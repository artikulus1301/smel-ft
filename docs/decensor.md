# Streaming, training-free decensoring (Heretic MPOA / ARA)

`smel/decensor.py` + `scripts/decensor.py` apply a Heretic-style, training-free modification **layer by layer**, with
the same streamed weights as probe/train (peak VRAM ~ one layer) and **without autoregressive generation**. Two
modifiers are implemented: MPOA (directional ablation) and ARA (Arbitrary-Rank Ablation).

The one thing that needs generation — the refusal rate — is measured on the exported GGUF in llama.cpp. Everything
here is a single forward pass per prompt set.

## Why it is streamable

Both modifiers need only forward-pass quantities:

| modifier | needs | cost |
|---|---|---|
| **MPOA** (Magnitude-Preserving Orthogonal Ablation) | per-layer residual means over good/bad prompts | 2 forward passes over the prompt sets |
| **ARA** (Arbitrary-Rank Ablation) | per-layer module I/O (input/output of `o_proj` / `down_proj`) over good/bad prompts | 2 forward passes; the L-BFGS then runs on the **cached** I/O, no model in the loop |

So collection is layer-major (like `probe`), the delta is a per-weight low-rank update, and the result is written with
`merge_deltas` (shard-aware, hard-links unchanged shards). No generation, no full model in memory.

## MPOA

1. **Residual means.** For each prompt, run all layers and take the last-token residual entering/leaving each layer,
   collapsing the hyper-connection streams (mean over `hc_count`) to width `hidden`. Heretic's indexing is mirrored:
   index 0 is the embedding, index `l+1` is the output of layer `l`, and the last entry is the post-mixer output
   (qwen4) or the post-final-norm output (Qwen/Gemma).
2. **Direction.** `v_l = normalize(bad_l − good_l)`, orthogonalized against `normalize(good_l)`.
3. **Delta.** For a target weight `W` (2-D) and unit direction `v`:

   ```
   delta W = −λ · v (vᵀ W)                       # rank-1 (row-norm none / pre)
   ```

   with row-normalization variants: `none`, `pre` (adapt a row-normalized weight), `full` (renormalize rows to the
   original magnitudes, then approximate the delta with a rank-`r` SVD). Fused experts `[E, out, in]` are handled per
   expert. Targets: attention `o_proj` / `out_proj`, `mlp.down_proj`, `mlp.shared_expert.down_proj`, and the fused
   `mlp.experts.down_proj`.
4. **Weights.** A triangular `WeightDistribution` (max at ~0.75·(N−1), linear falloff) sets λ per layer for the
   attention and MLP components separately.

## ARA

1. **Module I/O.** `collect_module_io` records, at the last token, the input/output of `o_proj`/`out_proj`, the shared
   `down_proj`, and (from the fused bank) the routed experts' `down_proj`.
2. **Optimization.** For each module, `ara_optimize` runs L-BFGS (strong-Wolfe) on a rank-`r` LoRA `(A, B)` that
   minimizes

   ```
   preserve_good·‖new_good − good‖²  +  steer_bad·( dist(new_bad, good) − overcorrect·dist(new_bad, bad) )
   ```

   using only the cached I/O (`new = x·Wᵀ + (x·Aᵀ)·Bᵀ`); row magnitudes are preserved by rescaling the outputs.
3. **Delta.** `delta W = B @ A`, per module (experts: per expert).

## Scoring without generation

- `forward_last_logits(ck, prompts, deltas=...)` returns last-token logits per prompt, applying the deltas to a
  shallow copy of each streamed layer per prompt (so they never accumulate and survive layer eviction).
- `kl_divergence(base, decensored)` gives the drift `KL(base‖decensored)`. Use it to keep the modification small; it is
  not a refusal metric.
- **Refusal rate** must be measured on the exported GGUF (llama.cpp), the only generation step.

## Usage

```bash
# MPOA (directional), write a float32 delta file:
python scripts/decensor.py --good good.jsonl --bad bad.jsonl --row-norm full --rank 3 \
    --out work/decensor.safetensors --report-kl

# ARA (module I/O), merge straight into a decensored model copy:
python scripts/decensor.py --good good.jsonl --bad bad.jsonl --method ara --rank 16 --ara-steps 5 \
    --merge-out work/decensored --verify

# with a non-default profile (e.g. Qwen4):
python scripts/decensor.py --config configs/qwen4.yaml --good good.jsonl --bad bad.jsonl --merge-out work/decensored
```

`good.jsonl` / `bad.jsonl` are line-delimited `{"text": ...}` or `{"messages": [...]}`. `--merge-out` writes a model
copy with `W ← W + Δ` (unchanged shards hard-linked); `--verify` checks `merged == base + delta`.

## GGUF export, refusal validation, search, FlexAttention

- **GGUF export** (`scripts/decensor_gguf.py`): patch a base-model GGUF with the deltas (`W ← W + Δ`), re-quantizing
  only the changed tensors with the same ggml type and importance matrix. Name map (`hf_name_to_gguf`): attention
  `o_proj`/`out_proj → attn_output.weight`, fused experts `down_proj → ffn_down_exps.weight`, shared down →
  `ffn_down_shexp.weight` (Qwen) / `ffn_down.weight` (Gemma). F32 tensors are written directly; quantized tensors need a
  llama.cpp build (ggml). `--dry-run` lists the changes without touching the file.
- **Refusal validation** (`smel/refusal.py`, `scripts/refusal_eval.py`): keyword refusal detector + a `llama-cli`
  driver that runs a harmful-prompt jsonl and reports the refusal rate. Run it on the base and decensored GGUFs — the
  only generation step.
- **Schedule search** (`smel/search.py`, `scripts/decensor_search.py`): minimize `KL(base‖decensored)` over the MPOA
  schedule (attn/mlp weight, peak position). Uses Optuna TPE when installed, otherwise a deterministic random search.
- **FlexAttention**: `qwen4_sparse_attention(backend="flex")` is gated — it raises on torch builds without
  `torch.nn.attention.flex_attention` (this build has none) instead of silently changing results; the chunked SDPA
  backend is the default.

## Pipeline placement

`download → decensor (optional) → probe → select → cache → pack → train → eval → merge → export_gguf`. Run decensor
on the base model first; the persona LoRA then trains on the decensored weights.

## Tests (`tests/test_decensor.py`)

- Rank-1 MPOA zeroes the direction projection (0.055 → 2.8e-8); row-magnitude ARA decreases its objective.
- Residual means == `transformers` hidden states (qwen4 and qwen3.5; bf16).
- Directions are unit; layer targets map correctly (incl. fused experts and shared).
- `collect_module_io` self-consistency `out == in @ Wᵀ` (attention/shared and routed experts).
- `merge_deltas` reproduces `base + delta` (verify 2e-4) and leaves untouched tensors byte-identical.
- `forward_last_logits` + `kl_divergence`: KL(base‖base)=0, KL>0 with a delta, and no per-prompt accumulation.
- `ara_layer_deltas` produces finite deltas of the right shape, including 3-D expert deltas.

## Known limits

- Expert I/O is captured at the **last token** only (one sample per prompt per routed expert).
- PLE / n-gram embeddings are not a decensor target (attention + MLP down-projections are).
- Schedule search currently uses a fixed `WeightDistribution`; an Optuna search over (KL, refusal) is the next step.
- Refusal scoring lives on the GGUF side, not in this module.