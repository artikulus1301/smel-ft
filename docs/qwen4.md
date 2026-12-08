# Qwen4-Exp support (`qwen4`)

How the Qwen4 branch (`qwen4` git branch) maps `Qwen/Qwen4-35B-A3B` onto the layer-major, 8 GB pipeline, and how it
is tested. For the fine-tuning stages see the main README; for the streaming decensoring see
[decensor.md](decensor.md).

## What Qwen4 adds over Qwen3.5/3.6

Qwen4-Exp keeps the Qwen3.5 MoE skeleton (Gated DeltaNet + fused routed experts + shared expert) and changes the
residual stream and attention:

| feature | transformers | in the pipeline |
|---|---|---|
| **Hyper-connections** | `hc_count` parallel residual streams, flattened into the last dim: hidden state width `hc_count * hidden`; `GatedResidual` mixes the streams into a width-`hidden` input and injects a sublayer output into every stream | residual width = `Dims.residual_width`; `gated_residual` re-implements `Qwen4ExpTextGatedResidual`; `bottom`/`probe` repeat the embedding `hc_count` times |
| **Qwen Sparse Attention** | `Qwen4ExpTextQSAIndexer` selects ≤ `indexer_budget` tokens per query | `qwen_sparse_attention`: for `max_len ≤ indexer_budget` (2048) the indexer selects all visible tokens, so a plain causal attention fast path is used; longer sequences run the real indexer (`qwen4_sparse_attention`: `compress_ratio`-pooled blocks, relu top-k, tail tokens) |
| **Per-Layer Embedding (PLE / n-gram)** | hashed bigram/trigram embedding added on `ple_layer_ids` (layer 2); conv + gating | `_ngram_embedding`, `_ple_short_conv`, `_ple_packed` (context/conv reset at packed-sequence boundaries); `ctx.ids` carries the raw token ids |
| **Head** | no final norm; `hyper_connection_mixer` collapses the streams, then `lm_head` | `Dims.final_norm() is None`, `Dims.final_mixer()`; `LayerMajorRunner._head` uses the mixer for `qwen4` |
| **Gated DeltaNet** | `output_gate_type="sigmoid"` | `gated_rmsnorm(..., act=d.output_gate_type)` |

`mlp.experts.*` and `mlp.shared_expert.*` keep the Qwen3.5 names, so the fused-expert MoE path, packing and merge are
shared with `qwen3_5_moe`.

## Qwen Sparse Attention (indexer)

`qwen4_sparse_attention` (in `smel/layer_runner.py`) ports `Qwen4ExpTextQSAIndexer`: it projects an index q / raw
keys, pools the visible keys into `compress_ratio`-sized blocks (rotated at the block start), scores blocks with
`relu(q·pooled)` summed over heads, takes a deterministic top-`block_topk` (`block_topk = indexer_budget /
compress_ratio`), keeps those tokens plus the `< compress_ratio` tail, and runs SDPA over the resulting mask. For
`max_len ≤ indexer_budget` the mask is exactly causal, so the fast path (tested earlier) is used; the indexer runs
only for longer sequences (the training window stays ≤ 2048).

The per-query block selection is a Python loop (O(seq² / compress_ratio)); it only runs for long inputs. Chunked SDPA
(bitwise-identical to the full computation) and backward determinism are tested, as are LoRA gradients through the
QSA path vs autograd; a FlexAttention variant behind a flag is the remaining performance option.

## Code map

| file | qwen4 changes |
|---|---|
| `smel/model_io.py` | `Dims._qwen4` (`full_attention → qwen_sparse_attention`, `hc_*`, `indexer_*`, `ple_*`, `eos_token_id`), `Dims.residual_width`, `Checkpoint.final_norm/final_mixer`, `SHARED_MLP["qwen4"]` |
| `smel/layer_runner.py` | `rmsnorm_grouped`, `gated_residual`, PLE helpers, `layer_forward_qwen4`, qwen4 dispatch, head-mixer in `LayerMajorRunner._head`, optional `cap` for module I/O |
| `smel/bottom.py` | embedding repeated over `hc_count`, `residual_width` buffers, token ids in the seq context |
| `smel/moe.py` | `shared_mlp`/`moe_forward` accept `cap` (module I/O capture for decensoring) |
| `smel/tiny.py` | `tiny_qwen4_config` / `build_tiny_qwen4`; `save_tiny_checkpoint` keeps integer buffers exact |
| `scripts/pack.py`, `train.py`, `eval.py` | build/consume the qwen4 head (mixer vs final norm) |
| `scripts/make_tiny_e2e.py` | `--arch qwen4` |
| `configs/qwen4.yaml` | the profile for `Qwen/Qwen4-35B-A3B` |

## Config notes

- `data.max_len` must stay `≤ indexer_budget` (2048) to use the causal fast path.
- `model.expert_group` dequantizes experts in small groups (256 experts, top-8).
- Everything else (probe, select, cache, pack, train, merge, export) is unchanged; `model_dir` points at the bf16
  safetensors.

## PLE hot rows (default for probe/cache)

The n-gram embedding table is enormous, so it is never read whole. `smel/ple_hot.py`:

- `build_ple_hot(ck, token_seqs, layer_ids)` computes the corpus n-gram ids with the model's own arithmetic
  (`_ngram_ids`), deduplicates/sorts them, and reads **only those rows** via `Checkpoint.get_range` (one read per
  contiguous run) into a compact `PleHot` `[M, head_dim]`.
- `PleHot.gather` maps per-token ids with `searchsorted` and gathers the compact rows; ids not in the corpus (e.g. a
  new evaluation prompt) fall back to `Checkpoint.get_rows` and are cached ("gather on miss").
- `CheckpointSource(ple_hot=...)` skips streaming `ple.ple_embedding.ngram_embedding.weight`; `run_bottom` builds the
  store from all token sets, caches it to `out_dir/ple_hot_{l}.safetensors`, and passes it through the seq context so
  the layer forward uses the hot path.

On a tiny corpus this reads ~8% of the table; the tests check exact parity with the full path (hits and misses),
layer forward + packing, and save/load.

The **real** checkpoint stores the table sharded as `ngram_embedding.shard_{i}.weight` (the 5.26 layout; 128 parts,
160M rows in Qwen4-35B-A3B). `ple_table_parts` / `read_rows` map every global id to the part that owns it and read
only those rows: a 3-sequence corpus reads ~0.0005% of the table. `scripts/check_qwen4_real.py` validates this on the
real weights (hot rows equal the full-row reads) and runs one real QSA layer.

## PLE key/value precompute

PLE's `key` and `value` depend only on the token ids (through the n-gram embedding); `query`, the gate and the conv
depend on the hidden state. `smel/ple_kv.py` computes `key [N, hc*hidden]` and `value [N, hidden]` once per
dialog/layer (sequence by sequence, so the n-gram context resets exactly as at runtime) and stores them (`PleKV`,
safetensors). A consumer gathers the rows of its micro-batch and passes `ctx.ple_kv`; `_ple_packed` then skips the
re-hash and the `key_proj`/`value_proj` GEMMs. The store pairs with the hot rows (no whole-table read). Tests:
`tests/test_ple_kv.py` (exact parity with the on-the-fly path, with and without hot rows, save/load).

## Tests (`tests/test_qwen4.py`, `tests/test_qwen4_extra.py`, `tests/test_ple_hot.py`, `tests/test_ple_kv.py`)

Exactness against `transformers` on a tiny random model of the same class (fp32 unless noted):

- **Forward** `layer_forward_qwen4` vs `Qwen4ExpForCausalLM`: max rel error ~1e-6 for 17/40/64 tokens; sequence
  packing == separate runs.
- **PLE** forward vs HF: ~5e-7; PLE packing == separate.
- **GatedResidual** vs `Qwen4ExpTextGatedResidual`: mixed input and injection weights match.
- **Grouped RMSNorm** vs a hand-computed reference.
- **QSA guard / indexer**: sequences longer than `indexer_budget` run the real indexer and match `transformers`
  (lengths 12/17/40, fp32, max rel ~1e-6); packed sequences match separate runs.
- **Capture (`cap`)**: `o_proj`/`out_proj` and shared `down_proj` outputs equal `input @ Wᵀ`; `moe_forward` output is
  unchanged by capture.
- **Checkpoint/Dims**: `full_attention → qwen_sparse_attention`, `residual_width`, `final_norm is None`,
  `final_mixer` keys, integer PLE buffers keep `int64`, shard count.
- **Streamed bottom == in-memory layer loop** (bf16); **LoRA gradients == autograd** (loss identical, grad rel 1.6e-5).
- **Full tiny e2e** (`scripts/make_tiny_e2e.py --arch qwen4` + every stage): probe → select → cache → pack → train →
  eval → merge.

## Known limits

- The QSA indexer is implemented (block selection matches `transformers`) and a real QSA layer runs on the real weights
  (`scripts/check_qwen4_real.py`). The per-query selection is a Python loop used only for sequences longer than
  `indexer_budget`; training keeps `max_len ≤ 2048` on the causal fast path. Chunked SDPA (bitwise-identical) and
  backward determinism are covered; a FlexAttention variant behind a flag remains a performance option.
- PLE key/value precompute is wired into the decensor: `ple_kv_for_prompts` computes it once and both
  `forward_last_logits` passes (base and decensored) share the cache; the decensor builds the hot rows internally, so
  it works on the real sharded table. Persisting the store between stages for eval reuse is optional.