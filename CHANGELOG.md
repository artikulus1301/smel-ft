# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Qwen4-Exp (`qwen4`) support.** Qwen4-35B-A3B is now a first-class architecture: hyper-connections
  (`hc_count` residual streams, residual width `hc_count * hidden`), Qwen Sparse Attention (QSA; the indexer is a
  no-op for sequences `<= indexer_budget = 2048`, so a causal fast path is used and asserted), the Per-Layer Embedding
  (PLE n-gram) table on layer 2, and the head collapse via `hyper_connection_mixer` instead of a final norm.
  - `smel/model_io.py`: `Dims._qwen4`, `residual_width`, `final_norm()` / `final_mixer()`.
  - `smel/layer_runner.py`: `rmsnorm_grouped`, `gated_residual`, PLE, `layer_forward_qwen4`, qwen4 head in the runner.
  - `smel/bottom.py`: embedding repeated over `hc_count`, residual width, token ids passed for PLE.
  - `scripts/pack.py`, `scripts/train.py`, `scripts/eval.py`: qwen4 head (mixer) wiring.
  - `configs/qwen4.yaml`; `scripts/make_tiny_e2e.py --arch qwen4`.
  - `tests/test_qwen4.py`: forward/PLE/packing vs transformers (fp32), checkpoint layout, streamed bottom vs in-memory
    bf16, and LoRA gradients vs autograd.
- **Streaming, training-free decensoring (Heretic MPOA).** `smel/decensor.py` + `scripts/decensor.py` compute the
  per-layer refusal directions and the magnitude-preserving orthogonal ablation deltas layer by layer, with the same
  streamed weights as probe/train and **without autoregressive generation**:
  - `collect_residual_means` (Heretic-faithful: hyper-connection streams are averaged; the last residual is the
    post-mixer output for qwen4 and the post-final-norm output otherwise), `compute_directions`,
    `mpoa_delta_2d` / `mpoa_delta_experts` (`none` / `pre` / `full` with low-rank SVD), `layer_deltas` and the
    `WeightDistribution` schedule.
  - `tests/test_decensor.py`: direction-zeroing, residual means vs transformers, target mapping, delta application.
- **Streaming decensor: merge and ARA.**
  - `merge_deltas` writes a decensored model copy (`W + delta`, shard-aware, unchanged shards are hard-linked);
    `scripts/decensor.py --merge-out/--verify`.
  - ARA: `ara_loss` / `ara_optimize` (L-BFGS with strong-Wolfe line search, row-magnitude preservation) and the
    streaming module I/O collection (`collect_module_io` for `o_proj` / `out_proj`, the shared down projection and
    the routed experts' down projection at the last token) with `ara_layer_deltas`.
  - `scripts/decensor.py --method {mpoa,ara}` (and `--merge-out`); ARA runs on the streamed module I/O.
  - `forward_last_logits` + `kl_divergence`: a single-forward KL score per trial (streamable), for schedule search and
    validation without autoregressive generation.
- `data`: tool schemas (`tools`) are passed through the chat template in `encode_chat`.
- **Qwen4 PLE hot rows.** `smel/ple_hot.py` reads only the n-gram table rows the corpus hashes to (coalesced
  `Checkpoint.get_range`), with `PleHot.gather` (searchsorted + gather-on-miss fallback). `CheckpointSource(ple_hot=...)`
  skips streaming the full table and `run_bottom` builds/caches the store from all token sets. Tests:
  `tests/test_ple_hot.py` (parity with the full path, packing, save/load); docs in `docs/qwen4.md`.
- **Qwen4 PLE key/value precompute.** `smel/ple_kv.py` computes the ids-only `key`/`value` per dialog/layer once
  (`PleKV`, safetensors) and reuses them through `ctx.ple_kv`, skipping the re-hash and the key/value projections.
  Tests: `tests/test_ple_kv.py` (exact parity on-the-fly vs precomputed, with/without hot rows, save/load).
- **Qwen4 Qwen Sparse Attention (QSA) indexer (step 2).** `qwen4_sparse_attention` ports the indexer: `compress_ratio`
  block pooling (rotated at block starts), `relu(q·pooled)` scoring, deterministic top-`block_topk`, tail tokens, and
  SDPA over the selected mask. Used for sequences longer than `indexer_budget`; `≤ 2048` keeps the causal fast path.
  Tests: `tests/test_qsa.py` (fp32 vs transformers for lengths 12/17/40, packing); LoRA gradients through the QSA
  path vs autograd (`tests/test_qwen4.py`); the guard test now checks it runs.
- **Qwen4 real checkpoint layout.** The PLE n-gram table is stored **sharded** (`ngram_embedding.shard_{i}.weight`,
  128 parts / 160M rows in Qwen4-35B-A3B); `ple_table_parts` / `read_rows` map ids to parts so the hot-rows path reads
  only the corpus rows (~0.0005% for a short corpus). `scripts/check_qwen4_real.py` validates it and a real QSA layer
  on the real weights.
- **Step 1 — PLE key/value reuse in the decensor.** `ple_kv_for_prompts` computes key/value once and
  `forward_last_logits(ple_kv=...)` reuses it across the base/decensored passes; the decensor builds the hot rows
  internally so it works on the real sharded table; `--report-kl` shares one cache. Test: `tests/test_ple_kv.py`.
- **Step 2 — QSA chunked SDPA and determinism.** Chunked query SDPA (bitwise-identical to the full computation) is used
  from the dispatcher (chunk 256); forward/backward determinism (`tests/test_qsa.py`) and LoRA gradients through the
  QSA path vs autograd are tested.
- **Decensor GGUF export, refusal validation, schedule search, FlexAttention flag.**
  - `scripts/decensor_gguf.py` + `hf_name_to_gguf`: patch a base GGUF with decensor deltas (same ggml type + imatrix;
    `o_proj → attn_output.weight`, experts `down → ffn_down_exps.weight`, shared → `ffn_down_shexp.weight`); F32 direct,
    quantized needs llama.cpp; `--dry-run`.
  - `smel/refusal.py` + `scripts/refusal_eval.py`: keyword refusal rate driven by `llama-cli`.
  - `smel/search.py` + `scripts/decensor_search.py`: TPE (Optuna when present) / deterministic random search over the
    MPOA schedule by KL.
  - `qwen4_sparse_attention(backend="flex")` gated (raises when `flex_attention` is absent); chunked SDPA stays default.
  - Tests: `tests/test_refusal_search_gguf.py` (refusal detector, search minimum, GGUF name map); QSA flex gating.

### Fixed

- `save_tiny_checkpoint` now keeps integer/bool buffers exact; casting Qwen4's int64 PLE n-gram id buffers to bf16
  corrupted them.
- Decensor delta evaluation now modifies a shallow copy of each streamed layer per prompt, so deltas are neither
  accumulated across prompts nor lost when the streaming source evicts a layer (KL is exact). `scripts/decensor.py`
  gains `--report-kl` (KL(base||decensored) on the prompts, two forwards, no generation).

## Notes

- Docs: [docs/qwen4.md](docs/qwen4.md) (Qwen4-Exp support and tests), [docs/decensor.md](docs/decensor.md)
  (streaming MPOA / ARA design, usage and tests).
- Refusal-rate scoring is not part of the streaming path (it needs generation); evaluate the exported GGUF in
  llama.cpp. KL-based scoring (one forward pass per trial) and the ARA modifier are implemented.