"""Real-weight sanity check for the Qwen4 path (needs the full checkpoint; not part of the fast test suite).

- Dims parse from the real config.
- PLE hot rows on the real (huge) n-gram table: only the corpus rows are read, and they equal the full-row reads.
- One real QSA layer forward is finite and its captured o_proj I/O satisfies out == in @ Wᵀ.

Usage: python scripts/check_qwen4_real.py [--model-dir C:/smel_data/Qwen4-35B-A3B] [--layer 3]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smel.layer_runner import layer_forward, make_ctx  # noqa: E402
from smel.model_io import Checkpoint  # noqa: E402
from smel.ple_hot import build_ple_hot, ple_table_parts, read_rows  # noqa: E402
from smel.stream import CheckpointSource  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"C:\smel_data\Qwen4-35B-A3B")
    ap.add_argument("--layer", type=int, default=3)          # a qwen_sparse_attention layer, no PLE
    ap.add_argument("--tokens", type=int, default=24)
    args = ap.parse_args()

    ck = Checkpoint(args.model_dir)
    d = ck.dims
    print(f"arch={d.arch} layers={d.n_layers} hidden={d.hidden} hc={d.hc_count} residual={d.residual_width}")
    print(f"ple_layer_ids={d.ple_layer_ids} indexer_budget={d.indexer_budget} ratio={d.indexer_compress_ratio} "
          f"layer_types[3]={d.layer_types[3]}")
    assert d.arch == "qwen4" and d.hc_count == 4

    # PLE hot rows on the real table: read only the rows the (small) corpus hashes to.
    l_ple = d.ple_layer_ids[0] - 1
    parts = ple_table_parts(ck, l_ple)
    total = sum(e - s for _, s, e in parts)
    print(f"PLE table: {len(parts)} part(s), {total} rows")
    g = torch.Generator().manual_seed(0)
    seqs = [torch.randint(0, d.vocab, (16,), generator=g) for _ in range(3)]
    hot = build_ple_hot(ck, seqs, [l_ple], device="cpu")[l_ple]
    print(f"PLE hot rows={len(hot)} ({100 * len(hot) / total:.4f}%)")
    sample = hot.ids[:16].tolist()
    full = read_rows(ck, parts, sample).to(hot.weight.dtype)
    assert torch.equal(full, hot.weight[:16]), "hot rows != full rows"
    print("PLE hot rows equal full rows: OK")

    # One real QSA layer (no PLE) forward + o_proj capture self-consistency.
    src = CheckpointSource(ck, "cuda")
    try:
        LW = src.get(args.layer)
        ids = torch.randint(0, d.vocab, (args.tokens,), generator=g).to("cuda")
        h = torch.randn(args.tokens, d.residual_width, device="cuda", dtype=torch.bfloat16,
                        generator=torch.Generator(device="cuda").manual_seed(1))
        ctx = make_ctx([args.tokens], d, "cuda", torch.bfloat16, ids=ids)
        cap = {}
        with torch.no_grad():
            out = layer_forward(h, LW, d, ctx, cap=cap)
        assert out.shape == h.shape and torch.isfinite(out).all()
        i, o = cap["attn.o_proj"]
        W = LW.W["self_attn.o_proj.weight"].float()
        err = (o.float() - i.float() @ W.T).abs().max().item()
        print(f"layer {args.layer}: out finite, o_proj I/O self-consistency {err:.2e}")
        assert err < 5e-2
    finally:
        src.close()
    print("Qwen4 real-weight check: OK")


if __name__ == "__main__":
    main()