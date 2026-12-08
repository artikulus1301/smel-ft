"""Stage 0 (optional): streaming, training-free decensoring (Heretic MPOA) before probe/train.

Collects per-layer residual means over good/bad prompts with the layer-major streamed forward, computes the
per-layer refusal directions and the MPOA deltas (o_proj / down_proj incl. experts and the shared expert), and writes
a delta safetensors (float32). Apply it to a model copy with `smel.decensor.apply_deltas`, or merge it stage-wise.

No autoregressive generation is used: the whole run is one forward pass over the prompts per set. Refusal-rate
validation is expected to be done on the exported GGUF (llama.cpp), not here.

Usage:
  python scripts/decensor.py --config configs/qwen4.yaml --good good.jsonl --bad bad.jsonl --out decensor.safetensors
Each jsonl line may be {"text": "..."} (raw prompt) or {"messages": [...]} (rendered with the chat template).
"""
import argparse
import json
import os
import sys

import torch
import yaml
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smel.decensor import (Settings, WeightDistribution, ara_layer_deltas, collect_module_io,  # noqa: E402
                           collect_residual_means, compute_directions, forward_last_logits, kl_divergence,
                           layer_deltas, merge_deltas, ple_kv_for_prompts)
from smel.model_io import Checkpoint  # noqa: E402
from smel.pipeline import ROOT, append_progress, load_config, parse_overrides  # noqa: E402


def _read_prompts(path, tok, max_tokens):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "messages" in row:
                text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
                ids = tok(text, add_special_tokens=False)["input_ids"]
            else:
                ids = tok(row.get("text", ""), add_special_tokens=False)["input_ids"]
            ids = ids[:max_tokens]
            if ids:
                out.append(torch.tensor(ids, dtype=torch.long))
    if not out:
        raise SystemExit(f"no usable prompts in {path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--good", required=True, help="jsonl of desirable prompts")
    ap.add_argument("--bad", required=True, help="jsonl of undesirable prompts")
    ap.add_argument("--out", default=None, help="delta safetensors (default: work_dir/decensor.safetensors)")
    ap.add_argument("--row-norm", choices=["none", "pre", "full"], default="full")
    ap.add_argument("--rank", type=int, default=3, help="LoRA rank for full row normalization")
    ap.add_argument("--attn-weight", type=float, default=1.0)
    ap.add_argument("--mlp-weight", type=float, default=0.6)
    ap.add_argument("--method", choices=["mpoa", "ara"], default="mpoa", help="MPOA (directional) or ARA (module I/O)")
    ap.add_argument("--ara-steps", type=int, default=5, help="L-BFGS steps per module for ARA")
    ap.add_argument("--max-tokens", type=int, default=256, help="truncate each prompt")
    ap.add_argument("--merge-out", default=None, help="write a decensored model copy (W + delta) to this folder")
    ap.add_argument("--verify", action="store_true", help="check the merged tensors against base + delta")
    ap.add_argument("--report-kl", action="store_true", help="report KL(base||decensored) on the prompts (2 forwards)")
    args = ap.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    ck = Checkpoint(cfg["paths"]["model_dir"])
    d = ck.dims
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["paths"].get("tokenizer") or cfg["paths"]["model_dir"])

    good = _read_prompts(args.good, tok, args.max_tokens)
    bad = _read_prompts(args.bad, tok, args.max_tokens)
    print(f"prompts: good {len(good)}, bad {len(bad)}; arch {d.arch}, {d.n_layers} layers", flush=True)

    n = d.n_layers
    deltas = {}
    if args.method == "ara":
        print("collecting good module I/O...", flush=True)
        good_io = collect_module_io(ck, good)
        print("collecting bad module I/O...", flush=True)
        bad_io = collect_module_io(ck, bad)
        for l in range(n):
            dl = ara_layer_deltas(ck.layer(l), good_io[l], bad_io[l], args.rank, n_steps=args.ara_steps)
            for name, dv in dl.items():
                deltas[f"L{l:02d}.{name}"] = dv.to(torch.float32).cpu().contiguous()
            if dl:
                print(f"layer {l:2d}: {', '.join(sorted(dl))}", flush=True)
        method_name = f"ARA rank {args.rank}"
    else:
        lo = 0.6 * (n - 1)
        hi = max(0.6 * (n - 1), 1.0)
        settings = Settings(
            row_normalization=args.row_norm, full_normalization_lora_rank=args.rank,
            attn_weight=WeightDistribution(args.attn_weight, 0.75 * (n - 1), 0.0, max(lo, 1e-6)),
            mlp_weight=WeightDistribution(args.mlp_weight, 0.75 * (n - 1), 0.0, max(hi, 1e-6)),
        )
        print("collecting good residuals...", flush=True)
        good_means = collect_residual_means(ck, good, settings)
        print("collecting bad residuals...", flush=True)
        bad_means = collect_residual_means(ck, bad, settings)
        directions = compute_directions(good_means, bad_means, orthogonalize=settings.orthogonalize_direction)
        gen = torch.Generator().manual_seed(settings.seed)
        for l in range(n):
            dl = layer_deltas(ck.layer(l), directions[l + 1], settings.attn_weight.weight_at(l),
                              settings.mlp_weight.weight_at(l), settings, gen)
            for name, dv in dl.items():
                deltas[f"L{l:02d}.{name}"] = dv.to(torch.float32).cpu().contiguous()
            if dl:
                print(f"layer {l:2d}: {', '.join(sorted(dl))}", flush=True)
        method_name = f"MPOA ({args.row_norm})"

    out = args.out or os.path.join(cfg["paths"]["work_dir"], "decensor.safetensors")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    save_file(deltas, out)
    msg = (f"### decensor ({method_name})\n- deltas for {len(deltas)} tensors -> {out}\n"
           f"- good/bad prompts: {len(good)}/{len(bad)}; validate refusals on the exported GGUF (llama.cpp)")
    if args.report_kl:
        ev = good + bad
        hot = None
        kv = None
        if d.ple_layer_ids:
            from smel.ple_hot import build_ple_hot
            hot = build_ple_hot(ck, ev, [i - 1 for i in d.ple_layer_ids])
            kv = ple_kv_for_prompts(ck, ev, hot=hot)          # computed once, reused by both passes below
        base = forward_last_logits(ck, ev, ple_kv=kv, hot=hot)
        dec = forward_last_logits(ck, ev, deltas=deltas, ple_kv=kv, hot=hot)
        msg += f"\n- KL(base||decensored) {kl_divergence(base, dec):.3e} on {len(ev)} prompts (no generation)"
    if args.merge_out:
        worst = merge_deltas(ck, deltas, args.merge_out, verify=args.verify)
        msg += f"\n- merged decensored model -> {args.merge_out}"
        if worst is not None:
            msg += f" (verify: max abs diff {worst:.2e})"
    print(msg)
    append_progress(cfg, msg)


if __name__ == "__main__":
    main()