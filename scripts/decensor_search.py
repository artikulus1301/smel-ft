"""Search the MPOA decensor schedule by minimizing KL(base||decensored) (and optionally a refusal penalty from a GGUF).

Uses Optuna TPE when installed, otherwise a deterministic random search (`smel/search.py`). The objective builds the
deltas for a candidate schedule with `smel.decensor` and scores them with `forward_last_logits` + `kl_divergence` on
the good/bad prompts (no generation; PLE key/value is computed once).

Usage: python scripts/decensor_search.py --config configs/qwen4.yaml --good good.jsonl --bad bad.jsonl --n-trials 30
"""
import argparse
import json
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smel.decensor import (Settings, WeightDistribution, collect_residual_means, compute_directions,  # noqa: E402
                           forward_last_logits, kl_divergence, layer_deltas, ple_kv_for_prompts)
from smel.model_io import Checkpoint  # noqa: E402
from smel.ple_hot import build_ple_hot  # noqa: E402
from smel.pipeline import load_config, parse_overrides  # noqa: E402
from smel.search import search_schedule  # noqa: E402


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
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--good", required=True)
    ap.add_argument("--bad", required=True)
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--row-norm", choices=["pre", "full"], default="pre")
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    ck = Checkpoint(cfg["paths"]["model_dir"])
    d = ck.dims
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["paths"].get("tokenizer") or cfg["paths"]["model_dir"])
    good, bad = _read_prompts(args.good, tok, args.max_tokens), _read_prompts(args.bad, tok, args.max_tokens)
    if not good or not bad:
        raise SystemExit("need non-empty good and bad prompts")
    ev = good + bad
    hot = build_ple_hot(ck, ev, [i - 1 for i in d.ple_layer_ids]) if d.ple_layer_ids else None
    ple_kv = ple_kv_for_prompts(ck, ev, hot=hot) if d.ple_layer_ids else None
    n = d.n_layers

    def score(params):
        s = Settings(
            row_normalization=args.row_norm, full_normalization_lora_rank=args.rank,
            attn_weight=WeightDistribution(params["attn"], params["pos"] * (n - 1), 0.0, max(0.6 * (n - 1), 1.0)),
            mlp_weight=WeightDistribution(params["mlp"], params["pos"] * (n - 1), 0.0, max(0.6 * (n - 1), 1.0)),
        )
        gm, bm = collect_residual_means(ck, good, s), collect_residual_means(ck, bad, s)
        v = compute_directions(gm, bm, s.orthogonalize_direction)
        gen = torch.Generator().manual_seed(s.seed)
        deltas = {}
        for l in range(n):
            for name, dv in layer_deltas(ck.layer(l), v[l + 1], s.attn_weight.weight_at(l),
                                         s.mlp_weight.weight_at(l), s, gen).items():
                deltas[f"L{l:02d}.{name}"] = dv.float()
        base = forward_last_logits(ck, ev, ple_kv=ple_kv, hot=hot)
        dec = forward_last_logits(ck, ev, deltas=deltas, ple_kv=ple_kv, hot=hot)
        return kl_divergence(base, dec)

    space = {"attn": ("float", 0.3, 1.3), "mlp": ("float", 0.0, 1.0), "pos": ("float", 0.5, 1.0)}
    best, best_score, hist = search_schedule(score, space, n_trials=args.n_trials, seed=0)
    out = {**(best or {}), "kl": best_score}
    print(json.dumps(out, indent=1))
    if args.out:
        json.dump({"best": out, "history": hist}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()