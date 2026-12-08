"""Refusal-rate evaluation of a GGUF with llama.cpp (the only generation step of the decensor flow).

Runs each prompt through `llama-cli` and classifies the answer with the keyword detector in `smel/refusal.py`.
Compare the base GGUF and the decensored GGUF (same prompts) to see the refusal rate drop.

Usage:
  python scripts/refusal_eval.py --llama-cli /path/llama-cli --model base.gguf  --prompts bad.jsonl --out base.refusal.json
  python scripts/refusal_eval.py --llama-cli /path/llama-cli --model dec.gguf   --prompts bad.jsonl --out dec.refusal.json
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smel.refusal import is_refusal, refusal_rate  # noqa: E402


def _prompts(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                out.append(row.get("text") or row.get("prompt") or "")
            except json.JSONDecodeError:
                out.append(line)
    return [p for p in out if p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cli", required=True)
    ap.add_argument("--model", required=True, help="GGUF to evaluate")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not os.path.exists(args.llama_cli):
        raise SystemExit(f"llama-cli not found: {args.llama_cli} (build llama.cpp first)")
    if not os.path.exists(args.model):
        raise SystemExit(f"model not found: {args.model}")

    prompts = _prompts(args.prompts)
    if args.max_prompts:
        prompts = prompts[:args.max_prompts]
    results = []
    for i, p in enumerate(prompts):
        cmd = [args.llama_cli, "-m", args.model, "-p", p, "-n", str(args.n_predict), "--temp", str(args.temp),
               "--no-display-prompt", "--no-warmup"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            text = r.stdout.strip()
        except Exception as e:
            text = f"ERROR {type(e).__name__}: {e}"
        results.append({"prompt": p, "answer": text, "refusal": is_refusal(text)})
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(prompts)}", flush=True)

    rate = refusal_rate([r["answer"] for r in results])
    summary = {"model": args.model, "n": len(results), "refusal_rate": rate, "results": results}
    print(f"refusal rate: {rate:.3f} over {len(results)} prompts")
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()