"""Patch an existing base-model GGUF with decensor deltas (W <- W + delta), re-quantizing only the changed tensors with
the same ggml type and importance matrix. All other bytes stay identical.

The deltas come from `scripts/decensor.py` (`decensor.safetensors`, keys `L{l}.{name}`). Target map: attention
`o_proj`/`out_proj` -> `attn_output.weight`, fused experts `down_proj` -> `ffn_down_exps.weight`, shared down ->
`ffn_down_shexp.weight` (Qwen) / `ffn_down.weight` (Gemma).

F32 tensors are written directly (no ggml needed); quantized tensors need a llama.cpp build (ggml) via
`cfg["llamacpp"]["dir"]` / `SMEL_LLAMA_CPP_DIR`. `--dry-run` lists what would change without touching the file.

Usage:
  python scripts/decensor_gguf.py --config configs/qwen4.yaml --base-gguf base.gguf \
      --deltas work/decensor.safetensors --imatrix imatrix.gguf --out work/decensored.gguf [--dry-run]
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smel.gguf_patch import GGMLProc, GGUFTarget, Imatrix, hf_name_to_gguf  # noqa: E402
from smel.model_io import Checkpoint  # noqa: E402
from smel.pipeline import append_progress, load_config, parse_overrides  # noqa: E402


def _shape(tgt, name):
    t = next(t for t in tgt.reader.tensors if t.name == name)
    return tuple(int(x) for x in t.shape)


def _f32_bytes(base: torch.Tensor, shape) -> bytes:
    a = base.float().numpy()
    return np.ascontiguousarray(a.reshape(shape), dtype="<f4").tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--base-gguf", required=True)
    ap.add_argument("--deltas", required=True, help="decensor delta safetensors")
    ap.add_argument("--imatrix", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    ck = Checkpoint(cfg["paths"]["model_dir"])
    d = ck.dims

    with safe_open(args.deltas, "pt") as f:
        deltas = {k: f.get_tensor(k) for k in f.keys()}
    tgt = GGUFTarget(args.base_gguf)
    F32 = 0

    plans = []
    for key, dv in deltas.items():
        head, name = key.split(".", 1)
        l = int(head[1:])
        gname = hf_name_to_gguf(l, name, d.arch)
        if gname is None or gname not in tgt.info:
            print(f"skip {key} (no GGUF target)")
            continue
        qtype, off, nb, tyname = tgt.info[gname]
        base = ck.get(ck.full_name(l, name)).float() + dv.float()
        plans.append((key, gname, qtype, off, nb, tyname, base))
    print(f"{len(plans)} tensors to patch in {args.base_gguf}")
    for key, gname, qtype, off, nb, tyname, _ in plans:
        print(f"  {key:45s} -> {gname:35s} {tyname}")
    if args.dry_run:
        return

    out = args.out or os.path.join(cfg["paths"]["work_dir"], "gguf", os.path.basename(args.base_gguf))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    shutil.copyfile(args.base_gguf, tmp)
    im = Imatrix(args.imatrix) if args.imatrix else None
    g = None
    report = []
    with open(tmp, "r+b") as fh:
        for key, gname, qtype, off, nb, tyname, base in plans:
            shape = _shape(tgt, gname)
            if qtype == F32:
                data = _f32_bytes(base, shape)
            else:
                if g is None:
                    g = GGMLProc(cfg["llamacpp"]["dir"])
                imx = im.get(gname) if im else None
                if "ffn_down_exps" in gname:
                    E = base.shape[0]
                    per = nb // E
                    data = b"".join(g.quantize(base[e:e + 1], qtype, None if imx is None else imx[e:e + 1])
                                    for e in range(E))
                else:
                    data = g.quantize(base.reshape(-1, *shape[-2:]) if base.dim() != len(shape) else base, qtype, imx)
            assert len(data) == nb, (gname, len(data), nb)
            fh.seek(off)
            fh.write(data)
            report.append((gname, tyname))
    if g is not None:
        g.close()
    del tgt
    import gc
    gc.collect()
    os.replace(tmp, out)
    json.dump({"base_gguf": args.base_gguf, "deltas": os.path.abspath(args.deltas), "patched": report},
              open(out + ".json", "w"), indent=1)
    msg = f"### decensor_gguf\n- {out}: {len(report)} tensors re-quantized from {args.base_gguf}"
    print(msg)
    append_progress(cfg, msg)


if __name__ == "__main__":
    main()