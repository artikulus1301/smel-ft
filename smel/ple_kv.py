"""Qwen4 PLE key/value precompute.

The PLE `key` and `value` depend only on the token ids (through the n-gram embedding), not on the hidden state; the
`query`, gate and the conv depend on the hidden state and are computed on the fly. So key/value can be computed once
per dialog/layer and reused across passes (eval, decensor trials, training recompute) instead of re-hashing and
re-projecting every time. This module builds that cache from a token set (ids + offsets) and stores it.

The tensors are plain [N, ...] slices aligned to the token set's rows, so a consumer gathers the rows of its
micro-batch: `kv.key[rows], kv.value[rows]` and passes them through `ctx.ple_kv`.
"""
from __future__ import annotations

import os

import torch

from .layer_runner import _ple_key_value


class PleKV:
    """Per-token key [N, hc_count*hidden] and value [N, hidden] for one PLE layer, aligned to a token set's rows."""

    def __init__(self, key: torch.Tensor, value: torch.Tensor):
        self.key, self.value = key, value

    def rows(self, rows):
        return self.key[rows], self.value[rows]

    def to(self, device):
        self.key, self.value = self.key.to(device), self.value.to(device)
        return self

    def half_kv(self):
        """The (key, value) tuple to put on `ctx.ple_kv` for a whole packed stream."""
        return self.key, self.value

    def save(self, path: str):
        from safetensors.torch import save_file
        save_file({"key": self.key.cpu().contiguous(), "value": self.value.cpu().contiguous()}, path)

    @classmethod
    def load(cls, path: str, device="cpu"):
        from safetensors import safe_open
        with safe_open(path, "pt") as f:
            return cls(f.get_tensor("key").to(device), f.get_tensor("value").to(device))


def build_ple_kv(ck, ts, layer_ids, hot=None, device="cuda", dtype=torch.bfloat16):
    """Compute `PleKV` per PLE layer for a token set (`ts.ids`, `ts.offsets`, `ts.lengths`), sequence by sequence so
    the n-gram context resets exactly as at runtime. With `hot` the big n-gram table is never read whole."""
    from .layer_runner import _ngram_embedding  # noqa: F401  (documented dependency of _ple_key_value)
    d = ck.dims
    p = "ple.ple_embedding."
    out = {}
    for l in layer_ids:
        W = {}
        for n in ("ple.key_proj.weight", "ple.value_proj.weight", "ple.norm_key.weight",
                  "ple.ple_embedding.layer_multipliers", "ple.ple_embedding.ngram_heads_vocab_sizes",
                  "ple.ple_embedding.ngram_heads_offsets"):
            W[n] = ck.get(ck.full_name(l, n))
        if hot is None:
            W["ple.ple_embedding.ngram_embedding.weight"] = ck.get(
                ck.full_name(l, "ple.ple_embedding.ngram_embedding.weight"))
        W = {k: v.to(device) for k, v in W.items()}
        keys, vals = [], []
        for i in range(len(ts.lengths)):
            a, b = int(ts.offsets[i]), int(ts.offsets[i + 1])
            ids = torch.from_numpy(ts.ids[a:b].astype("int64")).to(device)
            k, v = _ple_key_value(ids, W, d, hot.get(l) if hot else None)
            keys.append(k.detach().to("cpu", dtype))
            vals.append(v.detach().to("cpu", dtype))
        out[l] = PleKV(torch.cat(keys), torch.cat(vals))
    return out


def save_ple_kv_dir(kvs: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for l, kv in kvs.items():
        kv.save(os.path.join(out_dir, f"ple_kv_{l}.safetensors"))


def load_ple_kv_dir(out_dir: str, layer_ids, device="cuda"):
    out = {}
    for l in layer_ids:
        p = os.path.join(out_dir, f"ple_kv_{l}.safetensors")
        if os.path.exists(p):
            out[l] = PleKV.load(p, device=device)
    return out