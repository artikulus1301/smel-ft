"""Qwen4 PLE hot rows: read only the n-gram embedding rows the corpus actually hashes to, instead of the whole
(very large) table.

The n-gram ids of a token corpus are computed offline with the same arithmetic as the model
(`layer_runner._ngram_ids`), deduplicated and sorted. The checkpoint rows for those ids are read with a single
`get_range` per contiguous run (coalesced) into a compact `[M, head_dim]` tensor. At runtime the layer maps its
per-token n-gram ids to compact rows with `searchsorted` and gathers; ids that were not in the corpus (e.g. a new
prompt at evaluation) fall back to a `get_rows` read from the checkpoint ("gather on miss") which is cached.

This is the memory win for real Qwen4: the PLE table (tens of GB) is never read whole.
"""
from __future__ import annotations

import json
import os

import torch


class PleHot:
    """Compact n-gram embedding rows for one PLE layer: sorted `ids` and the aligned `weight` rows."""

    def __init__(self, ids: torch.Tensor, weight: torch.Tensor, ck=None, name: str | None = None, device="cuda",
                 dtype=None):
        self.ids = ids.to(device=device, dtype=torch.long)
        self.weight = (weight if dtype is None else weight.to(dtype)).to(device)
        self._ck, self._name = ck, name
        self._cache = {}

    def __len__(self) -> int:
        return int(self.ids.numel())

    def to(self, device):
        self.ids, self.weight = self.ids.to(device), self.weight.to(device)
        return self

    def _fetch(self, ids: torch.Tensor) -> torch.Tensor:
        uniq, inv = torch.unique(ids, return_inverse=True)
        upl = uniq.tolist()
        missing = [int(u) for u in upl if int(u) not in self._cache]
        if missing:
            if self._ck is None or self._name is None:
                raise KeyError(f"PLE hot rows: {len(missing)} ids not in the corpus and no checkpoint fallback")
            rows = self._ck.get_rows(self._name, missing)
            for k, u in enumerate(missing):
                self._cache[int(u)] = rows[k].cpu()
        return torch.stack([self._cache[int(u)] for u in upl])[inv.cpu()].to(self.weight.device, self.weight.dtype)

    def gather(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """ngram_ids [.., heads] int64 -> embeddings [.., heads, head_dim]."""
        flat = ngram_ids.reshape(-1)
        idx = torch.searchsorted(self.ids, flat)
        idx_c = idx.clamp(max=max(len(self) - 1, 0))
        hit = (idx < len(self)) & (self.ids[idx_c] == flat)
        emb = self.weight.new_zeros((flat.numel(), self.weight.shape[1]))
        if hit.any():
            emb[hit] = self.weight[idx_c[hit]]
        miss = ~hit
        if miss.any():
            emb[miss] = self._fetch(flat[miss])
        return emb.view(*ngram_ids.shape, self.weight.shape[1])

    def save(self, path: str):
        from safetensors.torch import save_file
        save_file({"ids": self.ids.cpu().contiguous(), "weight": self.weight.cpu().contiguous()}, path)
        with open(path + ".json", "w") as f:
            json.dump({"name": self._name, "count": int(self.ids.numel())}, f)

    @classmethod
    def load(cls, path: str, ck=None, device="cuda"):
        from safetensors import safe_open
        with safe_open(path, "pt") as f:
            ids, weight = f.get_tensor("ids"), f.get_tensor("weight")
        name = None
        if os.path.exists(path + ".json"):
            name = json.load(open(path + ".json")).get("name")
        return cls(ids, weight, ck=ck, name=name, device=device)


def _contiguous_runs(sorted_ids: torch.Tensor):
    """Split sorted unique ids into maximal contiguous runs [(start_id, end_id_exclusive), ...]."""
    if sorted_ids.numel() == 0:
        return []
    breaks = (torch.nonzero(sorted_ids[1:] - sorted_ids[:-1] != 1).squeeze(1) + 1).tolist()
    starts = [0] + breaks
    ends = breaks + [sorted_ids.numel()]
    return [(int(sorted_ids[s]), int(sorted_ids[e - 1]) + 1) for s, e in zip(starts, ends)]


def build_ple_hot(ck, token_seqs, layer_ids, device="cuda", dtype=None):
    """Build a `PleHot` per PLE layer from the union of the token sequences in `token_seqs` (1-D long tensors).
    Reads only the rows the corpus hashes to, coalescing contiguous runs into single reads."""
    from .layer_runner import _ngram_ids
    d = ck.dims
    p = "ple.ple_embedding."
    out = {}
    for l in layer_ids:
        W = {p + "layer_multipliers": ck.get(ck.full_name(l, p + "layer_multipliers")),
             p + "ngram_heads_vocab_sizes": ck.get(ck.full_name(l, p + "ngram_heads_vocab_sizes")),
             p + "ngram_heads_offsets": ck.get(ck.full_name(l, p + "ngram_heads_offsets"))}
        ids = [_ngram_ids(seq.to(torch.long).cpu(), W, d).reshape(-1) for seq in token_seqs]
        flat = torch.cat(ids) if ids else torch.empty(0, dtype=torch.long)
        uniq = torch.unique(flat)                          # sorted unique
        name = ck.full_name(l, p + "ngram_embedding.weight")
        head_dim = ck.shape(name)[1]
        rows = [ck.get_range(name, s, e) for s, e in _contiguous_runs(uniq)]
        weight = torch.cat(rows) if rows else torch.empty(0, head_dim)
        out[l] = PleHot(uniq, weight, ck=ck, name=name, device=device, dtype=dtype)
    return out