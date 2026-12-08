"""Qwen4 PLE hot rows: read only the n-gram embedding rows the corpus actually hashes to, instead of the whole
(very large) table.

The n-gram ids of a token corpus are computed offline with the same arithmetic as the model
(`layer_runner._ngram_ids`), deduplicated and sorted. The checkpoint rows for those ids are read with a single
`get_range` per contiguous run (coalesced) into a compact `[M, head_dim]` tensor. At runtime the layer maps its
per-token n-gram ids to compact rows with `searchsorted` and gathers; ids that were not in the corpus (e.g. a new
prompt at evaluation) fall back to a `get_rows` read from the checkpoint ("gather on miss") which is cached.

The real Qwen4 checkpoint (transformers 5.26) stores the table **sharded** as `ngram_embedding.shard_{i}.weight`
(contiguous global-id ranges); the older 5.17 layout used a single `ngram_embedding.weight`. Both are handled: the
rows are mapped to the part that owns their global id, and only those rows are read.
"""
from __future__ import annotations

import json
import os

import torch


def ple_table_parts(ck, layer: int):
    """The parts of the PLE table as [(tensor_name, global_start, global_end_exclusive), ...]. Handles the sharded
    5.26 layout and the single-tensor 5.17 layout."""
    base = "ple.ple_embedding."
    single = ck.full_name(layer, base + "ngram_embedding.weight")
    if single in ck.weight_map:
        return [(single, 0, ck.shape(single)[0])]
    parts, i = [], 0
    while True:
        name = ck.full_name(layer, base + f"ngram_embedding.shard_{i}.weight")
        if name not in ck.weight_map:
            break
        parts.append(name)
        i += 1
    if not parts:
        raise KeyError(f"no PLE n-gram table found for layer {layer}")
    out, start = [], 0
    for name in parts:
        n = ck.shape(name)[0]
        out.append((name, start, start + n))
        start += n
    return out


def read_rows(ck, parts, ids):
    """Read the given global ids from the PLE table (per owning part, coalesced), in the given order."""
    head_dim = ck.shape(parts[0][0])[1]
    ids = torch.as_tensor(ids, dtype=torch.long)
    out = torch.empty(ids.numel(), head_dim, dtype=ck.get_rows(parts[0][0], [0]).dtype)
    for name, start, end in parts:
        # positions and local rows of the ids that this part owns
        pos = torch.nonzero((ids >= start) & (ids < end)).squeeze(1)
        if pos.numel() == 0:
            continue
        local = ids[pos] - start
        rows = [ck.get_range(name, s, e) for s, e in _contiguous_runs(local)]
        out[pos] = torch.cat(rows) if rows else torch.empty(0, head_dim, dtype=out.dtype)
    return out


class PleHot:
    """Compact n-gram embedding rows for one PLE layer: sorted `ids` and the aligned `weight` rows."""

    def __init__(self, ids: torch.Tensor, weight: torch.Tensor, ck=None, parts=None, device="cuda", dtype=None):
        self.ids = ids.to(device=device, dtype=torch.long)
        self.weight = (weight if dtype is None else weight.to(dtype)).to(device)
        self._ck, self._parts = ck, parts or []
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
            if self._ck is None or not self._parts:
                raise KeyError(f"PLE hot rows: {len(missing)} ids not in the corpus and no checkpoint fallback")
            got = read_rows(self._ck, self._parts, missing)
            for k, u in enumerate(missing):
                self._cache[int(u)] = got[k].cpu()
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
            json.dump({"parts": self._parts, "count": int(self.ids.numel())}, f)

    @classmethod
    def load(cls, path: str, ck=None, device="cuda"):
        from safetensors import safe_open
        with safe_open(path, "pt") as f:
            ids, weight = f.get_tensor("ids"), f.get_tensor("weight")
        parts = None
        if os.path.exists(path + ".json"):
            parts = json.load(open(path + ".json")).get("parts")
        return cls(ids, weight, ck=ck, parts=parts, device=device)


def _contiguous_runs(sorted_ids: torch.Tensor):
    """Split sorted ids into maximal contiguous runs [(start_id, end_id_exclusive), ...]."""
    if sorted_ids.numel() == 0:
        return []
    breaks = (torch.nonzero(sorted_ids[1:] - sorted_ids[:-1] != 1).squeeze(1) + 1).tolist()
    starts = [0] + breaks
    ends = breaks + [sorted_ids.numel()]
    return [(int(sorted_ids[s]), int(sorted_ids[e - 1]) + 1) for s, e in zip(starts, ends)]


def build_ple_hot(ck, token_seqs, layer_ids, device="cuda", dtype=None):
    """Build a `PleHot` per PLE layer from the union of the token sequences in `token_seqs` (1-D long tensors).
    Reads only the rows the corpus hashes to, coalescing contiguous runs into single reads (per table part)."""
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
        uniq = torch.unique(flat)                          # sorted unique global ids
        parts = ple_table_parts(ck, l)
        head_dim = ck.shape(parts[0][0])[1]
        weight = torch.empty(uniq.numel(), head_dim, dtype=ck.get_rows(parts[0][0], [0]).dtype)
        pos = 0
        for name, start, end in parts:
            lo = int(torch.searchsorted(uniq, torch.tensor(start)))
            hi = int(torch.searchsorted(uniq, torch.tensor(end)))
            local = uniq[lo:hi] - start
            rows = [ck.get_range(name, s, e) for s, e in _contiguous_runs(local)]
            if rows:
                weight[pos:pos + (hi - lo)] = torch.cat(rows)
            pos += hi - lo
        out[l] = PleHot(uniq, weight, ck=ck, parts=parts, device=device, dtype=dtype)
    return out