"""Qwen4 PLE key/value precompute: computing key/value from the ids once and reusing them must reproduce the on-the-fly
path exactly, with or without the hot-rows table, and the reuse must survive through forward_last_logits."""
import numpy as np
import torch

from smel.layer_runner import _ple_packed, make_ctx
from smel.model_io import Checkpoint
from smel.pipeline import TokenSet
from smel.ple_hot import build_ple_hot
from smel.ple_kv import PleKV, build_ple_kv
from smel.tiny import build_tiny_qwen4, save_tiny_checkpoint

DEV = "cuda"


def _setup(tmp_path, lens=(9, 7), seed=0):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    d = ck.dims
    l = d.ple_layer_ids[0] - 1
    g = np.random.default_rng(seed)
    ids = g.integers(0, 512, sum(lens)).astype(np.int32)
    tgt = np.full(len(ids), -100, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    ts = TokenSet(ids, tgt, offsets, ["train"] * len(lens))
    return ck, d, l, ts


def _run(ck, d, l, ts, kv=None):
    W = {k: v.to(DEV) for k, v in ck.layer(l).items()}
    hyper = torch.randn(int(ts.offsets[-1]), d.residual_width, device=DEV, dtype=torch.bfloat16,
                        generator=torch.Generator(device=DEV).manual_seed(1))
    ids = torch.from_numpy(ts.ids.astype("int64")).to(DEV)
    ctx = make_ctx(list(np.diff(ts.offsets)), d, DEV, torch.bfloat16, ids=ids, ple_kv=kv)
    return _ple_packed(hyper, ids, W, d, ctx)


def test_ple_kv_matches_on_the_fly(tmp_path):
    ck, d, l, ts = _setup(tmp_path)
    kv = build_ple_kv(ck, ts, [l])
    full = _run(ck, d, l, ts)
    reused = _run(ck, d, l, ts, kv=kv[l].half_kv())
    assert torch.equal(full, reused)


def test_ple_kv_with_hot_rows(tmp_path):
    ck, d, l, ts = _setup(tmp_path)
    seqs = [torch.from_numpy(ts.ids[ts.offsets[i]:ts.offsets[i + 1]].astype("int64")) for i in range(len(ts.lengths))]
    hot = build_ple_hot(ck, seqs, [l])
    kv = build_ple_kv(ck, ts, [l], hot=hot)
    full = _run(ck, d, l, ts)
    reused = _run(ck, d, l, ts, kv=kv[l].half_kv())
    assert torch.equal(full, reused)


def test_ple_kv_save_load(tmp_path):
    ck, d, l, ts = _setup(tmp_path)
    kv = build_ple_kv(ck, ts, [l])[l]
    p = str(tmp_path / "kv.safetensors")
    kv.save(p)
    back = PleKV.load(p, device="cpu")
    assert torch.equal(back.key, kv.key) and torch.equal(back.value, kv.value)


def test_forward_logits_reuses_ple_kv(tmp_path):
    from smel.decensor import forward_last_logits, ple_kv_for_prompts
    ck, d, l, ts = _setup(tmp_path)
    prompts = [torch.from_numpy(ts.ids[ts.offsets[i]:ts.offsets[i + 1]].astype("int64")).to(DEV)
               for i in range(len(ts.lengths))]
    base = forward_last_logits(ck, prompts)
    kv = ple_kv_for_prompts(ck, prompts)                 # computed once, reused below
    reused = forward_last_logits(ck, prompts, ple_kv=kv)
    assert torch.equal(base, reused)