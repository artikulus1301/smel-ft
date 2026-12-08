"""Qwen4 PLE hot rows: the compact row store must reproduce the full-table path exactly (hits and
gather-on-miss), including inside a layer forward and under packing."""
import torch

from smel.layer_runner import _ngram_embedding, layer_forward, make_ctx
from smel.model_io import Checkpoint
from smel.ple_hot import PleHot, build_ple_hot
from smel.stream import CheckpointSource
from smel.tiny import build_tiny_qwen4, save_tiny_checkpoint

DEV = "cuda"


def _ck(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    return Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))


def _seqs(n, length=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 512, (length,), generator=g) for _ in range(n)]


def test_ple_hot_matches_full_embedding(tmp_path):
    ck = _ck(tmp_path)
    d = ck.dims
    l = d.ple_layer_ids[0] - 1                      # PLE layer index
    W = {k: v.to(DEV) for k, v in ck.layer(l).items()}
    seqs = _seqs(3, seed=1)
    hot = build_ple_hot(ck, seqs, [l])
    for ids in seqs:
        full = _ngram_embedding(ids.to(DEV), W, d)
        hot_e = _ngram_embedding(ids.to(DEV), W, d, hot[l])
        assert torch.equal(full, hot_e)
    print("PLE hot rows:", len(hot[l]), "of", ck.shape(ck.full_name(l, "ple.ple_embedding.ngram_embedding.weight"))[0])


def test_ple_hot_gather_on_miss(tmp_path):
    ck = _ck(tmp_path)
    d = ck.dims
    l = d.ple_layer_ids[0] - 1
    W = {k: v.to(DEV) for k, v in ck.layer(l).items()}
    seqs = _seqs(3, seed=2)
    hot = build_ple_hot(ck, seqs[:2], [l])          # only the first two sequences are in the corpus
    for ids in seqs[1:]:                            # seq 2 hashes to rows the corpus lacks -> checkpoint fallback
        full = _ngram_embedding(ids.to(DEV), W, d)
        hot_e = _ngram_embedding(ids.to(DEV), W, d, hot[l])
        assert torch.equal(full, hot_e)


def test_ple_hot_layer_forward_and_packing(tmp_path):
    ck = _ck(tmp_path)
    d = ck.dims
    l = d.ple_layer_ids[0] - 1
    hot = build_ple_hot(ck, _seqs(2, seed=3), [l])[l]
    full_src, hot_src = CheckpointSource(ck, DEV), CheckpointSource(ck, DEV, ple_hot={l: hot})
    try:
        LWf, LWh = full_src.get(l), hot_src.get(l)
        assert "ple.ple_embedding.ngram_embedding.weight" in LWf.W
        assert "ple.ple_embedding.ngram_embedding.weight" not in LWh.W   # the big table is not streamed
        a = torch.randint(0, 512, (9,), generator=torch.Generator().manual_seed(4)).to(DEV)
        b = torch.randint(0, 512, (7,), generator=torch.Generator().manual_seed(5)).to(DEV)
        ha = torch.randn(9, d.residual_width, device=DEV, dtype=torch.bfloat16)
        hb = torch.randn(7, d.residual_width, device=DEV, dtype=torch.bfloat16)
        # packed run with the hot store == separate runs with the full table
        sep = torch.cat([layer_forward(ha, LWf, d, make_ctx([9], d, DEV, torch.bfloat16, ids=a)),
                         layer_forward(hb, LWf, d, make_ctx([7], d, DEV, torch.bfloat16, ids=b))])
        packed = layer_forward(torch.cat([ha, hb]), LWh, d,
                               make_ctx([9, 7], d, DEV, torch.bfloat16, ids=torch.cat([a, b]), ple_hot=hot))
        print("packed(hot) vs separate(full) max abs err", (packed - sep).abs().max().item())
        assert torch.allclose(packed, sep, atol=1e-4, rtol=1e-4)
    finally:
        full_src.close()
        hot_src.close()


def test_ple_hot_save_load(tmp_path):
    ck = _ck(tmp_path)
    d = ck.dims
    l = d.ple_layer_ids[0] - 1
    hot = build_ple_hot(ck, _seqs(2, seed=6), [l])[l]
    p = str(tmp_path / "hot.safetensors")
    hot.save(p)
    back = PleHot.load(p, ck=ck, device=DEV)
    assert torch.equal(back.ids, hot.ids) and torch.equal(back.weight, hot.weight)