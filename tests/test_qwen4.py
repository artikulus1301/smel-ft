"""Qwen4-Exp MoE path == transformers Qwen4ExpForCausalLM on a tiny random model of the same class.

This first slice exercises: hyper-connections (hc_count residual streams), Gated DeltaNet, Qwen Sparse Attention in
the causal fast path (every sequence <= indexer_budget, where the QSA indexer selects all visible tokens) and the
routed + shared experts. PLE (n-gram Per-Layer Embedding) is covered separately below.
"""
import numpy as np
import pytest
import torch

from smel.bottom import run_bottom
from smel.layer_runner import LayerMajorRunner, LayerWeights, gated_residual, layer_forward, make_ctx
from smel.lora import BlockLoRA
from smel.loss import LMHead
from smel.moe import BF16Experts, LayerExperts
from smel.model_io import Checkpoint, Dims
from smel.pipeline import HiddenStore, TokenSet
from smel.stream import DictSource
from smel.tiny import build_tiny_qwen4, save_tiny_checkpoint
from helpers import layers_from_hf, patch_hf_lora, patch_hf_routing, randomize_lora_b, seq_loss_sum

DEV = "cuda"


def dims(model):
    return Dims.from_config(model.config.to_dict())


def layer_weights(model):
    d = dims(model)
    out = {}
    for l in range(d.n_layers):
        p = f"model.layers.{l}."
        t = {k[len(p):]: v.detach() for k, v in model.state_dict().items() if k.startswith(p)}
        gu, dn = t.pop("mlp.experts.gate_up_proj"), t.pop("mlp.experts.down_proj")
        ex = LayerExperts(BF16Experts(gu, dn), group=4, act=d.act)
        out[l] = LayerWeights(l, d.layer_types[l], t, ex)
    return d, out


def mixer_weights(model):
    return {k.split("model.", 1)[1]: v.detach() for k, v in model.state_dict().items()
            if "hyper_connection_mixer." in k}


def seq_forward(model, ids):
    d, ls = layer_weights(model)
    h = model.model.embed_tokens.weight.detach()[ids]
    h = torch.cat([h] * d.hc_count, dim=-1)          # Qwen4 repeats the embedding over hc_count streams
    ctx = make_ctx([len(ids)], d, ids.device, h.dtype)
    for l in range(d.n_layers):
        h = layer_forward(h, ls[l], d, ctx)
    mixed = gated_residual(h, mixer_weights(model), "hyper_connection_mixer", d, use_combine=False)
    return model.lm_head(mixed)                       # Qwen4 has no separate final norm: the mixer normalizes


@pytest.fixture(scope="module")
def q4():
    return build_tiny_qwen4(seed=0, dtype=torch.float32, ple=False)


@pytest.fixture(scope="module")
def q4ple():
    return build_tiny_qwen4(seed=0, dtype=torch.float32, ple=True)


def stream_forward(model, ids_list):
    """Layer-major forward over a packed stream (PLE needs the raw ids) -> logits [T, V]."""
    d, ls = layer_weights(model)
    emb = model.model.embed_tokens.weight.detach()
    ids = torch.cat(ids_list)
    h = torch.cat([emb[ids]] * d.hc_count, dim=-1)
    ctx = make_ctx([len(x) for x in ids_list], d, ids.device, emb.dtype, ids=ids)
    for l in range(d.n_layers):
        h = layer_forward(h, ls[l], d, ctx)
    mixed = gated_residual(h, mixer_weights(model), "hyper_connection_mixer", d, use_combine=False)
    return model.lm_head(mixed)


def test_dims(q4):
    d = dims(q4)
    assert d.arch == "qwen4"
    assert d.hc_count == 2 and d.output_gate_type == "sigmoid"
    assert d.layer_types[0] == "linear_attention" and d.layer_types[3] == "qwen_sparse_attention"
    assert d.indexer_budget == 64 and d.ple_layer_ids == []


@pytest.mark.parametrize("n", [17, 40, 64])
def test_forward_matches_hf(q4, n):
    g = torch.Generator().manual_seed(n)
    ids = torch.randint(0, 512, (n,), generator=g).to(DEV)   # n <= indexer_budget (64)
    ours = seq_forward(q4, ids)
    with torch.no_grad():
        ref = q4(input_ids=ids[None]).logits[0]
    err = (ours - ref).abs().max().item()
    scale = ref.abs().max().item()
    print(f"n={n}: max abs err {err:.3e} (scale {scale:.3f})")
    assert err < 1e-3 * max(scale, 1.0)


def test_packing_equals_separate(q4):
    g = torch.Generator().manual_seed(11)
    a = torch.randint(0, 512, (23,), generator=g).to(DEV)
    b = torch.randint(0, 512, (37,), generator=g).to(DEV)
    d, ls = layer_weights(q4)
    emb = q4.model.embed_tokens.weight.detach()
    ha = torch.cat([emb[a]] * d.hc_count, dim=-1)
    hb = torch.cat([emb[b]] * d.hc_count, dim=-1)
    ca = make_ctx([23], d, DEV, ha.dtype)
    cb = make_ctx([37], d, DEV, hb.dtype)
    for l in range(d.n_layers):
        ha = layer_forward(ha, ls[l], d, ca)
        hb = layer_forward(hb, ls[l], d, cb)
    sep = torch.cat([ha, hb])
    # packed: one stream of 23+37 tokens with a block-diagonal causal mask
    hp = torch.cat([torch.cat([emb[a]] * d.hc_count, dim=-1), torch.cat([emb[b]] * d.hc_count, dim=-1)])
    cp = make_ctx([23, 37], d, DEV, hp.dtype)
    for l in range(d.n_layers):
        hp = layer_forward(hp, ls[l], d, cp)
    print("packed vs separate max abs err", (hp - sep).abs().max().item())
    assert torch.allclose(hp, sep, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n", [17, 40])
def test_ple_forward_matches_hf(q4ple, n):
    d = dims(q4ple)
    assert d.ple_layer_ids == [2]
    g = torch.Generator().manual_seed(n)
    ids = torch.randint(0, 512, (n,), generator=g).to(DEV)
    ours = stream_forward(q4ple, [ids])
    with torch.no_grad():
        ref = q4ple(input_ids=ids[None]).logits[0]
    err = (ours - ref).abs().max().item()
    scale = ref.abs().max().item()
    print(f"PLE n={n}: max abs err {err:.3e} (scale {scale:.3f})")
    assert err < 1e-3 * max(scale, 1.0)


def test_ple_packing_equals_separate(q4ple):
    g = torch.Generator().manual_seed(3)
    a = torch.randint(0, 512, (10,), generator=g).to(DEV)
    b = torch.randint(0, 512, (13,), generator=g).to(DEV)
    sep = torch.cat([stream_forward(q4ple, [a]), stream_forward(q4ple, [b])])
    packed = stream_forward(q4ple, [a, b])
    print("PLE packed vs separate max abs err", (packed - sep).abs().max().item())
    assert torch.allclose(packed, sep, atol=1e-4, rtol=1e-4)


# ----------------------------------------------------------------------------------------------- checkpoint / pipeline
def test_checkpoint_qwen4(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    d = ck.dims
    assert d.arch == "qwen4" and d.residual_width == d.hidden * d.hc_count == 256
    assert ck.final_norm() is None
    mw = ck.final_mixer()
    assert "hyper_connection_mixer.hc_norm.weight" in mw
    base = {"layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets", "ngram_embedding.weight"}
    assert base <= {k.split("ple.ple_embedding.")[-1] for k in ck.layer(1)}   # int buffers kept exactly
    assert ck.layer(1)["ple.ple_embedding.ngram_heads_vocab_sizes"].dtype == torch.int64


def _stream_hidden_bf16(model, ids_list):
    d, ls = layer_weights(model)
    emb = model.model.embed_tokens.weight.detach()
    ids = torch.cat(ids_list)
    h = torch.cat([emb[ids]] * d.hc_count, dim=-1)
    ctx = make_ctx([len(x) for x in ids_list], d, ids.device, torch.bfloat16, ids=ids)
    for l in range(d.n_layers):
        h = layer_forward(h, ls[l], d, ctx)
    return h


def test_bottom_equals_inmemory_bf16(tmp_path):
    """The streamed bottom pass (checkpoint source, embedding x hc, ids for PLE) == the in-memory layer loop."""
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    d = dims(model)
    ckpt = save_tiny_checkpoint(model, str(tmp_path / "q4"))
    g = np.random.default_rng(0)
    lens = [20, 30, 12]
    ids = g.integers(0, 512, sum(lens)).astype(np.int32)
    tgt = np.full(len(ids), -100, dtype=np.int32)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    ts = TokenSet(ids, tgt, off, ["train"] * len(lens))
    out = str(tmp_path / "bottom")
    run_bottom({"paths": {"model_dir": ckpt}}, {"domain": (ts, list(range(len(lens))))}, d.n_layers, out,
               save_at=[d.n_layers], mb_tokens=128, log=lambda m: None)
    hb = HiddenStore(f"{out}/L{d.n_layers}/h_domain.npy").read(slice(None)).cuda()
    assert hb.shape[-1] == d.residual_width
    h = _stream_hidden_bf16(model, [torch.from_numpy(ids[off[i]:off[i + 1]].astype(np.int64)).cuda()
                                    for i in range(len(lens))])
    rel = (hb.float() - h.float()).norm() / h.float().norm()
    print("bottom vs in-memory bf16 hidden rel", rel.item())
    assert rel < 3e-2


# ----------------------------------------------------------------------------------------------- LoRA gradients
def _mixer(model):
    return {k.split("model.", 1)[1]: v.detach() for k, v in model.state_dict().items()
            if "hyper_connection_mixer." in k}


def _q4_runner(model, layers, lora=None, selection=None):
    d = dims(model)
    src = DictSource(layers_from_hf(model, layers=layers, selection=selection))
    head = LMHead.from_weight(model.lm_head.weight.detach())
    return d, LayerMajorRunner(d, src, layers, lora, None, head, final_mixer=_mixer(model))


def _q4_mbs(model, seqs):
    d = dims(model)
    emb = model.model.embed_tokens.weight.detach()
    hs, ctxs, tg = [], [], []
    for ids, t in seqs:
        hs.append(torch.cat([emb[ids]] * d.hc_count, dim=-1))
        ctxs.append(make_ctx([len(ids)], d, DEV, emb.dtype, ids=ids))
        tg.append(t)
    return hs, ctxs, tg


def _lora_grads_check(model, lens):
    d = dims(model)
    L = 2
    block = list(range(L, d.n_layers))
    g = torch.Generator().manual_seed(5)
    seqs = []
    for n in lens:
        ids = torch.randint(0, 512, (n,), generator=g).to(DEV)
        tgt = torch.full((n,), -100, dtype=torch.long, device=DEV)
        tgt[n // 3:n - 1] = ids[n // 3 + 1:n]
        seqs.append((ids, tgt))
    denom = sum(int((t != -100).sum()) for _, t in seqs)
    selection = {l: [(3 * l) % 16, (5 * l + 1) % 16, (7 * l + 2) % 16] for l in block}
    torch.manual_seed(0)
    lora = BlockLoRA.build(selection, d.hidden, d.moe_inter, d.shared_inter, r=4, alpha=8).cuda()
    randomize_lora_b(lora)

    _, low = _q4_runner(model, list(range(L)))
    _, run = _q4_runner(model, block, lora, selection)
    routes = {}
    cb = lambda l, mb, p, v, t: routes.setdefault(l, []).append(t)
    hs, ctxs, _tg = _q4_mbs(model, seqs)
    hs, _ = low.forward(hs, ctxs)
    run.forward(hs, ctxs, stats_cb=cb)
    forced = {l: [x for t in v for x in [t]] for l, v in routes.items()}

    patch_hf_lora(model, lora)
    patch_hf_routing(model, forced)
    try:
        loss = sum(seq_loss_sum(model(input_ids=ids[None]).logits[0], t) for ids, t in seqs) / denom
        loss.backward()
    finally:
        for layer in model.model.layers:
            for m in (layer.mlp.experts, layer.mlp.shared_expert, layer.mlp.gate):
                if "forward" in m.__dict__:
                    del m.__dict__["forward"]
    ref = {n: p.grad.clone() for n, p in lora.named_parameters()}
    ref_loss = float(loss)
    lora.zero_grad(set_to_none=True)

    hs, ctxs, tg = _q4_mbs(model, seqs)
    hs, _ = low.forward(hs, ctxs)
    our_loss = run.train_step(hs, ctxs, tg, denom)
    print(f"loss ref {ref_loss:.6f} ours {our_loss:.6f}")
    assert abs(our_loss - ref_loss) / ref_loss < 1e-4
    worst = max(((p.grad - ref[n]).abs().max() / max(ref[n].abs().max(), 1e-9)).item()
                for n, p in lora.named_parameters())
    print(f"worst LoRA grad rel err {worst:.2e}")
    assert worst < 1e-3


def test_lora_grads_match_autograd():
    _lora_grads_check(build_tiny_qwen4(seed=0, dtype=torch.float32, ple=True), (23, 31))


def test_lora_grads_match_autograd_qsa():
    # lengths > indexer_budget (8) so the real QSA indexer runs inside the trained block
    _lora_grads_check(build_tiny_qwen4(seed=0, dtype=torch.float32, ple=True, indexer_budget=8,
                                       indexer_compress_ratio=2), (12, 13))

