"""Qwen4 QSA indexer: real block selection (sequences longer than indexer_budget) must match transformers, and packed
sequences must match separate runs."""
import pytest
import torch

from smel.layer_runner import LayerWeights, gated_residual, layer_forward, make_ctx, qwen4_sparse_attention
from smel.moe import BF16Experts, LayerExperts
from smel.model_io import Dims
from smel.tiny import build_tiny_qwen4

DEV = "cuda"


def layer_weights(model):
    d = Dims.from_config(model.config.to_dict())
    out = {}
    for l in range(d.n_layers):
        p = f"model.layers.{l}."
        t = {k[len(p):]: v.detach() for k, v in model.state_dict().items() if k.startswith(p)}
        gu, dn = t.pop("mlp.experts.gate_up_proj"), t.pop("mlp.experts.down_proj")
        out[l] = LayerWeights(l, d.layer_types[l], t, LayerExperts(BF16Experts(gu, dn), group=4, act=d.act))
    return d, out


def mixer(model):
    return {k.split("model.", 1)[1]: v.detach() for k, v in model.state_dict().items()
            if "hyper_connection_mixer." in k}


def seq_forward(model, ids_list):
    d, ls = layer_weights(model)
    emb = model.model.embed_tokens.weight.detach()
    ids = torch.cat(ids_list)
    h = torch.cat([emb[ids]] * d.hc_count, dim=-1)
    ctx = make_ctx([len(x) for x in ids_list], d, DEV, emb.dtype, ids=ids)
    for l in range(d.n_layers):
        h = layer_forward(h, ls[l], d, ctx)
    return model.lm_head(gated_residual(h, mixer(model), "hyper_connection_mixer", d, use_combine=False))


@pytest.fixture(scope="module")
def qsa():
    return build_tiny_qwen4(seed=0, dtype=torch.float32, ple=False, indexer_budget=8, indexer_compress_ratio=2)


@pytest.mark.parametrize("n", [12, 17, 40])
def test_qsa_forward_matches_hf(qsa, n):
    g = torch.Generator().manual_seed(n)
    ids = torch.randint(0, 512, (n,), generator=g).to(DEV)      # n > indexer_budget (8) -> real block selection
    ours = seq_forward(qsa, [ids])
    with torch.no_grad():
        ref = qsa(input_ids=ids[None]).logits[0]
    err = (ours - ref).abs().max().item()
    scale = ref.abs().max().item()
    print(f"QSA n={n}: max abs err {err:.3e} (scale {scale:.3f})")
    assert err < 1e-3 * max(scale, 1.0)


def test_qsa_packing_equals_separate(qsa):
    g = torch.Generator().manual_seed(7)
    a = torch.randint(0, 512, (12,), generator=g).to(DEV)       # both > budget 8
    b = torch.randint(0, 512, (9,), generator=g).to(DEV)
    sep = torch.cat([seq_forward(qsa, [a]), seq_forward(qsa, [b])])
    packed = seq_forward(qsa, [a, b])
    print("QSA packed vs separate max abs err", (packed - sep).abs().max().item())
    assert torch.allclose(packed, sep, atol=1e-4, rtol=1e-4)


def _qsa_layer_inputs(qsa, n=20):
    d, ls = layer_weights(qsa)
    LW = ls[3]
    ids = torch.randint(0, 512, (n,), generator=torch.Generator().manual_seed(2)).to(DEV)
    x = torch.randn(n, d.hidden, device=DEV, dtype=torch.float32,
                    generator=torch.Generator(device=DEV).manual_seed(3))
    ctx = make_ctx([n], d, DEV, torch.float32, ids=ids)
    return d, LW, x, ctx


def test_qsa_chunked_matches_full(qsa):
    d, LW, x, ctx = _qsa_layer_inputs(qsa, 20)           # 20 > budget 8
    full = qwen4_sparse_attention(x, LW.W, d, ctx)
    chunked = qwen4_sparse_attention(x, LW.W, d, ctx, chunk=7)
    print("QSA chunked vs full max abs err", (full - chunked).abs().max().item())
    assert torch.allclose(full, chunked, atol=1e-5, rtol=1e-5)


def test_qsa_forward_bitwise_repeat(qsa):
    d, LW, x, ctx = _qsa_layer_inputs(qsa, 20)
    a = qwen4_sparse_attention(x, LW.W, d, ctx)
    b = qwen4_sparse_attention(x, LW.W, d, ctx)
    assert torch.equal(a, b)                              # deterministic selection + SDPA forward


def test_qsa_backward_bitwise_repeat(qsa):
    d, LW, x, ctx = _qsa_layer_inputs(qsa, 20)

    def grad():
        xx = x.clone().requires_grad_(True)
        out = qwen4_sparse_attention(xx, LW.W, d, ctx)
        out.sum().backward()
        return xx.grad

    g1, g2 = grad(), grad()
    print("QSA backward repeat bitwise equal:", bool(torch.equal(g1, g2)))
    assert torch.equal(g1, g2)


def test_qsa_flex_backend_gated(qsa):
    import importlib.util
    d, LW, x, ctx = _qsa_layer_inputs(qsa, 20)
    have_flex = importlib.util.find_spec("torch.nn.attention.flex_attention") is not None
    if have_flex:
        pytest.skip("flex_attention present; gating test only covers its absence")
    with pytest.raises(RuntimeError):
        qwen4_sparse_attention(x, LW.W, d, ctx, backend="flex")