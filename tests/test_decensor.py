"""Streaming decensor (MPOA) math and residual collection == Heretic's on tiny models."""
import torch
import torch.nn.functional as F

from smel.decensor import (Settings, WeightDistribution, apply_deltas, ara_layer_deltas, ara_loss, ara_optimize,
                           collect_module_io, collect_residual_means, compute_directions, forward_last_logits,
                           kl_divergence, layer_deltas, merge_deltas, mpoa_delta_2d)
from smel.model_io import Checkpoint, Dims
from smel.tiny import build_tiny_model, build_tiny_qwen4, save_tiny_checkpoint

DEV = "cuda"


def test_mpoa_rank1_zeroes_direction():
    torch.manual_seed(0)
    W = torch.randn(32, 16) * 0.3
    v = F.normalize(torch.randn(32), p=2, dim=0)
    delta = mpoa_delta_2d(W, v, 1.0, "none", 3)
    assert delta.shape == W.shape
    assert (v @ (W + delta)).abs().max().item() < 1e-5


def test_mpoa_full_keeps_shape():
    torch.manual_seed(0)
    W = torch.randn(24, 12) * 0.3
    v = F.normalize(torch.randn(24), p=2, dim=0)
    delta = mpoa_delta_2d(W, v, 0.7, "full", 3)
    assert delta.shape == W.shape
    assert torch.isfinite(delta).all()


def test_weight_distribution_schedule():
    wd = WeightDistribution(max_weight=1.0, max_weight_position=3.0, min_weight=0.0, min_weight_distance=3.0)
    assert wd.weight_at(3) == 1.0
    assert abs(wd.weight_at(0) - 0.0) < 1e-9
    assert wd.weight_at(10) == 0.0
    assert 0.0 < wd.weight_at(1) < 1.0


def _hf_residual_means(model, ids_list):
    d = Dims.from_config(model.config.to_dict())
    rows = []
    for ids in ids_list:
        with torch.no_grad():
            o = model(input_ids=ids[None], output_hidden_states=True)
        col = []
        for h in o.hidden_states:
            if d.hc_count > 1 and h.shape[-1] == d.hidden * d.hc_count:
                h = h.unflatten(-1, (d.hc_count, d.hidden)).mean(-2)
            col.append(h[0, -1, :].float())
        rows.append(torch.stack(col))
    return torch.stack(rows).mean(0)


def _prompts(n, seed, length=16):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 512, (length,), generator=g).to(DEV) for _ in range(n)]


def test_collect_residuals_matches_hf_qwen4(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    prompts = _prompts(4, seed=1)
    ref = _hf_residual_means(model, prompts)
    ours = collect_residual_means(ck, prompts, Settings())
    assert ours.shape == ref.shape and ours.shape[0] == ck.dims.n_layers + 1
    rel = (ours - ref).abs().max().item() / max(ref.abs().max().item(), 1.0)
    print("qwen4 residual means rel", rel)
    assert rel < 1e-1


def test_collect_residuals_matches_hf_qwen3(tmp_path):
    model = build_tiny_model(seed=0, dtype=torch.bfloat16)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q3")))
    prompts = _prompts(4, seed=2)
    ref = _hf_residual_means(model, prompts)
    ours = collect_residual_means(ck, prompts, Settings())
    rel = (ours - ref).abs().max().item() / max(ref.abs().max().item(), 1.0)
    print("qwen3.5 residual means rel", rel)
    assert rel < 1e-1


def test_directions_and_layer_deltas_qwen4(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    good = torch.randn(ck.dims.n_layers + 1, ck.dims.hidden)
    bad = good + torch.randn_like(good) * 0.1
    v = compute_directions(good, bad, orthogonalize=True)
    assert v.shape == good.shape
    assert torch.allclose(v.norm(dim=1), torch.ones_like(v.norm(dim=1)), atol=1e-5)

    # layer 3 is a qwen_sparse_attention layer -> self_attn.o_proj + experts + shared down_proj
    W = ck.layer(3)
    deltas = layer_deltas(W, v[3], attn_weight=1.0, mlp_weight=0.5, settings=Settings())
    assert "self_attn.o_proj.weight" in deltas
    assert "mlp.experts.down_proj" in deltas
    assert deltas["mlp.experts.down_proj"].shape == W["mlp.experts.down_proj"].shape
    assert "mlp.shared_expert.down_proj.weight" in deltas
    assert torch.isfinite(deltas["self_attn.o_proj.weight"]).all()


def test_apply_deltas_zeroes_attn_direction(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    W = {k: v.float() for k, v in ck.layer(3).items()}
    v = F.normalize(torch.randn(ck.dims.hidden), p=2, dim=0)
    before = (v @ W["self_attn.o_proj.weight"].float()).abs().max().item()
    deltas = layer_deltas(W, v, attn_weight=1.0, mlp_weight=0.0, settings=Settings(row_normalization="none"))
    apply_deltas(W, deltas)
    after = (v @ W["self_attn.o_proj.weight"].float()).abs().max().item()
    print(f"attn direction projection: before {before:.4f} after {after:.2e}")
    assert after < 1e-4 * max(before, 1.0)


def test_merge_deltas_qwen4(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    l, name = 3, "self_attn.o_proj.weight"
    full = ck.full_name(l, name)
    delta = torch.randn_like(ck.get(full).float()) * 1e-3
    worst = merge_deltas(ck, {f"L{l:02d}.{name}": delta}, str(tmp_path / "merged"), verify=True)
    ck2 = Checkpoint(str(tmp_path / "merged"))
    got = ck2.get(full).float()
    want = ck.get(full).float() + delta
    print(f"merge verify max abs diff {worst:.2e}")
    assert worst is not None and worst < 1e-3
    assert (got - want).abs().max().item() < 1e-3
    # an untouched tensor stays byte-identical
    other = ck.full_name(5, "mlp.shared_expert.down_proj.weight")
    assert torch.equal(ck2.get(other), ck.get(other))


def test_ara_reduces_loss():
    torch.manual_seed(0)
    out_f, in_f, P, r = 24, 16, 8, 4
    W = torch.randn(out_f, in_f) * 0.3
    gi, bi = torch.randn(P, in_f), torch.randn(P, in_f)
    go, bo = gi @ W.T, bi @ W.T

    def loss(A, B):
        ng = go + (gi @ A.T) @ B.T
        nb = bo + (bi @ A.T) @ B.T
        return ara_loss(go, bo, ng, nb, 1.0, 1.0, 0.0, 1)

    init = loss(torch.zeros(r, in_f), torch.zeros(out_f, r)).item()
    A, B = ara_optimize(W, gi, go, bi, bo, r, n_steps=10, preserve_row_magnitudes=False)
    final = loss(A, B).item()
    print(f"ARA loss {init:.4f} -> {final:.4f}")
    assert final < init


def test_collect_module_io_qwen4(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    io = collect_module_io(ck, _prompts(3, seed=5))
    W = ck.layer(3)["self_attn.o_proj.weight"].float()
    gin, gout = io[3]["attn.o_proj"]
    assert gin.shape[0] == 3 and gout.shape == (3, W.shape[0])
    err = (gout - gin @ W.T).abs().max().item()   # captured output is exactly input @ W.T
    print("o_proj I/O self-consistency", err)
    assert err < 1e-2


def test_ara_layer_deltas_qwen4(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    good = collect_module_io(ck, _prompts(3, seed=6))
    bad = collect_module_io(ck, _prompts(3, seed=7))
    W = ck.layer(3)
    deltas = ara_layer_deltas(W, good[3], bad[3], rank=4, n_steps=3)
    assert "self_attn.o_proj.weight" in deltas
    assert deltas["self_attn.o_proj.weight"].shape == W["self_attn.o_proj.weight"].shape
    assert torch.isfinite(deltas["self_attn.o_proj.weight"]).all()


def test_forward_last_logits_and_kl(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    prompts = _prompts(3, seed=8)
    base = forward_last_logits(ck, prompts)
    assert base.shape[0] == 3
    assert kl_divergence(base, base) == 0.0
    l, name = 3, "self_attn.o_proj.weight"
    delta = torch.randn_like(ck.get(ck.full_name(l, name)).float()) * 1e-2
    new = forward_last_logits(ck, prompts, deltas={f"L{l:02d}.{name}": delta})
    k = kl_divergence(base, new)
    print(f"KL(base||decensored) {k:.3e}")
    assert k > 0.0 and torch.isfinite(new).all()


def test_forward_logits_no_delta_accumulation(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    p = _prompts(1, seed=9)[0]
    l, name = 3, "self_attn.o_proj.weight"
    delta = torch.randn_like(ck.get(ck.full_name(l, name)).float()) * 1e-2
    d = {f"L{l:02d}.{name}": delta}
    one = forward_last_logits(ck, [p], deltas=d)[0]
    two = forward_last_logits(ck, [p, p], deltas=d)   # cached layer must get the delta once, not per prompt
    assert torch.allclose(two[0], two[1], atol=1e-6)
    assert torch.allclose(one, two[0], atol=1e-5)


def test_expert_io_and_ara(tmp_path):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    ck = Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))
    io = collect_module_io(ck, _prompts(3, seed=10))
    layers = [l for l in range(ck.dims.n_layers) if "mlp.experts.down_proj" in io[l]]
    assert layers
    l = layers[0]
    ex = io[l]["mlp.experts.down_proj"]
    e = next(iter(ex))
    W = ck.layer(l)["mlp.experts.down_proj"].float()
    gin, gout = ex[e]
    err = (gout - gin @ W[e].T).abs().max().item()
    print("expert down_proj I/O consistency", err)
    assert err < 1e-2
    bad = collect_module_io(ck, _prompts(3, seed=11))
    deltas = ara_layer_deltas(ck.layer(l), io[l], bad[l], rank=4, n_steps=2)
    assert "mlp.experts.down_proj" in deltas
    assert deltas["mlp.experts.down_proj"].shape == W.shape
    assert torch.isfinite(deltas["mlp.experts.down_proj"]).all()