"""Extra coverage for the Qwen4 branch: Dims mapping, grouped norm, hyper-connections vs transformers, the QSA
guard, the capture (`cap`) paths in attention / DeltaNet / shared expert / MoE, the tiny model + checkpoint, the
shipped config, and the decensor row-magnitude-preserving ARA."""
import os

import pytest
import torch
import torch.nn.functional as F
import yaml

from smel.decensor import Settings, ara_loss, ara_optimize
from smel.layer_runner import LayerWeights, gated_residual, layer_forward, make_ctx, rmsnorm_grouped
from smel.model_io import Checkpoint, Dims
from smel.moe import BF16Experts, LayerExperts, moe_forward
from smel.stream import CheckpointSource
from smel.tiny import build_tiny_qwen4, save_tiny_checkpoint, tiny_qwen4_config

DEV = "cuda"


def _ck(tmp_path, **kw):
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True, **kw)
    return Checkpoint(save_tiny_checkpoint(model, str(tmp_path / "q4")))


# ----------------------------------------------------------------------------------------------- Dims
def test_qwen4_dims_maps_full_attention():
    cfg = tiny_qwen4_config(ple=True).to_dict()
    cfg["layer_types"] = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2
    d = Dims.from_config(cfg)
    assert d.arch == "qwen4" and d.hc_count == 2
    assert d.layer_types[3] == "qwen_sparse_attention"
    assert d.residual_width == d.hidden * d.hc_count
    assert d.output_gate_type == "sigmoid"


def test_qwen4_checkpoint_head_and_width(tmp_path):
    ck = _ck(tmp_path)
    d = ck.dims
    assert d.residual_width == 2 * d.hidden
    assert ck.final_norm() is None
    mw = ck.final_mixer()
    assert {"hyper_connection_mixer.hc_norm.weight", "hyper_connection_mixer.input_mix_weight_up.weight"} <= set(mw)


# ----------------------------------------------------------------------------------------------- norms / hyper-connections
def test_rmsnorm_grouped_matches_reference():
    torch.manual_seed(0)
    hc, hidden = 2, 16
    x = torch.randn(5, hc * hidden, device=DEV)
    w = (torch.randn(hc * hidden, device=DEV) * 0.1)
    got = rmsnorm_grouped(x, w, 1e-6, hidden)
    xf = x.float().unflatten(-1, (hc, hidden))
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(-2) * (1.0 + w)
    assert torch.allclose(got, ref, atol=1e-6)


def test_gated_residual_matches_transformers():
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual
    cfg = tiny_qwen4_config(ple=False)
    d = Dims.from_config(cfg.to_dict())
    mod = Qwen4ExpTextGatedResidual(cfg).to(DEV).float()
    W = {f"gr.{k}": v.detach() for k, v in mod.state_dict().items()}
    h = torch.randn(7, d.residual_width, device=DEV)
    mixed, hyper, inj = gated_residual(h, W, "gr", d, use_combine=True)
    ref_mixed, ref_hyper, ref_inj = mod(h)
    assert hyper is h
    assert torch.allclose(mixed, ref_mixed, atol=1e-5)
    assert torch.allclose(inj, ref_inj, atol=1e-5)


# ----------------------------------------------------------------------------------------------- QSA guard
def _layer_weights(model, l):
    d = Dims.from_config(model.config.to_dict())
    p = f"model.layers.{l}."
    t = {k[len(p):]: v.detach() for k, v in model.state_dict().items() if k.startswith(p)}
    gu, dn = t.pop("mlp.experts.gate_up_proj"), t.pop("mlp.experts.down_proj")
    return d, LayerWeights(l, d.layer_types[l], t, LayerExperts(BF16Experts(gu, dn), group=4, act=d.act))


def test_qsa_over_budget_runs():
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=False, indexer_budget=8, indexer_compress_ratio=2)
    d, LW = _layer_weights(model, 3)                   # layer 3 is qwen_sparse_attention
    ids = torch.randint(0, 512, (12,), generator=torch.Generator().manual_seed(0)).to(DEV)  # 12 > budget 8
    h = torch.randn(12, d.residual_width, device=DEV, dtype=torch.bfloat16)
    ctx = make_ctx([12], d, DEV, torch.bfloat16, ids=ids)
    out = layer_forward(h, LW, d, ctx)                 # real indexer selects blocks; no longer not-implemented
    assert out.shape == h.shape and torch.isfinite(out).all()


# ----------------------------------------------------------------------------------------------- capture (cap)
def test_cap_o_proj_and_shared_self_consistent(tmp_path):
    ck = _ck(tmp_path)
    d = ck.dims
    ids = torch.randint(0, 512, (10,), generator=torch.Generator().manual_seed(1)).to(DEV)
    emb = ck.embed(ids.cpu()).to(DEV)
    h = torch.cat([emb] * d.hc_count, dim=-1) if d.hc_count > 1 else emb
    ctx = make_ctx([10], d, DEV, torch.bfloat16, ids=ids)
    src = CheckpointSource(ck, DEV)
    try:
        LW = src.get(0)                                # layer 0: Gated DeltaNet + MoE/shared
        cap = {}
        layer_forward(h, LW, d, ctx, cap=cap)
        o_in, o_out = cap["attn.o_proj"]
        Wo = LW.W["linear_attn.out_proj.weight"].float()
        assert (o_out - o_in.float() @ Wo.T).abs().max().item() < 1e-2
        m_in, m_out = cap["mlp.shared_expert.down_proj"]
        Wd = LW.W["mlp.shared_expert.down_proj.weight"].float()
        assert (m_out - m_in.float() @ Wd.T).abs().max().item() < 1e-2
    finally:
        src.close()


def test_moe_cap_does_not_change_output(tmp_path):
    ck = _ck(tmp_path)
    d = ck.dims
    src = CheckpointSource(ck, DEV)
    try:
        LW = src.get(0)
        x = torch.randn(9, d.hidden, device=DEV, dtype=torch.bfloat16)
        y0 = moe_forward(x, LW.W, LW.experts, d.top_k)
        cap = {}
        y1 = moe_forward(x, LW.W, LW.experts, d.top_k, cap=cap)
        assert torch.allclose(y0, y1, atol=1e-5)
        assert "mlp.x_last" in cap and "mlp.topi_last" in cap
    finally:
        src.close()


# ----------------------------------------------------------------------------------------------- tiny / config
def test_tiny_qwen4_config_and_save(tmp_path):
    assert tiny_qwen4_config(ple=True).ple_layer_ids == [2]
    assert tiny_qwen4_config(ple=False).ple_layer_ids == []
    model = build_tiny_qwen4(seed=0, dtype=torch.bfloat16, ple=True)
    out = save_tiny_checkpoint(model, str(tmp_path / "m"), n_shards=5)
    ck = Checkpoint(out)
    assert len(set(ck.weight_map.values())) == 5
    assert ck.layer(1)["ple.ple_embedding.ngram_heads_offsets"].dtype == torch.int64


def test_qwen4_config_file():
    p = os.path.join(os.path.dirname(__file__), "..", "configs", "qwen4.yaml")
    cfg = yaml.safe_load(open(p, encoding="utf-8"))
    assert cfg["paths"]["model_dir"]
    assert cfg["data"]["max_len"] <= 2048              # QSA fast path requires len <= indexer_budget
    assert cfg["model"]["expert_group"] >= 1 and cfg["train"]["r"] >= 1


# ----------------------------------------------------------------------------------------------- decensor row-magnitude ARA
def test_ara_preserve_row_magnitudes_reduces_objective():
    torch.manual_seed(0)
    out_f, in_f, P, r = 20, 12, 6, 3
    W = torch.randn(out_f, in_f) * 0.3
    gi, bi = torch.randn(P, in_f), torch.randn(P, in_f)
    go, bo = gi @ W.T, bi @ W.T
    rn = W.norm(dim=1).detach()

    def objective(A, B):
        ng = go + (gi @ A.T) @ B.T
        nb = bo + (bi @ A.T) @ B.T
        scale = rn / (W + (B @ A)).norm(dim=1)
        return ara_loss(go, bo, ng * scale, nb * scale, 1.0, 1.0, 0.0, 1)

    init = objective(torch.zeros(r, in_f), torch.zeros(out_f, r)).item()
    A, B = ara_optimize(W, gi, go, bi, bo, r, n_steps=10, preserve_row_magnitudes=True)
    final = objective(A, B).item()
    print(f"row-preserving ARA objective {init:.4f} -> {final:.4f}")
    assert final <= init + 1e-6