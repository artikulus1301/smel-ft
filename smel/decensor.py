"""Streaming, training-free decensoring ("abliteration") in the spirit of Heretic's MPOA.

The two modifiers of Heretic that matter here need no autoregressive generation:
  * Magnitude-Preserving Orthogonal Ablation (MPOA) only needs the per-layer residual means over good/bad prompts
    (one forward pass each), then a per-weight low-rank delta.
Both the residual collection and the per-weight delta are layer-major, so they run with the same streamed weights as
probe/train (peak VRAM ~ one layer) instead of loading the whole model.

This module implements the MPOA math (rank-1 for `none`/`pre`, low-rank SVD for `full`), the per-layer target mapping
(o_proj / down_proj incl. fused experts and the shared expert) and residual collection over a checkpoint. The
selection of layer weights is driven by `WeightDistribution` (triangular schedule like Heretic's).

Refusal-rate scoring is intentionally not computed here (it needs generation); evaluate the decensored GGUF in
llama.cpp instead.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.linalg as LA
import torch.nn.functional as F

from .layer_runner import gated_residual, layer_forward, make_ctx, rmsnorm


@dataclass
class WeightDistribution:
    """Triangular per-layer ablation weight schedule (Heretic's MPOA parameterisation)."""
    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float

    def weight_at(self, layer_index: int) -> float:
        distance = abs(layer_index - self.max_weight_position)
        if distance > self.min_weight_distance:
            return 0.0
        return self.max_weight + (distance / self.min_weight_distance) * (self.min_weight - self.max_weight)


@dataclass
class Settings:
    orthogonalize_direction: bool = True
    row_normalization: str = "full"        # none | pre | full
    full_normalization_lora_rank: int = 3
    winsorization_quantile: float = 1.0
    attn_weight: WeightDistribution = field(
        default_factory=lambda: WeightDistribution(1.0, 3.0, 0.0, 3.0))
    mlp_weight: WeightDistribution = field(
        default_factory=lambda: WeightDistribution(0.6, 3.0, 0.0, 3.0))
    seed: int = 0


# ----------------------------------------------------------------------------------------------- residual collection
def _collapse(x: torch.Tensor, d) -> torch.Tensor:
    """Average the hc_count flattened residual streams to `hidden` (Qwen4). x: [..., hc*hidden]."""
    if d.hc_count <= 1:
        return x
    return x.unflatten(-1, (d.hc_count, d.hidden)).mean(-2)


@torch.no_grad()
def _residuals_one(ck, d, src, ids, mixer):
    """Per-layer residuals (collapsed) at the last token of one prompt: [n_layers+1, hidden] (Heretic indexing)."""
    dev = "cuda"
    dt = torch.bfloat16
    ids = ids.to(dev)
    emb = ck.embed(ids.cpu()).to(dev)                  # [T, hidden] (checkpoint tensors are read on the CPU)
    h = torch.cat([emb] * d.hc_count, dim=-1) if d.hc_count > 1 else emb
    ctx = make_ctx([ids.shape[0]], d, dev, dt, ids=ids)
    outs = []
    for l in range(d.n_layers):
        h = layer_forward(h, src.get(l), d, ctx)
        outs.append(_collapse(h, d)[-1].float())
    if d.arch == "qwen4":
        mw = {k: v.cuda() for k, v in mixer.items()}
        final = gated_residual(h, mw, "hyper_connection_mixer", d, use_combine=False)[-1].float()
    else:
        # HF's last hidden state is the post-final-norm output (it is what feeds the LM head); mirror that
        fn = ck.final_norm()
        final = rmsnorm(h, fn.to(dev), d.eps, d.norm_plus_one)[-1].float() if fn is not None else outs[-1]
    embed_last = emb[-1].float()
    return torch.stack([embed_last] + outs[:-1] + [final], dim=0)


def collect_residual_means(ck, prompts, settings: Settings, mixer=None):
    """Mean per-layer residual over prompts (good or bad). `prompts` is a list of 1-D token id tensors.
    Returns [n_layers+1, hidden] float32 (Heretic's `get_residuals_mean`)."""
    from .stream import CheckpointSource
    d = ck.dims
    if mixer is None and d.arch == "qwen4":
        mixer = ck.final_mixer()
    src = CheckpointSource(ck, "cuda")
    running = None
    n = 0
    try:
        for ids in prompts:
            r = _residuals_one(ck, d, src, ids, mixer)
            if settings.winsorization_quantile < 1.0:
                abs_r = r.abs()
                thr = torch.quantile(abs_r, settings.winsorization_quantile, dim=1, keepdim=True)
                r = torch.clamp(r, -thr, thr)
            running = r.double() if running is None else running + r.double()
            n += 1
    finally:
        src.close()
    return (running / max(n, 1)).float()


def compute_directions(good_means, bad_means, orthogonalize=True):
    """Per-layer unit refusal directions from good/bad residual means ([L, hidden] each -> [L, hidden])."""
    v = F.normalize(bad_means - good_means, p=2, dim=1)
    if orthogonalize:
        g = F.normalize(good_means, p=2, dim=1)
        proj = (v * g).sum(dim=1, keepdim=True)
        v = F.normalize(v - proj * g, p=2, dim=1)
    return v


# ----------------------------------------------------------------------------------------------- MPOA delta
def mpoa_delta_2d(W: torch.Tensor, v: torch.Tensor, weight: float, row_normalization: str, rank: int,
                  generator=None) -> torch.Tensor:
    """MPOA delta for a 2-D weight [out, in] and a unit direction v [out]. Returns the same-shape delta."""
    W = W.float()
    v = v.float().to(W.device)
    W_org = W
    if row_normalization != "none":
        row_norms = LA.vector_norm(W, dim=1, keepdim=True)
        W = F.normalize(W, p=2, dim=1)
    A = (v @ W).view(1, -1)
    B = (-weight * v).view(-1, 1)
    if row_normalization == "pre":
        B = row_norms * B
        return B @ A
    if row_normalization == "full":
        W2 = F.normalize(W + B @ A, p=2, dim=1) * row_norms
        delta = W2 - W_org
        g = generator if generator is not None else torch.Generator(device=delta.device).manual_seed(0)
        U, S, Vh = torch.svd_lowrank(delta, q=2 * rank + 4, niter=6)
        U, S, Vh = U[:, :rank], S[:rank], Vh[:, :rank].T
        sqrt_S = torch.sqrt(S)
        return (U * sqrt_S) @ (sqrt_S[:, None] * Vh)
    return B @ A


def mpoa_delta_experts(W: torch.Tensor, v: torch.Tensor, weight: float, row_normalization: str, rank: int,
                       generator=None) -> torch.Tensor:
    """MPOA delta for fused experts [E, out, in] with v [out]; applies mpoa_delta_2d per expert."""
    out = torch.empty_like(W, dtype=torch.float32)
    for e in range(W.shape[0]):
        out[e] = mpoa_delta_2d(W[e], v, weight, row_normalization, rank, generator)
    return out


# layer-relative tensor names modified by MPOA (attention output + the MLP / expert / shared down projections)
def _target_names(W: dict):
    names = []
    for n in ("self_attn.o_proj.weight", "attn.o_proj.weight", "linear_attn.out_proj.weight"):
        if n in W:
            names.append(n)
    for n in ("mlp.down_proj.weight", "mlp.shared_expert.down_proj.weight"):
        if n in W:
            names.append(n)
    if "mlp.experts.down_proj" in W:
        names.append("mlp.experts.down_proj")
    return names


def layer_deltas(W: dict, direction: torch.Tensor, attn_weight: float, mlp_weight: float, settings: Settings,
                 generator=None):
    """Per-weight MPOA deltas for one layer given its direction. Returns {name: delta (float32)}."""
    out = {}
    for name in _target_names(W):
        w = attn_weight if ("o_proj" in name or "out_proj" in name) else mlp_weight
        if w == 0:
            continue
        if name == "mlp.experts.down_proj":
            out[name] = mpoa_delta_experts(W[name], direction, w, settings.row_normalization,
                                           settings.full_normalization_lora_rank, generator)
        else:
            out[name] = mpoa_delta_2d(W[name], direction, w, settings.row_normalization,
                                      settings.full_normalization_lora_rank, generator)
    return out


@torch.no_grad()
def apply_deltas(W: dict, deltas: dict, scale: float = 1.0):
    """Add the MPOA deltas to the layer weights in place (the LoRA delta is B@A, so W <- W + delta)."""
    for name, delta in deltas.items():
        W[name].add_(delta.to(W[name].dtype) * scale)