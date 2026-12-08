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

from .layer_runner import LayerWeights, gated_residual, layer_forward, make_ctx, rmsnorm
from .moe import act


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
def _residuals_one(ck, d, src, ids, mixer, hot=None):
    """Per-layer residuals (collapsed) at the last token of one prompt: [n_layers+1, hidden] (Heretic indexing)."""
    dev = "cuda"
    dt = torch.bfloat16
    ids = ids.to(dev)
    emb = ck.embed(ids.cpu()).to(dev)                  # [T, hidden] (checkpoint tensors are read on the CPU)
    h = torch.cat([emb] * d.hc_count, dim=-1) if d.hc_count > 1 else emb
    ctx = make_ctx([ids.shape[0]], d, dev, dt, ids=ids)
    outs = []
    for l in range(d.n_layers):
        ctx.ple_hot = hot.get(l) if hot else None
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
    hot = None
    if d.ple_layer_ids:
        from .ple_hot import build_ple_hot
        hot = build_ple_hot(ck, prompts, [i - 1 for i in d.ple_layer_ids])
    src = CheckpointSource(ck, "cuda")
    running = None
    n = 0
    try:
        for ids in prompts:
            r = _residuals_one(ck, d, src, ids, mixer, hot)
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


def merge_deltas(ck, deltas: dict, out_dir: str, verify: bool = False):
    """Write a decensored copy of the checkpoint: W <- W + delta for the changed tensors, hard-linking the untouched
    shards (the original folder is never modified). Deltas are keyed `L{l}.{layer_relative_name}`. Returns the max abs
    verification error (or None)."""
    import json
    import os
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    from .model_io import Checkpoint

    changes = {}
    for key, dv in deltas.items():
        head, name = key.split(".", 1)
        changes[ck.full_name(int(head[1:]), name)] = dv.float()

    src = ck.dir
    touched = sorted({ck.weight_map[n] for n in changes})
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(src):
        sp, dp = os.path.join(src, f), os.path.join(out_dir, f)
        if os.path.isdir(sp) or os.path.exists(dp):
            continue
        if f.endswith(".safetensors"):
            if f in touched:
                continue
            os.link(sp, dp)                                  # unchanged shard: no extra space
        else:
            shutil.copy2(sp, dp)
    for s in touched:
        dp = os.path.join(out_dir, s)
        with safe_open(os.path.join(src, s), "pt") as f:
            meta, tensors = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
        for name in list(tensors):
            if name in changes:
                t = tensors[name]
                tensors[name] = (t.float() + changes[name]).to(t.dtype)
        save_file(tensors, dp + ".tmp", metadata=meta or {"format": "pt"})
        os.replace(dp + ".tmp", dp)
        del tensors
    json.dump({"base": src, "changed_tensors": sorted(changes), "rewritten_shards": touched},
              open(os.path.join(out_dir, "decensor_merge.json"), "w"), indent=1)

    if not verify:
        return None
    ck2 = Checkpoint(out_dir)
    worst = 0.0
    for name, d in changes.items():
        worst = max(worst, float((ck2.get(name).float() - (ck.get(name).float() + d)).abs().max()))
    return worst


# ----------------------------------------------------------------------------------------------- ARA
def mean_distances_to_knn(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    distances = torch.cdist(a, b)
    nearest, _ = distances.topk(k, dim=1, largest=False)
    return nearest.mean(1)


def ara_loss(good_output, bad_output, new_good_output, new_bad_output, preserve_good_behavior_weight,
             steer_bad_behavior_weight, overcorrect_relative_weight, neighbor_count):
    """Arbitrary-Rank Ablation objective (Weidmann 2026): keep good outputs, pull bad outputs towards the good ones
    and away from their own (overcorrection)."""
    preserve = ((new_good_output - good_output) ** 2).mean()
    steer = (mean_distances_to_knn(new_bad_output, good_output, neighbor_count).mean()
             + overcorrect_relative_weight * -mean_distances_to_knn(new_bad_output, bad_output, neighbor_count).mean())
    return preserve_good_behavior_weight * preserve + steer_bad_behavior_weight * steer


def ara_optimize(W, good_input, good_output, bad_input, bad_output, rank, n_steps=5, learning_rate=1.0, max_iter=20,
                 history_size=10, preserve_good_behavior_weight=1.0, steer_bad_behavior_weight=1.0,
                 overcorrect_relative_weight=0.0, neighbor_count=1, preserve_row_magnitudes=True, seed=0):
    """Optimize a rank-`rank` LoRA (A, B) for one module from cached module I/O, exactly as Heretic's ARA: only the
    low-rank term is recomputed per step; row magnitudes are preserved by rescaling the outputs. Returns (A, B)."""
    from torch.optim import LBFGS

    W_base = W.float()
    row_norms = LA.vector_norm(W_base, dim=1, keepdim=True).detach()
    good_input, bad_input = good_input.float(), bad_input.float()
    good_output, bad_output = good_output.float(), bad_output.float()
    good_product, bad_product = good_input @ W_base.T, bad_input @ W_base.T

    A = torch.empty((rank, W_base.shape[1]))
    torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=torch.Generator().manual_seed(seed))
    A = A.requires_grad_(True)
    B = torch.zeros((W_base.shape[0], rank), requires_grad=True)

    def objective():
        new_good = good_product + (good_input @ A.T) @ B.T
        new_bad = bad_product + (bad_input @ A.T) @ B.T
        if preserve_row_magnitudes:
            scale = row_norms.squeeze(1) / LA.vector_norm(W_base + (B @ A), dim=1)
            new_good, new_bad = new_good * scale, new_bad * scale
        return ara_loss(good_output, bad_output, new_good, new_bad, preserve_good_behavior_weight,
                        steer_bad_behavior_weight, overcorrect_relative_weight, neighbor_count)

    optimizer = LBFGS([A, B], lr=learning_rate, max_iter=max_iter, history_size=history_size,
                      line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    for _ in range(n_steps):
        optimizer.step(closure)
    optimizer.zero_grad(set_to_none=True)
    return A.detach(), B.detach()


_ARA_WEIGHT = {"attn.o_proj": ("self_attn.o_proj.weight", "linear_attn.out_proj.weight"),
               "mlp.shared_expert.down_proj": ("mlp.shared_expert.down_proj.weight",)}


def collect_module_io(ck, prompts, components=("attn.o_proj", "mlp.shared_expert.down_proj")):
    """Per-prompt module I/O at the last token, layer by layer (for ARA). Returns a list per layer of
    {component: (input [P, in], output [P, out])} float32, plus `"mlp.experts.down_proj"` as
    {expert_id: (input, output)} for the experts that the last token was routed to (fused bank)."""
    from .stream import CheckpointSource
    d = ck.dims
    hot = None
    if d.ple_layer_ids:
        from .ple_hot import build_ple_hot
        hot = build_ple_hot(ck, prompts, [i - 1 for i in d.ple_layer_ids])
    src = CheckpointSource(ck, "cuda")
    io = [{c: ([], []) for c in components} for _ in range(d.n_layers)]
    ex_io = [dict() for _ in range(d.n_layers)]
    try:
        for ids in prompts:
            ids = ids.to("cuda")
            emb = ck.embed(ids.cpu()).to("cuda")
            h = torch.cat([emb] * d.hc_count, dim=-1) if d.hc_count > 1 else emb
            ctx = make_ctx([ids.shape[0]], d, "cuda", torch.bfloat16, ids=ids)
            for l in range(d.n_layers):
                cap = {}
                LW = src.get(l)
                ctx.ple_hot = hot.get(l) if hot else None
                h = layer_forward(h, LW, d, ctx, cap=cap)
                for c in components:
                    if c in cap:
                        i, o = cap[c]
                        io[l][c][0].append(i[-1].float().cpu())
                        io[l][c][1].append(o[-1].float().cpu())
                if "mlp.x_last" in cap and hasattr(LW.experts.frozen, "gate_up"):
                    fr, act_name = LW.experts.frozen, LW.experts.act
                    xl = cap["mlp.x_last"].to("cuda", fr.gate_up.dtype)
                    for e in cap["mlp.topi_last"].tolist():
                        g, u = (xl @ fr.gate_up[e].t()).chunk(2)
                        mid = act(g, act_name) * u
                        down = mid @ fr.down[e].t()
                        ex_io[l].setdefault(e, ([], []))
                        ex_io[l][e][0].append(mid.float().cpu())
                        ex_io[l][e][1].append(down.float().cpu())
    finally:
        src.close()
    out = []
    for l in range(d.n_layers):
        ld = {c: (torch.stack(ins), torch.stack(outs)) for c, (ins, outs) in io[l].items() if ins}
        if ex_io[l]:
            ld["mlp.experts.down_proj"] = {e: (torch.stack(i), torch.stack(o)) for e, (i, o) in ex_io[l].items() if i}
        out.append(ld)
    return out


def ara_layer_deltas(W, good_io, bad_io, rank, **kw):
    """ARA deltas (B@A) for one layer from its captured good/bad module I/O. Keys are layer-relative weight names."""
    out = {}
    for comp, val in good_io.items():
        if comp not in bad_io:
            continue
        if comp == "mlp.experts.down_proj":
            W3 = W.get("mlp.experts.down_proj")
            if W3 is None:
                continue
            delta = torch.zeros_like(W3, dtype=torch.float32)
            for e, (gin, gout) in val.items():
                if e not in bad_io[comp]:
                    continue
                bin_, bout = bad_io[comp][e]
                A, B = ara_optimize(W3[e], gin, gout, bin_, bout, rank, **kw)
                delta[e] = (B @ A).float()
            out["mlp.experts.down_proj"] = delta
            continue
        gin, gout = val
        name = next((n for n in _ARA_WEIGHT[comp] if n in W), None)
        if name is None or W[name].dim() != 2:
            continue
        bin_, bout = bad_io[comp]
        A, B = ara_optimize(W[name], gin, gout, bin_, bout, rank, **kw)
        out[name] = (B @ A).float()
    return out


def _modified_layer(LW: LayerWeights, deltas):
    """A shallow copy of a layer with the deltas added (never mutates the (possibly cached) source layer)."""
    from .moe import BF16Experts, LayerExperts
    if not deltas:
        return LW
    newW, new_ex = LW.W, LW.experts
    for name, dv in deltas:
        if name in LW.W:
            if newW is LW.W:
                newW = dict(LW.W)
            w = LW.W[name]
            newW[name] = w + dv.to(w.device, w.dtype)
        elif name == "mlp.experts.down_proj" and hasattr(LW.experts.frozen, "down"):
            fr = LW.experts.frozen
            new_ex = LayerExperts(BF16Experts(fr.gate_up, fr.down + dv.to(fr.down.device, fr.down.dtype)),
                                  LW.experts.sel_ids, LW.experts.sel_gate_up, LW.experts.sel_down,
                                  group=LW.experts.group, act=LW.experts.act)
    return LayerWeights(LW.idx, LW.ltype, newW, new_ex)


@torch.no_grad()
def forward_last_logits(ck, prompts, deltas=None, mixer=None, lm_head=None, ple_kv=None, hot=None):
    """Last-token logits for each prompt, optionally with decensor deltas applied per layer (deltas keyed
    `L{l}.{name}`). Layer-major; each layer's weights are read fresh so deltas never accumulate. `ple_kv` (from
    `ple_kv_for_prompts`) is reused across calls; `hot` is built from the prompts if omitted. Returns [P, V]."""
    from .stream import CheckpointSource
    d = ck.dims
    dev = "cuda"
    if mixer is None and d.arch == "qwen4":
        mixer = ck.final_mixer()
    mw = {k: v.to(dev) for k, v in mixer.items()} if mixer else None
    wl = (lm_head if lm_head is not None else ck.get(ck.lm_head_name())).to(dev).float()
    fn = ck.final_norm()
    fn = fn.to(dev) if fn is not None else None
    if hot is None and d.ple_layer_ids:
        from .ple_hot import build_ple_hot
        hot = build_ple_hot(ck, prompts, [i - 1 for i in d.ple_layer_ids])
    per_layer = {}
    for key, dv in (deltas or {}).items():
        head, name = key.split(".", 1)
        per_layer.setdefault(int(head[1:]), []).append((name, dv))
    src = CheckpointSource(ck, dev)
    outs = []
    try:
        for pi, ids in enumerate(prompts):
            ids = ids.to(dev)
            emb = ck.embed(ids.cpu()).to(dev)
            h = torch.cat([emb] * d.hc_count, dim=-1) if d.hc_count > 1 else emb
            ctx = make_ctx([ids.shape[0]], d, dev, torch.bfloat16, ids=ids)
            for l in range(d.n_layers):
                ctx.ple_hot = hot.get(l) if hot else None
                if ple_kv is not None and l in ple_kv:
                    ctx.ple_kv = (ple_kv[l][0][pi].to(dev), ple_kv[l][1][pi].to(dev))
                LW = _modified_layer(src.get(l), per_layer.get(l, ()))
                h = layer_forward(h, LW, d, ctx)
            hn = (gated_residual(h, mw, "hyper_connection_mixer", d, use_combine=False) if d.arch == "qwen4"
                  else rmsnorm(h, fn, d.eps, d.norm_plus_one))
            outs.append(hn[-1].float() @ wl.T)
    finally:
        src.close()
    return torch.stack(outs)


def ple_kv_for_prompts(ck, prompts, layer_ids=None, hot=None, device="cuda"):
    """Precompute PLE key/value per prompt per PLE layer (ids-only part), for reuse across `forward_last_logits` calls.
    Returns {layer: ([key_prompt], [value_prompt])}. With `hot` the sharded n-gram table is read row-wise only."""
    from .layer_runner import _ple_key_value
    d = ck.dims
    p = "ple.ple_embedding."
    if layer_ids is None:
        layer_ids = [i - 1 for i in d.ple_layer_ids]
    out = {}
    for l in layer_ids:
        W = {}
        for n in ("ple.key_proj.weight", "ple.value_proj.weight", "ple.norm_key.weight",
                  "ple.ple_embedding.layer_multipliers", "ple.ple_embedding.ngram_heads_vocab_sizes",
                  "ple.ple_embedding.ngram_heads_offsets"):
            W[n] = ck.get(ck.full_name(l, n)).to(device)
        if hot is None:
            W["ple.ple_embedding.ngram_embedding.weight"] = ck.get(
                ck.full_name(l, "ple.ple_embedding.ngram_embedding.weight")).to(device)
        keys, vals = [], []
        for ids in prompts:
            k, v = _ple_key_value(ids.to(device), W, d, hot.get(l) if hot else None)
            keys.append(k.detach())
            vals.append(v.detach())
        out[l] = (keys, vals)
    return out


def kl_divergence(base_logits, new_logits, mask=None):
    """Mean KL(base || new) over the prompts (float64)."""
    lp = torch.log_softmax(base_logits.double(), dim=-1)
    lq = torch.log_softmax(new_logits.double(), dim=-1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return float(kl.mean() if mask is None else kl[mask].mean())