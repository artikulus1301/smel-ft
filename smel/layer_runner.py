"""Functional forward of one MoE decoder layer on a packed stream of sequences, and the layer-major runner that
executes a whole optimizer step layer by layer.

  * qwen3_5_moe: Gated DeltaNet or gated full attention, then experts + gated shared expert.
  * gemma4:      sliding-window or global attention (K = V, partial RoPE), then a dense MLP and the experts in
                 parallel, each with its own norms, and a per-layer output scalar."""
import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import norm as _norm
from .model_io import Dims
from .moe import LayerExperts, mlp_lora, moe_forward, route_gemma4, routed_experts

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
except Exception:  # pragma: no cover
    _fla_chunk_gdr = None


def _torch_reference_gdr():
    """Pure-torch chunked gated delta rule from transformers, without the hub-kernel decorator (which would swap it
    for FLA when FLA is installed)."""
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as M
    src = inspect.getsource(M).split("def torch_chunk_gated_delta_rule(")[1].split("\n@use_kernel_func_from_hub")[0]
    ns = dict(M.__dict__)
    exec("def torch_chunk_gated_delta_rule(" + src, ns)
    return ns["torch_chunk_gated_delta_rule"]


_TORCH_GDR = None
USE_FLA = _fla_chunk_gdr is not None


def gated_delta_rule(q, k, v, g, beta, cu_seqlens, lens):
    global _TORCH_GDR
    if USE_FLA and q.is_cuda:
        o, _ = _fla_chunk_gdr(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True,
                              cu_seqlens=cu_seqlens if len(lens) > 1 else None)
        return o
    if _TORCH_GDR is None:
        _TORCH_GDR = _torch_reference_gdr()
    outs, s = [], 0
    for n in lens:
        o, _ = _TORCH_GDR(q[:, s:s + n], k[:, s:s + n], v[:, s:s + n], g[:, s:s + n], beta[:, s:s + n],
                          use_qk_l2norm_in_kernel=True)
        outs.append(o)
        s += n
    return torch.cat(outs, 1)


# ----------------------------------------------------------------------------------------------- sequence context
@dataclass
class SeqCtx:
    lens: list
    cu_seqlens: torch.Tensor  # int32 [n+1]
    pos: torch.Tensor  # position inside its sequence, long [T]
    cos: torch.Tensor  # [T, rotary_dim]
    sin: torch.Tensor
    attn_mask: torch.Tensor | None  # bool [T, T] (True = attend) or None for one sequence
    # gemma4: RoPE of the global layers and the sliding-window mask (None = plain causal is enough)
    cos_g: torch.Tensor | None = None
    sin_g: torch.Tensor | None = None
    sliding_mask: torch.Tensor | None = None
    ids: torch.Tensor | None = None  # packed token ids (qwen4 PLE needs the raw ids)
    ple_hot: object | None = None    # qwen4 PLE hot-rows store (compact n-gram table + checkpoint fallback on miss)
    ple_kv: object | None = None     # qwen4 PLE precomputed (key [T, hc*hidden], value [T, hidden]) for the packed stream

    @property
    def T(self):
        return int(self.cu_seqlens[-1])


def _cos_sin(pos, inv_freq, dtype):
    freqs = pos.float()[:, None] * inv_freq[None]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def make_ctx(lens, d: Dims, device, dtype, ids=None, ple_hot=None, ple_kv=None) -> SeqCtx:
    lens = [int(x) for x in lens]
    cu = torch.tensor([0] + lens, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    pos = torch.cat([torch.arange(n, device=device) for n in lens])
    inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float32, device=device)
                                       / d.rotary_dim))
    cos, sin = _cos_sin(pos, inv_freq, dtype)
    mask = None
    T = int(cu[-1])
    if len(lens) > 1:
        seg = torch.repeat_interleave(torch.arange(len(lens), device=device), torch.tensor(lens, device=device))
        causal = torch.ones(T, T, dtype=torch.bool, device=device).tril_()
        mask = causal & (seg[:, None] == seg[None, :])
    ctx = SeqCtx(lens, cu, pos, cos, sin, mask, ids=ids, ple_hot=ple_hot, ple_kv=ple_kv)
    if d.arch == "gemma4":
        # global layers: "proportional" RoPE - the first global_rotary_dim/2 frequencies use the full head dim in
        # the exponent, the rest are 0 (cos 1, sin 0: those dims are not rotated)
        ghd, rot = d.global_head_dim, d.global_rotary_dim
        inv_g = 1.0 / (d.global_rope_theta ** (torch.arange(0, rot, 2, dtype=torch.float32, device=device) / ghd))
        inv_g = torch.cat([inv_g, torch.zeros(ghd // 2 - rot // 2, device=device)])
        ctx.cos_g, ctx.sin_g = _cos_sin(pos, inv_g, dtype)
        if max(lens) > d.sliding_window:   # the window only matters inside sequences longer than it
            i = torch.arange(T, device=device)
            win = (i[:, None] - i[None, :]) < d.sliding_window
            base = mask if mask is not None else torch.ones(T, T, dtype=torch.bool, device=device).tril_()
            ctx.sliding_mask = base & win
    return ctx


# ----------------------------------------------------------------------------------------------- primitives
def rmsnorm(x, w, eps, plus_one=True):
    """RMSNorm in fp32: x * (1 + w) (Qwen3.5) or x * w (Gemma 4, plus_one=False); w=None: no scale.
    bf16 activations on CUDA with a frozen weight (the training path) take the Triton kernels of norm.py; fp32
    (the exact gradient checks of test_layer_major) and CPU stay on the torch code below."""
    if _norm.supported(x, w):
        return _norm.rmsnorm(x, w, eps, plus_one)
    xf = x.float()
    if plus_one:
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return (xf * (1.0 + w.float())).type_as(x)
    xf = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    return (xf if w is None else xf * w.float()).type_as(x)


def add_rmsnorm(h, x, w, eps, plus_one=True):
    """(h + x, rmsnorm(h + x)): the residual add and the norm that follows it, one kernel each way on the kernel path."""
    if _norm.supported(h, w) and x.dtype == h.dtype and x.shape == h.shape and w is not None:
        return _norm.add_rmsnorm(h, x, w, eps, plus_one)
    s = h + x
    return s, rmsnorm(s, w, eps, plus_one)


def gated_rmsnorm(x, z, w, eps, act="silu"):
    if act == "silu" and _norm.supported(x, w) and w is not None and z.dtype == x.dtype and z.shape == x.shape:
        return _norm.gated_rmsnorm(x, z, w, eps)
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = w * xf.to(dt)
    gz = F.silu(z.float()) if act == "silu" else torch.sigmoid(z.float())
    return (y * gz).to(dt)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _rope(x, cos, sin):
    # x [1, H, T, D]; cos/sin [T, R] applied to the first R dims
    R = cos.shape[-1]
    xr, xp = x[..., :R], x[..., R:]
    xr = xr * cos + _rotate_half(xr) * sin
    return torch.cat([xr, xp], dim=-1)


def causal_conv_silu(x, w, pos):
    """Depthwise causal conv1d over a packed stream; taps never cross sequence starts. x [T, C], w [C, 1, K]."""
    K = w.shape[-1]
    w = w.reshape(w.shape[0], K).float()
    xf = x.float()
    out = xf * w[:, K - 1]
    for s in range(1, K):
        sh = F.pad(xf[:-s], (0, 0, s, 0)) if s < xf.shape[0] else torch.zeros_like(xf)
        sh = sh * (pos >= s).unsqueeze(1)
        out = out + sh * w[:, K - 1 - s]
    return F.silu(out).to(x.dtype)


def attention(x, W, d: Dims, ctx: SeqCtx, cap=None):
    T = x.shape[0]
    p = "self_attn."
    qg = F.linear(x, W[p + "q_proj.weight"]).view(T, d.n_heads, 2 * d.head_dim)
    q, gate = qg.chunk(2, dim=-1)
    gate = gate.reshape(T, -1)
    q = rmsnorm(q, W[p + "q_norm.weight"], d.eps).transpose(0, 1).unsqueeze(0)
    k = rmsnorm(F.linear(x, W[p + "k_proj.weight"]).view(T, d.n_kv, d.head_dim), W[p + "k_norm.weight"], d.eps)
    k = k.transpose(0, 1).unsqueeze(0)
    v = F.linear(x, W[p + "v_proj.weight"]).view(T, d.n_kv, d.head_dim).transpose(0, 1).unsqueeze(0)
    q, k = _rope(q, ctx.cos, ctx.sin), _rope(k, ctx.cos, ctx.sin)
    rep = d.n_heads // d.n_kv
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    if ctx.attn_mask is None:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=d.head_dim ** -0.5)
    else:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx.attn_mask, scale=d.head_dim ** -0.5)
    o = o.squeeze(0).transpose(0, 1).reshape(T, -1)
    o = o * torch.sigmoid(gate)
    out = F.linear(o, W[p + "o_proj.weight"])
    if cap is not None:
        cap["attn.o_proj"] = (o, out)
    return out


def qwen4_sparse_attention(x, W, d: Dims, ctx: SeqCtx, cap=None, chunk=None, backend="sdpa"):
    """Qwen Sparse Attention: the QSA indexer pools keys into `compress_ratio` blocks, scores the visible blocks
    (relu-sum of the index q·pooled, deterministic top-k), and attends only to the selected tokens plus the tail.
    For sequences <= indexer_budget every block is selected, i.e. this reduces to causal attention.

    `backend="sdpa"` uses the (optionally chunked) SDPA over the selected mask. `backend="flex"` is gated: it needs
    `torch.nn.attention.flex_attention`, which this torch build does not provide, so it raises instead of silently
    falling back (use the chunked SDPA path)."""
    if backend == "flex":
        try:
            from torch.nn.attention.flex_attention import flex_attention  # noqa: F401
        except Exception as e:  # pragma: no cover - depends on the torch build
            raise RuntimeError(f"FlexAttention is unavailable in this torch build: {e}") from e
        raise NotImplementedError("FlexAttention QSA backend is not implemented; use backend='sdpa' (chunked)")
    T = x.shape[0]
    p = "self_attn."
    qg = F.linear(x, W[p + "q_proj.weight"]).view(T, d.n_heads, 2 * d.head_dim)
    q, gate = qg.chunk(2, dim=-1)
    gate = gate.reshape(T, -1)
    q = rmsnorm(q, W[p + "q_norm.weight"], d.eps).transpose(0, 1).unsqueeze(0)
    k = rmsnorm(F.linear(x, W[p + "k_proj.weight"]).view(T, d.n_kv, d.head_dim), W[p + "k_norm.weight"], d.eps)
    k = k.transpose(0, 1).unsqueeze(0)
    v = F.linear(x, W[p + "v_proj.weight"]).view(T, d.n_kv, d.head_dim).transpose(0, 1).unsqueeze(0)
    q, k = _rope(q, ctx.cos, ctx.sin), _rope(k, ctx.cos, ctx.sin)
    rep = d.n_heads // d.n_kv
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

    pi = "self_attn.indexer."
    hd, nh, kvh = d.indexer_head_dim, d.indexer_n_heads, d.indexer_kv_heads
    qk = F.linear(x, W[pi + "index_qk_proj.weight"])
    qi = rmsnorm(qk[:, :nh * hd].view(T, nh, hd), W[pi + "q_layernorm.weight"], d.eps)
    qi = _rope(qi.transpose(0, 1).unsqueeze(0), ctx.cos, ctx.sin).squeeze(0).transpose(0, 1)   # [T, nh, hd]
    ti = qk[:, nh * hd:].view(T, kvh, hd).squeeze(1)                                            # [T, hd]

    base = ctx.attn_mask if ctx.attn_mask is not None else torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
    sel = torch.zeros(T, T, dtype=torch.bool, device=x.device)
    ratio = d.indexer_compress_ratio
    btopk = d.indexer_budget // ratio
    dev = x.device
    s = 0
    for L in ctx.lens:
        for i in range(L):
            gi, vis, nb = s + i, i + 1, (i + 1) // ratio
            if nb > 0:
                blocks = torch.arange(nb * ratio, device=dev).view(nb, ratio) + s
                pooled = ti[blocks].float().mean(1).to(ti.dtype)
                pooled = rmsnorm(pooled, W[pi + "k_layernorm.weight"], d.eps)
                starts = blocks[:, 0]
                pooled = _rope(pooled.view(1, 1, nb, hd), ctx.cos[starts], ctx.sin[starts]).view(nb, hd)
                score = torch.relu(torch.matmul(qi[gi].float(), pooled.float().T)).sum(0) / math.sqrt(hd)
                top = score.topk(min(btopk, nb)).indices
                chosen = torch.cat([blocks.index_select(0, top).reshape(-1),
                                    torch.arange(nb * ratio, vis, device=dev) + s])
            else:
                chosen = torch.arange(vis, device=dev) + s
            sel[gi, chosen] = True
        s += L
    mask = base & sel
    if chunk and chunk < T:                            # chunked SDPA: bound the per-block attention memory
        parts = [F.scaled_dot_product_attention(q[:, :, a:a + chunk], k, v, attn_mask=mask[a:a + chunk],
                                                scale=d.head_dim ** -0.5) for a in range(0, T, chunk)]
        o = torch.cat(parts, dim=2)
    else:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=d.head_dim ** -0.5)
    o = o.squeeze(0).transpose(0, 1).reshape(T, -1)
    o = o * torch.sigmoid(gate)
    out = F.linear(o, W[p + "o_proj.weight"])
    if cap is not None:
        cap["attn.o_proj"] = (o, out)
    return out


def deltanet(x, W, d: Dims, ctx: SeqCtx, cap=None):
    T = x.shape[0]
    p = "linear_attn."
    kd, vd = d.lin_k_heads * d.lin_k_dim, d.lin_v_heads * d.lin_v_dim
    qkv = F.linear(x, W[p + "in_proj_qkv.weight"])
    z = F.linear(x, W[p + "in_proj_z.weight"])
    b = F.linear(x, W[p + "in_proj_b.weight"])
    a = F.linear(x, W[p + "in_proj_a.weight"])
    qkv = causal_conv_silu(qkv, W[p + "conv1d.weight"], ctx.pos)
    q, k, v = torch.split(qkv, [kd, kd, vd], dim=-1)
    q = q.reshape(1, T, d.lin_k_heads, d.lin_k_dim)
    k = k.reshape(1, T, d.lin_k_heads, d.lin_k_dim)
    v = v.reshape(1, T, d.lin_v_heads, d.lin_v_dim)
    beta = torch.sigmoid(b).unsqueeze(0)
    g = (-W[p + "A_log"].float().exp() * F.softplus(a.float() + W[p + "dt_bias"])).unsqueeze(0)
    rep = d.lin_v_heads // d.lin_k_heads
    if rep > 1:
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)
    o = gated_delta_rule(q, k, v, g, beta, ctx.cu_seqlens, ctx.lens)
    o = gated_rmsnorm(o.reshape(-1, d.lin_v_dim), z.reshape(-1, d.lin_v_dim), W[p + "norm.weight"], d.eps,
                      d.output_gate_type)
    o = o.reshape(T, vd)
    out = F.linear(o, W[p + "out_proj.weight"])
    if cap is not None:
        cap["attn.o_proj"] = (o, out)
    return out


def attention_gemma4(x, W, d: Dims, ctx: SeqCtx, is_global: bool):
    T = x.shape[0]
    p = "self_attn."
    hd = d.global_head_dim if is_global else d.head_dim
    n_kv = d.global_n_kv if is_global else d.n_kv
    cos, sin = (ctx.cos_g, ctx.sin_g) if is_global else (ctx.cos, ctx.sin)
    q = rmsnorm(F.linear(x, W[p + "q_proj.weight"]).view(T, d.n_heads, hd), W[p + "q_norm.weight"], d.eps, False)
    k = F.linear(x, W[p + "k_proj.weight"]).view(T, n_kv, hd)
    v = k if (is_global and d.k_eq_v) else F.linear(x, W[p + "v_proj.weight"]).view(T, n_kv, hd)
    k = rmsnorm(k, W[p + "k_norm.weight"], d.eps, False)
    v = rmsnorm(v, None, d.eps, False)
    q = _rope(q.transpose(0, 1).unsqueeze(0), cos, sin)
    k = _rope(k.transpose(0, 1).unsqueeze(0), cos, sin)
    v = v.transpose(0, 1).unsqueeze(0)
    rep = d.n_heads // n_kv
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    mask = ctx.attn_mask if is_global else (ctx.sliding_mask if ctx.sliding_mask is not None else ctx.attn_mask)
    if mask is None:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)
    else:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
    o = o.squeeze(0).transpose(0, 1).reshape(T, -1)
    return F.linear(o, W[p + "o_proj.weight"])


def layer_forward_gemma4(h, LW, d: Dims, ctx: SeqCtx, lora_layer=None, stats=None):
    W = LW.W
    x = rmsnorm(h, W["input_layernorm.weight"], d.eps, False)
    x = attention_gemma4(x, W, d, ctx, LW.ltype == "full_attention")
    h, xm = add_rmsnorm(h, rmsnorm(x, W["post_attention_layernorm.weight"], d.eps, False),
                        W["pre_feedforward_layernorm.weight"], d.eps, False)
    lora_sh = lora_layer.shared if lora_layer is not None else None
    lora_ex = lora_layer.experts if lora_layer is not None else None
    # dense MLP (gets the "shared" LoRA) and the experts read the same residual through different norms
    m = mlp_lora(xm, W["mlp.gate_proj.weight"],
                 W["mlp.up_proj.weight"], W["mlp.down_proj.weight"], lora_sh, d.act, W.get("mlp.gate_up_proj.weight"))
    m = rmsnorm(m, W["post_feedforward_layernorm_1.weight"], d.eps, False)
    probs, topv, topi = route_gemma4(h, W, d.top_k, d.eps)
    if stats is not None:
        stats(probs, topv, topi)
    e = routed_experts(rmsnorm(h, W["pre_feedforward_layernorm_2.weight"], d.eps, False), topv, topi, LW.experts,
                       lora_ex)
    e = rmsnorm(e, W["post_feedforward_layernorm_2.weight"], d.eps, False)
    h = h + rmsnorm(m + e, W["post_feedforward_layernorm.weight"], d.eps, False)
    return h * W["layer_scalar"]


# ----------------------------------------------------------------------------------------------- qwen4 (Qwen4-Exp)
def rmsnorm_grouped(x, w, eps, group_size):
    """Qwen4 RMSNorm with per-group normalization (e.g. each hyper-connection stream of `hidden` values), then the
    full-width (1 + w) scale. Mirrors Qwen4ExpTextRMSNorm(group_size=...)."""
    dt = x.dtype
    xf = x.float().unflatten(-1, (-1, group_size))
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    xf = xf.flatten(-2)
    return (xf * (1.0 + w.float())).to(dt)


def gated_residual(hyper, W, prefix, d, use_combine=True):
    """Qwen4 hyper-connection (GatedResidual): mix the hc_count residual streams into one width-`hidden` input and
    (for the layer blocks) compute the per-stream injection weights.

    Returns `mixed` (width hidden), or `(mixed, hyper, injection_weights)` where injection_weights is [T, hc_count]."""
    hc = d.hc_count
    normed = rmsnorm_grouped(hyper, W[prefix + ".hc_norm.weight"], d.eps, d.hidden)
    mix = F.silu(F.linear(normed, W[prefix + ".input_mix_weight_down.weight"]) / hc)
    mix = torch.sigmoid(F.linear(mix, W[prefix + ".input_mix_weight_up.weight"]))
    mix = mix.unflatten(-1, (hc, d.hidden))
    mixed = (mix * normed.unflatten(-1, (hc, d.hidden))).mean(dim=-2)
    if not use_combine:
        return mixed
    injection = 2.0 * torch.sigmoid(F.linear(normed, W[prefix + ".block_inject_weight.weight"]) / hc)
    return mixed, hyper, injection


def _shift_right_ignore_eos(hist, shift, eos):
    """Shift a 1-D token history right by `shift` inside each eos-delimited segment (Qwen4 n-gram context)."""
    T = hist.shape[0]
    positions = torch.arange(T, device=hist.device, dtype=torch.long)
    eos_pos = torch.where(hist == eos, positions, torch.full_like(positions, -1))
    prev_incl = torch.cummax(eos_pos, 0).values
    prev_eos = torch.cat([eos_pos.new_full((1,), -1), prev_incl[:-1]])
    pos_in_seg = positions - (prev_eos + 1)
    src = positions - shift
    shifted = hist.gather(0, src.clamp_min(0))
    valid = (pos_in_seg >= shift) & (src >= 0)
    return torch.where(valid, shifted, torch.full_like(hist, eos))


def _ngram_ids(ids, W, d: Dims):
    """Hashed n-gram ids for one sequence: [T, (ngram_size-1) * heads_per_ngram] int64."""
    p = "ple.ple_embedding."
    ids = ids.to(torch.long)
    T = ids.shape[0]
    ng, heads, C = d.ngram_size, d.heads_per_ngram, d.ngram_size - 1
    dev = ids.device
    hist = torch.cat([torch.full((C,), d.eos_token_id, dtype=torch.long, device=dev), ids])
    shifted = [_shift_right_ignore_eos(hist, s, d.eos_token_id) for s in range(ng)]
    mult = W[p + "layer_multipliers"].to(torch.long)
    sizes = W[p + "ngram_heads_vocab_sizes"].to(torch.long)
    offs = W[p + "ngram_heads_offsets"].to(torch.long)
    blocks = []
    for ngram in range(2, ng + 1):
        start, end = (ngram - 2) * heads, (ngram - 1) * heads
        mixed = shifted[0] * mult[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * mult[pos])
        ngram_ids = torch.remainder(mixed.unsqueeze(-1), sizes[start:end].view(1, -1)) + offs[start:end].view(1, -1)
        blocks.append(ngram_ids)
    return torch.cat(blocks, dim=-1)[-T:]


def _ngram_embedding(ids, W, d: Dims, hot=None):
    """Concatenated hashed n-gram embeddings for one sequence: [T, ple_embed_dim]. With `hot` the big n-gram table
    is replaced by the compact hot-rows store (gather with a checkpoint fallback on miss)."""
    p = "ple.ple_embedding."
    ngram_ids = _ngram_ids(ids, W, d)
    if hot is not None:
        return hot.gather(ngram_ids).flatten(-2)
    return F.embedding(ngram_ids, W[p + "ngram_embedding.weight"]).flatten(-2)


def _ple_short_conv(x, w, d: Dims):
    """Qwen4 PLE dilated depthwise causal conv + SiLU over one sequence. x [T, C], w [C, 1, K]."""
    T, C = x.shape
    pad = (d.ple_conv_kernel_size - 1) * d.ngram_size
    xt = F.pad(x.transpose(0, 1).unsqueeze(0), (pad, 0))
    xt = F.conv1d(xt, w, groups=C, dilation=d.ngram_size)
    return F.silu(xt).squeeze(0).transpose(0, 1)


def _ple_key_value(ids, W, d: Dims, hot=None):
    """PLE key/value that depend only on the token ids (not on the hidden state): key [T, hc*hidden], value [T, hidden].
    This is the part that can be precomputed per dialog and reused across passes."""
    p = "ple."
    emb = _ngram_embedding(ids, W, d, hot)
    key = rmsnorm_grouped(F.linear(emb, W[p + "key_proj.weight"]), W[p + "norm_key.weight"], d.eps, d.hidden)
    value = F.linear(emb, W[p + "value_proj.weight"])
    return key, value


def _ple_one(hyper, ids, W, d: Dims, hot=None, key=None, value=None):
    p = "ple."
    hc, H = d.hc_count, d.hidden
    if key is None:
        key, value = _ple_key_value(ids, W, d, hot)
    query = rmsnorm_grouped(hyper, W[p + "norm_query.weight"], d.eps, H)
    key, query = key.unflatten(-1, (hc, H)), query.unflatten(-1, (hc, H))
    gate = (key * query).sum(-1, keepdim=True) / math.sqrt(H)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = torch.sigmoid(gate) * value.unsqueeze(-2)
    flat = gated.flatten(-2)
    normed = rmsnorm_grouped(flat, W[p + "norm_conv.weight"], d.eps, H)
    return flat + _ple_short_conv(normed, W[p + "conv1d.weight"], d)


def _ple_packed(hyper, ids, W, d: Dims, ctx: SeqCtx, hot=None):
    """PLE output for a packed stream, resetting the n-gram context / conv at every sequence boundary. Uses the
    precomputed key/value from `ctx.ple_kv` when present (ids-only part reused across passes)."""
    out = torch.empty_like(hyper)
    kv = getattr(ctx, "ple_kv", None)
    s = 0
    for n in ctx.lens:
        key = kv[0][s:s + n].to(hyper.device) if kv is not None else None
        value = kv[1][s:s + n].to(hyper.device) if kv is not None else None
        out[s:s + n] = _ple_one(hyper[s:s + n], ids[s:s + n], W, d, hot, key, value)
        s += n
    return out


def layer_forward_qwen4(h, LW, d: Dims, ctx: SeqCtx, lora_layer=None, stats=None, cap=None):
    """One Qwen4 decoder layer on the flattened hyper-connection residual h [T, hc_count * hidden].

    QSA uses the causal fast path (plain attention) when every packed sequence is no longer than `indexer_budget`;
    longer sequences go through the real indexer (`qwen4_sparse_attention`)."""
    W = LW.W
    if (LW.idx + 1) in d.ple_layer_ids:
        if ctx.ids is None:
            raise ValueError("qwen4 PLE layer needs ctx.ids (raw token ids)")
        h = h + _ple_packed(h, ctx.ids, W, d, ctx, getattr(ctx, "ple_hot", None))
    mixed, hyper, inj = gated_residual(h, W, "attn_hyper_connection", d)
    if LW.ltype == "linear_attention":
        a = deltanet(mixed, W, d, ctx, cap)
    elif d.indexer_budget and max(ctx.lens) > d.indexer_budget:
        a = qwen4_sparse_attention(mixed, W, d, ctx, cap, chunk=256)
    else:
        a = attention(mixed, W, d, ctx, cap)
    h = hyper + (a.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    mixed, hyper, inj = gated_residual(h, W, "mlp_hyper_connection", d)
    m = moe_forward(mixed, W, LW.experts, d.top_k, lora_layer, stats, cap)
    return hyper + (m.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


class LayerWeights:
    """Device tensors of one decoder layer: dense part (dict, names relative to the layer) + routed experts."""

    def __init__(self, idx: int, ltype: str, W: dict, experts: LayerExperts):
        W = dict(W)
        # gate and up of the dense / shared MLP read the same input: stack them once per layer load (the old names
        # stay as views), so that moe.mlp_lora runs one base GEMM over [2I, H]
        for pre in ("mlp.shared_expert.", "mlp."):
            g, u = W.get(pre + "gate_proj.weight"), W.get(pre + "up_proj.weight")
            if g is not None and u is not None and g.shape == u.shape:
                gu = torch.cat((g, u))
                W[pre + "gate_up_proj.weight"], W[pre + "gate_proj.weight"], W[pre + "up_proj.weight"] = \
                    gu, gu[:g.shape[0]], gu[g.shape[0]:]
        self.idx, self.ltype, self.W, self.experts = idx, ltype, W, experts


def layer_forward(h, LW: LayerWeights, d: Dims, ctx: SeqCtx, lora_layer=None, stats=None, cap=None):
    if d.arch == "gemma4":
        return layer_forward_gemma4(h, LW, d, ctx, lora_layer, stats)
    if d.arch == "qwen4":
        return layer_forward_qwen4(h, LW, d, ctx, lora_layer, stats, cap)
    W = LW.W
    x = rmsnorm(h, W["input_layernorm.weight"], d.eps)
    if LW.ltype == "linear_attention":
        x = deltanet(x, W, d, ctx, cap)
    else:
        x = attention(x, W, d, ctx, cap)
    h, x = add_rmsnorm(h, x, W["post_attention_layernorm.weight"], d.eps)
    return h + moe_forward(x, W, LW.experts, d.top_k, lora_layer, stats, cap)


# ----------------------------------------------------------------------------------------------- layer-major runner
class LayerMajorRunner:
    """Runs layers [first, last] of the model on a list of packed microbatches, layer by layer.

    forward: every layer is loaded once and applied to all microbatches (inputs of each layer are checkpointed).
    backward: layers are loaded again in reverse order; each microbatch is recomputed under autograd and
    back-propagated, which accumulates LoRA grads and yields the gradient w.r.t. the layer input.
    """

    def __init__(self, dims: Dims, source, layers, lora=None, final_norm=None, lm_head=None, ckpt_device=None,
                 timer=None, final_mixer=None):
        self.d, self.src, self.layers = dims, source, list(layers)
        self.lora, self.final_norm, self.lm_head = lora, final_norm, lm_head
        self.final_mixer = final_mixer
        self.ckpt_device = ckpt_device
        self.timer = timer

    def _head(self, h):
        """Final transform before the LM head: qwen4 collapses the hyper-connection streams with the mixer (there is
        no final norm); the other architectures apply the final RMSNorm."""
        if self.d.arch == "qwen4":
            return gated_residual(h, self.final_mixer, "hyper_connection_mixer", self.d, use_combine=False)
        return rmsnorm(h, self.final_norm, self.d.eps, self.d.norm_plus_one)

    def _lora(self, l):
        return self.lora.get(l) if self.lora is not None else None

    def _get(self, i, order):
        LW = self.src.get(order[i])
        if i + 1 < len(order):
            self.src.prefetch(order[i + 1])
        return LW

    @torch.no_grad()
    def forward(self, hs, ctxs, keep_ckpt=False, stats_cb=None):
        ckpt = {}
        order = self.layers
        for i, l in enumerate(order):
            LW = self._get(i, order)
            if keep_ckpt:
                ckpt[l] = [h if self.ckpt_device is None else h.to(self.ckpt_device, non_blocking=True) for h in hs]
            for m in range(len(hs)):
                st = (lambda p, v, t, _l=l, _m=m: stats_cb(_l, _m, p, v, t)) if stats_cb else None
                hs[m] = layer_forward(hs[m], LW, self.d, ctxs[m], self._lora(l), st)
        return hs, ckpt

    def head_loss(self, hs, targets, denom, grad=True):
        """Final norm + chunked CE on supervised positions. Returns (loss_sum/denom, grads wrt hs or None)."""
        from .loss import chunked_ce
        total, grads = 0.0, []
        for h, t in zip(hs, targets):
            rows = (t != -100).nonzero().squeeze(1)
            if grad:
                h = h.detach().requires_grad_(True)
                with torch.enable_grad():
                    hn = self._head(h[rows])
                    loss = chunked_ce(hn, self.lm_head, t[rows], denom)
                    loss.backward()
                grads.append(h.grad)
            else:
                with torch.no_grad():
                    hn = self._head(h[rows])
                    loss = chunked_ce(hn, self.lm_head, t[rows], denom, need_grad=False)
            total += float(loss)
        return total, (grads if grad else None)

    def backward(self, ckpt, grads, ctxs):
        order = self.layers[::-1]
        for i, l in enumerate(order):
            LW = self._get(i, order)
            for m in range(len(grads)):
                x = ckpt[l][m]
                x = x.to(grads[m].device, non_blocking=True).detach().requires_grad_(True)
                with torch.enable_grad():
                    y = layer_forward(x, LW, self.d, ctxs[m], self._lora(l))
                    y.backward(grads[m])
                grads[m] = x.grad
                ckpt[l][m] = None
        return grads

    def train_step(self, hs, ctxs, targets, denom):
        hs, ckpt = self.forward(hs, ctxs, keep_ckpt=True)
        loss, grads = self.head_loss(hs, targets, denom, grad=True)
        del hs
        self.backward(ckpt, grads, ctxs)
        return loss

    @torch.no_grad()
    def eval_loss(self, hs, ctxs, targets, denom, stats_cb=None):
        hs, _ = self.forward(hs, ctxs, keep_ckpt=False, stats_cb=stats_cb)
        loss, _ = self.head_loss(hs, targets, denom, grad=False)
        return loss
