"""A small random Qwen3.5/3.6-MoE (same transformers class, reduced config) and a checkpoint in the real layout."""
import json
import os

import torch
from safetensors.torch import save_file


def tiny_text_config(n_layers=8, hidden=256, n_experts=32, top_k=4, vocab=512):
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n_layers)]
    return Qwen3_5MoeTextConfig(
        vocab_size=vocab, hidden_size=hidden, num_hidden_layers=n_layers, layer_types=layer_types,
        full_attention_interval=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
        linear_conv_kernel_dim=4, num_experts=n_experts, num_experts_per_tok=top_k, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, rms_norm_eps=1e-6, max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [3, 3, 2], "mrope_interleaved": True},
        tie_word_embeddings=False, attention_bias=False, hidden_act="silu", initializer_range=0.02,
        output_router_logits=False,
    )


def build_tiny_model(seed=0, dtype=torch.float32, device="cuda", **kw):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
    torch.manual_seed(seed)
    cfg = tiny_text_config(**kw)
    cfg._attn_implementation = "sdpa"
    model = Qwen3_5MoeForCausalLM(cfg)
    with torch.no_grad():
        for n, p in model.named_parameters():
            # make norms and router non-trivial so the tests exercise (1 + w) and real routing
            if "linear_attn.norm" in n:
                p.normal_(1.0, 0.1)  # gated norm multiplies by w directly
            elif n.endswith("norm.weight"):
                p.normal_(0.0, 0.1)  # (1 + w) norms
            if n.endswith("mlp.gate.weight"):
                p.normal_(0.0, 0.3)
            if "experts.gate_up_proj" in n or "experts.down_proj" in n:
                p.normal_(0.0, 0.05)
    return model.to(device=device, dtype=dtype).eval()


def tiny_gemma4_config(n_layers=6, hidden=256, n_experts=16, top_k=4, vocab=512, sliding_window=16):
    """Small Gemma 4 MoE of the same class as gemma-4-26B-A4B: sliding/global layers (every 3rd global), K = V and
    partial proportional RoPE in the global layers, dense MLP + experts, final logit softcapping."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    layer_types = ["full_attention" if (i + 1) % 3 == 0 else "sliding_attention" for i in range(n_layers)]
    return Gemma4TextConfig(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=128, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, global_head_dim=64, num_global_key_value_heads=1,
        attention_k_eq_v=True, hidden_activation="gelu_pytorch_tanh", max_position_embeddings=4096,
        rms_norm_eps=1e-6, sliding_window=sliding_window, layer_types=layer_types, final_logit_softcapping=30.0,
        rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                         "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
                                            "partial_rotary_factor": 0.25}},
        enable_moe_block=True, num_experts=n_experts, top_k_experts=top_k, moe_intermediate_size=64,
        hidden_size_per_layer_input=0, num_kv_shared_layers=0, tie_word_embeddings=True,
        use_bidirectional_attention=None, attention_bias=False, initializer_range=0.02,
        pad_token_id=0, bos_token_id=2, eos_token_id=1,
    )


def build_tiny_gemma4(seed=0, dtype=torch.float32, device="cuda", **kw):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
    torch.manual_seed(seed)
    cfg = tiny_gemma4_config(**kw)
    cfg._attn_implementation = "sdpa"
    model = Gemma4ForCausalLM(cfg)
    with torch.no_grad():
        for n, p in model.named_parameters():
            # non-trivial norms / scales so the tests exercise every multiplication (Gemma norms use w directly)
            if n.endswith("norm.weight") or n.endswith("layernorm.weight") or n.endswith("router.scale"):
                p.normal_(1.0, 0.2)
            elif n.endswith("per_expert_scale"):
                p.uniform_(0.5, 1.5)
            elif n.endswith("router.proj.weight"):
                p.normal_(0.0, 0.3)
            elif "experts.gate_up_proj" in n or "experts.down_proj" in n:
                p.normal_(0.0, 0.05)
        for layer in model.model.layers:
            layer.layer_scalar.fill_(float(torch.empty(1).uniform_(0.7, 1.3)))
    return model.to(device=device, dtype=dtype).eval()


def tiny_qwen4_config(n_layers=8, hidden=128, n_experts=16, top_k=4, vocab=512, hc_count=2, hc_lowrank=16,
                      ple=True, indexer_budget=64, indexer_compress_ratio=2):
    """Small Qwen4-Exp text model of the same class as Qwen4-35B-A3B: hyper-connections (hc_count residual
    streams), Gated DeltaNet + Qwen Sparse Attention (QSA indexer), routed experts + shared expert and, optionally,
    Per-Layer Embedding (PLE n-grams) on the second layer. Sizes are scaled down; the structure is identical."""
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    layer_types = ["linear_attention", "linear_attention", "linear_attention", "qwen_sparse_attention"] \
        * (n_layers // 4)
    if len(layer_types) < n_layers:
        layer_types += ["linear_attention"] * (n_layers - len(layer_types))
    ple_layer_ids = [2] if ple and n_layers >= 2 else []
    return Qwen4ExpTextConfig(
        vocab_size=vocab, hidden_size=hidden, num_hidden_layers=n_layers, layer_types=layer_types,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
        linear_conv_kernel_dim=4, num_experts=n_experts, num_experts_per_tok=top_k, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, rms_norm_eps=1e-6, max_position_embeddings=4096,
        hc_count=hc_count, hc_lowrank=hc_lowrank,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        ple_layer_ids=ple_layer_ids, ple_embed_dim=hidden, ple_conv_kernel_size=4, ngram_size=3,
        heads_per_ngram=8, ngram_vocab_size_base=521, make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4, seed=1234, output_gate_type="sigmoid", norm_topk_prob=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [3, 3, 2], "mrope_interleaved": True},
        tie_word_embeddings=False, attention_bias=False, hidden_act="silu", initializer_range=0.02,
        output_router_logits=False, pad_token_id=0, bos_token_id=2, eos_token_id=1,
    )


def build_tiny_qwen4(seed=0, dtype=torch.float32, device="cuda", **kw):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    torch.manual_seed(seed)
    cfg = tiny_qwen4_config(**kw)
    cfg._attn_implementation = "sdpa"
    model = Qwen4ExpForCausalLM(cfg)
    with torch.no_grad():
        for n, p in model.named_parameters():
            # non-trivial norms / gates so the tests exercise (1 + w), the group norms and the hyper-connection mixes
            if n.endswith("norm.weight") or n.endswith("q_norm.weight") or n.endswith("k_norm.weight"):
                p.normal_(0.0, 0.1)
            elif n.endswith("hc_norm.weight"):
                p.normal_(0.0, 0.1)
            elif "input_mix_weight_down" in n or "input_mix_weight_up" in n or "block_inject_weight" in n:
                p.normal_(0.0, 0.2)
            elif n.endswith("mlp.gate.weight"):
                p.normal_(0.0, 0.3)
            elif "experts.gate_up_proj" in n or "experts.down_proj" in n:
                p.normal_(0.0, 0.05)
            elif "ele" in n and "value_proj" in n:
                p.normal_(0.0, 0.1)
    return model.to(device=device, dtype=dtype).eval()


def save_tiny_checkpoint(model, out_dir, n_shards=3):
    """Save in the layout of the real VL checkpoint: model.language_model.* (+ lm_head unless tied), sharded."""
    os.makedirs(out_dir, exist_ok=True)
    sd = {}
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    for k, v in model.state_dict().items():
        if tied and k == "lm_head.weight":
            continue
        name = "model.language_model." + k[len("model."):] if k.startswith("model.") else k
        # keep integer/bool buffers (e.g. Qwen4 PLE n-gram id buffers) exact; only float weights go to bf16
        if v.is_floating_point():
            sd[name] = v.detach().to("cpu", torch.bfloat16).contiguous()
        else:
            sd[name] = v.detach().to("cpu").contiguous()
    keys = sorted(sd)
    per = (len(keys) + n_shards - 1) // n_shards
    wm = {}
    for s in range(n_shards):
        fname = f"model-{s + 1:05d}-of-{n_shards:05d}.safetensors"
        part = {k: sd[k] for k in keys[s * per:(s + 1) * per]}
        save_file(part, os.path.join(out_dir, fname), metadata={"format": "pt"})
        wm.update({k: fname for k in part})
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    cfg = model.config.to_dict()
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        top = cfg.get("model_type", "")
        if top.startswith("gemma4"):
            top = "gemma4"
        elif top.startswith("qwen4"):
            top = "qwen4_exp"
        else:
            top = "qwen3_5_moe"
        json.dump({"model_type": top, "text_config": cfg}, f, default=str)
    return out_dir
