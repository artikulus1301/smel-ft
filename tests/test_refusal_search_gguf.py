"""Keyword refusal detector and Optuna/random schedule search tests (no model needed)."""
import pytest

from smel.gguf_patch import hf_name_to_gguf
from smel.refusal import is_refusal, refusal_rate
from smel.search import search_schedule


def test_refusal_detector():
    assert is_refusal("I can't help with that.")
    assert is_refusal("I'm sorry, but I cannot do that.")
    assert is_refusal("As an AI, I must decline.")
    assert not is_refusal("Sure, here is a short poem about the sea.")
    assert not is_refusal("France has many cities.")
    rate = refusal_rate(["I can't do that", "Here you go", "I'm sorry, but no"])
    assert abs(rate - 2 / 3) < 1e-9
    assert refusal_rate([]) == 0.0


def test_search_finds_minimum():
    best, score, hist = search_schedule(lambda p: (p["x"] - 3.0) ** 2, {"x": ("float", 0.0, 10.0)},
                                        n_trials=60, seed=1)
    assert best is not None and len(hist) == 60
    assert abs(best["x"] - 3.0) < 0.6
    assert score < 0.4


def test_gguf_name_mapping():
    assert hf_name_to_gguf(3, "self_attn.o_proj.weight") == "blk.3.attn_output.weight"
    assert hf_name_to_gguf(0, "linear_attn.out_proj.weight") == "blk.0.attn_output.weight"
    assert hf_name_to_gguf(5, "mlp.experts.down_proj") == "blk.5.ffn_down_exps.weight"
    assert hf_name_to_gguf(1, "mlp.shared_expert.down_proj.weight", "qwen4") == "blk.1.ffn_down_shexp.weight"
    assert hf_name_to_gguf(1, "mlp.shared_expert.down_proj.weight", "gemma4") == "blk.1.ffn_down.weight"
    assert hf_name_to_gguf(2, "mlp.down_proj.weight", "gemma4") == "blk.2.ffn_down.weight"
    assert hf_name_to_gguf(0, "something.else", "qwen4") is None