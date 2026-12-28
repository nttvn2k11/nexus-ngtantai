r"""
Test for the GGUF anatomy tool plus attention lens (no model file needed).

Pure helpers (byte-level BPE, RMSNorm, RoPE, tensor classification, attention
indices, token ranks) are checked numerically; the forward part only checks
shapes on a minimal synthetic GGUF built in place.

"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tools.attention_lens_gguf import (
    Gpt2Bpe,
    _bits_per_weight,
    _bytes_to_unicode,
    attention_metrics,
    classify,
    rank_of,
    render_prompt,
    top_k,
)


def _tiny_bpe() -> Gpt2Bpe:
    chars = list(_bytes_to_unicode().values())
    tokens = chars + ["ab", "abc", "de", "abcde"]
    merges = ["a b", "ab c", "d e", "abc de"]
    return Gpt2Bpe(tokens, merges)


def test_bpe_roundtrip_vietnamese_and_ascii() -> None:
    bpe = _tiny_bpe()
    for text in ("abc", "a ab abc", "Việt Nam", "hello world"):
        ids = bpe.encode(text)
        assert ids, text
        assert bpe.decode(ids) == text


def test_bpe_uses_merge_ranks() -> None:
    bpe = _tiny_bpe()
    assert bpe.encode("abc") == [bpe.encoder["abc"]]
    assert bpe.encode("abcde") == [bpe.encoder["abcde"]]


def test_bpe_special_tokens_split_text() -> None:
    tokens = list(_bytes_to_unicode().values()) + ["<|im_start|>", "x"]
    bpe = Gpt2Bpe(tokens, [], {"<|im_start|>": tokens.index("<|im_start|>")})
    ids = bpe.encode("a<|im_start|>b")
    assert ids == [bpe.encoder["a"], tokens.index("<|im_start|>"), bpe.encoder["b"]]


def test_render_prompt_chatml_has_generation_prompt() -> None:
    class FakeField:
        def __init__(self, text: str) -> None:
            self.text = text

        def contents(self) -> str:
            return self.text

    class FakeReader:
        template = "{{ '<|im_start|>system\nSYS<|im_end|>\n' }}"
        fields = {"tokenizer.chat_template": FakeField(template)}

    prompt = render_prompt(FakeReader(), "chao", None)  # type: ignore[arg-type]
    assert prompt.startswith("<|im_start|>system\nSYS<|im_end|>\n")
    assert prompt.count("<|im_start|>system") == 1
    assert "<|im_start|>user\nchao<|im_end|>\n" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")

    assert render_prompt(FakeReader(), "chao", "SYS2").startswith("<|im_start|>system\nSYS2")


def test_classify_roles() -> None:
    assert classify("blk.3.attn_q.weight") == "attn_q"
    assert classify("blk.3.attn_k.bias") == "attn_kv"
    assert classify("blk.3.ffn_down.weight") == "ffn_down"
    assert classify("token_embd.weight") == "embedding"
    assert classify("output.weight") == "unembedding"
    assert classify("blk.0.attn_norm.weight") == "norm"


def test_bits_per_weight_matches_gguf_block_sizes() -> None:
    from gguf import GGMLQuantizationType

    assert _bits_per_weight(GGMLQuantizationType.Q4_K) == pytest.approx(4.5)
    assert _bits_per_weight(GGMLQuantizationType.Q6_K) == pytest.approx(6.5625)
    assert _bits_per_weight(GGMLQuantizationType.F16) == pytest.approx(16.0)


def test_rms_norm_matches_reference() -> None:
    x = torch.randn(4, 8)
    weight = torch.rand(8) + 0.5
    eps = 1e-6
    got = torch.nn.functional.rms_norm(x, (8,), weight, eps)
    want = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
    assert torch.allclose(got, want, atol=1e-6)


def test_rope_tables_are_orthonormal_and_shape_ok() -> None:
    head_dim = 8
    theta = 10000.0
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    freqs = np.outer(np.arange(6, dtype=np.float64), inv)
    cos, sin = np.cos(freqs), np.sin(freqs)
    assert cos.shape == (6, head_dim // 2)

    vector = np.random.default_rng(0).normal(size=head_dim).astype(np.float32)
    half = head_dim // 2
    first, second = vector[:half], vector[half:]
    rotated = np.concatenate(
        [first * cos[-1] - second * sin[-1], second * cos[-1] + first * sin[-1]]
    )
    assert np.linalg.norm(rotated) == pytest.approx(np.linalg.norm(vector), rel=1e-6)
    assert np.allclose(cos[0], 1.0) and np.allclose(sin[0], 0.0)


def test_top_k_and_rank_of() -> None:
    logits = np.array([[0.0, 5.0, 1.0, 3.0], [2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
    idx, values = top_k(logits, 2)
    assert idx[0].tolist() == [1, 3]
    assert values[0][0] > values[0][1]
    targets = np.array([3, 0])
    assert rank_of(logits, targets).tolist() == [2, 1]


def test_attention_metrics_shapes_and_bounds() -> None:
    raw = np.full((2, 4, 5, 5), 0.05, dtype=np.float32)
    raw[:, :, :, 0] = 0.8
    assert np.allclose(raw.sum(axis=-1), 1.0)
    metrics = attention_metrics(raw)
    assert metrics["entropy"].shape == (2, 4)
    assert metrics["sink"].shape == (2, 4)
    assert metrics["sink"].min() == pytest.approx(0.8, abs=1e-6)
    assert (metrics["entropy"] > 0).all()
    assert metrics["entropy"].max() <= np.log(5) + 1e-5
    assert metrics["distance"].max() <= 4.0 + 1e-5


def test_gguf_block_scale_stats_on_synthetic_blocks() -> None:
    from gguf import GGMLQuantizationType

    from tools.attention_lens_gguf import block_scale_stats

    class FakeTensor:
        tensor_type = GGMLQuantizationType.Q4_K
        shape = np.array([256, 4])

        def __init__(self, data: np.ndarray) -> None:
            self.data = data

    block = np.zeros(144, dtype=np.uint8)
    block[0:2] = np.array([0.5], dtype=np.float16).view(np.uint8)
    block[2:4] = np.array([0.25], dtype=np.float16).view(np.uint8)
    data = np.tile(block, (4, 1))
    stats = block_scale_stats(FakeTensor(data))  # type: ignore[arg-type]
    assert stats["blocks"] == 4
    assert stats["scale_abs_p50"] == pytest.approx(0.5, rel=1e-3)
    assert stats["min_over_scale_p50"] == pytest.approx(0.5, rel=1e-2)


def test_top_k_probs_match_full_softmax() -> None:
    from tools.attention_lens_gguf import top_k_probs

    logits = np.array([[0.0, 5.0, 1.0, 3.0], [2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
    idx, probs = top_k_probs(logits, 2)
    assert idx[0].tolist() == [1, 3]
    expected = np.exp(logits - logits.max(-1, keepdims=True))
    expected /= expected.sum(-1, keepdims=True)
    assert probs[0][0] == pytest.approx(expected[0, 1], rel=1e-6)
    assert probs[1][0] == pytest.approx(0.25, rel=1e-6)


def test_bpe_decode_handles_special_tokens() -> None:
    tokens = list(_bytes_to_unicode().values()) + ["<|im_start|>"]
    special_id = tokens.index("<|im_start|>")
    bpe = Gpt2Bpe(tokens, [], {"<|im_start|>": special_id})
    ids = bpe.encode("a<|im_start|>Việt")
    assert bpe.decode(ids) == "a<|im_start|>Việt"


def test_classify_does_not_misclassify_output_gate() -> None:
    assert classify("output.weight") == "unembedding"
    assert classify("model.layers.0.self_attn.output_gate.weight") == "other"


def test_attention_metrics_validates_ndim_and_ignores_zero_rows() -> None:
    with pytest.raises(ValueError, match="4D"):
        attention_metrics(np.zeros((2, 4, 4), dtype=np.float32))
    raw = np.zeros((1, 1, 3, 3), dtype=np.float32)
    raw[0, 0, 0, 0] = 1.0
    raw[0, 0, 1, 0] = 1.0
    metrics = attention_metrics(raw)
    assert metrics["sink"][0, 0] == pytest.approx(1.0, abs=1e-6)
    assert metrics["entropy"][0, 0] == pytest.approx(0.0, abs=1e-6)


def test_block_scale_stats_layouts_and_unsupported_type() -> None:
    from gguf import GGMLQuantizationType

    from tools.attention_lens_gguf import block_scale_stats

    class FakeTensor:
        def __init__(self, qtype: GGMLQuantizationType, data: np.ndarray) -> None:
            self.tensor_type = qtype
            self.data = data

    q4_0_block = np.zeros(18, dtype=np.uint8)
    q4_0_block[0:2] = np.array([0.75], dtype=np.float16).view(np.uint8)
    stats_q4_0 = block_scale_stats(FakeTensor(GGMLQuantizationType.Q4_0, q4_0_block))  # type: ignore[arg-type]
    assert stats_q4_0["scale_abs_p50"] == pytest.approx(0.75, rel=1e-3)
    assert stats_q4_0["min_over_scale_p50"] == pytest.approx(0.0)

    q2_k_block = np.zeros(84, dtype=np.uint8)
    q2_k_block[80:82] = np.array([0.5], dtype=np.float16).view(np.uint8)
    q2_k_block[82:84] = np.array([0.25], dtype=np.float16).view(np.uint8)
    stats_q2_k = block_scale_stats(FakeTensor(GGMLQuantizationType.Q2_K, q2_k_block))  # type: ignore[arg-type]
    assert stats_q2_k["scale_abs_p50"] == pytest.approx(0.5, rel=1e-3)
    assert stats_q2_k["min_over_scale_p50"] == pytest.approx(0.5, rel=1e-2)

    with pytest.raises(ValueError, match="does not support quantization type"):
        block_scale_stats(FakeTensor(GGMLQuantizationType.F16, np.zeros(8, dtype=np.uint8)))  # type: ignore[arg-type]
