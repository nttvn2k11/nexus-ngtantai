r"""Integration tests for the inference engine."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from inference.batching import GenerationRequest
from inference.engine.engine import InferenceEngine, clear_quantization_caches
from inference.kv_cache import KVQuantizedCache
from inference.quantization import Int4Linear, Int8WeightLinear
from model.config import (
    AttentionConfig,
    InferenceConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
)
from model.core.model import nexusForCausalLM


def _small_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=128,
        moe=MoEConfig(num_experts=4),
    )


def test_engine_generate_single_request() -> None:
    torch.manual_seed(0)
    engine = InferenceEngine(_small_config(), InferenceConfig(block_size=8), device="cpu")
    prompt = torch.randint(0, 64, (1, 5))
    output = engine.generate(prompt, max_new_tokens=4)
    assert output.shape == (1, 9)


def test_engine_generate_batched_requests() -> None:
    torch.manual_seed(0)
    engine = InferenceEngine(
        _small_config(),
        InferenceConfig(block_size=8, max_batch_size=4),
        device="cpu",
    )
    requests = [
        GenerationRequest(
            request_id=f"r{index}",
            prompt_ids=list(torch.randint(0, 64, (5,)).tolist()),
            max_new_tokens=4,
        )
        for index in range(3)
    ]
    results = engine.generate_batch(requests)
    assert len(results) == 3
    for result, request in zip(results, requests, strict=True):
        assert result.request_id == request.request_id
        assert len(result.generated_ids) == 4
        assert result.finish_reason == "length"


def test_engine_submit_drives_continuous_scheduler() -> None:
    r"""Queued requests complete without needing the old batch API."""

    torch.manual_seed(7)
    engine = InferenceEngine(
        _small_config(),
        InferenceConfig(block_size=8, max_batch_size=2),
        device="cpu",
    )
    requests = [
        GenerationRequest(
            request_id=f"queued-{index}",
            prompt_ids=list(torch.randint(0, 64, (4 + index,)).tolist()),
            max_new_tokens=2,
            temperature=0.0,
        )
        for index in range(2)
    ]
    try:
        futures = [engine.submit(request) for request in requests]
        results = [future.result(timeout=30) for future in futures]
    finally:
        engine.stop_scheduler()
    assert [result.request_id for result in results] == [request.request_id for request in requests]
    assert all(len(result.generated_ids) == 2 for result in results)


def test_engine_supports_quantized_kv_cache() -> None:
    torch.manual_seed(9)
    engine = InferenceEngine(
        _small_config(),
        InferenceConfig(block_size=8, kv_cache_quantization="fp4"),
        device="cpu",
    )
    prompt = torch.randint(0, 64, (1, 5))
    output = engine.generate(prompt, max_new_tokens=2, temperature=0.0)
    assert output.shape == (1, 7)
    assert isinstance(engine.cache, KVQuantizedCache)
    assert engine.cache.quantization == "fp4"
    assert engine.cache_stats()["quantization"] == "fp4"


def test_engine_supports_fp2_kv_cache() -> None:
    r"""fp2 serves a whole generation step, not just one quantize/dequantize call."""

    torch.manual_seed(9)
    engine = InferenceEngine(
        _small_config(),
        InferenceConfig(block_size=8, kv_cache_quantization="fp2"),
        device="cpu",
    )
    prompt = torch.randint(0, 64, (1, 5))
    output = engine.generate(prompt, max_new_tokens=2, temperature=0.0)
    assert output.shape == (1, 7)
    assert isinstance(engine.cache, KVQuantizedCache)
    assert engine.cache.quantization == "fp2"
    assert engine.cache_stats()["quantization"] == "fp2"


def _engine_pair(
    *,
    config: ModelConfig | None = None,
    paged: InferenceConfig | None = None,
) -> tuple[InferenceEngine, InferenceEngine]:
    r"""Two engines share one model, one of them decoding from paged pages."""
    torch.manual_seed(21)
    model = nexusForCausalLM(config or _small_config())
    dense = InferenceEngine(
        _small_config() if config is None else config,
        paged or InferenceConfig(block_size=4, default_dtype="float32"),
        model=model,
        device="cpu",
    )
    paged_engine = InferenceEngine(
        _small_config() if config is None else config,
        paged or InferenceConfig(block_size=4, default_dtype="float32"),
        model=model,
        device="cpu",
        paged_attention=True,
    )
    return dense, paged_engine


def _requests(prompt_lengths: list[int]) -> list[GenerationRequest]:
    return [
        GenerationRequest(
            request_id=f"paged-{index}",
            prompt_ids=list(torch.randint(0, 64, (length,)).tolist()),
            max_new_tokens=6,
            temperature=0.0,
        )
        for index, length in enumerate(prompt_lengths)
    ]


def test_engine_paged_decode_matches_dense_generation() -> None:
    r"""Paged decode yields the same tokens as the dense path, including uneven batches."""
    dense, paged = _engine_pair()
    requests = _requests([5, 9, 7])
    dense_results = dense.generate_batch(requests)
    paged_results = paged.generate_batch(requests)
    assert [result.generated_ids for result in paged_results] == [
        result.generated_ids for result in dense_results
    ]
    assert paged.cache_stats()["paged_attention"] == "decode"
    assert dense.cache_stats()["paged_attention"] == "dense"


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for the paged CUDA path"
)
def test_engine_paged_decode_matches_dense_on_cuda() -> None:
    r"""The paged path must match the dense path on CUDA when a GPU is available."""
    torch.manual_seed(21)
    config = _small_config()
    model = nexusForCausalLM(config)
    dense = InferenceEngine(
        config,
        InferenceConfig(block_size=4, default_dtype="float32"),
        model=model,
        device="cuda",
    )
    paged = InferenceEngine(
        config,
        InferenceConfig(block_size=4, default_dtype="float32"),
        model=model,
        device="cuda",
        paged_attention=True,
    )
    requests = _requests([5, 9, 7])
    dense_results = dense.generate_batch(requests)
    paged_results = paged.generate_batch(requests)
    assert [result.generated_ids for result in dense_results] == [
        result.generated_ids for result in paged_results
    ]


def test_engine_paged_decode_never_materializes_dense_history() -> None:
    r"""The decode step must not materialize a dense history when paged attention is on."""
    _, paged = _engine_pair()

    def fail(*args, **kwargs):  # pragma: no cover
        raise AssertionError("paged decode must not materialize a dense KV history")

    paged._materialize_past = fail  # type: ignore[method-assign]
    results = paged.generate_batch(_requests([6, 6]))
    assert [len(result.generated_ids) for result in results] == [6, 6]
    assert paged.cache_stats()["used_blocks"] > 0


def test_engine_paged_decode_matches_dense_with_sliding_window(monkeypatch) -> None:
    r"""With a history trimmed by a window, decode is identical on both paths."""
    config = replace(
        _small_config(),
        attention=AttentionConfig(use_sliding_window=True, sliding_window=8),
    )
    dense, paged = _engine_pair(config=config)
    evicted: list[int] = []
    original = type(paged.cache).evict_sliding_window

    def counting_evict(self, sequence_id, window=None):
        evicted.append(sequence_id)
        return original(self, sequence_id, window)

    monkeypatch.setattr(type(paged.cache), "evict_sliding_window", counting_evict)
    requests = _requests([12, 16])
    dense_results = dense.generate_batch(requests)
    paged_results = paged.generate_batch(requests)
    assert [result.generated_ids for result in paged_results] == [
        result.generated_ids for result in dense_results
    ]
    assert evicted


@pytest.mark.parametrize("quantization", ["int8", "fp8", "fp4"])
def test_engine_paged_decode_matches_dense_with_quantized_cache(quantization: str) -> None:
    r"""Paged decode also serves quantized pages, reading them one at a time."""
    dense, paged = _engine_pair(
        paged=InferenceConfig(
            block_size=4, default_dtype="float32", kv_cache_quantization=quantization
        )
    )
    requests = _requests([5, 8])
    dense_results = dense.generate_batch(requests)
    paged_results = paged.generate_batch(requests)
    assert [result.generated_ids for result in paged_results] == [
        result.generated_ids for result in dense_results
    ]


def test_engine_rejects_paged_attention_when_unsupported() -> None:
    r"""Unsupported attention variants are rejected instead of silently falling back to dense."""
    latent = replace(
        _small_config(),
        shared_kv_heads=1,
        attention=replace(
            _small_config().attention,
            latent_kv_enable=True,
            kv_lora_rank=8,
            decoupled_head_dim=4,
        ),
    )
    with pytest.raises(NotImplementedError):
        InferenceEngine(latent, InferenceConfig(block_size=4), device="cpu", paged_attention=True)
    linear = replace(
        _small_config(),
        attention=AttentionConfig(attention_type="linear"),
        recency=RecencyConfig(mode="none"),
    )
    with pytest.raises(NotImplementedError):
        InferenceEngine(linear, InferenceConfig(block_size=4), device="cpu", paged_attention=True)
    sparse = replace(
        _small_config(),
        attention=AttentionConfig(sparse_enable=True),
        recency=RecencyConfig(mode="none"),
    )
    sparse_engine = InferenceEngine(
        sparse, InferenceConfig(block_size=4), device="cpu", paged_attention=True
    )
    assert sparse_engine.cache_stats()["paged_attention"] == "decode"
    assert (
        InferenceEngine(latent, InferenceConfig(block_size=4), device="cpu").cache_stats()[
            "paged_attention"
        ]
        == "dense"
    )
    assert (
        InferenceEngine(sparse, InferenceConfig(block_size=4), device="cpu").cache_stats()[
            "paged_attention"
        ]
        == "dense"
    )


def test_engine_skips_prefix_reuse_after_sliding_eviction() -> None:
    r"""A window-trimmed history must not be stored as a position-aligned prefix."""
    config = replace(
        _small_config(),
        attention=AttentionConfig(use_sliding_window=True, sliding_window=4),
    )
    engine = InferenceEngine(
        config,
        InferenceConfig(block_size=2, default_dtype="float32"),
        device="cpu",
    )
    engine.generate_batch(_requests([16]))
    assert engine.cache_stats()["prefix_entries"] == 0
    assert engine.cache_stats()["paged_attention"] == "dense"


def test_int8_on_cuda_warns_instead_of_silently_falling_back_to_cpu() -> None:
    r"""
    The INT8 path has no CUDA kernel, so it moves the model to the host.

    Nothing reported that before: the engine advertised a CUDA device in its cache
    stats while serving a CPU model, which let a benchmark compare a CPU run with a
    GPU run under the same name.

    """
    from unittest.mock import patch

    real_to = torch.nn.Module.to

    def to_without_cuda(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if args and str(args[0]).startswith("cuda"):
            return self
        return real_to(self, *args, **kwargs)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.device_count", return_value=1),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.is_bf16_supported", return_value=True),
        patch.object(torch.nn.Module, "to", to_without_cuda),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            engine = InferenceEngine(
                _small_config(),
                InferenceConfig(quantization="int8"),
                device="cuda",
            )
    assert any(
        "no CUDA kernel" in str(record.message) and record.category is RuntimeWarning
        for record in caught
    ), [str(record.message) for record in caught]
    assert engine.device.type == "cpu"


def test_quantized_layers_release_their_cached_dequantized_weight() -> None:
    r"""
    The dequantization cache keeps a full copy of every layer it has served.

    Keys track the storage address and the transformation version of the packed
    buffers, so loading new weights invalidates it automatically; an explicit
    purge still exists for a process that wants memory back early -- before a
    training job, or a checkpoint save that should not carry a duplicate.

    """

    torch.manual_seed(0)
    source = torch.nn.Linear(16, 8)
    int8_layer = Int8WeightLinear(source)
    int4_layer = Int4Linear(source)
    hidden = torch.randn(3, 16)

    expected = int8_layer(hidden).detach()
    int4_layer(hidden)
    assert int8_layer._dequant_cache is not None
    assert int4_layer._dequant_cache is not None

    container = torch.nn.ModuleList([int8_layer, int4_layer])
    assert clear_quantization_caches(container) == 2
    assert int8_layer._dequant_cache is None
    assert int8_layer._dequant_cache_key is None
    assert int4_layer._dequant_cache is None
    assert int4_layer._dequant_cache_key is None

    rebuilt = int8_layer(hidden).detach()
    assert int8_layer._dequant_cache is not None
    assert torch.allclose(rebuilt, expected, atol=1e-6)


def test_a_buffer_write_invalidates_the_cached_dequantized_weight() -> None:
    r"""
    A stale dequantized weight would keep serving the previous checkpoint forever.

    The packed codes and their scales are buffers, so ``load_state_dict`` (or an
    in-place write) changes the weights without touching the cache. Keys carry
    each buffer's ``data_ptr`` and ``_version``, so every such write rebuilds the
    float weights on the next forward pass instead of reusing the stale copy.

    """

    torch.manual_seed(0)
    source = torch.nn.Linear(16, 8, bias=False)
    layer = Int8WeightLinear(source)
    hidden = torch.randn(3, 16)

    layer(hidden)
    assert layer._dequant_cache is not None
    cached = layer._dequant_cache

    replacement = Int8WeightLinear(torch.nn.Linear(16, 8, bias=False))
    layer.load_state_dict(replacement.state_dict())

    rebuilt = layer(hidden)
    assert layer._dequant_cache is not cached
    assert torch.allclose(rebuilt, replacement(hidden).detach(), atol=1e-6)

    with torch.no_grad():
        layer.scales.mul_(2.0)
    after_write = layer(hidden)
    assert torch.allclose(after_write, rebuilt * 2.0, atol=1e-6)


def test_dequant_cache_disabled_matches_cached_output() -> None:
    r"""
    Disabling the dequantization cache preserves the arithmetic; it just drops the global copy.

    A RAM-starved laptop needs the correct output from the cached path while
    keeping only the packed version in RAM; the two paths must match bit-for-bit.

    """

    torch.manual_seed(0)
    source = torch.nn.Linear(16, 8)
    cached_int8 = Int8WeightLinear(source)
    cached_int4 = Int4Linear(source)
    lazy_int8 = Int8WeightLinear(source)
    lazy_int4 = Int4Linear(source)
    lazy_int8.dequant_cache_enabled = False
    lazy_int4.dequant_cache_enabled = False
    hidden = torch.randn(3, 16)

    expected_int8 = cached_int8(hidden)
    expected_int4 = cached_int4(hidden)
    assert torch.allclose(lazy_int8(hidden), expected_int8, atol=1e-6)
    assert torch.allclose(lazy_int4(hidden), expected_int4, atol=1e-6)
    assert lazy_int8._dequant_cache is None
    assert lazy_int4._dequant_cache is None
    assert cached_int8._dequant_cache is not None
    assert cached_int4._dequant_cache is not None


def test_engine_disables_dequant_cache_when_configured() -> None:
    engine = InferenceEngine(
        _small_config(),
        InferenceConfig(block_size=8, quantization="int8", dequant_cache=False),
        device="cpu",
    )
    quantized = [
        module
        for module in engine.model.modules()
        if isinstance(module, (Int8WeightLinear, Int4Linear))
    ]
    assert quantized
    assert all(module.dequant_cache_enabled is False for module in quantized)
    prompt = torch.randint(0, 64, (1, 3))
    engine.generate(prompt, max_new_tokens=1)
    assert all(module._dequant_cache is None for module in quantized)


def test_engine_keeps_dequant_cache_by_default() -> None:
    engine = InferenceEngine(
        _small_config(),
        InferenceConfig(block_size=8, quantization="int8"),
        device="cpu",
    )
    quantized = [
        module
        for module in engine.model.modules()
        if isinstance(module, (Int8WeightLinear, Int4Linear))
    ]
    assert quantized
    assert all(module.dequant_cache_enabled is True for module in quantized)


def test_engine_applies_cpu_threads_on_cpu_device() -> None:
    previous = torch.get_num_threads()
    try:
        InferenceEngine(
            _small_config(),
            InferenceConfig(block_size=8, cpu_threads=1),
            device="cpu",
        )
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(previous)


def test_engine_meta_loads_safetensors_checkpoint(tmp_path: Path) -> None:
    r"""
    Loading safetensors via the meta device: parameters are real tensors on CPU.

    A full checkpoint does not build a temporary fp32 copy, so peak RAM during
    loading is close to the file size; the post-load state must match the
    ``from_checkpoint`` path bit-for-bit.

    """

    from test_checkpoint import _nexus_tiny_config, _write_nexus_safetensors

    config = _nexus_tiny_config()
    checkpoint = tmp_path / "model.safetensors"
    _write_nexus_safetensors(checkpoint, config)

    engine = InferenceEngine(
        config,
        InferenceConfig(block_size=8),
        checkpoint=str(checkpoint),
        device="cpu",
    )
    assert engine._meta_load is True
    parameters = list(engine.model.parameters())
    assert parameters
    assert all(parameter.device.type == "cpu" for parameter in parameters)

    reference = nexusForCausalLM.from_checkpoint(checkpoint, config=config, dtype="bfloat16")
    engine_state = engine.model.state_dict()
    for key, value in reference.state_dict().items():
        assert torch.equal(engine_state[key], value)

    prompt = torch.randint(0, 16, (1, 3))
    output = engine.generate(prompt, max_new_tokens=2)
    assert output.shape == (1, 5)


def test_engine_stats_expose_stage_timings() -> None:
    engine = InferenceEngine(_small_config(), InferenceConfig(block_size=8), device="cpu")
    engine.generate(torch.randint(0, 64, (1, 5)), max_new_tokens=4)
    stats = engine.cache_stats()
    assert stats["prefill_seconds"] >= 0.0
    assert stats["decode_seconds"] >= 0.0


def test_prefill_groups_splits_by_length_ratio() -> None:
    from types import SimpleNamespace

    from inference.engine.engine_decode import _prefill_groups

    def state(length: int) -> SimpleNamespace:
        return SimpleNamespace(request=SimpleNamespace(prompt_ids=list(range(length))))

    states = [state(length) for length in (7, 11, 40, 100)]
    assert [sorted(group) for group in _prefill_groups(states, 2.0)] == [[0, 1], [2], [3]]
    assert _prefill_groups(states, 0.0) == [[0, 1, 2, 3]]
    assert len(_prefill_groups(states, 1.0)) == 4


def test_mixed_length_batched_matches_unbucketed() -> None:
    torch.manual_seed(21)
    config = replace(_small_config(), max_context_length=256)
    model = nexusForCausalLM(config)
    common = InferenceConfig(block_size=4, default_dtype="float32", max_batch_size=8)
    batched = InferenceEngine(
        config,
        replace(common, prefill_length_ratio=2.0),
        model=model,
        device="cpu",
    )
    plain = InferenceEngine(
        config,
        replace(common, prefill_length_ratio=0.0),
        model=model,
        device="cpu",
    )
    requests = [
        GenerationRequest(
            request_id="long",
            prompt_ids=list(range(60)),
            max_new_tokens=8,
            temperature=0.0,
        ),
        GenerationRequest(
            request_id="short_a",
            prompt_ids=list(range(7)),
            max_new_tokens=8,
            temperature=0.0,
        ),
        GenerationRequest(
            request_id="short_b",
            prompt_ids=list(range(11)),
            max_new_tokens=8,
            temperature=0.0,
        ),
        GenerationRequest(
            request_id="mid",
            prompt_ids=list(range(40)),
            max_new_tokens=8,
            temperature=0.0,
        ),
    ]
    assert [result.generated_ids for result in batched.generate_batch(requests)] == [
        result.generated_ids for result in plain.generate_batch(requests)
    ]
