r"""
Tests the uncovered paths in ``inference/`` (engine, server, batching, speculative).

Everything here targets a line that no test has reached, and each test asserts an outcome that
could fail: a check must reject, a billing decision must be honest, and a failing path must
surface instead of hanging. No test calls a function just to satisfy coverage -- each one states
clearly what would break if the branch went the other way.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from concurrent.futures import Future as ConcurrentFuture
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient
from torch import nn

import inference.server.server as server_module
import inference.server.server_support as server_support
from inference.batching import (
    DynamicBatcher,
    GenerationRequest,
    GenerationResult,
    RequestState,
    pad_token_batch,
)
from inference.engine.engine import InferenceEngine, resolve_torch_dtype
from inference.engine.engine_support import _mla_tail
from inference.kv_cache import KVQuantizedCache
from inference.quantization import Int4Linear, Int8WeightLinear
from inference.server.server import CompletionRequest, create_app, run_reasoning_flow
from inference.server.server_support import _BodySizeLimitMiddleware, _offset_stream_callback
from inference.speculative import SpeculativeConfig, SpeculativeDecoder, SpeculativeResult
from model.config import InferenceConfig, ModelConfig, MoEConfig, nexusConfig
from model.core.model import nexusForCausalLM
from model.reasoning import ReasoningConfig


def _small_config(**overrides: Any) -> ModelConfig:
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
        **overrides,
    )


def _latent_config() -> ModelConfig:
    r"""A model whose cache entry is a compressed KV pair (MLA), not a pair of pages."""

    base = _small_config()
    return replace(
        base,
        shared_kv_heads=1,
        attention=replace(
            base.attention, latent_kv_enable=True, kv_lora_rank=8, decoupled_head_dim=4
        ),
    )


def _inference(**overrides: Any) -> InferenceConfig:
    values: dict[str, Any] = {
        "block_size": 4,
        "default_dtype": "float32",
        "max_new_tokens": 4,
    }
    values.update(overrides)
    return InferenceConfig(**values)


def _engine(
    model_config: ModelConfig | None = None,
    inference_config: InferenceConfig | None = None,
    **kwargs: Any,
) -> InferenceEngine:
    torch.manual_seed(0)
    kwargs.setdefault("device", "cpu")
    return InferenceEngine(
        model_config or _small_config(),
        inference_config or _inference(),
        **kwargs,
    )


def _request(request_id: str, length: int = 4, **overrides: Any) -> GenerationRequest:
    values: dict[str, Any] = {
        "prompt_ids": [(index + 1) % 64 for index in range(length)],
        "max_new_tokens": 2,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    values.update(overrides)
    return GenerationRequest(request_id=request_id, **values)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"request_id": ""}, "request_id must be a non-empty string"),
        ({"request_id": 7}, "request_id must be a non-empty string"),
        ({"prompt_ids": "1 2 3"}, "prompt_ids must be a sequence of token ids"),
        ({"prompt_ids": 12}, "prompt_ids must be a sequence of token ids"),
        ({"prompt_ids": []}, "prompt_ids must not be empty"),
        ({"prompt_ids": [1, -2]}, "prompt_ids must contain non-negative integers"),
        ({"prompt_ids": [1, True]}, "prompt_ids must contain non-negative integers"),
        ({"prompt_ids": [1, 2.0]}, "prompt_ids must contain non-negative integers"),
        ({"max_new_tokens": 1.5}, "max_new_tokens must be an integer"),
        ({"max_new_tokens": True}, "max_new_tokens must be an integer"),
        ({"max_new_tokens": -1}, "max_new_tokens must be non-negative"),
        ({"temperature": -0.1}, "temperature must be finite and non-negative"),
        ({"temperature": float("inf")}, "temperature must be finite and non-negative"),
        ({"top_p": 0.0}, "top_p must be finite and in (0, 1]"),
        ({"top_p": 1.5}, "top_p must be finite and in (0, 1]"),
        ({"top_p": float("nan")}, "top_p must be finite and in (0, 1]"),
        ({"stop_token_ids": (-1,)}, "stop_token_ids must contain non-negative integers"),
        ({"stop_token_ids": (1, True)}, "stop_token_ids must contain non-negative integers"),
        ({"stream": 1}, "stream must be a boolean"),
        ({"stream_callback": "not callable"}, "stream_callback must be callable when provided"),
    ],
)
def test_generation_request_rejects_every_invalid_field(overrides: dict[str, Any], message: str):
    r"""
    A malformed request must be rejected at construction time, not on the first forward pass.

    Each field is a trust boundary: the HTTP layer builds ``GenerationRequest`` from
    untrusted input, and a value that slips through here silently becomes a wrong
    answer (a negative token id, a boolean counted as an int) or crashes deep in
    the scheduler, where the caller cannot see which request was broken.

    """

    values: dict[str, Any] = {"request_id": "r", "prompt_ids": [1, 2, 3]}
    values.update(overrides)
    with pytest.raises(ValueError, match=re.escape(message)):
        GenerationRequest(**values)


def test_prompt_tokens_counts_the_prompt_not_the_budget():
    r"""``prompt_tokens`` is the billing input at receipt time, so it must be the prompt."""

    request = GenerationRequest("r", [4, 5, 6], max_new_tokens=17)
    assert request.prompt_tokens == 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_batch_size": 0}, "max_batch_size must be positive"),
        ({"max_total_tokens": 0}, "max_total_tokens must be positive when provided"),
    ],
)
def test_dynamic_batcher_rejects_a_non_positive_budget(kwargs: dict[str, Any], message: str):
    r"""A non-positive budget would silently admit nothing and stall every request."""

    with pytest.raises(ValueError, match=re.escape(message)):
        DynamicBatcher(**kwargs)


def test_extend_queues_every_request_and_returns_their_states():
    r"""``extend`` must queue exactly what ``add`` would queue, and report the states that were
    queued."""

    batcher = DynamicBatcher()
    requests = [_request(f"r{index}") for index in range(3)]
    states = batcher.extend(requests)
    assert [state.request.request_id for state in states] == ["r0", "r1", "r2"]
    assert batcher.pending == 3
    assert [state.request for state in batcher.admit([])] == requests


def test_admit_rotates_past_a_request_that_does_not_fit_the_token_budget():
    r"""
    An oversized prompt must not block the short requests queued behind it.

    A strict FIFO ``break`` at the first over-budget candidate would stall the
    whole queue on a single long context, so a queue that can block rotates once.
    The over-budget request stays in the queue, preserving its original relative order.

    """

    batcher = DynamicBatcher(max_batch_size=4, max_total_tokens=6)
    long_request = _request("long", length=8)
    short_request = _request("short", length=2)
    batcher.add(long_request)
    batcher.add(short_request)
    admitted = batcher.admit([])
    assert [state.request.request_id for state in admitted] == ["short"]
    assert batcher.pending == 1
    remaining = batcher.pop()
    assert remaining is not None
    assert remaining.request.request_id == "long", "the rotated request kept its place"
    assert batcher.pop() is None


def test_pop_returns_none_rather_than_blocking_on_an_empty_queue():
    r"""Shutdown drains the queue with ``pop``; a single blocking read would hang it."""

    batcher = DynamicBatcher()
    assert batcher.pop() is None
    state = batcher.add(_request("r"))
    assert batcher.pop() is state
    assert batcher.pop() is None


def test_wait_for_work_reports_work_that_is_already_queued():
    r"""
    The scheduler relies on the boolean value and on the wait actually blocking.

    A non-blocking probe returning the same answer turns the scheduler loop into
    a spin: it burns a core on a queue that is simply empty at that moment.

    """

    batcher = DynamicBatcher()
    started = time.perf_counter()
    assert batcher.wait_for_work(0.05) is False
    assert time.perf_counter() - started >= 0.04, "wait_for_work did not block"
    batcher.add(_request("r"))
    assert batcher.wait_for_work(0) is True
    batcher.pop()
    assert batcher.wait_for_work(0) is False


def test_clear_empties_the_queue():
    r"""A cleared queue must report that there is no work left, or the scheduler spins on a
    phantom."""

    batcher = DynamicBatcher()
    batcher.extend([_request("r0"), _request("r1")])
    batcher.clear()
    assert batcher.pending == 0
    assert batcher.admit([]) == []


def test_pad_token_batch_left_aligns_and_reports_every_row_length():
    r"""
    Padding goes on the right, and a shorter row keeps its real tokens in place.

    Left padding would feed pad tokens to the model as context and silently shift
    every position, so both the layout and the reported lengths are part of the
    contract that the attention mask is built from.

    """

    tensor, lengths = pad_token_batch([[1, 2, 3], [], [4]], pad_token_id=9)
    assert lengths == [3, 0, 1]
    assert tensor.dtype is torch.long
    assert tensor.tolist() == [[1, 2, 3], [9, 9, 9], [4, 9, 9]]


def test_pad_token_batch_of_nothing_is_an_empty_grid():
    r"""The empty case must not call ``max()`` on nothing."""

    tensor, lengths = pad_token_batch([], pad_token_id=0)
    assert lengths == []
    assert tensor.shape == (0, 0)
    assert tensor.dtype is torch.long


class _ConstantDraft(nn.Module):
    r"""A stub draft/target that appends an already-scripted continuation and never samples."""

    def __init__(self, continuation: list[int], vocab: int = 8) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", torch.zeros(6, vocab))
        self.continuation = continuation

    def forward(
        self, input_ids: torch.Tensor, *, logits_to_keep: int = 0, **_: object
    ) -> SimpleNamespace:
        logits = self.fixed_logits.unsqueeze(0)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        tail = self.continuation[:max_new_tokens]
        if not tail:
            return input_ids
        return torch.cat((input_ids, torch.tensor([tail], dtype=input_ids.dtype)), dim=1)


class _ForeignDeviceDraft:
    r"""A draft whose parameters live on a device other than the prompt's device."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.moved_to: list[torch.device] = []

    def parameters(self):  # type: ignore[no-untyped-def]
        return iter([SimpleNamespace(device=self.device)])

    def to(self, device: torch.device) -> _ForeignDeviceDraft:
        self.moved_to.append(device)
        self.device = device
        return self

    def eval(self) -> _ForeignDeviceDraft:
        return self

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        return torch.cat(
            (
                input_ids,
                torch.zeros((1, max_new_tokens), dtype=input_ids.dtype, device=input_ids.device),
            ),
            dim=1,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_steps": 0}, "num_steps must be positive"),
        ({"max_candidates": -1}, "max_candidates must be positive"),
    ],
)
def test_speculative_config_rejects_a_non_positive_budget(kwargs: dict[str, Any], message: str):
    r"""A step count of zero builds a decoder that proposes nothing and never terminates."""

    with pytest.raises(ValueError, match=re.escape(message)):
        SpeculativeConfig(**kwargs)


def test_propose_moves_a_draft_that_sits_on_another_device():
    r"""
    The draft must be moved to the prompt's device before it generates.

    Otherwise the concatenation inside ``propose`` mixes devices and throws a
    device-mismatch error on the very first speculative step, for callers that
    parked the draft somewhere else.

    """

    draft = _ForeignDeviceDraft(torch.device("meta"))
    decoder = SpeculativeDecoder(draft, SpeculativeConfig(num_steps=3))  # type: ignore[arg-type]
    prompt = torch.zeros(1, 4, dtype=torch.long)
    proposed = decoder.propose(prompt)
    assert draft.moved_to == [torch.device("cpu")]
    assert proposed.shape == (1, 7)


@pytest.mark.parametrize(
    ("input_ids", "message"),
    [
        (torch.zeros(4, dtype=torch.long), "input_ids must have shape [batch, sequence]"),
        (torch.zeros(2, 4, dtype=torch.long), "accepts batch size 1"),
    ],
)
def test_decode_step_rejects_shapes_it_cannot_verify(input_ids: torch.Tensor, message: str):
    r"""Verification indexes row by row; a wrong shape is a silent misread."""

    decoder = SpeculativeDecoder(_ConstantDraft([1, 2, 3, 4]), SpeculativeConfig(num_steps=4))
    with pytest.raises(ValueError, match=re.escape(message)):
        decoder.decode_step(_ConstantDraft([]), input_ids)


@pytest.mark.parametrize(
    ("kwargs", "prompt_length", "message"),
    [
        ({"max_new_tokens": 0}, 4, ""),
    ],
)
def test_zero_new_tokens_is_legal(kwargs: dict[str, Any], prompt_length: int, message: str) -> None:
    decoder = SpeculativeDecoder(_ConstantDraft([1, 2, 3, 4]), SpeculativeConfig(num_steps=4))
    prompt = torch.zeros(1, prompt_length, dtype=torch.long)
    assert decoder.generate(_ConstantDraft([]), prompt, max_new_tokens=0).tolist() == [[0, 0, 0, 0]]


@pytest.mark.parametrize(
    ("prompt", "kwargs", "message"),
    [
        (torch.zeros(4, dtype=torch.long), {}, "input_ids must have shape [1, sequence]"),
        (torch.zeros(2, 4, dtype=torch.long), {}, "input_ids must have shape [1, sequence]"),
        (
            torch.zeros(1, 4, dtype=torch.long),
            {"max_new_tokens": "3"},
            "max_new_tokens must be an integer",
        ),
        (
            torch.zeros(1, 4, dtype=torch.long),
            {"max_new_tokens": True},
            "max_new_tokens must be an integer",
        ),
        (
            torch.zeros(1, 4, dtype=torch.long),
            {"max_new_tokens": -2},
            "max_new_tokens must be non-negative",
        ),
        (
            torch.zeros(1, 4, dtype=torch.long),
            {"max_length": "8"},
            "max_length must be an integer when provided",
        ),
        (
            torch.zeros(1, 9, dtype=torch.long),
            {"max_length": 8},
            "input_ids exceed max_length",
        ),
        (
            torch.zeros(1, 4, dtype=torch.long),
            {"stop_token_ids": (-1,)},
            "stop_token_ids must contain non-negative integers",
        ),
    ],
)
def test_generate_rejects_an_illegal_budget_or_shape(
    prompt: torch.Tensor, kwargs: dict[str, Any], message: str
) -> None:
    r"""
    Every budget is checked before the first model call, otherwise one bad decode loops forever.

    ``max_length`` is especially the only guard keeping a generation inside the
    context that is being served; a non-integer or too-small value that slips
    through will run until the caller's process dies.

    """

    decoder = SpeculativeDecoder(_ConstantDraft([1, 2, 3, 4]), SpeculativeConfig(num_steps=4))
    call = {"kwargs": {"max_new_tokens": 4, **kwargs}}
    with pytest.raises(ValueError, match=re.escape(message)):
        decoder.generate(_ConstantDraft([]), prompt, **call["kwargs"])


def test_generate_stops_when_a_step_accepts_nothing():
    r"""
    A step that proposes nothing must end generation rather than loop on that same step.

    The loop is driven by accepted tokens: with an empty step there is nothing
    to append and nothing to stop on, so continuing would spin forever on the
    same context.

    """

    decoder = SpeculativeDecoder(_ConstantDraft([1, 2, 3, 4]), SpeculativeConfig(num_steps=4))
    steps = [
        SpeculativeResult([7], [], 0.0, "greedy"),
        SpeculativeResult([], [], 0.0, "greedy"),
    ]
    calls: list[int] = []

    def empty_step(target: nn.Module, input_ids: torch.Tensor) -> SpeculativeResult:
        calls.append(int(input_ids.size(1)))
        return steps[min(len(calls) - 1, len(steps) - 1)]

    decoder.decode_step = empty_step  # type: ignore[method-assign]
    output = decoder.generate(
        _ConstantDraft([]), torch.zeros(1, 3, dtype=torch.long), max_new_tokens=5
    )
    assert output.tolist() == [[0, 0, 0, 7]]
    assert calls == [3, 4], "an empty step must not be retried forever"


def test_generate_reports_streamed_positions_relative_to_the_prompt():
    r"""
    Stream positions are indices within the generated span, starting at one.

    A client builds its record from positions with no other way to know which
    token belongs where, and an absolute position (or one that skips accepted
    candidates) would misplace the entire response.

    """

    decoder = SpeculativeDecoder(_ConstantDraft([1, 2, 3, 4]), SpeculativeConfig(num_steps=4))
    steps = [
        SpeculativeResult([7, 8], [], 0.0, "greedy"),
        SpeculativeResult([9], [], 0.0, "greedy"),
    ]
    iterator = iter(steps)
    decoder.decode_step = lambda target, input_ids: next(iterator)  # type: ignore[method-assign]
    events: list[tuple[int, int]] = []
    output = decoder.generate(
        _ConstantDraft([]),
        torch.zeros(1, 3, dtype=torch.long),
        max_new_tokens=3,
        stream_callback=lambda token, position: events.append((token, position)),
    )
    assert events == [(7, 1), (8, 2), (9, 3)]
    assert output.tolist() == [[0, 0, 0, 7, 8, 9]]


def test_generate_stops_at_a_stop_token_and_keeps_it_in_the_output():
    r"""
    The stop token is part of the generated ids, and nothing after it is generated.

    The caller bills and decodes the generated ids exactly as received, so
    dropping the stop token changes the text it returns, while continuing
    generation past it spends tokens the caller explicitly refused to pay for.

    """

    decoder = SpeculativeDecoder(_ConstantDraft([1, 2, 3, 4]), SpeculativeConfig(num_steps=4))
    calls: list[int] = []

    def one_step(target: nn.Module, input_ids: torch.Tensor) -> SpeculativeResult:
        calls.append(int(input_ids.size(1)))
        return SpeculativeResult([7, 8, 9], [], 0.0, "greedy")

    decoder.decode_step = one_step  # type: ignore[method-assign]
    output = decoder.generate(
        _ConstantDraft([]),
        torch.zeros(1, 3, dtype=torch.long),
        max_new_tokens=8,
        stop_token_ids=(8,),
    )
    assert output.tolist() == [[0, 0, 0, 7, 8]]
    assert calls == [3], "generation continued past the stop token"


def test_mla_tail_slices_the_sequence_axis_of_both_halves():
    r"""
    The latent concatenation helper must drop the past from *both* tensors.

    Prefill keeps the whole history in the payload and only writes the new tail
    into the cache. Cutting one half without cutting the other would store a
    key/value pair that is not the pair the model produced, and that pair would
    decode into fluent nonsense.

    """

    keys = torch.arange(1 * 2 * 5 * 3, dtype=torch.float32).reshape(1, 2, 5, 3)
    values = keys + 100.0
    tail_key, tail_value = _mla_tail((keys, values), 2)
    assert tail_key.shape == (1, 2, 3, 3)
    assert torch.equal(tail_key, keys[:, :, 2:, :])
    assert torch.equal(tail_value, values[:, :, 2:, :])


@pytest.mark.parametrize(
    ("name", "device", "bf16_supported", "expected"),
    [
        ("bf16", "cpu", False, torch.bfloat16),
        ("bfloat16", "cpu", False, torch.bfloat16),
        ("fp16", "cpu", False, torch.float16),
        ("float16", "cpu", False, torch.float16),
        ("int8", "cpu", False, torch.float32),
        ("bf16", "cuda", False, torch.float16),
        ("bf16", "cuda", True, torch.bfloat16),
    ],
)
def test_resolve_torch_dtype_maps_names_and_guards_cuda_bf16(
    name: str, device: str, bf16_supported: bool, expected: torch.dtype
) -> None:
    r"""
    A dtype name must resolve, and a CUDA build without bf16 must not accept it.

    Returning bf16 for a GPU that cannot run it would fail on the first forward
    pass with a kernel error, long after the engine has reported its config.

    """

    original = torch.cuda.is_bf16_supported
    torch.cuda.is_bf16_supported = lambda: bf16_supported  # type: ignore[assignment]
    try:
        assert resolve_torch_dtype(name, device) is expected
    finally:
        torch.cuda.is_bf16_supported = original  # type: ignore[assignment]


def test_resolve_torch_dtype_rejects_an_unknown_name() -> None:
    r"""An unknown dtype must fail loudly instead of silently serving fp32."""

    with pytest.raises(ValueError, match="unsupported dtype: fp8"):
        resolve_torch_dtype("fp8", "cpu")


def test_int4_linear_packs_an_odd_width_without_changing_the_output_width() -> None:
    r"""
    An odd ``in_features`` is padded to a nibble pair and then trimmed.

    The padded column never touches the output: a weight that keeps it would
    silently shift every column of the projection and change what the layer
    computes for the same input.

    """

    linear = Int4Linear(nn.Linear(3, 2, bias=True))
    weight = linear._weight_for(torch.zeros(1, 3))
    assert weight.shape == (2, 3)
    hidden = torch.tensor([[0.5, -0.25, 1.0]])
    assert torch.allclose(linear(hidden), nn.functional.linear(hidden, weight, linear.bias))


def test_engine_rejects_a_parallelism_it_cannot_serve() -> None:
    r"""
    Tensor/pipeline parallelism is only metadata, so it must be rejected.

    Silently ignoring it would serve a sharded checkpoint on a single rank and
    report a distributed deployment that does not exist.

    """

    for field in ("tensor_parallel_size", "pipeline_parallel_size"):
        with pytest.raises(NotImplementedError, match="metadata-only"):
            _engine(_small_config(), _inference(**{field: 2}))


def test_the_configured_device_wins_over_automatic_selection() -> None:
    r"""
    ``inference.device`` is the operator's decision and must win over auto-detection.

    Otherwise a deployment that asks for CPU because the accelerator is busy
    would silently fall back to GPU, and the cache stats would then describe a
    device the operator never chose.

    """

    with patch("torch.cuda.is_available", return_value=True):
        engine = _engine(_small_config(), _inference(device="cpu"), device=None)
    assert engine.device.type == "cpu"
    assert engine.cache_stats()["paged_attention"] == "dense"


def test_automatic_device_selection_prefers_cuda_then_mps() -> None:
    r"""
    With no device configured, the engine takes the best available accelerator.

    Order matters: a build with both must not downgrade to the weaker one, and
    a build with neither must still resolve to CPU rather than ``"auto"``.

    """

    class _RecorderCache:
        instances: list[_RecorderCache] = []

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.sliding_window: int | None = None
            _RecorderCache.instances.append(self)

    original = torch.nn.Module.to

    def to_without_cuda(self: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
        if args and not str(args[0]).startswith("cpu"):
            return self
        return original(self, *args, **kwargs)

    with patch("inference.engine.engine.PagedKVCache", _RecorderCache):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.nn.Module.to", to_without_cuda),
        ):
            cuda_engine = _engine(_small_config(), _inference(device=None), device=None)
        assert cuda_engine.device.type == "cuda"
        assert _RecorderCache.instances[-1].kwargs["device"] == torch.device("cuda")

        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=True),
            patch("torch.nn.Module.to", to_without_cuda),
        ):
            mps_engine = _engine(_small_config(), _inference(device=None), device=None)
        assert mps_engine.device.type == "mps"
        assert _RecorderCache.instances[-1].kwargs["device"] == torch.device("mps")


def test_e2m1_kv_quantization_is_served_as_fp4() -> None:
    r"""
    The E2M1 encoding must reach the FP4 cache and not fall through when not yet quantized.

    ``is_kv_quantized`` and ``cache_stats()`` are what the operator reads to
    know how much memory the deployment uses, so a silently dropped quantization
    setting makes that number higher than the actual cache.

    """

    engine = _engine(_small_config(), _inference(kv_cache_quantization="e2m1"))
    assert engine.kv_cache_quantization == "fp4"
    assert isinstance(engine.cache, KVQuantizedCache)
    assert engine.cache.quantization == "fp4"
    assert engine.is_kv_quantized is True
    results = engine.generate_batch([_request("kv", max_new_tokens=2)])
    assert len(results[0].generated_ids) == 2


def test_compile_model_actually_compiles_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""
    ``compile_model`` is optional because it changes the module that executes.

    If that flag is dropped, a deployment that charges compile costs would
    silently get eager decode and a graph break on every dynamic batch.

    """

    compiled: list[tuple[Any, str | None]] = []

    def fake_compile(module: Any, mode: str | None = None, **_: Any) -> Any:
        compiled.append((module, mode))
        return "compiled-model"

    monkeypatch.setattr(torch, "compile", fake_compile)
    engine = _engine(
        _small_config(),
        _inference(compile_model=True, compile_mode="max-autotune"),
    )
    assert compiled and compiled[0][1] == "max-autotune"
    assert engine.model == "compiled-model"


def test_cpu_offload_reports_the_host_it_actually_serves_from() -> None:
    r"""
    Offloading to host must move both the model *and* the reported device.

    Reporting a CUDA device while the model sits on CPU makes a benchmark compare
    two different machines under one name.

    """

    original = torch.nn.Module.to
    moved: list[Any] = []

    def recording_to(self: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
        if args:
            moved.append(args[0])
            if not str(args[0]).startswith("cpu"):
                return self
        return original(self, *args, **kwargs)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.nn.Module.to", recording_to),
    ):
        engine = _engine(_small_config(), _inference(cpu_offload=True), device=None)
    assert engine.device.type == "cpu"
    assert "cpu" in {str(target) for target in moved}
    assert engine.device == torch.device("cpu")


def test_a_non_positive_cache_block_budget_is_rejected() -> None:
    r"""
    A zero or negative block budget can never allocate a page.

    Otherwise ``0`` would be treated by the ``or`` as "unset" and silently fall
    back to the full budget, so the caller's own limit would be bypassed.

    """

    for budget in (0, -4):
        with pytest.raises(ValueError, match="max_cache_blocks must be positive"):
            _engine(_small_config(), _inference(), max_cache_blocks=budget)


def test_a_latent_model_gets_a_quantized_latent_cache() -> None:
    r"""
    A quantized latent model must not be given a page-pair cache.

    The latent cache entry is a compressed pair; a normal page cache would store
    the compressed tensor in a key/value layout and decode it into garbage.

    """

    engine = _engine(_latent_config(), _inference(kv_cache_quantization="int8"))
    assert isinstance(engine.cache, KVQuantizedCache)
    assert engine.cache.latent_width == 8
    assert engine.cache.decoupled_width == 4
    results = engine.generate_batch([_request("latent", max_new_tokens=2)])
    assert len(results[0].generated_ids) == 2


def test_a_draft_model_is_cast_to_the_engine_dtype() -> None:
    r"""
    The draft runs in the same forward pass as the target model, so it must match it.

    A float32 draft dropped into bfloat16 activations would break at the very
    first speculative step, and a draft still in train mode would bring dropout
    into the target model's check.

    """

    draft = nexusForCausalLM(_small_config())
    engine = _engine(_small_config(), _inference(default_dtype="bf16"), draft_model=draft)
    assert engine.dtype is torch.bfloat16
    assert next(draft.parameters()).dtype is torch.bfloat16
    assert draft.training is False


def test_paged_attention_is_refused_when_the_cache_cannot_serve_pages() -> None:
    r"""
    The engine must not fall back to dense pages it promised never to allocate.

    ``paged_attention=True`` was chosen because of a memory constraint; silently
    falling back to dense pages would keep that flag set while returning exactly
    the memory that was requested.

    """

    engine = _engine()
    engine.cache.latent_width = 8
    with pytest.raises(NotImplementedError, match="paged attention is unavailable"):
        engine._resolve_paged_attention(True)


def test_a_safetensors_checkpoint_is_loaded_through_the_hf_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    r"""
    A ``.safetensors`` checkpoint must not fall through to the training loader.

    The two loaders use different name spaces, so the wrong one either cannot
    match or loads nothing while the engine still reports a checkpoint.

    """

    import model.loading as loading
    import training.checkpoint as training_checkpoint

    resolved = tmp_path / "resolved.safetensors"
    calls: list[tuple[Path, Any]] = []

    def fake_loader(model: Any, checkpoint: Any, *, map_location: Any = None, strict: bool = True):
        calls.append((Path(checkpoint), map_location))
        return SimpleNamespace(path=resolved)

    def never(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a safetensors path must not reach the training loader")

    monkeypatch.setattr(loading, "load_hf_nexus_moe_safetensors", fake_loader)
    monkeypatch.setattr(training_checkpoint, "load_checkpoint", never)
    directory = tmp_path / "hf"
    directory.mkdir()
    (directory / "model.safetensors").touch()

    engine = _engine()
    engine._load_checkpoint(str(directory / "model.safetensors"))
    assert calls[0] == (directory / "model.safetensors", engine.device)
    assert engine.stats.metadata["checkpoint"] == str(resolved)

    engine._load_checkpoint(str(directory))
    assert calls[1][0] == directory
    assert engine.stats.metadata["checkpoint"] == str(resolved)


def _offline(engine: InferenceEngine) -> InferenceEngine:
    r"""An engine whose background worker is never started, so the task stays queued."""

    engine._start_scheduler = lambda: None  # type: ignore[method-assign]
    return engine


def test_start_and_stop_scheduler_run_and_join_the_worker() -> None:
    r"""
    The public pair of functions must actually own a live worker thread.

    A start that returns without running a thread, or a stop that leaves one
    behind, will either drop every request sent or hold the model resident after
    the server has reported it shut down.

    """

    engine = _engine()
    assert engine._scheduler_thread is None
    engine.start_scheduler()
    thread = engine._scheduler_thread
    assert thread is not None
    assert thread.is_alive()
    assert thread.name == "nexus-scheduler"
    engine.stop_scheduler()
    assert engine._scheduler_thread is None
    assert thread.is_alive() is False


def test_stopping_the_scheduler_fails_the_requests_it_never_ran() -> None:
    r"""
    Shutdown must resolve the queued requests instead of ignoring their futures.

    A future that nobody completes is a client waiting forever, holding a
    connection and a queue slot as long as the process lives.

    """

    engine = _offline(_engine())
    future = engine.submit(_request("queued"))
    engine.stop_scheduler()
    with pytest.raises(RuntimeError, match="scheduler stopped"):
        future.result(timeout=5)
    assert engine.batcher.pending == 0
    assert engine._pending_results == {}


def test_stopping_the_scheduler_gives_up_on_a_queue_it_cannot_drain() -> None:
    r"""
    The drain loop must exit instead of spinning when ``pop`` returns nothing.

    ``pending`` is read once per loop iteration while ``pop`` yields a different
    count; a persistent mismatch would hang the whole shutdown instead of just
    losing one request.

    """

    class _StuckBatcher:
        def __init__(self) -> None:
            self.pending_calls = 0
            self.pop_calls = 0

        @property
        def pending(self) -> int:
            self.pending_calls += 1
            return 1 if self.pending_calls == 1 else 0

        def pop(self) -> None:
            self.pop_calls += 1
            return None

        def wake(self) -> None:
            return None

    engine = _offline(_engine())
    batcher = _StuckBatcher()
    engine.batcher = batcher  # type: ignore[assignment]
    engine.stop_scheduler()
    assert batcher.pop_calls == 1, "shutdown retried a queue that had nothing to give"
    assert engine._scheduler_thread is None


def test_a_duplicate_request_id_is_rejected_without_disturbing_the_first() -> None:
    r"""
    The second submission must fail, and the running future must survive it.

    Replacing the registered future would leave the original caller waiting on a
    future nobody resolves and hand the second caller the answer of the first request.

    """

    engine = _offline(_engine())
    first = engine.submit(_request("dup"))
    with pytest.raises(ValueError, match="duplicate request_id: dup"):
        engine.submit(_request("dup"))
    assert engine._pending_results["dup"] is first
    assert engine.batcher.pending == 1
    engine.stop_scheduler()


def test_a_submission_that_cannot_be_queued_leaves_no_dangling_future() -> None:
    r"""
    A rejected submission must not poison the request id it asked for.

    The registry entry outlives the failed call unless it is removed, and after
    that every subsequent request with that id is rejected as a duplicate of a
    request that never existed.

    """

    class _FullQueue:
        def add(self, request: GenerationRequest) -> RequestState:
            raise MemoryError("batch queue is full")

    engine = _offline(_engine())
    engine.batcher = _FullQueue()  # type: ignore[assignment]
    with pytest.raises(MemoryError, match="batch queue is full"):
        engine.submit(_request("lost"))
    assert engine._pending_results == {}, "a failed submission poisoned the request registry"
    engine.batcher = DynamicBatcher()
    assert engine.submit(_request("lost")) is not None
    engine.stop_scheduler()


def test_generate_async_queues_the_request_exactly_like_submit() -> None:
    r"""A compatibility alias must touch the same queue, not a separate path."""

    engine = _offline(_engine())
    future = engine.generate_async(_request("async"))
    assert engine._pending_results["async"] is future
    assert engine.batcher.pending == 1
    engine.stop_scheduler()


def test_wait_for_result_returns_the_queued_result_and_rejects_unknown_ids() -> None:
    r"""
    The blocking accessor is how a non-async integration reads a result.

    An unknown id must raise instead of returning ``None``, so a mistyped request
    id is visible rather than looking like an empty completion.

    """

    engine = _engine()
    try:
        engine.submit(_request("wait", max_new_tokens=2))
        result = engine.wait_for_result("wait", timeout=30)
    finally:
        engine.stop_scheduler()
    assert result.request_id == "wait"
    assert result.finish_reason == "length"
    assert len(result.generated_ids) == 2
    with pytest.raises(KeyError, match="unknown request_id: nope"):
        engine.wait_for_result("nope")


def test_a_failed_request_raises_on_its_future_and_records_why() -> None:
    r"""
    A failed request must not be reported as a completed generation.

    Returning a truncated result with ``finish_reason="length"`` would make the
    caller bill a failed inference as a short answer, and the real cause would
    only appear in the engine's own logs.

    """

    engine = _offline(_engine())
    future = engine.submit(_request("boom"))
    state = engine.batcher.pop()
    assert state is not None
    engine._complete_state(state, error=RuntimeError("prefill exploded"))
    assert state.finish_reason == "error"
    assert state.error == "prefill exploded"
    with pytest.raises(RuntimeError, match="prefill exploded"):
        future.result(timeout=1)
    assert engine._pending_results == {}


def test_the_scheduler_answers_an_oversized_prompt_with_context_length() -> None:
    r"""
    A prompt that does not fit the context is rejected, with a named reason.

    The alternative -- accepting it and failing on the first decode step -- would
    spend a prefill of the whole prompt and report an async error that only the
    queueing path could see.

    """

    engine = _engine(_small_config(), _inference(max_context_length=32, max_new_tokens=1))
    try:
        result = engine.submit(_request("huge", length=31, max_new_tokens=8)).result(timeout=30)
    finally:
        engine.stop_scheduler()
    assert result.finish_reason == "context_length"
    assert result.generated_ids == []
    assert len(engine._free_sequence_slots) == 1, "the reserved cache slot was not released"


def test_a_prefill_failure_fails_every_request_it_admitted() -> None:
    r"""
    A failed batch must fail every member and return their slots.

    Leaving a member unresolved would hang its caller, and keeping its cache
    slot would shrink the pool for every later request.

    """

    engine = _engine()

    def broken_prefill(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("prefill exploded")

    engine._prefill = broken_prefill  # type: ignore[method-assign]
    try:
        futures = [engine.submit(_request(f"p{index}")) for index in range(2)]
        for future in futures:
            with pytest.raises(RuntimeError, match="prefill exploded"):
                future.result(timeout=30)
    finally:
        engine.stop_scheduler()
    assert engine._pending_results == {}
    assert list(engine._free_sequence_slots), "the cache slots were not released"
    del engine._prefill
    assert len(engine.generate_batch([_request("later", max_new_tokens=1)])[0].generated_ids) == 1


def test_a_completion_failure_does_not_release_one_slot_twice() -> None:
    r"""
    A failure while completing a finished batch must not release a slot twice.

    ``_scheduler_work`` completes each finished batch and then returns its slot.
    The error handler reports the release for every row that ``active`` still
    holds, so a row removed from ``active`` before its future is resolved -- or
    left in it after its slot was returned -- skews that accounting: the old
    code appended the slot to an empty list twice, and two later requests would
    share one cache row, watching each other's keys while stats still reported a
    healthy cache.

    The error is injected through the live scheduler rather than by re-running
    the loop by hand, so reverting the fix would turn this test red. The
    scheduler's ``raise`` is fatal anyway, so what is asserted is the slot
    accounting and that a new worker still serves, not that sibling rows
    survive that same thread.

    """

    engine = _engine()
    original = engine._complete_state
    calls = [0]

    def flaky(state: RequestState, *, error: BaseException | None = None) -> None:
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("completion exploded")
        return original(state, error=error)

    engine._complete_state = flaky  # type: ignore[method-assign]
    try:
        futures = []
        for index in range(2):
            request = _request(f"pair-{index}", length=4, max_new_tokens=2)
            future: ConcurrentFuture[GenerationResult] = ConcurrentFuture()
            with engine._result_lock:
                engine._pending_results[request.request_id] = future
            engine.batcher.add(request)
            futures.append(future)
        engine.start_scheduler()

        outcomes = []
        for future in futures:
            try:
                future.result(timeout=30)
                outcomes.append("ok")
            except RuntimeError as exc:
                assert "completion exploded" in str(exc)
                outcomes.append("failed")
        assert outcomes.count("failed") == 1, outcomes
    finally:
        engine._complete_state = original  # type: ignore[method-assign]
        engine.stop_scheduler()

    slots = list(engine._free_sequence_slots)
    assert len(slots) == len(set(slots)), f"a cache slot was released twice: {slots}"
    generated = engine.generate_batch([_request("after", max_new_tokens=1)])[0].generated_ids
    assert len(generated) == 1, "a slot released twice could not be reused safely"


def test_a_decode_failure_does_not_take_the_scheduler_down_with_it() -> None:
    r"""
    The worker must survive a decode error and serve the next request.

    A decode that throws once (a shape error after eviction, OOM) would otherwise
    end the loop, and every request queued behind it would wait for the process
    to restart.

    """

    engine = _engine()
    original = engine._decode_batch
    calls = {"count": 0}

    def flaky(active: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("decode exploded")
        return original(active, **kwargs)

    engine._decode_batch = flaky  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="decode exploded"):
            engine.submit(_request("first")).result(timeout=30)
        recovered = engine.submit(_request("second", max_new_tokens=2)).result(timeout=30)
    finally:
        engine.stop_scheduler()
    assert calls["count"] >= 2
    assert recovered.finish_reason == "length"
    assert len(recovered.generated_ids) == 2


def test_a_stopping_scheduler_leaves_once_the_queue_reports_empty() -> None:
    r"""A worker that is stopping must not block waiting for work that will never arrive."""

    class _DrainingBatcher:
        def __init__(self) -> None:
            self.pending_calls = 0
            self.admit_calls = 0

        @property
        def pending(self) -> int:
            self.pending_calls += 1
            return 1 if self.pending_calls == 1 else 0

        def admit(self, active: Any) -> list[RequestState]:
            self.admit_calls += 1
            return []

        def wait_for_work(self, timeout: float | None = None) -> bool:
            raise AssertionError("a stopping scheduler must not block on an empty queue")

    engine = _engine()
    engine._scheduler_stop.set()
    batcher = _DrainingBatcher()
    engine.batcher = batcher  # type: ignore[assignment]
    engine._scheduler_loop()
    assert batcher.admit_calls == 0, "a stopping scheduler must not admit new work"


def test_a_stopping_scheduler_fails_the_requests_it_never_admitted() -> None:
    r"""Requests still queued at shutdown receive the same error as requests that are running."""

    engine = _offline(_engine())
    future = engine.submit(_request("left-behind"))
    engine._scheduler_stop.set()
    engine._scheduler_loop()
    with pytest.raises(RuntimeError, match="scheduler stopped"):
        future.result(timeout=1)
    assert engine._pending_results == {}
    assert engine.batcher.pending == 0


def test_a_request_larger_than_the_token_budget_is_failed_instead_of_retried() -> None:
    r"""
    A request that can never be admitted must be marked failed rather than retried every
    iteration.

    It is never admitted when the running set is empty, so retrying would spin
    the worker forever and starve every other request queued behind it.

    """

    engine = _offline(_engine(_small_config(), _inference(max_total_tokens=4)))
    future = engine.submit(_request("oversized", length=12))

    def stop_after_this_pass(timeout: float | None = None) -> bool:
        engine._scheduler_stop.set()
        return False

    engine.batcher.wait_for_work = stop_after_this_pass  # type: ignore[method-assign]
    engine._scheduler_loop()
    with pytest.raises(RuntimeError, match="max_total_tokens"):
        future.result(timeout=1)
    assert engine.batcher.pending == 0


def test_is_kv_quantized_reflects_the_configured_cache() -> None:
    r"""This flag is what a deployment reads to trust its own memory accounting."""

    plain = _engine(_small_config(), _inference(kv_cache_quantization="none"))
    quantized = _engine(_small_config(), _inference(kv_cache_quantization="fp4"))
    assert plain.is_kv_quantized is False
    assert quantized.is_kv_quantized is True
    assert plain.cache_stats()["quantization"] == "none"
    assert quantized.cache_stats()["quantization"] == "fp4"


def test_prefix_storage_is_skipped_when_the_entry_budget_is_zero() -> None:
    r"""
    A zero budget means "keep nothing", so nothing is retained.

    Storing anyway would pin cache blocks that no entry accounts for, and the
    pool would fill with history nothing can ever hit.

    """

    engine = _engine(_small_config(), _inference(block_size=2, prefix_cache_max_entries=0))
    results = engine.generate_batch([_request("noprefix", length=4, max_new_tokens=2)])
    assert len(results[0].generated_ids) == 2
    assert engine.prefix_cache == {}
    assert engine._prefix_lengths == set()
    assert engine.cache_stats()["prefix_entries"] == 0


def test_a_sequence_with_no_blocks_is_never_published_as_a_prefix() -> None:
    r"""
    A prefix entry needs a block; publishing an empty entry is advertising reuse.

    A later hit would attach zero blocks and run the whole prompt as new while
    still reporting a hit -- i.e. lying about the reuse that occurred.

    """

    engine = _engine(_small_config(), _inference(block_size=4))
    engine.cache.allocate(1)
    engine._store_prefix([1, 2, 3, 4, 5, 6, 7, 8], 0)
    assert engine.prefix_cache == {}
    assert engine._prefix_lengths == set()


def test_long_prefixes_are_published_under_a_bounded_number_of_aliases() -> None:
    r"""
    The number of aliases must stay bounded while still spanning the stored range.

    One alias per block boundary would make the dict grow with context; a single
    key per prompt would only match an exact byte-for-byte repetition. The
    bounds below are what keeps a shared system prompt findable both ways.

    """

    engine = _engine()
    assert engine._prefix_boundaries(24, 8) == [24, 16, 8]
    thinned = engine._prefix_boundaries(1600, 8)
    assert len(thinned) <= engine._max_prefix_aliases
    assert thinned[0] == 1600, "the longest matchable prefix was dropped"
    assert thinned == sorted(thinned, reverse=True)
    assert all(boundary % 8 == 0 for boundary in thinned)
    gaps = [high - low for high, low in zip(thinned, thinned[1:], strict=False)]
    assert max(gaps) <= (len(thinned) // 2) * 8 or max(gaps) <= 13 * 8
    assert thinned[-1] > 0


def test_eviction_that_runs_out_of_entries_clears_the_length_index() -> None:
    r"""
    When the block budget drains the cache, the length index goes with it.

    A surviving index would keep advertising lengths whose keys are gone, and
    every later lookup would walk a stale set to find nothing.

    """

    engine = _engine(
        _small_config(),
        _inference(block_size=2),
        max_cache_blocks=18,
    )
    shared = [index % 64 for index in range(24)]
    longer = shared + [7, 8, 9, 10]
    engine.generate_batch([_request("a", prompt_ids=shared, max_new_tokens=2)])
    assert engine.prefix_cache, "the first prompt should have published a prefix"
    engine.generate_batch([_request("b", prompt_ids=longer, max_new_tokens=2)])
    assert engine.prefix_cache == {}
    assert engine._prefix_lengths == set()
    assert engine.cache_stats()["prefix_entries"] == 0
    hits = engine.stats.prefix_hits
    repeated = engine.generate_batch([_request("c", prompt_ids=longer, max_new_tokens=2)])
    assert len(repeated[0].generated_ids) == 2
    assert engine.stats.prefix_hits == hits, "an evicted prefix was still matched"
    small_prompt = [index % 64 for index in range(8)]
    first = engine.generate_batch([_request("e", prompt_ids=small_prompt, max_new_tokens=1)])
    before = engine.stats.prefix_hits
    second = engine.generate_batch([_request("f", prompt_ids=small_prompt, max_new_tokens=1)])
    assert second[0].generated_ids == first[0].generated_ids
    assert engine.stats.prefix_hits > before, "a real prefix reuse was not counted"


def test_materialize_past_is_empty_for_no_rows_and_for_a_fresh_sequence() -> None:
    r"""
    No history must be reported as no history, not as a zero-padded page.

    A zero-width page tensor would be attended to and inserted into keys that
    were never written, which reads as real context that the model then conditions on.

    """

    engine = _engine()
    assert engine._materialize_past([]) == []
    slot = engine._acquire_sequence_slot()
    assert engine.cache.sequence_length(slot) == 0
    assert engine._materialize_past([slot]) == []
    engine._release_sequence_slot(slot)


def test_prefill_rejects_a_batch_whose_parts_do_not_line_up() -> None:
    r"""
    Mismatched parameters would silently pair a state with the wrong cache slot.

    The state would then write its KV into another request's history, and the
    error would show up as a plausible but wrong answer instead of an error.

    """

    engine = _engine()
    state = RequestState(request=_request("a"), input_ids=[1, 2, 3])
    with pytest.raises(ValueError, match="must have equal lengths"):
        engine._prefill([state], [0, 1], [None, None])


def test_a_one_token_prompt_cannot_reuse_a_stored_prefix() -> None:
    r"""
    The final prompt token is never reused, so a one-token prompt reuses nothing.

    Attaching a prefix and skipping the single prompt token would leave the
    model generating from a string that never contained the user's prompt.

    """

    engine = _engine(_small_config(), _inference(block_size=2))
    engine.generate_batch([_request("warm", length=4, max_new_tokens=1)])
    assert engine.prefix_cache
    entry = next(iter(engine.prefix_cache.values()))
    slot = engine._acquire_sequence_slot()
    hits = engine.stats.prefix_hits
    state = RequestState(request=_request("tiny", prompt_ids=[7], max_new_tokens=1), input_ids=[7])
    try:
        engine._prefill([state], [slot], [entry])
    finally:
        engine._release_sequence_slot(slot)
    assert engine.stats.prefix_hits == hits
    assert len(state.generated_ids) == 1, "the prefill produced no first token"


def test_a_failed_page_reservation_retries_once_the_prefixes_are_freed() -> None:
    r"""
    Prefixes are held by real blocks, so a full pool must release them first.

    Failing the request at the first ``MemoryError`` would fill the pool with
    cache history that never gets served, even though the blocks it needs are
    sitting in the prefix cache doing nothing.

    """

    engine = _engine(_small_config(), _inference(block_size=4))
    engine.generate_batch([_request("warm", length=12, max_new_tokens=1)])
    assert engine.prefix_cache, "the warm-up prompt should have published a prefix"
    real_reserve = engine.cache.reserve_for_length
    attempts = {"count": 0}

    def flaky_reserve(sequence_id: int, length: int) -> int:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise MemoryError("pool exhausted")
        return real_reserve(sequence_id, length)

    engine.cache.reserve_for_length = flaky_reserve  # type: ignore[method-assign]
    other_prompt = [index + 20 for index in range(12)]
    results = engine.generate_batch(
        [_request("recovered", prompt_ids=other_prompt, max_new_tokens=2)]
    )
    assert attempts["count"] >= 2, "the reservation was not retried"
    assert len(results[0].generated_ids) == 2


def test_a_pool_that_really_is_full_still_raises_memory_error() -> None:
    r"""
    Recovery must not turn real exhaustion into a silently wrong answer.

    Reporting a request as served when no page was kept for it would produce
    output missing part of the history instead of an error the caller can handle
    (back off, or reduce context).

    """

    engine = _engine(_small_config(), _inference(block_size=4), max_cache_blocks=1)
    with pytest.raises(MemoryError):
        engine.generate_batch([_request("too-big", length=12, max_new_tokens=1)])


def test_sample_helper_is_argmax_at_zero_temperature() -> None:
    r"""
    ``_sample`` is the scalar entry point, so it must follow the same rule.

    Omitting temperature would turn a greedy request into a sampled one behind
    the caller's back.

    """

    engine = _engine()
    logits = torch.tensor([[0.1, 5.0, 0.2, 0.0]])
    assert engine._sample(logits, 0.0, 1.0) == [1]


def test_generate_rejects_anything_but_a_single_prompt() -> None:
    r"""
    ``generate`` is a single-prompt API; batch shapes must be rejected.

    Accepting ``[batch, sequence]`` and generating from only the first row would
    answer a different question than the one the caller asked.

    """

    engine = _engine()
    with pytest.raises(ValueError, match="one prompt"):
        engine.generate(torch.zeros(2, 4, dtype=torch.long))
    with pytest.raises(ValueError, match="one prompt"):
        engine.generate(torch.zeros(4, dtype=torch.long))


def test_generate_batch_with_no_requests_returns_nothing() -> None:
    r"""An empty batch is not an error, and it must not run the model."""

    engine = _engine()
    before = engine.stats.decodes
    assert engine.generate_batch([]) == []
    assert engine.generate_batch() == []
    assert engine.stats.decodes == before


def test_speculation_is_declined_while_the_prefix_cache_is_enabled() -> None:
    r"""
    The speculative path bypasses page sharing, so it cannot own a request.

    Routing a request through it while the prefix cache is enabled would silently
    turn off the cache the deployment was configured to keep, and the request
    would never reuse a prefix at all.

    """

    torch.manual_seed(1)
    draft = nexusForCausalLM(_small_config())
    with_cache = _engine(
        _small_config(),
        _inference(speculative_enable=True, speculative_num_steps=2, prefix_cache_enable=True),
        draft_model=draft,
    )
    without_cache = _engine(
        _small_config(),
        _inference(speculative_enable=True, speculative_num_steps=2, prefix_cache_enable=False),
        draft_model=draft,
    )
    request = _request("spec", max_new_tokens=2)
    assert with_cache._can_use_speculative([request]) is False
    assert without_cache._can_use_speculative([request]) is True
    assert "speculative" not in with_cache.generate_batch([request])[0].metadata
    assert without_cache.generate_batch([request])[0].metadata["speculative"] is True


def test_freeing_prefix_blocks_reports_whether_the_request_can_fit() -> None:
    r"""
    The return value is the only way the caller can tell recovery from failure.

    Returning ``True`` after freeing nothing would turn a truly full pool into a
    ``MemoryError`` on the retry instead of an honest failure, while returning
    ``False`` after space was freed would drop a request that could have run.

    """

    engine = _engine(_small_config(), _inference(block_size=4), max_cache_blocks=8)
    engine.generate_batch([_request("warm", length=16, max_new_tokens=2)])
    assert engine.prefix_cache
    free_before = engine.cache.stats.free_blocks
    needed = engine.cache.blocks_for_length(16)
    assert free_before < needed, "the scenario needs a pool that is already full"
    stored = len(engine.prefix_cache)
    assert engine._free_prefix_blocks_for(16) is True
    assert engine.cache.stats.free_blocks >= needed
    assert len(engine.prefix_cache) < stored, "nothing was released"
    assert engine._free_prefix_blocks_for(4096) is False
    assert engine.prefix_cache == {}


def test_dropping_a_prefix_removes_every_alias_that_points_at_it() -> None:
    r"""
    An entry reachable under many keys must lose all of them at once.

    A half-removed entry leaves its blocks referenced with no way to find the
    entry that owns them, so the pool leaks for the life of the process.

    """

    engine = _engine(_small_config(), _inference(block_size=2))
    engine.generate_batch([_request("warm", length=8, max_new_tokens=1)])
    assert len(engine.prefix_cache) > 1
    assert engine._drop_oldest_prefix() is True
    assert engine.prefix_cache == {}
    assert engine._drop_oldest_prefix() is False


def test_rebuilding_the_length_index_uses_the_surviving_keys() -> None:
    r"""The index must describe the cache, not whatever was stored last."""

    engine = _engine(_small_config(), _inference(block_size=2))
    engine.generate_batch([_request("warm", length=8, max_new_tokens=1)])
    engine._prefix_lengths = {999}
    engine._rebuild_prefix_lengths()
    assert engine._prefix_lengths == {len(key) for key in engine.prefix_cache}
    assert 999 not in engine._prefix_lengths


def test_a_latent_model_prefills_and_decodes_each_row_independently() -> None:
    r"""
    Batched latent prefill must give each row its own history and tokens.

    Writing the wrong row's KV tail, or padding past it, would leave the cache
    holding keys from another sequence: the generated text would still flow and
    the model would condition on a prompt it was never given.

    """

    torch.manual_seed(3)
    engine = InferenceEngine(
        _latent_config(), _inference(block_size=4, prefix_cache_enable=False), device="cpu"
    )
    engine.cache.allocate(9)
    short_prompt = [1, 2, 3, 4, 5]
    long_prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13]

    def make(name: str, prompt: list[int]) -> RequestState:
        request = GenerationRequest(name, prompt, max_new_tokens=2, temperature=0.0, top_p=1.0)
        return RequestState(request=request, input_ids=list(prompt))

    solo_short = make("solo-short", short_prompt)
    solo_long = make("solo-long", long_prompt)
    engine._prefill([solo_short], [0], [None])
    engine._prefill([solo_long], [1], [None])

    engine._prefill([make("seed", short_prompt[:2])], [2], [None])
    ragged = [make("ragged-0", short_prompt), make("ragged-1", long_prompt)]
    engine._prefill(ragged, [2, 3], [None, None])
    assert [engine.cache.sequence_length(slot) for slot in (2, 3)] == [
        len(short_prompt),
        len(long_prompt),
    ]
    assert ragged[1].pending_token_id == solo_long.pending_token_id

    uniform = [make("uniform-0", short_prompt), make("uniform-1", short_prompt)]
    engine._prefill(uniform, [4, 5], [None, None])
    assert [engine.cache.sequence_length(slot) for slot in (4, 5)] == [len(short_prompt)] * 2
    assert [state.pending_token_id for state in uniform] == [solo_short.pending_token_id] * 2

    reference = make("decode-reference", short_prompt)
    engine._prefill([reference], [6], [None])
    engine._decode_batch([(6, reference)], dense_past=None, dense_ids=None, dense_offset=None)
    engine._decode_batch(
        [(4, uniform[0]), (5, uniform[1])], dense_past=None, dense_ids=None, dense_offset=None
    )
    assert [state.generated_ids for state in uniform] == [reference.generated_ids] * 2
    assert [engine.cache.sequence_length(slot) for slot in (4, 5)] == [len(short_prompt) + 1] * 2


def test_engine_rejects_a_hybrid_state_space_stack() -> None:
    r"""
    A state-space layer has no token axis, so it cannot fit in a page.

    Allocating a page for it would still cache a fixed-size recurrent state in a
    key/value page layout, and the decode path would then read a different tensor
    than the one the model wrote.

    """

    with pytest.raises(NotImplementedError, match="hybrid state-space stack"):
        _engine(replace(_small_config(), num_layers=4, ssm_layer_step=2), _inference())


def test_the_weight_only_linear_layers_keep_their_bias() -> None:
    r"""
    Replacing a ``Linear`` must not silently drop its bias.

    The ``bias=False`` weights here are a projection-fusion optimization, so
    dropping a real bias would change every layer output and the model would
    answer a question the caller did not ask.

    """

    reference = nn.Linear(4, 2, bias=True)
    for layer_type in (Int8WeightLinear, Int4Linear):
        layer = layer_type(reference)
        assert layer.bias is not None
        hidden = torch.randn(1, 4)
        assert torch.allclose(
            layer(hidden), nn.functional.linear(hidden, layer._weight_for(hidden), layer.bias)
        )
    unbiased = Int8WeightLinear(nn.Linear(4, 2, bias=False))
    assert unbiased.bias is None


def test_a_stop_token_ends_a_dense_generation_and_is_kept() -> None:
    r"""
    The stop token is part of the output, and nothing after it is generated.

    Dropping it changes the text the caller decodes, while continuing to generate
    past it spends tokens the caller explicitly refused to pay for.

    """

    engine = _engine()
    results = engine.generate_batch(
        [_request("stop", max_new_tokens=4, stop_token_ids=tuple(range(64)))]
    )
    assert results[0].finish_reason == "stop"
    assert len(results[0].generated_ids) == 1
    assert results[0].generated_ids[0] in range(64)


def test_clearing_the_prefix_cache_releases_the_blocks_it_pinned() -> None:
    r"""
    A cleared cache must return its blocks, not just forget the keys.

    The held blocks are real pages; forgetting the entries without freeing them
    would leak the pool until every later request fails with MemoryError.

    """

    engine = _engine(_small_config(), _inference(block_size=4))
    engine.generate_batch([_request("warm", length=16, max_new_tokens=1)])
    assert engine.prefix_cache
    pinned = engine.cache.stats.used_blocks
    engine.clear_prefix_cache()
    assert engine.prefix_cache == {}
    assert engine._prefix_lengths == set()
    assert engine.cache_stats()["prefix_entries"] == 0
    assert engine.cache.stats.used_blocks < pinned, "the pinned blocks were not released"
    hits = engine.stats.prefix_hits
    cold = engine.generate_batch([_request("cold", length=16, max_new_tokens=1)])[0]
    assert len(cold.generated_ids) == 1
    assert engine.stats.prefix_hits == hits


def test_a_ragged_past_prefill_touches_only_the_rows_that_have_work() -> None:
    r"""
    A row with nothing left to prefill must be skipped, not fed a token.

    Its cache length already equals the prompt, so a sampled "first token" for
    it would be fabricated from a prompt the model did not see in this turn.

    """

    torch.manual_seed(5)
    engine = InferenceEngine(
        _small_config(), _inference(block_size=4, prefix_cache_enable=False), device="cpu"
    )
    engine.cache.allocate(4)
    short_prompt = [1, 2, 3, 4, 5]
    long_prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13]

    def make(name: str, prompt: list[int]) -> RequestState:
        request = GenerationRequest(name, prompt, max_new_tokens=2, temperature=0.0, top_p=1.0)
        return RequestState(request=request, input_ids=list(prompt))

    solo = make("solo-long", long_prompt)
    engine._prefill([solo], [0], [None])
    engine._prefill([make("seed", short_prompt)], [1], [None])
    rows = [make("row-0", short_prompt), make("row-1", long_prompt)]
    engine._prefill(rows, [1, 2], [None, None])
    assert engine.cache.sequence_length(1) == len(short_prompt)
    assert engine.cache.sequence_length(2) == len(long_prompt)
    assert rows[0].finished is True
    assert rows[0].finish_reason == "length"
    assert rows[0].pending_token_id is None
    assert rows[1].pending_token_id == solo.pending_token_id


def _server_config(**inference_overrides: Any) -> nexusConfig:
    return nexusConfig(model=_small_config(), inference=_inference(**inference_overrides))


def _server_tokenizer() -> Any:
    from training.tokenizer import SimpleTokenizer, TokenizerConfig

    tokenizer = SimpleTokenizer(
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]"))
    )
    tokenizer.train_from_iterator(["hello world this is a serving test"])
    return tokenizer


def _endpoint(app: Any, path: str) -> Any:
    for route in app.router.routes:
        if getattr(route, "path", None) == path and "POST" in getattr(route, "methods", ()):
            return route.endpoint
    raise AssertionError(f"no POST route at {path}")


def _closure(function: Any, name: str) -> Any:
    r"""Reaches one of the handlers bundled by ``create_app``, to call it directly."""

    for cell in function.__closure__ or ():
        contents = cell.cell_contents
        if callable(contents) and getattr(contents, "__name__", "") == name:
            return contents
    raise AssertionError(f"{name} is not closed over by {function!r}")


def _sse_payloads(chunks: list[str]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for chunk in chunks:
        if not chunk.startswith("data: ") or chunk[6:].strip() == "[DONE]":
            continue
        payloads.append(json.loads(chunk[6:]))
    return payloads


def _controlled_stream_app(
    monkeypatch: pytest.MonkeyPatch, *, max_queue_size: int = 8
) -> tuple[Any, ConcurrentFuture, list[Any]]:
    r"""
    An app whose engine futures the test resolves itself, keeping every stream callback.

    The callback is how a token reaches the SSE generator, so a test that holds
    them can decide exactly when a token is generated and when the request is
    done -- exactly what the queue-overflow paths depend on.

    """

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=max_queue_size)
    engine_future: ConcurrentFuture = ConcurrentFuture()
    app.state.engine.submit = lambda request: engine_future  # type: ignore[assignment]
    callbacks: list[Any] = []
    real_request = server_module.GenerationRequest

    def capturing(**kwargs: Any) -> GenerationRequest:
        callbacks.append(kwargs.get("stream_callback"))
        return real_request(**kwargs)

    monkeypatch.setattr(server_module, "GenerationRequest", capturing)
    return app, engine_future, callbacks


def test_offset_stream_callback_continues_the_first_stage_positions() -> None:
    r"""
    The second stage's positions must continue the first stage's record.

    A caller building a reasoning-plus-answer stream has no other way to place a
    token, so an answer stage that does not shift positions would overwrite the trace.

    """

    seen: list[tuple[str, int, int]] = []
    wrapped = _offset_stream_callback(lambda *args: seen.append(args), offset=5)
    wrapped("r", 3, 2)
    assert seen == [("r", 3, 7)]
    assert wrapped.__name__.startswith("wrapped")


def test_the_reasoning_flow_refuses_settings_it_cannot_resolve() -> None:
    r"""
    Both stages share one budget, so an unresolved stage must be rejected.

    Giving each stage its own limit would let a request generate twice as many
    tokens as it is billed for.

    """

    async def enqueue(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("an unresolved request must not reach the engine")

    with pytest.raises(ValueError, match="must be resolved before reasoning"):
        asyncio.run(
            run_reasoning_flow(
                CompletionRequest(prompt="what is 6 times 7?"),
                ReasoningConfig(enable=True, max_reasoning_tokens=4),
                "r1",
                enqueue=enqueue,
                tokenizer=_server_tokenizer(),
            )
        )


def test_the_reasoning_flow_stops_after_one_stage_when_the_answer_is_already_there() -> None:
    r"""
    An answer already marked inside the reasoning output is returned as is.

    Still sending the second stage would append a new answer to a response that
    already had one, and the caller would be billed for both.

    """

    class _MarkedTokenizer:
        def decode(self, ids: Any) -> str:
            return "counting <reasoning>seven times six</reasoning> <answer>42</answer>"

    class _RecordingEnqueue:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []

        async def __call__(
            self,
            prompt: str,
            request_id: str,
            *,
            max_new_tokens: int,
            temperature: float,
            top_p: float,
            stream_callback: Any = None,
        ) -> Any:
            self.calls.append((request_id, max_new_tokens))
            future = asyncio.get_running_loop().create_future()
            future.set_result(GenerationResult(request_id, [1], [2, 3], "length"))
            return future

    enqueue = _RecordingEnqueue()
    payload = asyncio.run(
        run_reasoning_flow(
            CompletionRequest(
                prompt="what is 6 times 7?",
                max_new_tokens=8,
                temperature=0.0,
                top_p=1.0,
            ),
            ReasoningConfig(enable=True, max_reasoning_tokens=4),
            "r1",
            enqueue=enqueue,
            tokenizer=_MarkedTokenizer(),
        )
    )
    assert enqueue.calls == [("r1:reasoning", 4)], "a second stage was sent anyway"
    assert payload["text"] == "42"
    assert payload["reasoning"] == "seven times six"
    assert payload["reasoning_ids"] == [2, 3]
    assert payload["finish_reason"] == "length"


def test_the_body_limit_middleware_passes_non_http_scopes_through() -> None:
    r"""
    ASGI lifespan and websocket scopes carry no request payload to limit.

    Rejecting them would prevent the application from ever starting.

    """

    seen: list[Any] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        seen.append(scope)

    async def receive() -> Any:
        raise AssertionError("a non-http scope has no body")

    async def send(message: Any) -> None:
        raise AssertionError("a non-http scope has no response")

    async def scenario() -> None:
        await _BodySizeLimitMiddleware(app, max_body_bytes=8)({"type": "lifespan"}, receive, send)

    asyncio.run(scenario())
    assert seen == [{"type": "lifespan"}]


def test_a_malformed_content_length_is_not_treated_as_a_oversized_body() -> None:
    r"""
    An unparsable header must fall back to the real limit, not to 413.

    Clients and proxies send odd headers; returning 413 for a small valid request
    is refusing the service to yourself.

    """

    seen: list[Any] = []
    sent: list[Any] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        seen.append(scope)

    async def receive() -> Any:
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message: Any) -> None:
        sent.append(message)

    scope = {"type": "http", "headers": [(b"content-length", b"not-a-number")]}

    async def scenario() -> None:
        await _BodySizeLimitMiddleware(app, max_body_bytes=8)(scope, receive, send)

    asyncio.run(scenario())
    assert seen == [scope]
    assert sent == []


def test_a_streamed_body_over_the_limit_is_refused() -> None:
    r"""
    A chunked request with no content-length must still be blocked.

    Counting only the declared header would let the client drop it entirely and
    buffer an unbounded payload in the server.

    """

    sent: list[Any] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await receive()

    async def receive() -> Any:
        return {"type": "http.request", "body": b"x" * 32, "more_body": False}

    async def send(message: Any) -> None:
        sent.append(message)

    async def scenario() -> None:
        await _BodySizeLimitMiddleware(app, max_body_bytes=8)(
            {"type": "http", "headers": []}, receive, send
        )

    asyncio.run(scenario())
    start = next(message for message in sent if message["type"] == "http.response.start")
    assert start["status"] == 413
    body = b"".join(
        message.get("body", b"") for message in sent if message["type"] == "http.response.body"
    )
    assert b"exceeds 8 bytes" in body


def test_an_oversized_body_after_the_response_started_is_not_answered_twice() -> None:
    r"""
    A response already in flight cannot be replaced with a 413.

    Sending a second response would break the stream the client is reading, so
    the error must surface to the server instead.

    """

    sent: list[Any] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await receive()

    async def receive() -> Any:
        return {"type": "http.request", "body": b"x" * 32, "more_body": False}

    async def send(message: Any) -> None:
        sent.append(message)

    async def scenario() -> None:
        await _BodySizeLimitMiddleware(app, max_body_bytes=8)(
            {"type": "http", "headers": []}, receive, send
        )

    with pytest.raises(server_support._RequestBodyTooLargeError):
        asyncio.run(scenario())
    assert [message["type"] for message in sent] == ["http.response.start"]


def _blocking_submit(app: Any) -> tuple[threading.Event, threading.Event]:
    entered = threading.Event()
    release = threading.Event()

    def blocking_submit(_request: Any) -> Any:
        entered.set()
        release.wait(timeout=10)
        raise RuntimeError("engine stopped")

    app.state.engine.submit = blocking_submit  # type: ignore[assignment]
    return entered, release


def test_the_server_refuses_work_beyond_its_queue_size() -> None:
    r"""
    Beyond ``max_queue_size`` in flight, later requests get 429, not a hang.

    Accepting them would let the downstream batch and memory grow unbounded, and
    the client would wait for a slot that never appears.

    """

    import contextlib

    import httpx

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=1)
    entered, release = _blocking_submit(app)
    payload = {"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0}

    async def scenario() -> tuple[int, Any]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with app.router.lifespan_context(app):
                first = asyncio.create_task(client.post("/v1/completions", json=payload))
                loop = asyncio.get_running_loop()
                assert await loop.run_in_executor(None, entered.wait, 10)
                rejected = await client.post("/v1/completions", json=payload)
                status, detail = rejected.status_code, rejected.json()["detail"]
            release.set()
            with contextlib.suppress(Exception):
                await first
            return status, detail

    status, detail = asyncio.run(scenario())
    assert status == 429
    assert detail == "completion queue is full"
    assert app.state.outstanding_requests == 0


def test_a_duplicate_request_id_is_refused_while_the_first_is_in_flight() -> None:
    r"""
    An id held by a live request must not be reused by a second caller.

    Both responses would carry the same id, so a client correlating results by id
    could attach this request's answer to the other one.

    """

    import contextlib

    import httpx

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=4)
    entered, release = _blocking_submit(app)
    payload = {
        "prompt": "hello world",
        "max_new_tokens": 2,
        "temperature": 0.0,
        "request_id": "dup",
        "reasoning": True,
        "reasoning_max_tokens": 1,
    }
    plain = {
        "prompt": "hello world",
        "max_new_tokens": 1,
        "temperature": 0.0,
        "request_id": "dup",
    }

    async def scenario() -> tuple[int, str]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with app.router.lifespan_context(app):
                first = asyncio.create_task(client.post("/v1/completions", json=payload))
                loop = asyncio.get_running_loop()
                assert await loop.run_in_executor(None, entered.wait, 10)
                rejected = await client.post("/v1/completions", json=plain)
                status, detail = rejected.status_code, rejected.json()["detail"]
            release.set()
            with contextlib.suppress(Exception):
                await first
            return status, detail

    status, detail = asyncio.run(scenario())
    assert status == 409
    assert "dup" in detail


def test_shutdown_cancels_the_result_bridges_and_fails_their_requests() -> None:
    r"""
    Shutting down must resolve every in-flight request and leave no tasks behind.

    A cancelled bridge is the only thing that releases the engine slot an in-flight
    request holds, and an unresolved request keeps the client waiting on a future
    that never completes.

    """

    import httpx

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=4)
    engine_future: ConcurrentFuture = ConcurrentFuture()
    app.state.engine.submit = lambda request: engine_future  # type: ignore[assignment]
    payload = {"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0}

    async def scenario() -> str:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with app.router.lifespan_context(app):
                task = asyncio.create_task(client.post("/v1/completions", json=payload))
                for _ in range(200):
                    if app.state.bridge_tasks:
                        break
                    await asyncio.sleep(0.01)
                assert app.state.bridge_tasks, "no result bridge was tracked"
                app.state.request_queue.put_nowait(
                    GenerationRequest(
                        "leftover", [1, 2, 3], max_new_tokens=1, temperature=0.0, top_p=1.0
                    )
                )
            try:
                await asyncio.wait_for(task, timeout=10)
            except Exception as exc:  # noqa: BLE001
                return f"raised:{type(exc).__name__}"
            else:
                return "completed"

    outcome = asyncio.run(scenario())
    assert outcome.startswith("raised"), "shutdown left the client waiting"
    assert not app.state.bridge_tasks
    assert not app.state.pending
    assert app.state.request_queue.empty(), "a queued request survived the shutdown"
    assert app.state.outstanding_requests == 0


def test_a_submission_failure_reaches_the_client_instead_of_hanging_it() -> None:
    r"""
    When the engine rejects a submission, the waiting client must find out.

    The bridge exists to carry the engine's error back; swallowing it would leave
    the request waiting forever until the process is restarted.

    """

    def failing_submit(_request: Any) -> Any:
        raise RuntimeError("engine submit failed")

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=4)
    app.state.engine.submit = failing_submit  # type: ignore[assignment]
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/v1/completions",
        json={"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0},
    )
    assert response.status_code == 500
    assert not app.state.pending
    assert app.state.outstanding_requests == 0


def test_unresolved_generation_defaults_fail_the_request_loudly() -> None:
    r"""
    A config missing a sampling default must fail, not generate with ``None``.

    Passing ``None`` through would reach the sampler as a ``None`` temperature and
    surface as a 500 error deep inside the engine, not pointing to the bad config.

    """

    app = create_app(_server_config(), tokenizer=_server_tokenizer())
    app.state.engine.inference_config = SimpleNamespace(
        max_new_tokens=None, temperature=None, top_p=None
    )
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/v1/completions", json={"prompt": "hello world"})
    assert response.status_code == 500
    assert not app.state.pending
    assert app.state.outstanding_requests == 0


def test_a_prompt_that_encodes_to_no_tokens_is_refused() -> None:
    r"""
    If the tokenizer returns nothing, the request must not be asked to generate from it.

    An empty prompt would prefill zero tokens and the request would either fail in
    the engine or answer with a model that has never seen the user.

    """

    class _EmptyTokenizer:
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return []

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return ""

    app = create_app(_server_config(), tokenizer=_EmptyTokenizer())
    client = TestClient(app)
    response = client.post(
        "/v1/completions",
        json={"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "prompt encoded to zero tokens"
    assert not app.state.pending
    assert app.state.outstanding_requests == 0


def test_a_second_enqueue_of_a_live_request_id_is_refused() -> None:
    r"""
    Re-queueing a pending id must not overwrite its future.

    The first caller would then be resolved with the second request's answer,
    because both key off the same future.

    """

    import httpx  # noqa: F401
    from fastapi import HTTPException

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=4)
    engine_future: ConcurrentFuture = ConcurrentFuture()
    app.state.engine.submit = lambda request: engine_future  # type: ignore[assignment]
    enqueue = _closure(_endpoint(app, "/v1/completions"), "_enqueue")

    async def scenario() -> tuple[int, str]:
        await enqueue("hello world", "dup", max_new_tokens=1, temperature=0.0, top_p=1.0)
        with pytest.raises(HTTPException) as info:
            await enqueue("hello world", "dup", max_new_tokens=1, temperature=0.0, top_p=1.0)
        return info.value.status_code, str(info.value.detail)

    status, detail = asyncio.run(scenario())
    assert status == 409
    assert "dup" in detail
    assert list(app.state.pending) == ["dup"]


def test_an_enqueue_that_cannot_build_its_request_releases_the_queue_slot() -> None:
    r"""
    A failed enqueue must not keep the slot it took.

    A leaked slot is invisible in the response and shows up much later as 429s
    for every client, when the in-flight count approaches the queue size.

    """

    def exploding_request(**_kwargs: Any) -> GenerationRequest:
        raise RuntimeError("cannot build the engine request")

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=4)
    payload = {"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server_module, "GenerationRequest", exploding_request)
        client = TestClient(app, raise_server_exceptions=False)
        assert client.post("/v1/completions", json=payload).status_code == 500
    assert not app.state.pending
    assert app.state.outstanding_requests == 0
    assert TestClient(app).post("/v1/completions", json=payload).status_code == 200


def test_submit_refuses_unresolved_generation_settings() -> None:
    r"""The submit path checks the budget it is handed instead of forwarding it."""

    app = create_app(_server_config(), tokenizer=_server_tokenizer())
    submit = _closure(_endpoint(app, "/v1/completions"), "_submit")

    async def scenario() -> None:
        await submit(CompletionRequest(prompt="hello world"))

    with pytest.raises(ValueError, match="must be resolved before submission"):
        asyncio.run(scenario())


def test_a_reasoning_budget_above_the_server_limit_is_refused() -> None:
    r"""
    ``reasoning_max_tokens`` is a token budget and obeys the output limit.

    Accepting a larger value would let the caller stream more tokens than the
    configured ceiling allows, through the very endpoint that bills the whole string.

    """

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_output_tokens=2)
    client = TestClient(app)
    response = client.post(
        "/v1/completions",
        json={
            "prompt": "hello world",
            "max_new_tokens": 2,
            "temperature": 0.0,
            "reasoning": True,
            "reasoning_max_tokens": 3,
        },
    )
    assert response.status_code == 400
    assert "reasoning_max_tokens" in response.json()["detail"]


def test_the_plain_stream_emits_queued_tokens_before_the_final_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""
    A token that entered the queue before the result arrived must still be emitted.

    The result and the final token usually finish in the same event-loop turn;
    dropping whatever remains in the queue would hand the client a stream one
    token shorter than the ids in its own final event.

    """

    app, engine_future, callbacks = _controlled_stream_app(monkeypatch, max_queue_size=8)
    endpoint = _endpoint(app, "/v1/completions/stream")

    async def scenario() -> list[str]:
        response = await endpoint(
            CompletionRequest(prompt="hello world", max_new_tokens=3, temperature=0.0)
        )
        for _ in range(200):
            if callbacks:
                break
            await asyncio.sleep(0.01)
        assert callbacks and callbacks[0] is not None
        callbacks[0]("stream-1", 11, 1)
        callbacks[0]("stream-1", 22, 2)
        engine_future.set_result(GenerationResult("stream-1", [1, 2], [11, 22], "length", {}))
        return [chunk async for chunk in response.body_iterator]

    chunks = asyncio.run(scenario())
    payloads = _sse_payloads(chunks)
    assert [item["token"] for item in payloads if "token" in item] == [11, 22]
    final = [item for item in payloads if "generated_ids" in item]
    assert final[0]["generated_ids"] == [11, 22]
    assert chunks[-1] == "event: end\ndata: [DONE]\n\n"


def test_the_plain_stream_fails_when_the_consumer_cannot_keep_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""
    An overflowing stream must fail, not be silently truncated.

    Reporting success on a stream that dropped tokens would give the caller an
    answer different from the ids it was billed for, with no way to tell.

    """

    app, _engine_future, callbacks = _controlled_stream_app(monkeypatch, max_queue_size=1)
    endpoint = _endpoint(app, "/v1/completions/stream")

    async def scenario() -> tuple[list[str], str]:
        response = await endpoint(
            CompletionRequest(prompt="hello world", max_new_tokens=3, temperature=0.0)
        )
        iterator = response.body_iterator.__aiter__()
        for _ in range(200):
            if callbacks:
                break
            await asyncio.sleep(0.01)
        assert callbacks and callbacks[0] is not None
        for position in range(4):
            callbacks[0]("stream-1", position + 1, position + 1)
        await asyncio.sleep(0.05)
        chunks: list[str] = []
        error = ""
        try:
            async for chunk in iterator:
                chunks.append(chunk)
        except RuntimeError as exc:
            error = str(exc)
        return chunks, error

    chunks, error = asyncio.run(scenario())
    assert error == "stream consumer is too slow"
    assert not any("[DONE]" in chunk for chunk in chunks), "a truncated stream claimed success"


def test_the_plain_stream_fails_when_the_queue_overflows_mid_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""An overflow detected after the token event must still cancel the stream."""

    app, engine_future, callbacks = _controlled_stream_app(monkeypatch, max_queue_size=1)
    endpoint = _endpoint(app, "/v1/completions/stream")

    async def scenario() -> tuple[list[str], str]:
        response = await endpoint(
            CompletionRequest(prompt="hello world", max_new_tokens=3, temperature=0.0)
        )
        iterator = response.body_iterator.__aiter__()
        for _ in range(200):
            if callbacks:
                break
            await asyncio.sleep(0.01)
        assert callbacks and callbacks[0] is not None
        callbacks[0]("stream-1", 11, 1)
        engine_future.set_result(GenerationResult("stream-1", [1], [11], "length", {}))
        for _ in range(500):
            if not app.state.pending:
                break
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.01)
        chunks: list[str] = []
        error = ""
        try:
            async for chunk in iterator:
                chunks.append(chunk)
                if len(chunks) == 1:
                    callbacks[0]("stream-1", 33, 2)
                    callbacks[0]("stream-1", 44, 3)
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
        except RuntimeError as exc:
            error = str(exc)
        return chunks, error

    chunks, error = asyncio.run(scenario())
    assert error == "stream consumer is too slow"
    assert not any("[DONE]" in chunk for chunk in chunks)


def test_the_reasoning_stream_fails_when_the_consumer_cannot_keep_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""
    The staged stream must also be cancelled on overflow, and stop its producer.

    A producer still running after the client has gone holds a model slot and
    keeps generating tokens nobody reads.

    """

    app, _engine_future, callbacks = _controlled_stream_app(monkeypatch, max_queue_size=1)
    endpoint = _endpoint(app, "/v1/completions/stream")

    async def scenario() -> tuple[list[str], str]:
        response = await endpoint(
            CompletionRequest(
                prompt="hello world",
                max_new_tokens=2,
                temperature=0.0,
                reasoning=True,
                request_id="cot-1",
            )
        )
        chunks: list[str] = []

        async def consume() -> None:
            async for chunk in response.body_iterator:
                chunks.append(chunk)

        task = asyncio.create_task(consume())
        for _ in range(200):
            if callbacks:
                break
            await asyncio.sleep(0.01)
        assert callbacks and callbacks[0] is not None
        for position in range(3):
            callbacks[0]("stream-1", position + 1, position + 1)
        error = ""
        try:
            await asyncio.wait_for(task, timeout=10)
        except RuntimeError as exc:
            error = str(exc)
        return chunks, error

    chunks, error = asyncio.run(scenario())
    assert error == "stream consumer is too slow"
    assert not any("[DONE]" in chunk for chunk in chunks)
    _closure(_endpoint(app, "/v1/completions"), "_reserve")("cot-1")


def test_a_failed_reasoning_stage_is_reported_on_the_stream() -> None:
    r"""
    An error inside the stream must reach the client as a stream event.

    Otherwise dropping the connection would leave the caller with a half-consumed
    stream and no sign that the answer it was waiting for never existed.

    """

    def failing_submit(_request: Any) -> Any:
        raise RuntimeError("engine submit failed")

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=4)
    app.state.engine.submit = failing_submit  # type: ignore[assignment]
    client = TestClient(app)
    response = client.post(
        "/v1/completions/stream",
        json={
            "prompt": "hello world",
            "max_new_tokens": 2,
            "temperature": 0.0,
            "reasoning": True,
            "reasoning_max_tokens": 2,
        },
    )
    assert response.status_code == 200
    payloads = _sse_payloads(response.text.splitlines(keepends=True))
    errors = [item for item in payloads if "error" in item]
    assert errors and errors[0]["error"] == "RuntimeError: engine submit failed"
    assert "[DONE]" in response.text
    assert not app.state.pending


def test_a_generation_failure_reaches_the_waiting_client() -> None:
    r"""
    A request that fails *during* generation must fail for its caller.

    The bridge is what carries the engine's error back to the event loop; dropping
    it would leave the response future unresolved and the client waiting for a
    result that never comes.

    """

    def failing_submit(_request: Any) -> Any:
        future: ConcurrentFuture = ConcurrentFuture()
        future.set_exception(RuntimeError("decode failed"))
        return future

    app = create_app(_server_config(), tokenizer=_server_tokenizer(), max_queue_size=4)
    app.state.engine.submit = failing_submit  # type: ignore[assignment]
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/v1/completions",
        json={"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0},
    )
    assert response.status_code == 500
    assert not app.state.pending
    assert app.state.outstanding_requests == 0, "the failed request kept its queue slot"
