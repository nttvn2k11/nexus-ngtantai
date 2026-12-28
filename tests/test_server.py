r"""Tests for server inference and checkpoint resolution."""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

from inference.server.server import _stuck_reservation_ids, create_app  # noqa: E402
from model.config import InferenceConfig, ModelConfig, MoEConfig, nexusConfig  # noqa: E402
from training.checkpoint import CheckpointManager, _resolve_checkpoint  # noqa: E402
from training.tokenizer import SimpleTokenizer, TokenizerConfig  # noqa: E402


def _config() -> nexusConfig:
    return nexusConfig(
        model=ModelConfig(
            vocab_size=64,
            hidden_size=32,
            num_layers=2,
            num_attention_heads=4,
            shared_kv_heads=2,
            head_dimension=8,
            intermediate_size=64,
            max_context_length=128,
            moe=MoEConfig(num_experts=4),
        ),
        inference=InferenceConfig(block_size=8),
    )


def _tokenizer() -> SimpleTokenizer:
    tokenizer = SimpleTokenizer(
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]", "[BOS]", "[EOS]"))
    )
    tokenizer.train_from_iterator(["hello world this is a serving test"])
    return tokenizer


def test_stuck_reservation_ids_flags_only_expired_entries() -> None:
    r"""Only ids that exceed their TTL (strictly greater) count as stuck; the boundary stays."""

    now = 1000.0
    ttl = 60.0
    reserved_at = {
        "fresh": now - 1.0,
        "boundary": now - ttl,
        "stuck": now - ttl - 1.0,
        "very_stuck": now - 3600.0,
    }
    assert _stuck_reservation_ids(reserved_at, now, ttl) == ["stuck", "very_stuck"]


def test_create_app_forwards_lossless_lookahead_config(monkeypatch) -> None:
    import types

    from inference.server import server
    from inference.lookahead import LookaheadConfig

    captured: dict[str, object] = {}

    def fake_build(*args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return types.SimpleNamespace(max_context=128, inference_config=InferenceConfig())

    monkeypatch.setattr(server, "build_inference_engine", fake_build)
    create_app(_config(), lookahead=LookaheadConfig(max_candidates=4))
    lookahead = captured["lookahead"]
    assert isinstance(lookahead, LookaheadConfig)
    assert lookahead.max_candidates == 4


def test_resolve_checkpoint_accepts_leaf_checkpoint_directory(tmp_path) -> None:
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    path = CheckpointManager(tmp_path).save(model, step=1)
    assert _resolve_checkpoint(path) == path


def test_server_health_and_completions(tmp_path) -> None:
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    response = client.post(
        "/v1/completions",
        json={"prompt": "hello world", "max_new_tokens": 2, "temperature": 0.0},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["finish_reason"] == "length"
    assert len(body["generated_ids"]) == 2


def test_server_stream_completion_emits_sse(tmp_path) -> None:
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)
    response = client.post(
        "/v1/completions/stream",
        json={"prompt": "hello world", "max_new_tokens": 2, "temperature": 0.0},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "[DONE]" in response.text


def _stream_tokens(client, prompt: str, max_new_tokens: int) -> tuple[list[int], list[int]]:
    r"""Returns the token ids emitted in the stream and the ids the final event reports."""

    import json

    response = client.post(
        "/v1/completions/stream",
        json={"prompt": prompt, "max_new_tokens": max_new_tokens, "temperature": 0.0},
    )
    assert response.status_code == 200
    streamed: list[int] = []
    reported: list[int] = []
    for line in response.text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            continue
        event = json.loads(payload)
        if "token" in event:
            streamed.append(event["token"])
        if "generated_ids" in event:
            reported = event["generated_ids"]
    return streamed, reported


def test_server_stream_emits_every_generated_token(tmp_path) -> None:
    r"""
    The stream loop must not miss a token relative to the ids it reports.

    The engine puts a token into the queue and completes the request in the same event-loop
    turn, so the result and the final token finish together; an already-completed `Queue.get`
    has taken its token out of the queue, so draining the queue after the result does not
    recover it. One token per generated id, at every budget, is an invariant that catches this
    bug.
    """

    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    client = TestClient(create_app(_config(), str(checkpoint), tokenizer=_tokenizer()))
    for max_new_tokens in (1, 2, 4, 8):
        streamed, reported = _stream_tokens(client, "hello world", max_new_tokens)
        assert reported, "the final event must report the generated ids"
        assert streamed == reported, f"lost tokens at max_new_tokens={max_new_tokens}"


def test_plain_stream_awaits_the_result_future_as_a_task(tmp_path) -> None:
    r"""
    `_plain_stream` hands a task to `asyncio.wait`, not the request's future.

    `wait` is specified to take tasks, so a future is waited on through a task; a deprecation
    warning from asyncio emitted by the server would mean the streaming path broke that contract
    again.
    """

    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    client = TestClient(create_app(_config(), str(checkpoint), tokenizer=_tokenizer()))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        streamed, reported = _stream_tokens(client, "hello world", 4)
    assert streamed == reported
    assert [
        warning
        for warning in caught
        if issubclass(warning.category, DeprecationWarning)
        and warning.filename.endswith("inference/server.py")
    ] == []


def test_server_without_tokenizer_returns_503(tmp_path) -> None:
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint))
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["tokenizer_ready"] is False
    assert health.json()["ready"] is False
    response = client.post(
        "/v1/completions",
        json={"prompt": "hello world", "max_new_tokens": 2, "temperature": 0.0},
    )
    assert response.status_code == 503


def test_server_api_key_and_request_limits(tmp_path) -> None:
    from model.core.model import nexusForCausalLM

    class Tokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [1] * len(text)

        def decode(self, ids, skip_special_tokens=True):
            return ""

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    config = _config()
    config = replace(
        config,
        inference=replace(config.inference, max_new_tokens=1, temperature=0.0, top_p=1.0),
    )
    app = create_app(
        config,
        str(checkpoint),
        tokenizer=Tokenizer(),
        api_key="secret",
        max_prompt_tokens=11,
        max_body_bytes=512,
        max_output_tokens=2,
        max_queue_size=4,
    )
    client = TestClient(app)
    payload = {"prompt": "hello world"}
    assert client.post("/v1/completions", json=payload).status_code == 401
    assert (
        client.post(
            "/v1/completions",
            json=payload,
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 401
    )
    response = client.post(
        "/v1/completions",
        json=payload,
        headers={"X-API-Key": "secret"},
    )
    assert response.status_code == 200
    assert len(response.json()["generated_ids"]) == 1
    assert app.state.request_queue.maxsize == 4
    assert (
        client.post(
            "/v1/completions",
            json={"prompt": "hello world", "max_new_tokens": 3},
            headers={"Authorization": "Bearer secret"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/completions",
            json={"prompt": "hello world this is too long"},
            headers={"X-API-Key": "secret"},
        ).status_code
        == 413
    )
    oversized = client.post(
        "/v1/completions",
        content=b"x" * 513,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": "secret",
        },
    )
    assert oversized.status_code == 413


def _video_values(count: int, bad_index: int | None = None) -> list[float]:
    values = [0.0] * count
    if bad_index is not None:
        values[bad_index] = 2.0
    return values


def test_multimodal_completions_rejects_wrong_video_length(tmp_path) -> None:
    r"""The endpoint states the expected clip length before encoding anything."""

    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)
    response = client.post(
        "/v1/multimodal-completions",
        json={"prompt": "hello world", "video": [0.0, 0.5, 0.25]},
    )
    assert response.status_code == 400
    assert "video must have" in response.json()["detail"]


def test_multimodal_completions_rejects_out_of_range_video(tmp_path) -> None:
    r"""A correctly sized clip whose pixels exceed the [0, 1] range is rejected with a specific
    reason."""

    from model.core.model import nexusForCausalLM
    from model.video import VideoConfig

    clip = VideoConfig()
    expected = clip.num_frames * clip.frame_height * clip.frame_width * 3
    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)
    response = client.post(
        "/v1/multimodal-completions",
        json={"prompt": "hello world", "video": _video_values(expected, bad_index=0)},
    )
    assert response.status_code == 400
    assert "video values must be in" in response.json()["detail"]


def test_multimodal_completions_serves_a_video(tmp_path) -> None:
    r"""
    The endpoint encodes the clip, conditions on it and returns tokens.

    A clip occupies 128 language positions, so the engine is built with a context of just prefix
    + prompt + budget. The conditioning quality is `BENCHMARKED` ; what is pinned is the round
    trip.
    """

    from dataclasses import replace as _replace

    from model.core.model import nexusForCausalLM
    from model.video import VideoConfig

    clip = VideoConfig()
    expected = clip.num_frames * clip.frame_height * clip.frame_width * 3
    config = _replace(_config(), model=_replace(_config().model, max_context_length=256))
    model = nexusForCausalLM(config.model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(config, str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)
    response = client.post(
        "/v1/multimodal-completions",
        json={
            "prompt": "hello world",
            "video": _video_values(expected),
            "max_new_tokens": 2,
            "temperature": 0.0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["finish_reason"] == "length"
    assert len(body["generated_ids"]) == 2


def test_multimodal_prompt_over_the_server_limit_is_refused(tmp_path) -> None:
    r"""
    A tokenized prompt over the limit is refused before video encoding.

    The length check runs on the encoded ids, before any vision work.
    """

    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)
    response = client.post(
        "/v1/multimodal-completions",
        json={"prompt": "world " * 150, "video": [0.0]},
    )
    assert response.status_code == 413
    assert "prompt exceeds the server limit" in response.json()["detail"]


def test_multimodal_max_new_tokens_over_the_server_limit_is_refused(tmp_path) -> None:
    r"""A generation budget over the server's output cap is refused with a specific reason."""

    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)
    response = client.post(
        "/v1/multimodal-completions",
        json={"prompt": "hello world", "video": [0.0], "max_new_tokens": 5000},
    )
    assert response.status_code == 400
    assert "max_new_tokens exceeds the server limit" in response.json()["detail"]


def test_model_generate_batched_multi_step_sampling() -> None:
    from model.core.model import nexusForCausalLM

    torch.manual_seed(3)
    model = nexusForCausalLM(_config().model)
    prompts = torch.randint(0, 64, (2, 4))
    for temperature in (0.0, 0.8):
        out = model.generate(prompts, max_new_tokens=4, temperature=temperature, top_p=0.9)
        assert out.shape == (2, 8)


def test_engine_quantized_and_speculative_generation() -> None:
    from inference.batching import GenerationRequest
    from inference.engine.engine import InferenceEngine
    from model.core.model import nexusForCausalLM

    model_config = _config().model
    inference_config = InferenceConfig(block_size=8)
    for quantization in ("none", "int8", "int4"):
        engine = InferenceEngine(
            model_config,
            InferenceConfig(quantization=quantization, block_size=8),
            device="cpu",
        )
        out = engine.generate(torch.randint(0, 64, (1, 4)), max_new_tokens=3, temperature=0.5)
        assert out.shape == (1, 7)
        assert engine.is_quantized == (quantization != "none")
    draft = nexusForCausalLM(model_config)
    inference_config = InferenceConfig(
        block_size=8,
        speculative_enable=True,
        speculative_num_steps=2,
        prefix_cache_enable=False,
        default_dtype="float32",
    )
    engine = InferenceEngine(
        model_config,
        inference_config,
        device="cpu",
        draft_model=draft,
    )
    assert draft.training is False
    assert engine.speculative is not None
    assert engine.speculative.config.num_steps == 2
    out = engine.generate(torch.randint(0, 64, (1, 4)), max_new_tokens=3, temperature=0.0)
    assert out.shape == (1, 7)
    stopped = engine.generate_batch(
        [
            GenerationRequest(
                "stop",
                [1, 2, 3, 4],
                max_new_tokens=3,
                temperature=0.0,
                stop_token_ids=tuple(range(64)),
            )
        ]
    )[0]
    assert stopped.finish_reason == "stop"
    assert len(stopped.generated_ids) == 1
    assert stopped.metadata["paged_cache_bypassed"] is True
    stream_tokens: list[int] = []
    streamed = engine.generate_batch(
        [
            GenerationRequest(
                "speculative-stream",
                [1, 2, 3, 4],
                max_new_tokens=1,
                temperature=0.0,
                stream=True,
                stream_callback=lambda _request_id, token, _position: stream_tokens.append(token),
            )
        ]
    )[0]
    assert len(streamed.generated_ids) == 1
    assert len(stream_tokens) == 1
    context = engine.generate_batch(
        [
            GenerationRequest(
                "speculative-context",
                list(range(1, 126)),
                max_new_tokens=4,
                temperature=0.0,
            )
        ]
    )[0]
    assert context.finish_reason == "context_length"


def test_engine_wires_generation_cache_window_context_and_stream_fallback() -> None:
    from inference.batching import GenerationRequest
    from inference.engine.engine import InferenceEngine
    from model.core.model import nexusForCausalLM

    config = _config()
    attention = replace(config.model.attention, use_sliding_window=True, sliding_window=8)
    model_config = replace(config.model, attention=attention)
    inference_config = replace(
        config.inference,
        default_dtype="float32",
        max_new_tokens=1,
        max_total_tokens=256,
        max_context_length=128,
    )
    engine = InferenceEngine(
        model_config,
        inference_config,
        model=nexusForCausalLM(model_config),
        device="cpu",
    )
    assert engine.cache.max_blocks == 32
    assert engine.cache.sliding_window == 8
    generated = engine.generate(torch.tensor([[1, 2, 3, 4]]))
    assert generated.shape == (1, 5)
    oversized = engine.generate_batch(
        [
            GenerationRequest(
                "context",
                list(range(1, 128)),
                max_new_tokens=2,
                temperature=0.0,
            )
        ]
    )[0]
    assert oversized.finish_reason == "context_length"
    stream_tokens: list[int] = []
    streamed = engine.generate_batch(
        [
            GenerationRequest(
                "stream",
                [1, 2, 3, 4],
                max_new_tokens=1,
                temperature=0.0,
                stream=True,
                stream_callback=lambda _request_id, token, _position: stream_tokens.append(token),
            )
        ]
    )[0]
    assert len(streamed.generated_ids) == 1
    assert len(stream_tokens) == 1


def test_server_reasoning_completion(tmp_path) -> None:
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)
    response = client.post(
        "/v1/completions",
        json={
            "prompt": "hello world",
            "max_new_tokens": 4,
            "temperature": 0.0,
            "reasoning": True,
            "reasoning_max_tokens": 3,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["reasoning"] is not None
    assert len(body["reasoning_ids"]) == 3
    assert len(body["generated_ids"]) == 1
    assert len(body["generated_ids"]) + len(body["reasoning_ids"]) == 4
    assert body["finish_reason"] == "length"
    reuse = client.post(
        "/v1/completions",
        json={
            "prompt": "hello world",
            "max_new_tokens": 1,
            "temperature": 0.0,
            "request_id": "cot-1",
            "reasoning": True,
            "reasoning_max_tokens": 2,
        },
    )
    assert reuse.status_code == 200
    again = client.post(
        "/v1/completions",
        json={
            "prompt": "hello world",
            "max_new_tokens": 1,
            "temperature": 0.0,
            "request_id": "cot-1",
        },
    )
    assert again.status_code == 200


def test_server_reasoning_stream_emits_phase_events(tmp_path) -> None:
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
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
    assert '"phase"' in response.text
    assert "[DONE]" in response.text


def test_server_non_ascii_credentials_are_rejected_not_crashed(tmp_path) -> None:
    r"""A non-ASCII key or credential must return 401, never throw from the digest."""

    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer(), api_key="café-maté")
    client = TestClient(app)
    payload = {"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0}
    assert client.post("/v1/completions", json=payload).status_code == 401
    assert (
        client.post(
            "/v1/completions",
            json=payload,
            headers={"X-API-Key": "café".encode()},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/v1/completions",
            json=payload,
            headers={"Authorization": b"Bearer cafe-mate"},
        ).status_code
        == 401
    )
    ascii_app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer(), api_key="secret")
    ascii_client = TestClient(ascii_app)
    assert (
        ascii_client.post(
            "/v1/completions", json=payload, headers={"X-API-Key": "secret"}
        ).status_code
        == 200
    )


def test_create_app_validates_limits(tmp_path) -> None:
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    for kwargs in (
        {"api_key": ""},
        {"api_key": 5},
        {"max_body_bytes": 0},
        {"max_queue_size": -1},
        {"max_prompt_tokens": 0},
        {"max_output_tokens": -1},
    ):
        with pytest.raises(ValueError):
            create_app(_config(), str(checkpoint), tokenizer=_tokenizer(), **kwargs)


def test_server_shutdown_fails_requests_that_can_no_longer_run(tmp_path) -> None:
    r"""Server shutdown must not leave a client waiting on a future that never completes."""

    import asyncio
    import threading

    import httpx

    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer(), max_queue_size=4)
    entered = threading.Event()
    release = threading.Event()

    def blocking_submit(_request):
        entered.set()
        release.wait(timeout=10)
        raise RuntimeError("engine stopped")

    app.state.engine.submit = blocking_submit

    async def scenario() -> str:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with app.router.lifespan_context(app):
                task = asyncio.create_task(
                    client.post(
                        "/v1/completions",
                        json={"prompt": "hello world", "max_new_tokens": 1, "temperature": 0.0},
                    )
                )
                loop = asyncio.get_running_loop()
                assert await loop.run_in_executor(None, entered.wait, 10)
            try:
                response = await asyncio.wait_for(task, timeout=10)
            except asyncio.TimeoutError:
                return "hung"
            except Exception as exc:  # noqa: BLE001
                return f"raised:{type(exc).__name__}"
            else:
                return f"completed:{response.status_code}"

    try:
        outcome = asyncio.run(scenario())
    finally:
        release.set()
    assert outcome != "hung", "shutdown left the client waiting on an unresolved request"
    assert not app.state.pending
    assert app.state.outstanding_requests == 0


def test_reasoning_and_answer_share_one_token_budget(tmp_path) -> None:
    r"""
    The N cap limits the answer, not each chunk within the two phases.

    The two phases used to draw separate budgets, so a caller setting an N-token cap on a
    request could be billed, streamed and rate-limited for 2N tokens. The two phases now draw
    from one budget, and the caller's larger reasoning budget is clamped rather than respected.
    """
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer())
    client = TestClient(app)

    for cap, requested in ((2, 64), (4, 3), (1, 1)):
        body = client.post(
            "/v1/completions",
            json={
                "prompt": "hello world",
                "max_new_tokens": cap,
                "temperature": 0.0,
                "reasoning": True,
                "reasoning_max_tokens": requested,
            },
        ).json()
        emitted = len(body["generated_ids"]) + len(body["reasoning_ids"])
        assert emitted <= cap, (
            f"cap={cap} reasoning_max_tokens={requested} produced {emitted} tokens"
        )


def test_health_requires_the_api_key_when_one_is_configured(tmp_path) -> None:
    r"""
    `/health` is not a plain liveness probe.

    It names the served model and returns all cache statistics, so letting it unauthenticated
    gives anyone with access to the port a map of capacity, batching and per-model traffic for
    the deployment -- while every other route, even the expensive ones, requires a key.
    """
    from model.core.model import nexusForCausalLM

    model = nexusForCausalLM(_config().model)
    checkpoint = CheckpointManager(tmp_path).save(model, step=1)
    app = create_app(_config(), str(checkpoint), tokenizer=_tokenizer(), api_key="secret")
    client = TestClient(app)

    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"x-api-key": "wrong"}).status_code == 401
    assert client.get("/health", headers={"x-api-key": "secret"}).status_code == 200
    assert client.get("/health", headers={"authorization": "Bearer secret"}).status_code == 200
