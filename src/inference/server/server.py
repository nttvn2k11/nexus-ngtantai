"""HTTP inference server built on FastAPI."""

from __future__ import annotations

import asyncio
import itertools
import secrets
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from inference.batching import GenerationRequest
from inference.engine.engine import build_inference_engine
from inference.lookahead import LookaheadConfig
from inference.server.server_support import (
    CompletionRequest,
    CompletionResponse,
    MultimodalRequest,
    _BodySizeLimitMiddleware,
    _fail_pending,
    _sse,
    run_reasoning_flow,
)
from inference.server.server_utils import (
    build_multimodal_media,
    resolve_reasoning_config,
    resolve_request,
)
from model.config import nexusConfig
from model.multimodal import MultimodalConfig, MultimodalEncoder
from model.reasoning import (
    ReasoningConfig,
)
from model.video import VideoConfig

RESERVATION_TTL_SECONDS = 300.0
RESERVATION_REAPER_INTERVAL_SECONDS = 30.0


def _stuck_reservation_ids(reserved_at: dict[str, float], now: float, ttl: float) -> list[str]:
    """Returns request_ids that have been reserved beyond TTL without being released."""
    return [
        request_id for request_id, reserved_time in reserved_at.items() if now - reserved_time > ttl
    ]


def create_app(
    config: nexusConfig,
    checkpoint: str | None = None,
    *,
    tokenizer: Any | None = None,
    device: str | None = None,
    api_key: str | None = None,
    max_prompt_tokens: int | None = None,
    max_body_bytes: int = 16 * 1024 * 1024,
    max_output_tokens: int | None = None,
    max_queue_size: int = 128,
    max_stream_buffer: int | None = None,
    lookahead: LookaheadConfig | None = None,
) -> FastAPI:
    """Creates a FastAPI app serving the configured model."""

    if api_key is not None and (not isinstance(api_key, str) or not api_key):
        raise ValueError("api_key must be a non-empty string")
    for name, value in (
        ("max_body_bytes", max_body_bytes),
        ("max_queue_size", max_queue_size),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if max_prompt_tokens is not None and (
        not isinstance(max_prompt_tokens, int)
        or isinstance(max_prompt_tokens, bool)
        or max_prompt_tokens <= 0
    ):
        raise ValueError("max_prompt_tokens must be a positive integer when provided")
    if max_output_tokens is not None and (
        not isinstance(max_output_tokens, int)
        or isinstance(max_output_tokens, bool)
        or max_output_tokens < 0
    ):
        raise ValueError("max_output_tokens must be a non-negative integer when provided")
    if max_stream_buffer is not None and (
        not isinstance(max_stream_buffer, int)
        or isinstance(max_stream_buffer, bool)
        or max_stream_buffer <= 0
    ):
        raise ValueError("max_stream_buffer must be a positive integer when provided")
    stream_buffer_size = max_stream_buffer if max_stream_buffer is not None else max_queue_size

    app_name = getattr(config, "name", None) or "nexus"

    @asynccontextmanager
    async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
        await _start_queue_worker()
        try:
            yield
        finally:
            await _stop_services()

    app = FastAPI(title="nexus", version=app_name, lifespan=_lifespan)
    app.add_middleware(_BodySizeLimitMiddleware, max_body_bytes=max_body_bytes)
    engine = build_inference_engine(
        config,
        checkpoint=checkpoint,
        tokenizer=tokenizer,
        device=device,
        lookahead=lookahead,
    )
    prompt_limit = max_prompt_tokens or engine.max_context
    output_limit = max_output_tokens
    if output_limit is None:
        output_limit = engine.inference_config.max_new_tokens
    request_ids = itertools.count(1)
    request_queue: asyncio.Queue[GenerationRequest] = asyncio.Queue(maxsize=max_queue_size)
    app.state.engine = engine
    app.state.request_queue = request_queue
    app.state.api_key_enabled = api_key is not None
    app.state.max_prompt_tokens = prompt_limit
    app.state.max_body_bytes = max_body_bytes
    app.state.max_output_tokens = output_limit
    app.state.max_queue_size = max_queue_size
    app.state.outstanding_requests = 0
    pending: dict[str, asyncio.Future[Any]] = {}
    reserved_ids: set[str] = set()
    reserved_at: dict[str, float] = {}
    bridge_tasks: set[asyncio.Task[None]] = set()
    app.state.pending = pending
    app.state.reserved_ids = reserved_ids
    app.state.reserved_at = reserved_at
    app.state.bridge_tasks = bridge_tasks
    worker_task: asyncio.Task[None] | None = None
    reaper_task: asyncio.Task[None] | None = None
    outstanding_requests = 0

    def _acquire_request_slot() -> None:
        nonlocal outstanding_requests
        if outstanding_requests >= max_queue_size:
            raise HTTPException(status_code=429, detail="completion queue is full")
        outstanding_requests += 1
        app.state.outstanding_requests = outstanding_requests

    def _release_request_slot() -> None:
        nonlocal outstanding_requests
        outstanding_requests = max(0, outstanding_requests - 1)
        app.state.outstanding_requests = outstanding_requests

    async def _ensure_queue_worker() -> None:
        nonlocal worker_task
        if worker_task is None or worker_task.done():
            worker_task = asyncio.create_task(_queue_worker(), name="nexus-request-queue")
            app.state.worker_task = worker_task

    def _pending_response_future(request_id: str) -> Any:
        response_future = pending.get(request_id)
        if response_future is not None and not response_future.done():
            return response_future
        return None

    multimodal_encoder: Any = None
    multimodal_encoder_key: Any = None
    multimodal_encoder_lock = threading.Lock()

    def _get_multimodal_encoder(multimodal_config: Any, video_config: Any) -> Any:
        nonlocal multimodal_encoder, multimodal_encoder_key
        key = (multimodal_config, video_config)
        with multimodal_encoder_lock:
            if multimodal_encoder is None or multimodal_encoder_key != key:
                encoder = MultimodalEncoder(
                    multimodal_config,
                    hidden_size=engine.model_config.hidden_size,
                    video=video_config,
                ).to(engine.device)
                encoder.eval()
                multimodal_encoder = encoder
                multimodal_encoder_key = key
            return multimodal_encoder

    async def _resolve_engine_future(
        request: GenerationRequest,
        engine_future: Any,
    ) -> None:
        """Copies results from worker thread into the event loop future."""

        try:
            try:
                result = await asyncio.wrap_future(engine_future)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                response_future = _pending_response_future(request.request_id)
                if response_future is not None:
                    response_future.set_exception(exc)
            else:
                response_future = _pending_response_future(request.request_id)
                if response_future is not None:
                    response_future.set_result(result)
        finally:
            pending.pop(request.request_id, None)
            _release_request_slot()

    def _track_bridge(task: asyncio.Task[None]) -> None:
        bridge_tasks.add(task)
        task.add_done_callback(bridge_tasks.discard)

    async def _queue_worker() -> None:
        while True:
            request = await request_queue.get()
            slot_owned = True
            try:
                future = await asyncio.to_thread(engine.submit, request)
                _track_bridge(
                    asyncio.create_task(
                        _resolve_engine_future(request, future),
                        name=f"nexus-result-{request.request_id}",
                    )
                )
                slot_owned = False
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                response_future = pending.pop(request.request_id, None)
                if response_future is not None and not response_future.done():
                    response_future.set_exception(exc)
            finally:
                if slot_owned:
                    _release_request_slot()
                request_queue.task_done()

    async def _reservation_reaper() -> None:
        """Releases request_ids held too long without completing.

        If the ASGI server skips ``aclose`` of a stream generator, ``finally`` does
        not run and ``reserved_ids`` keeps IDs forever. The reaper periodically evicts
        IDs past TTL so later retries are not rejected as duplicates.
        """

        while True:
            await asyncio.sleep(RESERVATION_REAPER_INTERVAL_SECONDS)
            now = time.monotonic()
            for request_id in _stuck_reservation_ids(reserved_at, now, RESERVATION_TTL_SECONDS):
                _release(request_id)

    async def _start_queue_worker() -> None:
        nonlocal worker_task, reaper_task
        worker_task = asyncio.create_task(_queue_worker(), name="nexus-request-queue")
        app.state.worker_task = worker_task
        if reaper_task is None or reaper_task.done():
            reaper_task = asyncio.create_task(
                _reservation_reaper(), name="nexus-reservation-reaper"
            )
            app.state.reaper_task = reaper_task

    async def _stop_services() -> None:
        nonlocal worker_task, reaper_task, outstanding_requests
        if reaper_task is not None:
            reaper_task.cancel()
            await asyncio.gather(reaper_task, return_exceptions=True)
            reaper_task = None
            app.state.reaper_task = None
        if worker_task is not None:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
            worker_task = None
        if bridge_tasks:
            for task in tuple(bridge_tasks):
                task.cancel()
            await asyncio.gather(*tuple(bridge_tasks), return_exceptions=True)
            bridge_tasks.clear()
        while not request_queue.empty():
            try:
                request_queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover
                break
            request_queue.task_done()
        _fail_pending(pending, "server is shutting down")
        reserved_ids.clear()
        reserved_at.clear()
        outstanding_requests = 0
        app.state.outstanding_requests = 0
        await asyncio.to_thread(engine.stop_scheduler)

    def _tokenizer_ready() -> bool:
        tokenizer = engine.tokenizer
        return bool(
            tokenizer is not None
            and callable(getattr(tokenizer, "encode", None))
            and callable(getattr(tokenizer, "decode", None))
        )

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        _authorize(request)
        tokenizer_ready = _tokenizer_ready()
        return {
            "status": "ok" if tokenizer_ready else "degraded",
            "ready": tokenizer_ready,
            "tokenizer_ready": tokenizer_ready,
            "model": app_name,
            "cache": engine.cache_stats(),
        }

    def _authorize(request: Request) -> None:
        if api_key is None:
            return
        supplied = request.headers.get("x-api-key")
        authorization = request.headers.get("authorization", "")
        scheme, separator, credentials = authorization.partition(" ")
        if supplied is None and separator and scheme.lower() == "bearer":
            supplied = credentials
        if supplied is None or not secrets.compare_digest(
            supplied.encode("utf-8"),
            api_key.encode("utf-8"),
        ):
            raise HTTPException(
                status_code=401,
                detail="invalid API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def _require_tokenizer() -> Any:
        tokenizer = engine.tokenizer
        if not _tokenizer_ready():
            raise HTTPException(
                status_code=503,
                detail="no usable tokenizer is configured for this server",
            )
        return tokenizer

    def _reserve(request_id: str) -> None:
        if request_id in pending or request_id in reserved_ids:
            raise HTTPException(status_code=409, detail=f"request_id already active: {request_id}")
        reserved_ids.add(request_id)
        reserved_at[request_id] = time.monotonic()

    def _release(request_id: str) -> None:
        reserved_ids.discard(request_id)
        reserved_at.pop(request_id, None)

    def _release_when_generated(future: asyncio.Future[Any], request_id: str) -> None:
        """Releases the ID when generation ends, regardless of stream state.

        The hold protects against a duplicate ID arriving while generation is in
        progress, so its lifetime is generation, not SSE stream. Only releasing it in
        the generator's ``finally`` makes correctness depend on the ASGI server closing
        that generator: when ``send`` raises, Starlette may drop it without ``aclose``,
        ``finally`` never runs, and the ID stays held for the process lifetime -- every
        later retry with that ID is rejected as a duplicate. ``_release`` is a discard,
        so releasing from both places is safe.
        """

        future.add_done_callback(lambda _finished: _release(request_id))

    async def _enqueue(
        prompt_text: str,
        request_id: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stream_callback: Callable[[str, int, int], None] | None = None,
    ) -> asyncio.Future[Any]:
        prompt_ids = _require_tokenizer().encode(prompt_text)
        if not prompt_ids:
            raise HTTPException(status_code=400, detail="prompt encoded to zero tokens")
        if len(prompt_ids) > prompt_limit:
            raise HTTPException(
                status_code=413,
                detail=f"prompt exceeds the server limit of {prompt_limit} tokens",
            )
        return await _enqueue_ids(
            list(prompt_ids),
            request_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stream_callback=stream_callback,
        )

    async def _enqueue_ids(
        prompt_ids: list[int],
        request_id: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        prefix_embeds: Any | None = None,
        stream_callback: Callable[[str, int, int], None] | None = None,
    ) -> asyncio.Future[Any]:
        """Queues an already-encoded request and returns the future it will resolve.

        The request slot is returned by the future-resolving bridge, so only the error
        branches return it here. Returning twice would drain the backpressure counter
        at double speed, and the configured ``max_queue_size`` becomes twice the
        actual number of generations accepted.
        """

        if request_id in pending:
            raise HTTPException(status_code=409, detail=f"request_id already active: {request_id}")
        _acquire_request_slot()
        try:
            response_future = asyncio.get_running_loop().create_future()
            pending[request_id] = response_future
            await _ensure_queue_worker()
            generation_request = GenerationRequest(
                request_id=request_id,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stream_callback=stream_callback,
                **({"prefix_embeds": prefix_embeds} if prefix_embeds is not None else {}),
            )
            request_queue.put_nowait(generation_request)
            return response_future
        except asyncio.QueueFull as exc:
            pending.pop(request_id, None)
            _release_request_slot()
            raise HTTPException(status_code=429, detail="completion queue is full") from exc
        except Exception:
            pending.pop(request_id, None)
            _release_request_slot()
            raise

    async def _submit(
        request: CompletionRequest,
        stream_callback: Callable[[str, int, int], None] | None = None,
    ) -> tuple[str, asyncio.Future[Any]]:
        _require_tokenizer()
        if request.max_new_tokens is None or request.temperature is None or request.top_p is None:
            raise ValueError("generation settings must be resolved before submission")
        request_id = request.request_id or f"request-{next(request_ids)}"
        _reserve(request_id)
        try:
            response_future = await _enqueue(
                request.prompt,
                request_id,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                stream_callback=stream_callback,
            )
        except Exception:
            _release(request_id)
            raise
        return request_id, response_future

    @app.post(
        "/v1/multimodal-completions",
        response_model=CompletionResponse,
        dependencies=[Depends(_authorize)],
    )
    async def multimodal_completions(request: MultimodalRequest) -> CompletionResponse:
        tokenizer = _require_tokenizer()
        _acquire_request_slot()
        try:
            prompt_ids = tokenizer.encode(request.prompt)
            if not prompt_ids:
                raise HTTPException(status_code=400, detail="prompt encoded to zero tokens")
            if len(prompt_ids) > prompt_limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"prompt exceeds the server limit of {prompt_limit} tokens",
                )
            if request.max_new_tokens is None:
                request.max_new_tokens = engine.inference_config.max_new_tokens
            if request.temperature is None:
                request.temperature = engine.inference_config.temperature
            if request.top_p is None:
                request.top_p = engine.inference_config.top_p
            if request.max_new_tokens > output_limit:
                raise HTTPException(
                    status_code=400,
                    detail=f"max_new_tokens exceeds the server limit of {output_limit}",
                )
            if request.image is None and request.video is None and request.audio is None:
                raise HTTPException(
                    status_code=400,
                    detail="at least one of image, video, or audio must be provided",
                )
            import torch

            video_config = getattr(config, "video", None) or VideoConfig()
            multimodal_config = getattr(config, "multimodal", None) or MultimodalConfig()
            image_config = multimodal_config.image
            audio_config = multimodal_config.audio

            media = await asyncio.to_thread(
                build_multimodal_media, request, image_config, video_config, audio_config
            )

            def _encode_prefix() -> Any:
                encoder = _get_multimodal_encoder(multimodal_config, video_config)
                with torch.inference_mode():
                    return encoder.prefix_embeddings(
                        {
                            modality: [tensor.to(engine.device) for tensor in tensors]
                            for modality, tensors in media.items()
                        }
                    )

            prefix_embeds = await asyncio.to_thread(_encode_prefix)
            prefix_length = prefix_embeds.size(1)
            if prefix_length + len(prompt_ids) + request.max_new_tokens > engine.max_context:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        "media prefix plus prompt plus max_new_tokens exceeds the "
                        f"server limit of {engine.max_context} tokens"
                    ),
                )
            request_id = request.request_id or f"request-{next(request_ids)}"
            _reserve(request_id)
            try:
                multimodal_request = GenerationRequest(
                    request_id=request_id,
                    prompt_ids=list(prompt_ids),
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    prefix_embeds=prefix_embeds,
                )
                result = await asyncio.to_thread(
                    lambda: engine.generate_batch([multimodal_request])[0]
                )
            finally:
                _release(request_id)
            text = tokenizer.decode(result.generated_ids)
            return CompletionResponse(
                request_id=result.request_id,
                text=text,
                generated_ids=result.generated_ids,
                finish_reason=result.finish_reason,
            )
        finally:
            _release_request_slot()

    @app.post(
        "/v1/completions",
        response_model=CompletionResponse,
        dependencies=[Depends(_authorize)],
    )
    async def completions(request: CompletionRequest) -> CompletionResponse:
        request = resolve_request(request, engine, output_limit)
        tokenizer = _require_tokenizer()
        reasoning_config = resolve_reasoning_config(request, config, output_limit)
        if reasoning_config is not None:
            request_id = request.request_id or f"request-{next(request_ids)}"
            _reserve(request_id)
            try:
                payload = await run_reasoning_flow(
                    request,
                    reasoning_config,
                    request_id,
                    enqueue=_enqueue,
                    tokenizer=tokenizer,
                )
            finally:
                _release(request_id)
            return CompletionResponse(**payload)
        request_id, response_future = await _submit(request)
        try:
            result = await response_future
        finally:
            _release(request_id)
        text = tokenizer.decode(result.generated_ids)
        return CompletionResponse(
            request_id=result.request_id,
            text=text,
            generated_ids=result.generated_ids,
            finish_reason=result.finish_reason,
        )

    @app.post(
        "/v1/completions/stream",
        dependencies=[Depends(_authorize)],
    )
    async def completions_stream(request: CompletionRequest) -> StreamingResponse:
        request = resolve_request(request, engine, output_limit)
        reasoning_config = resolve_reasoning_config(request, config, output_limit)
        if reasoning_config is None:
            return await _plain_stream(request)
        return _reasoning_stream(request, reasoning_config)

    async def _plain_stream(request: CompletionRequest) -> StreamingResponse:
        """Stream a regular completion as server-sent events."""

        tokenizer = _require_tokenizer()
        token_queue: asyncio.Queue[tuple[int, int]] = asyncio.Queue(maxsize=stream_buffer_size)
        overflowed = False
        loop = asyncio.get_running_loop()

        def on_token(_request_id: str, token: int, position: int) -> None:
            def enqueue() -> None:
                nonlocal overflowed
                try:
                    token_queue.put_nowait((token, position))
                except asyncio.QueueFull:
                    overflowed = True

            try:
                loop.call_soon_threadsafe(enqueue)
            except RuntimeError:
                return

        request_id, response_future = await _submit(request, stream_callback=on_token)
        _release_when_generated(response_future, request_id)

        async def _events() -> AsyncIterator[str]:
            async def _await_future(fut: asyncio.Future[Any]) -> Any:
                return await fut

            result_task = asyncio.ensure_future(_await_future(response_future))
            token_task = asyncio.create_task(token_queue.get())
            try:
                while True:
                    done, _ = await asyncio.wait(
                        {result_task, token_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if overflowed:
                        raise RuntimeError("stream consumer is too slow")
                    if token_task in done:
                        token, position = token_task.result()
                        yield _sse(
                            {
                                "request_id": request_id,
                                "token": token,
                                "position": position,
                            }
                        )
                        if result_task not in done:
                            token_task = asyncio.create_task(token_queue.get())
                            continue
                    if result_task in done:
                        if overflowed:
                            raise RuntimeError("stream consumer is too slow")
                        result = result_task.result()
                        while not token_queue.empty():
                            token, position = token_queue.get_nowait()
                            event = {
                                "request_id": request_id,
                                "token": token,
                                "position": position,
                            }
                            yield _sse(event)
                        final_event = {
                            "request_id": request_id,
                            "text": tokenizer.decode(result.generated_ids),
                            "generated_ids": result.generated_ids,
                            "finish_reason": result.finish_reason,
                        }
                        yield _sse(final_event)
                        yield "event: end\ndata: [DONE]\n\n"
                        break
            finally:
                _release(request_id)
                for task in (result_task, token_task):
                    if not task.done():
                        task.cancel()

        return StreamingResponse(_events(), media_type="text/event-stream")

    def _reasoning_stream(
        request: CompletionRequest,
        reasoning_config: ReasoningConfig,
    ) -> StreamingResponse:
        """Streams a chain-of-thought completion, labeling events with phase."""

        tokenizer = _require_tokenizer()
        request_id = request.request_id or f"request-{next(request_ids)}"
        _reserve(request_id)
        event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=stream_buffer_size)
        overflowed = False
        loop = asyncio.get_running_loop()
        phase = {"name": "reasoning"}

        def on_stage_token(_request_id: str, token: int, position: int) -> None:
            event = {
                "request_id": request_id,
                "token": token,
                "position": position,
                "phase": phase["name"],
            }

            def enqueue() -> None:
                nonlocal overflowed
                try:
                    event_queue.put_nowait({"type": "token", "event": event})
                except asyncio.QueueFull:
                    overflowed = True

            try:
                loop.call_soon_threadsafe(enqueue)
            except RuntimeError:
                return

        async def _producer() -> None:
            try:
                payload = await run_reasoning_flow(
                    request,
                    reasoning_config,
                    request_id,
                    enqueue=_enqueue,
                    tokenizer=tokenizer,
                    stream_callback=on_stage_token,
                    on_phase=lambda name: phase.update(name=name),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                payload = {"request_id": request_id, "error": f"{type(exc).__name__}: {exc}"}
            await event_queue.put({"type": "final", "payload": payload})

        producer = asyncio.create_task(_producer(), name=f"nexus-cot-{request_id}")
        _track_bridge(producer)
        producer.add_done_callback(lambda _finished: _release(request_id))

        async def _reasoning_events() -> AsyncIterator[str]:
            try:
                while True:
                    if overflowed:
                        raise RuntimeError("stream consumer is too slow")
                    item = await event_queue.get()
                    if item["type"] == "token":
                        yield _sse(item["event"])
                        continue
                    yield _sse(item["payload"])
                    yield "event: end\ndata: [DONE]\n\n"
                    break
            finally:
                _release(request_id)
                if not producer.done():
                    producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)

        return StreamingResponse(_reasoning_events(), media_type="text/event-stream")

    return app


__all__ = ["CompletionRequest", "CompletionResponse", "create_app", "run_reasoning_flow"]
