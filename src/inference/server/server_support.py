r"""Request/response schema, middleware, and inference flow for the HTTP server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from model.reasoning import (
    ReasoningConfig,
    build_answer_prompt,
    build_reasoning_prompt,
    split_reasoning_text,
    strip_answer_markers,
)


class CompletionRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int | None = Field(default=None, ge=0)
    temperature: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    request_id: str | None = None
    reasoning: bool | None = Field(
        default=None,
        description="Enable chain-of-thought decoding; None follows the configured default.",
    )
    reasoning_max_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Override the configured reasoning token budget.",
    )


class MultimodalRequest(BaseModel):
    r"""
    A completion request conditioned on an arbitrary subset of the media towers.

    Each media field is a flat list of floats in the layout encoded by its tower; at least one
    field must be present. Prefixes are concatenated in the canonical modality order (image,
    video, audio) before the prompt tokens.
    """

    prompt: str = Field(min_length=1)
    image: list[float] | None = Field(
        default=None,
        description=(
            "Image pixels as a flat list of floats in [0, 1]. "
            "Length must be image_height * image_width * 3."
        ),
    )
    video: list[float] | None = Field(
        default=None,
        description=(
            "Video frames as a flat list of floats in [0, 1]. "
            "Length must be num_frames * frame_height * frame_width * 3."
        ),
    )
    audio: list[float] | None = Field(
        default=None,
        description=(
            "Log-mel spectrogram values as a flat list of finite floats. "
            "Length must be num_mel_bins * num_time_frames."
        ),
    )
    max_new_tokens: int | None = Field(default=None, ge=0)
    temperature: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    request_id: str | None = None


class CompletionResponse(BaseModel):
    request_id: str
    text: str
    generated_ids: list[int]
    finish_reason: str
    reasoning: str | None = None
    reasoning_ids: list[int] | None = None


class _ReasoningEnqueue(Protocol):
    def __call__(
        self,
        prompt_text: str,
        request_id: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stream_callback: Callable[[str, int, int], None] | None = ...,
    ) -> Awaitable[asyncio.Future[Any]]: ...


def _offset_stream_callback(
    callback: Callable[[str, int, int], None],
    offset: int,
) -> Callable[[str, int, int], None]:
    r"""Shifts streamed positions so the second phase can continue the first."""

    def wrapped(request_id: str, token: int, position: int) -> None:
        callback(request_id, token, position + offset)

    return wrapped


def _sse(payload: dict[str, Any]) -> str:
    r"""Formats a single data line of a server-sent event."""

    return f"data: {json.dumps(payload)}\n\n"


async def run_reasoning_flow(
    request: CompletionRequest,
    reasoning_config: ReasoningConfig,
    request_id: str,
    *,
    enqueue: _ReasoningEnqueue,
    tokenizer: Any,
    stream_callback: Callable[[str, int, int], None] | None = None,
    on_phase: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    r"""
    Runs the reasoning phase followed by the answer phase, like two requests to the engine.

    ``enqueue`` and ``tokenizer`` are injected by :func:`create_app` so the processing flow does
    not have to hold closure state. The second prompt extends the first, so the engine's prefix
    cache can reuse the KV blocks of the reasoning phase instead of re-prefilling them.
    """
    if request.max_new_tokens is None or request.temperature is None or request.top_p is None:
        raise ValueError("generation settings must be resolved before reasoning")
    cot_prompt = build_reasoning_prompt(request.prompt, reasoning_config)
    budget = request.max_new_tokens
    reasoning_limit = min(reasoning_config.max_reasoning_tokens, budget)
    stage1 = await enqueue(
        cot_prompt,
        f"{request_id}:reasoning",
        max_new_tokens=reasoning_limit,
        temperature=request.temperature,
        top_p=request.top_p,
        stream_callback=stream_callback,
    )
    reasoning_result = await stage1
    raw_reasoning = tokenizer.decode(reasoning_result.generated_ids)
    trace = split_reasoning_text(raw_reasoning, reasoning_config)
    if trace.used_reasoning and trace.answer:
        return {
            "request_id": request_id,
            "text": trace.answer,
            "generated_ids": reasoning_result.generated_ids,
            "finish_reason": reasoning_result.finish_reason,
            "reasoning": trace.reasoning,
            "reasoning_ids": reasoning_result.generated_ids,
        }
    if on_phase is not None:
        on_phase("answer")
    answer_callback = stream_callback
    if stream_callback is not None:
        answer_callback = _offset_stream_callback(
            stream_callback,
            len(reasoning_result.generated_ids),
        )
    answer_prompt = build_answer_prompt(cot_prompt, raw_reasoning, reasoning_config)
    stage2 = await enqueue(
        answer_prompt,
        f"{request_id}:answer",
        max_new_tokens=max(0, budget - len(reasoning_result.generated_ids)),
        temperature=request.temperature,
        top_p=request.top_p,
        stream_callback=answer_callback,
    )
    answer_result = await stage2
    return {
        "request_id": request_id,
        "text": strip_answer_markers(
            tokenizer.decode(answer_result.generated_ids),
            reasoning_config,
        ),
        "generated_ids": answer_result.generated_ids,
        "finish_reason": answer_result.finish_reason,
        "reasoning": trace.reasoning if trace.used_reasoning else raw_reasoning.strip(),
        "reasoning_ids": reasoning_result.generated_ids,
    }


def _fail_pending(pending: dict[str, asyncio.Future[Any]], reason: str) -> int:
    r"""
    Fails every pending request that has not finished so that no client waits forever.

    Returns the number of futures marked failed.
    """

    failed = 0
    for request_id, future in tuple(pending.items()):
        if not future.done():
            future.set_exception(RuntimeError(reason))
            failed += 1
        pending.pop(request_id, None)
    return failed


class _RequestBodyTooLargeError(Exception):
    pass


class _BodySizeLimitMiddleware:
    def __init__(self, app: Any, *, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", ())}
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = 0
            if declared_size > self.max_body_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": f"request body exceeds {self.max_body_bytes} bytes"},
                )
                await response(scope, receive, send)
                return
        received = 0
        response_started = False

        async def limited_receive() -> Any:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise _RequestBodyTooLargeError
            return message

        async def tracked_send(message: Any) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _RequestBodyTooLargeError:
            if response_started:
                raise
            response = JSONResponse(
                status_code=413,
                content={"detail": f"request body exceeds {self.max_body_bytes} bytes"},
            )
            await response(scope, receive, send)
