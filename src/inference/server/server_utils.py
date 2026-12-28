"""Pure helpers for the server: request normalization and input media building."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import torch
from fastapi import HTTPException

from inference.server.server_support import CompletionRequest
from model.reasoning import ReasoningConfig


def _unit_range(values: list[float], modality: str) -> None:
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise HTTPException(
            status_code=400,
            detail=f"{modality} values must be in [0, 1]",
        )


def build_multimodal_media(
    request: Any,
    image_config: Any,
    video_config: Any,
    audio_config: Any,
) -> dict[str, list[torch.Tensor]]:
    media: dict[str, list[torch.Tensor]] = {}
    if request.image is not None:
        expected = image_config.image_height * image_config.image_width * 3
        if len(request.image) != expected:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"image must have {expected} values "
                    f"({image_config.image_height}x{image_config.image_width}x3), "
                    f"got {len(request.image)}"
                ),
            )
        _unit_range(request.image, "image")
        media["image"] = [
            torch.tensor(request.image, dtype=torch.float32).reshape(
                1,
                3,
                image_config.image_height,
                image_config.image_width,
            )
        ]
    if request.video is not None:
        expected_length = (
            video_config.num_frames * video_config.frame_height * video_config.frame_width * 3
        )
        if len(request.video) != expected_length:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"video must have {expected_length} values "
                    f"({video_config.num_frames} frames of "
                    f"{video_config.frame_height}x{video_config.frame_width}x3), "
                    f"got {len(request.video)}"
                ),
            )
        _unit_range(request.video, "video")
        media["video"] = [
            torch.tensor(request.video, dtype=torch.float32).reshape(
                1,
                video_config.num_frames,
                3,
                video_config.frame_height,
                video_config.frame_width,
            )
        ]
    if request.audio is not None:
        expected = audio_config.num_mel_bins * audio_config.num_time_frames
        if len(request.audio) != expected:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"audio must have {expected} values "
                    f"({audio_config.num_mel_bins} mel bins of "
                    f"{audio_config.num_time_frames} frames), "
                    f"got {len(request.audio)}"
                ),
            )
        if any(not math.isfinite(value) for value in request.audio):
            raise HTTPException(
                status_code=400,
                detail="audio must contain finite values",
            )
        media["audio"] = [
            torch.tensor(request.audio, dtype=torch.float32).reshape(
                1,
                audio_config.num_mel_bins,
                audio_config.num_time_frames,
            )
        ]
    return media


def resolve_request(
    request: CompletionRequest,
    engine: Any,
    output_limit: int,
) -> CompletionRequest:
    values = dict(request)
    if values["max_new_tokens"] is None:
        values["max_new_tokens"] = engine.inference_config.max_new_tokens
    if values["temperature"] is None:
        values["temperature"] = engine.inference_config.temperature
    if values["top_p"] is None:
        values["top_p"] = engine.inference_config.top_p
    resolved = CompletionRequest(**values)
    if resolved.max_new_tokens is None or resolved.temperature is None or resolved.top_p is None:
        raise ValueError("generation defaults could not be resolved")
    if resolved.max_new_tokens > output_limit:
        raise HTTPException(
            status_code=400,
            detail=f"max_new_tokens exceeds the server limit of {output_limit}",
        )
    return resolved


def resolve_reasoning_config(
    request: CompletionRequest,
    config: Any,
    output_limit: int,
) -> ReasoningConfig | None:
    base = getattr(config, "reasoning", ReasoningConfig())
    enabled = base.enable if request.reasoning is None else request.reasoning
    if not enabled:
        return None
    if request.reasoning_max_tokens is not None and request.reasoning_max_tokens > output_limit:
        raise HTTPException(
            status_code=400,
            detail=f"reasoning_max_tokens exceeds the server limit of {output_limit}",
        )
    budget = min(
        base.max_reasoning_tokens
        if request.reasoning_max_tokens is None
        else request.reasoning_max_tokens,
        output_limit,
    )
    return replace(base, enable=True, max_reasoning_tokens=budget)
