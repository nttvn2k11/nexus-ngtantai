r"""
Video encoding for multimodal conditioning.

``VideoEncoder`` turns a clip of frames into a sequence of embedding vectors
in the model language's hidden space. The vision tower is separate from
:class:`~model.core.model.nexusForCausalLM`: video conditioning works by concatenating
the encoder output with token embeddings via ``inputs_embeds`` (or the generated
``prefix_embeds`` parameter), so the language model's parameter formula,
checkpoint, and serving paths are unchanged. The quality of the untrained
vision tower is ``NOT BENCHMARKED``.

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

import torch
import torch.nn.functional as F
from torch import nn

from model.moe.moe import Expert
from model.normalization import RMSNorm

__all__ = [
    "VideoBlock",
    "VideoConfig",
    "VideoEncoder",
    "build_inputs_embeds",
    "prepare_frames",
    "sample_frame_indices",
]


class _EmbeddingModel(Protocol):
    embed_tokens: Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class VideoConfig:
    r"""Architecture and preprocessing configuration for the video encoder."""

    num_frames: int = 8
    frame_height: int = 64
    frame_width: int = 64
    patch_size: int = 16
    embed_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    intermediate_size: int = 1024
    rms_norm_eps: float = 1.0e-6
    dropout: float = 0.0
    frame_sampling: str = "uniform"

    def __post_init__(self) -> None:
        positive_ints = {
            "num_frames": self.num_frames,
            "frame_height": self.frame_height,
            "frame_width": self.frame_width,
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "intermediate_size": self.intermediate_size,
        }
        for name, value in positive_ints.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"video {name} must be a positive integer")
        if self.frame_height % self.patch_size or self.frame_width % self.patch_size:
            raise ValueError("video frame dimensions must be divisible by patch_size")
        if self.embed_dim % self.num_heads:
            raise ValueError("video embed_dim must be divisible by num_heads")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError("video rms_norm_eps must be positive and finite")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("video dropout must be in [0, 1)")
        if self.frame_sampling != "uniform":
            raise ValueError(f"unsupported video frame sampling: {self.frame_sampling}")

    @property
    def patches_per_frame(self) -> int:
        r"""Number of spatial patches in one sampled frame."""

        return (self.frame_height // self.patch_size) * (self.frame_width // self.patch_size)

    @property
    def tokens_per_clip(self) -> int:
        r"""Length of the video prefix measured in model-language positions."""

        return self.num_frames * self.patches_per_frame


def sample_frame_indices(
    total_frames: int,
    num_frames: int,
    strategy: str = "uniform",
) -> list[int]:
    r"""
    Select ``num_frames`` indices from ``total_frames`` evenly spaced.

    Indices always stay in the valid range; a clip shorter than ``num_frames``
    repeats frames instead of erroring, so highlight clips and long videos share
    one preprocessing path.

    """

    if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames <= 0:
        raise ValueError("total_frames must be a positive integer")
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames <= 0:
        raise ValueError("num_frames must be a positive integer")
    if strategy != "uniform":
        raise ValueError(f"unsupported frame sampling strategy: {strategy}")
    if total_frames == 1:
        return [0] * num_frames
    if num_frames == 1:
        return [total_frames // 2]
    step = (total_frames - 1) / (num_frames - 1)
    return [min(total_frames - 1, round(index * step)) for index in range(num_frames)]


class VideoBlock(nn.Module):
    r"""Pre-norm bidirectional attention block for the vision tower."""

    def __init__(self, config: VideoConfig) -> None:
        super().__init__()
        width = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dimension = width // config.num_heads
        self.input_norm = RMSNorm(width, eps=config.rms_norm_eps)
        self.qkv_proj = nn.Linear(width, 3 * width, bias=False)
        self.output_proj = nn.Linear(width, width, bias=False)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.post_norm = RMSNorm(width, eps=config.rms_norm_eps)
        self.mlp = Expert(width, config.intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = hidden_states.shape
        normalized = self.input_norm(hidden_states)
        query, key, value = self.qkv_proj(normalized).chunk(3, dim=-1)
        query = query.view(batch, sequence, self.num_heads, self.head_dimension).transpose(1, 2)
        key = key.view(batch, sequence, self.num_heads, self.head_dimension).transpose(1, 2)
        value = value.view(batch, sequence, self.num_heads, self.head_dimension).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.attention_dropout.p if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch, sequence, width)
        hidden_states = hidden_states + self.attention_dropout(self.output_proj(attended))
        normalized = self.post_norm(hidden_states)
        return hidden_states + self.attention_dropout(self.mlp(normalized))


class VideoEncoder(nn.Module):
    r"""Encode sampled video frames into language-model prefix embeddings."""

    def __init__(self, config: VideoConfig, hidden_size: int) -> None:
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        self.config = config
        self.hidden_size = hidden_size
        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.spatial_position = nn.Parameter(
            torch.zeros(1, 1, config.patches_per_frame, config.embed_dim)
        )
        self.temporal_position = nn.Parameter(
            torch.zeros(1, config.num_frames, 1, config.embed_dim)
        )
        self.blocks = nn.ModuleList(VideoBlock(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.embed_dim, eps=config.rms_norm_eps)
        self.projection = nn.Linear(config.embed_dim, hidden_size, bias=False)
        self.input_dropout = nn.Dropout(config.dropout)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        nn.init.normal_(self.spatial_position, mean=0.0, std=0.02)
        nn.init.normal_(self.temporal_position, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def tokens_per_clip(self) -> int:
        r"""Length of the video prefix measured in model-language positions."""

        return self.config.tokens_per_clip

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        r"""
        Returns embeddings ``[batch, tokens_per_clip, hidden_size]``.

        ``frames`` has shape ``[batch, num_frames, 3, height, width]``, or
        ``[num_frames, 3, height, width]`` for a single clip (encoded as a batch
        of one; the batch dimension always exists in the output). Values are
        floating-point numbers in ``[0, 1]``. Use :func:`prepare_frames` to sample
        and resize a raw clip to this layout.

        """
        config = self.config
        if not isinstance(frames, torch.Tensor):
            raise TypeError("frames must be a torch.Tensor")
        if frames.dim() == 4:
            frames = frames.unsqueeze(0)
        if frames.dim() != 5:
            raise ValueError(
                "frames must have shape [num_frames, 3, height, width] or "
                "[batch, num_frames, 3, height, width]"
            )
        expected = (config.num_frames, 3, config.frame_height, config.frame_width)
        if tuple(frames.shape[1:]) != expected:
            raise ValueError(
                f"frames must match the configured clip {expected}, got {tuple(frames.shape[1:])}"
            )
        if not frames.is_floating_point():
            raise ValueError("frames must be a floating point tensor")
        if not torch.isfinite(frames).all() or bool((frames < 0).any()) or bool((frames > 1).any()):
            raise ValueError("frames must contain finite values in [0, 1]")
        batch, num_frames, _, height, width = frames.shape
        flat = frames.reshape(batch * num_frames, 3, height, width)
        tokens = self.patch_embed(flat).flatten(2).transpose(1, 2)
        tokens = tokens.view(batch, num_frames, config.patches_per_frame, config.embed_dim)
        tokens = tokens + self.spatial_position.to(tokens.dtype)
        tokens = tokens + self.temporal_position.to(tokens.dtype)
        tokens = tokens.reshape(batch, config.tokens_per_clip, config.embed_dim)
        tokens = self.input_dropout(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        return self.projection(self.norm(tokens))


def prepare_frames(video: torch.Tensor, config: VideoConfig) -> torch.Tensor:
    r"""
    Sample and resize a video tensor to the encoder's clip layout.

    Takes ``[frames, 3, height, width]`` for a clip or
    ``[batch, frames, 3, height, width]`` for a batch of clips, with float values
    in ``[0, 1]``. Frames are selected by the configured sampling strategy and
    bilinearly resized to the configured frame size.

    """

    if not isinstance(video, torch.Tensor):
        raise TypeError("video must be a torch.Tensor")
    if video.dim() not in {4, 5}:
        raise ValueError(
            "video must have shape [frames, 3, height, width] or [batch, frames, 3, height, width]"
        )
    if video.size(-3) != 3:
        raise ValueError("video must have three color channels")
    if video.size(-2) < 1 or video.size(-1) < 1:
        raise ValueError("video frames must have positive spatial size")
    if not video.is_floating_point():
        raise ValueError("video must be a floating point tensor in [0, 1]")
    if not torch.isfinite(video).all() or bool((video < 0).any()) or bool((video > 1).any()):
        raise ValueError("video must contain finite values in [0, 1]")
    indices = sample_frame_indices(video.size(-4), config.num_frames, config.frame_sampling)
    index_tensor = torch.tensor(indices, dtype=torch.long, device=video.device)
    if video.dim() == 5:
        sampled = video.index_select(1, index_tensor)
    else:
        sampled = video.index_select(0, index_tensor)
    height, width = sampled.size(-2), sampled.size(-1)
    if (height, width) != (config.frame_height, config.frame_width):
        leading = sampled.shape[:-3]
        flat = sampled.reshape(-1, 3, height, width)
        flat = F.interpolate(
            flat,
            size=(config.frame_height, config.frame_width),
            mode="bilinear",
            align_corners=False,
        ).clamp_(0.0, 1.0)
        sampled = flat.reshape(*leading, 3, config.frame_height, config.frame_width)
    return sampled.contiguous()


def build_inputs_embeds(
    model: nn.Module,
    video_encoder: VideoEncoder,
    video: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    r"""
    Concatenate video prefix embeddings with token embeddings.

    The result goes straight into ``nexusForCausalLM(inputs_embeds=...)``; video
    occupies the first ``VideoEncoder.tokens_per_clip`` positions. During training,
    labels should mask those positions with ``-100``.

    """

    if not hasattr(model, "embed_tokens"):
        raise ValueError("model must expose an embed_tokens module")
    if not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2:
        raise TypeError("input_ids must be a 2D token tensor")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must have dtype torch.long")
    target = next(iter(video_encoder.parameters()), None)
    model_parameter = next(iter(model.parameters()), None)
    if (
        target is not None
        and model_parameter is not None
        and target.device != model_parameter.device
    ):
        raise ValueError("video encoder and language model must be on the same device")
    if model_parameter is not None and input_ids.device != model_parameter.device:
        raise ValueError("input_ids and language model must be on the same device")
    frames = prepare_frames(video, video_encoder.config)
    if target is not None:
        frames = frames.to(device=target.device, dtype=target.dtype)
    video_embeds = video_encoder(frames)
    text_embeds = cast(_EmbeddingModel, model).embed_tokens(input_ids)
    if video_embeds.size(0) != text_embeds.size(0):
        raise ValueError("video batch must match input_ids batch")
    if video_embeds.size(2) != text_embeds.size(2):
        raise ValueError("video encoder output width must match the model hidden size")
    return torch.cat((video_embeds.to(dtype=text_embeds.dtype), text_embeds), dim=1)
