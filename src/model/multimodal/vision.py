r"""Image encoding: configuration, VisionBlock, and ImageEncoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from model.moe.moe import Expert
from model.multimodal.common import _validate_positive_int
from model.normalization import RMSNorm


class VisionBlock(nn.Module):
    r"""
    Pre-norm bidirectional attention block shared by the vision towers.

    Patch tokens of a media item attend to each other with no causal mask: the
    towers are encoders, and a causal mask would bind a patch's representation to
    the sampling order of frames or time axes of the spectrogram for no reason. The
    feed-forward is the only SwiGLU expert the language model's MLPs use, so the
    two stacks share an activation convention.
    """

    def __init__(
        self,
        width: int,
        num_heads: int,
        intermediate_size: int,
        *,
        dropout: float = 0.0,
        rms_norm_eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        _validate_positive_int("vision width", width)
        _validate_positive_int("vision num_heads", num_heads)
        _validate_positive_int("vision intermediate_size", intermediate_size)
        if width % num_heads:
            raise ValueError("vision width must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dimension = width // num_heads
        self.input_norm = RMSNorm(width, eps=rms_norm_eps)
        self.qkv_proj = nn.Linear(width, 3 * width, bias=False)
        self.output_proj = nn.Linear(width, width, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.post_norm = RMSNorm(width, eps=rms_norm_eps)
        self.mlp = Expert(width, intermediate_size)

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


def _validate_tower_geometry(config: Any, *, label: str) -> None:
    r"""Checks shared by every vision/audio tower configuration."""

    positive_ints = {
        "embed_dim": config.embed_dim,
        "num_layers": config.num_layers,
        "num_heads": config.num_heads,
        "intermediate_size": config.intermediate_size,
    }
    for name, value in positive_ints.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} {name} must be a positive integer")
    if config.embed_dim % config.num_heads:
        raise ValueError(f"{label} embed_dim must be divisible by num_heads")
    if not math.isfinite(config.rms_norm_eps) or config.rms_norm_eps <= 0:
        raise ValueError(f"{label} rms_norm_eps must be positive and finite")
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError(f"{label} dropout must be in [0, 1)")


@dataclass(frozen=True)
class ImageConfig:
    r"""Architecture and preprocessing configuration for the image encoder."""

    image_height: int = 224
    image_width: int = 224
    patch_size: int = 16
    embed_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    intermediate_size: int = 1024
    rms_norm_eps: float = 1.0e-6
    dropout: float = 0.0

    def __post_init__(self) -> None:
        _validate_tower_geometry(self, label="image")
        for name in ("image_height", "image_width", "patch_size"):
            _validate_positive_int(f"image {name}", getattr(self, name))
        if self.image_height % self.patch_size or self.image_width % self.patch_size:
            raise ValueError("image dimensions must be divisible by patch_size")

    @property
    def patch_rows(self) -> int:
        """Patch-grid height of an image."""

        return self.image_height // self.patch_size

    @property
    def patch_columns(self) -> int:
        """Patch-grid width of an image."""

        return self.image_width // self.patch_size

    @property
    def patches_per_image(self) -> int:
        r"""Number of spatial patches in one image."""

        return self.patch_rows * self.patch_columns

    @property
    def tokens_per_image(self) -> int:
        r"""Length of the image prefix measured in language-model positions."""

        return self.patches_per_image


def prepare_images(images: torch.Tensor, config: ImageConfig) -> torch.Tensor:
    r"""
    Resizes a batch of images to the layout the encoder expects.

    Takes ``[3, height, width]`` for a single image or ``[batch, 3, height, width]``
    for a batch, with float values in ``[0, 1]``. Images already at the configured
    size are returned intact; any other size is resized with bilinear, so raw and
    preprocessed inputs share one path.
    """

    if not isinstance(images, torch.Tensor):
        raise TypeError("images must be a torch.Tensor")
    if images.dim() not in {3, 4}:
        raise ValueError("images must have shape [3, height, width] or [batch, 3, height, width]")
    if images.size(-3) != 3:
        raise ValueError("images must have three color channels")
    if images.size(-2) < 1 or images.size(-1) < 1:
        raise ValueError("images must have positive spatial size")
    if not images.is_floating_point():
        raise ValueError("images must be a floating point tensor in [0, 1]")
    if not torch.isfinite(images).all() or bool((images < 0).any()) or bool((images > 1).any()):
        raise ValueError("images must contain finite values in [0, 1]")
    height, width = images.size(-2), images.size(-1)
    if (height, width) == (config.image_height, config.image_width):
        return images.contiguous()
    leading = images.shape[:-3]
    flat = images.reshape(-1, 3, height, width)
    flat = F.interpolate(
        flat,
        size=(config.image_height, config.image_width),
        mode="bilinear",
        align_corners=False,
    ).clamp_(0.0, 1.0)
    return flat.reshape(*leading, 3, config.image_height, config.image_width).contiguous()


class ImageEncoder(nn.Module):
    r"""Encodes static images into prefix embeddings for the language model."""

    def __init__(self, config: ImageConfig, hidden_size: int) -> None:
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
        self.row_position = nn.Parameter(
            torch.zeros(1, config.image_height // config.patch_size, 1, config.embed_dim)
        )
        self.column_position = nn.Parameter(
            torch.zeros(1, 1, config.image_width // config.patch_size, config.embed_dim)
        )
        self.blocks = nn.ModuleList(
            VisionBlock(
                config.embed_dim,
                config.num_heads,
                config.intermediate_size,
                dropout=config.dropout,
                rms_norm_eps=config.rms_norm_eps,
            )
            for _ in range(config.num_layers)
        )
        self.norm = RMSNorm(config.embed_dim, eps=config.rms_norm_eps)
        self.projection = nn.Linear(config.embed_dim, hidden_size, bias=False)
        self.input_dropout = nn.Dropout(config.dropout)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        nn.init.normal_(self.row_position, mean=0.0, std=0.02)
        nn.init.normal_(self.column_position, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def tokens_per_image(self) -> int:
        r"""Length of the image prefix measured in language-model positions."""

        return self.config.tokens_per_image

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        r"""
        Returns ``[batch, tokens_per_image, hidden_size]`` embeddings.

        ``images`` has shape ``[3, height, width]``, or ``[batch, 3, height, width]``
        for a batch (encoded as a batch of one; the batch dimension in the output
        always exists). Values are floating point numbers in ``[0, 1]``. Use
        :func:`prepare_images` to resize raw images to this layout.
        """

        config = self.config
        if not isinstance(images, torch.Tensor):
            raise TypeError("images must be a torch.Tensor")
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.dim() != 4:
            raise ValueError(
                "images must have shape [3, height, width] or [batch, 3, height, width]"
            )
        expected = (3, config.image_height, config.image_width)
        if tuple(images.shape[1:]) != expected:
            raise ValueError(
                f"images must match the configured size {expected}, got {tuple(images.shape[1:])}"
            )
        if not images.is_floating_point():
            raise ValueError("images must be a floating point tensor")
        if not torch.isfinite(images).all() or bool((images < 0).any()) or bool((images > 1).any()):
            raise ValueError("images must contain finite values in [0, 1]")
        batch = images.size(0)
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        tokens = tokens.view(batch, config.patch_rows, config.patch_columns, config.embed_dim)
        tokens = tokens + self.row_position.to(tokens.dtype)
        tokens = tokens + self.column_position.to(tokens.dtype)
        tokens = tokens.reshape(batch, config.tokens_per_image, config.embed_dim)
        tokens = self.input_dropout(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        return self.projection(self.norm(tokens))
