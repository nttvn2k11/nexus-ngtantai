r"""Audio encoding: configuration, spectrograms, and AudioEncoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from model.multimodal.common import _validate_positive_int
from model.multimodal.vision import VisionBlock, _validate_tower_geometry
from model.normalization import RMSNorm


@dataclass(frozen=True)
class AudioConfig:
    r"""Architecture and preprocessing configuration for the audio encoder."""

    num_mel_bins: int = 64
    num_time_frames: int = 256
    patch_size: int = 4
    embed_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    intermediate_size: int = 1024
    rms_norm_eps: float = 1.0e-6
    dropout: float = 0.0

    def __post_init__(self) -> None:
        _validate_tower_geometry(self, label="audio")
        for name in ("num_mel_bins", "num_time_frames", "patch_size"):
            _validate_positive_int(f"audio {name}", getattr(self, name))
        if self.num_time_frames % self.patch_size:
            raise ValueError("audio num_time_frames must be divisible by patch_size")

    @property
    def patches_per_clip(self) -> int:
        """Số patch phổ trong một clip."""

        return self.num_time_frames // self.patch_size

    @property
    def tokens_per_clip(self) -> int:
        r"""Length of the audio prefix measured in language-model positions."""

        return self.patches_per_clip


def prepare_spectrogram(spectrogram: torch.Tensor, config: AudioConfig) -> torch.Tensor:
    r"""
    Pads or truncates a log-mel spectrogram to the layout the encoder expects.

    Takes ``[num_mel_bins, time]`` for a single clip or ``[batch, num_mel_bins, time]`` for a
    batch. Unlike the vision path there is no resizing here: a log-mel
    value is a logarithmic ratio, so interpolating would fabricate energies the clip
    never had. Short clips are padded with 0 on the right and long clips are
    truncated, so clips and long recordings share one preprocessing path.
    """

    if not isinstance(spectrogram, torch.Tensor):
        raise TypeError("spectrogram must be a torch.Tensor")
    if spectrogram.dim() not in {2, 3}:
        raise ValueError(
            "spectrogram must have shape [num_mel_bins, time] or [batch, num_mel_bins, time]"
        )
    if spectrogram.size(-2) != config.num_mel_bins:
        raise ValueError(
            f"spectrogram must have {config.num_mel_bins} mel bins, got {spectrogram.size(-2)}"
        )
    if spectrogram.size(-1) < 1:
        raise ValueError("spectrogram time axis must be positive")
    if not spectrogram.is_floating_point():
        raise ValueError("spectrogram must be a floating point tensor")
    if not torch.isfinite(spectrogram).all():
        raise ValueError("spectrogram must contain finite values")
    time = spectrogram.size(-1)
    if time == config.num_time_frames:
        return spectrogram.contiguous()
    leading = spectrogram.shape[:-1]
    if time > config.num_time_frames:
        cropped = spectrogram[..., : config.num_time_frames]
    else:
        padding = torch.zeros(
            *leading,
            config.num_time_frames - time,
            dtype=spectrogram.dtype,
            device=spectrogram.device,
        )
        cropped = torch.cat((spectrogram, padding), dim=-1)
    return cropped.contiguous()


class AudioEncoder(nn.Module):
    r"""Encodes log-mel spectrogram clips into prefix embeddings for the language model."""

    def __init__(self, config: AudioConfig, hidden_size: int) -> None:
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        self.config = config
        self.hidden_size = hidden_size
        self.patch_proj = nn.Linear(
            config.num_mel_bins * config.patch_size,
            config.embed_dim,
            bias=False,
        )
        self.position = nn.Parameter(torch.zeros(1, config.tokens_per_clip, config.embed_dim))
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
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def tokens_per_clip(self) -> int:
        r"""Length of the audio prefix measured in language-model positions."""

        return self.config.tokens_per_clip

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        r"""
        Returns ``[batch, tokens_per_clip, hidden_size]`` embeddings.

        ``spectrogram`` has shape ``[num_mel_bins, time]`` , or ``[batch, num_mel_bins, time]``
        for a batch (encoded as a batch of one; the batch dimension in the
        output always exists). Values are finite log-mel energies with any sign. Use
        :func:`prepare_spectrogram` to pad or truncate raw clips to this layout.
        """

        config = self.config
        if not isinstance(spectrogram, torch.Tensor):
            raise TypeError("spectrogram must be a torch.Tensor")
        if spectrogram.dim() == 2:
            spectrogram = spectrogram.unsqueeze(0)
        if spectrogram.dim() != 3:
            raise ValueError(
                "spectrogram must have shape [num_mel_bins, time] or [batch, num_mel_bins, time]"
            )
        expected = (config.num_mel_bins, config.num_time_frames)
        if tuple(spectrogram.shape[1:]) != expected:
            raise ValueError(
                f"spectrogram must match the configured clip {expected}, "
                f"got {tuple(spectrogram.shape[1:])}"
            )
        if not spectrogram.is_floating_point():
            raise ValueError("spectrogram must be a floating point tensor")
        if not torch.isfinite(spectrogram).all():
            raise ValueError("spectrogram must contain finite values")
        batch, mel_bins, time = spectrogram.shape
        patches = spectrogram.reshape(batch, mel_bins, time // config.patch_size, config.patch_size)
        patches = patches.permute(0, 2, 1, 3).reshape(
            batch,
            config.tokens_per_clip,
            mel_bins * config.patch_size,
        )
        projected = self.patch_proj(patches)
        tokens = projected + self.position.to(projected.dtype)
        tokens = self.input_dropout(tokens)
        for block in self.blocks:
            tokens = block(tokens)
        return self.projection(self.norm(tokens))
