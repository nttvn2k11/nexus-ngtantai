r"""Multimodal conditioning for the nexus model."""

from __future__ import annotations

from model.multimodal.audio import AudioConfig, AudioEncoder, prepare_spectrogram
from model.multimodal.common import (
    MODALITIES,
    PLACEHOLDER_TOKENS,
    placeholder_token,
    placeholder_token_id,
)
from model.multimodal.encoder import (
    MultimodalConfig,
    MultimodalEncoder,
    build_interleaved_embeds,
    build_media_positions_mask,
    build_multimodal_inputs_embeds,
)
from model.multimodal.vision import (
    ImageConfig,
    ImageEncoder,
    VisionBlock,
    prepare_images,
)

__all__ = [
    "MODALITIES",
    "PLACEHOLDER_TOKENS",
    "AudioConfig",
    "AudioEncoder",
    "ImageConfig",
    "ImageEncoder",
    "MultimodalConfig",
    "MultimodalEncoder",
    "VisionBlock",
    "build_interleaved_embeds",
    "build_media_positions_mask",
    "build_multimodal_inputs_embeds",
    "placeholder_token",
    "placeholder_token_id",
    "prepare_images",
    "prepare_spectrogram",
]
