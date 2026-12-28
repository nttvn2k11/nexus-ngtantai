r"""MultimodalEncoder and helpers that embed media into the token sequence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn

from model.multimodal.audio import AudioConfig, AudioEncoder
from model.multimodal.common import (
    MODALITIES,
    PLACEHOLDER_TOKENS,
    _EmbeddingModel,
    placeholder_token,
)
from model.multimodal.vision import ImageConfig, ImageEncoder
from model.video import VideoConfig, VideoEncoder


@dataclass(frozen=True)
class MultimodalConfig:
    r"""
    Encoder configuration for modalities other than video.

    The video tower keeps its ``video`` entry at the top level, so a
    video-only conditioning implementation is unaffected by this configuration.
    """

    image: ImageConfig = ImageConfig()
    audio: AudioConfig = AudioConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.image, ImageConfig):
            raise TypeError("multimodal image must be an ImageConfig")
        if not isinstance(self.audio, AudioConfig):
            raise TypeError("multimodal audio must be an AudioConfig")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MultimodalConfig:
        data = dict(value)
        allowed = {"image", "audio"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown multimodal configuration keys: {sorted(unknown)}")
        return cls(
            image=ImageConfig(**dict(data.pop("image", {}))),
            audio=AudioConfig(**dict(data.pop("audio", {}))),
        )


MediaItem = torch.Tensor


MediaInput = Mapping[str, MediaItem | Sequence[MediaItem]]


class MultimodalEncoder(nn.Module):
    r"""
    Three modality towers, accessed by modality name.

    An encoder object owns every enabled tower and maps raw modalities to prefixes
    in the hidden space, so the caller never needs to know which tower a modality
    uses. The video tower is optional: an implementation that does not configure
    the ``video`` entry only has images and audio.
    """

    def __init__(
        self,
        config: MultimodalConfig,
        hidden_size: int,
        video: VideoConfig | None = None,
    ) -> None:
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if video is not None and not isinstance(video, VideoConfig):
            raise TypeError("video must be a VideoConfig when provided")
        self.config = config
        self.hidden_size = hidden_size
        self.image_encoder = ImageEncoder(config.image, hidden_size)
        self.audio_encoder = AudioEncoder(config.audio, hidden_size)
        self.video_encoder: VideoEncoder | None = (
            VideoEncoder(video, hidden_size) if video is not None else None
        )

    @property
    def towers(self) -> dict[str, nn.Module]:
        r"""The enabled towers, keyed by modality name."""

        towers: dict[str, nn.Module] = {"image": self.image_encoder}
        if self.video_encoder is not None:
            towers["video"] = self.video_encoder
        towers["audio"] = self.audio_encoder
        return towers

    def tokens_per_modality(self, modality: str) -> int:
        r"""Number of language-model positions one ``modality`` item occupies."""

        tower = self._tower(modality)
        for attribute in ("tokens_per_image", "tokens_per_clip"):
            width = getattr(tower, attribute, None)
            if isinstance(width, int):
                return width
        raise ValueError(f"{modality} tower reports no token width")

    def encode(
        self,
        *,
        image: Any = None,
        video: Any = None,
        audio: Any = None,
    ) -> dict[str, torch.Tensor]:
        r"""
        Encodes the given media into per-modality prefix embeddings.

        Each keyword argument is an item (or a sequence of items) for its modality;
        ``None`` drops that modality. The mapping returns a ``[1, tokens, hidden_size]``
        tensor for each requested modality.
        """

        media: dict[str, MediaItem | Sequence[MediaItem]] = {}
        for modality, item in (("image", image), ("video", video), ("audio", audio)):
            if item is not None:
                media[modality] = item
        return self.encode_media(media)

    def encode_media(self, media: MediaInput) -> dict[str, torch.Tensor]:
        r"""Encodes a modality-keyed mapping of media into prefix embeddings."""

        if not isinstance(media, Mapping):
            raise TypeError("media must be a mapping of modality name to media")
        if not media:
            raise ValueError("media must contain at least one modality")
        unknown = sorted(set(media) - set(MODALITIES))
        if unknown:
            raise ValueError(
                f"unsupported media modalities: {unknown}; expected any of {sorted(MODALITIES)}"
            )
        encoded: dict[str, torch.Tensor] = {}
        for modality, item in media.items():
            tower = self._tower(modality)
            pieces: list[torch.Tensor] = []
            for value in _iter_media_items(modality, item):
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"{modality} media must be a torch.Tensor")
                if not value.is_floating_point():
                    raise ValueError(f"{modality} media must be a floating point tensor")
                piece = tower(value)
                if piece.dim() != 3 or piece.size(0) != 1:
                    raise ValueError(f"{modality} encoder returned an unexpected batch shape")
                pieces.append(piece)
            encoded[modality] = torch.cat(pieces, dim=1)
        return encoded

    def prefix_embeddings(self, media: MediaInput) -> torch.Tensor:
        r"""Concatenates encoded media into a prefix, in ``MODALITIES`` order."""

        encoded = self.encode_media(media)
        ordered = [
            encoded[modality].to(dtype=self._dtype())
            for modality in MODALITIES
            if modality in encoded
        ]
        if not ordered:
            raise ValueError("media must contain at least one modality")
        return torch.cat(ordered, dim=1)

    def tokens_for(self, media: MediaInput) -> int:
        r"""Total prefix length ``media`` will occupy, before encoding it."""

        if not isinstance(media, Mapping):
            raise TypeError("media must be a mapping of modality name to media")
        if not media:
            raise ValueError("media must contain at least one modality")
        total = 0
        for modality, item in media.items():
            self._tower(modality)
            total += self.tokens_per_modality(modality) * len(_iter_media_items(modality, item))
        return total

    def _tower(self, modality: str) -> nn.Module:
        towers = self.towers
        if modality not in towers:
            raise ValueError(
                f"unsupported modality: {modality!r}; expected one of {sorted(towers)}"
            )
        return towers[modality]

    def _dtype(self) -> torch.dtype:
        parameter = next(iter(self.parameters()), None)
        return torch.float32 if parameter is None else parameter.dtype


def _iter_media_items(modality: str, item: MediaItem | Sequence[MediaItem]) -> list[MediaItem]:
    r"""Normalizes a media item into a list of single-item tensors."""

    if isinstance(item, torch.Tensor):
        return [item]
    if isinstance(item, (str, bytes)) or not isinstance(item, Sequence):
        raise TypeError(f"{modality} media must be a tensor or a sequence of tensors")
    if not item:
        raise ValueError(f"{modality} media sequence must not be empty")
    return list(item)


def _validate_media_pairing(
    encoder: MultimodalEncoder,
    media: Mapping[str, torch.Tensor],
    counts: Mapping[str, int],
) -> None:
    r"""Checks that every placeholder occurrence has media, and that every item is used."""

    for modality, count in counts.items():
        if count < 1:
            raise ValueError(f"{modality} placeholder count must be positive")
        if modality not in media:
            raise ValueError(
                f"prompt places {count} {placeholder_token(modality)} token(s) but no "
                f"{modality} media was provided"
            )
        expected = count * encoder.tokens_per_modality(modality)
        if media[modality].dim() != 3 or media[modality].size(0) != 1:
            raise ValueError(f"{modality} media must have shape [1, tokens, hidden_size]")
        if media[modality].size(1) != expected:
            raise ValueError(
                f"{count} {placeholder_token(modality)} token(s) need {expected} "
                f"{modality} positions, got {media[modality].size(1)}"
            )
    unused = sorted(set(media) - set(counts))
    if unused:
        raise ValueError(f"media provided for modalities the prompt never places: {unused}")


def build_multimodal_inputs_embeds(
    model: Any,
    encoder: MultimodalEncoder,
    media: MediaInput,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    r"""
    Concatenates media prefix embeddings with token embeddings.

    The result goes straight into ``nexusForCausalLM(inputs_embeds=...)``; media
    occupies the leading positions, in ``MODALITIES`` order. During training, labels
    should mask those positions with ``-100``.
    """

    if not hasattr(model, "embed_tokens"):
        raise ValueError("model must expose an embed_tokens module")
    if not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2:
        raise TypeError("input_ids must be a 2D token tensor")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must have dtype torch.long")
    target = next(iter(encoder.parameters()), None)
    model_parameter = next(iter(model.parameters()), None)
    if (
        target is not None
        and model_parameter is not None
        and target.device != model_parameter.device
    ):
        raise ValueError("multimodal encoder and language model must be on the same device")
    if model_parameter is not None and input_ids.device != model_parameter.device:
        raise ValueError("input_ids and language model must be on the same device")
    media_embeds = encoder.prefix_embeddings(media)
    text_embeds = cast(_EmbeddingModel, model).embed_tokens(input_ids)
    if media_embeds.size(0) != text_embeds.size(0):
        raise ValueError("media batch must match input_ids batch")
    if media_embeds.size(2) != text_embeds.size(2):
        raise ValueError("encoder output width must match the model hidden size")
    return torch.cat((media_embeds.to(dtype=text_embeds.dtype), text_embeds), dim=1)


def _placeholder_lookup(placeholder_ids: Mapping[str, int]) -> dict[int, str]:
    lookup: dict[int, str] = {}
    for modality, token_id in placeholder_ids.items():
        if modality not in PLACEHOLDER_TOKENS:
            raise ValueError(
                f"unsupported modality: {modality!r}; expected one of {sorted(MODALITIES)}"
            )
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"{modality} placeholder id must be a non-negative integer")
        lookup[token_id] = modality
    return lookup


def _placeholder_widths(
    encoder: MultimodalEncoder,
    row: torch.Tensor,
    lookup: dict[int, str],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int], int]:
    r"""
    Per-modality placeholder indices, the expanded width, and the placeholder count.

    Placeholder ids are just a known set of constants, so a per-modality comparison
    resolves exactly the lookup a Python dict used to provide -- without copying
    the prompt to host. At a 128K context, that copy, plus the per-token Python
    loop built on it, dominated the embedding expansion this function serves; the
    remaining host reads are only the per-modality counts and the total width the
    caller needs to size its output.
    """

    sequence_length = row.numel()
    modality_index = torch.full((sequence_length,), -1, dtype=torch.int64, device=row.device)
    widths = torch.ones(sequence_length, dtype=torch.int64, device=row.device)
    for token_id, modality in lookup.items():
        matches = row == token_id
        if not bool(matches.any()):
            continue
        index = MODALITIES.index(modality)
        modality_index = torch.where(
            matches,
            torch.full_like(modality_index, index),
            modality_index,
        )
        widths = torch.where(
            matches,
            torch.full_like(widths, encoder.tokens_per_modality(modality)),
            widths,
        )
    counts_per_modality = torch.zeros(len(MODALITIES), dtype=torch.int64, device=row.device)
    counts_per_modality.scatter_add_(
        0,
        modality_index.clamp_min(0),
        (modality_index >= 0).to(torch.int64),
    )
    summary = torch.cat([counts_per_modality, widths.sum().reshape(1)]).tolist()
    counts = {
        modality: summary[index] for index, modality in enumerate(MODALITIES) if summary[index] > 0
    }
    return modality_index, widths, counts, summary[-1]


def _destination_positions(
    widths: torch.Tensor,
    expanded_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Maps each expanded position to its prompt position and offset within the span.

    Prompt position ``i`` occupies ``widths[i]`` expanded positions starting from
    ``sum(widths[:i])``, so the destination axis can be recovered from a cumulative
    sum and a ``searchsorted`` -- an operation with no per-token host loop and no
    slicing.
    """

    sequence_length = widths.numel()
    starts = torch.cumsum(widths, dim=0) - widths
    destinations = torch.arange(expanded_length, dtype=torch.int64, device=widths.device)
    position = (torch.searchsorted(starts, destinations, right=True) - 1).clamp_(
        0,
        max(sequence_length - 1, 0),
    )
    return position, destinations - starts[position]


def build_interleaved_embeds(
    model: _EmbeddingModel,
    encoder: MultimodalEncoder,
    media: MediaInput,
    input_ids: torch.Tensor,
    placeholder_ids: Mapping[str, int],
) -> torch.Tensor:
    r"""
    Inserts media embeddings into the prompt at its placeholders.

    ``placeholder_ids`` maps a modality to the token id representing it, and
    ``media`` holds that modality's encoded prefix. Each placeholder token in the
    prompt is replaced by exactly ``tokens_per_modality`` media positions, so the
    returned sequence keeps the prompt's text order with media exactly where the
    prompt requires it. Use :func:`build_media_positions_mask` with the same
    arguments to mask the media positions of the training labels.
    """

    if not hasattr(model, "embed_tokens"):
        raise ValueError("model must expose an embed_tokens module")
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a torch.Tensor")
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.dim() != 2 or input_ids.size(0) != 1:
        raise ValueError("input_ids must have shape [sequence] or [1, sequence]")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must have dtype torch.long")
    lookup = _placeholder_lookup(placeholder_ids)
    row = input_ids[0]
    sequence_length = row.numel()
    modality_index, widths, counts, expanded_length = _placeholder_widths(encoder, row, lookup)
    media_input: dict[str, torch.Tensor] = {}
    for modality, item in media.items():
        if modality not in PLACEHOLDER_TOKENS:
            raise ValueError(
                f"unsupported modality: {modality!r}; expected one of {sorted(MODALITIES)}"
            )
        if not isinstance(item, torch.Tensor):
            raise TypeError(f"{modality} media must be a torch.Tensor")
        media_input[modality] = item
    _validate_media_pairing(encoder, media_input, counts)

    embeds = cast(_EmbeddingModel, model).embed_tokens(input_ids)
    if expanded_length == 0:
        return embeds.new_zeros((1, 0, embeds.size(-1)))
    bases = torch.zeros(len(MODALITIES), dtype=torch.int64, device=row.device)
    media_tokens = 0
    for modality in MODALITIES:
        if modality in media_input:
            bases[MODALITIES.index(modality)] = media_tokens
            media_tokens += media_input[modality].size(1)
    stacked = (
        torch.cat(
            [media_input[modality] for modality in MODALITIES if modality in media_input],
            dim=1,
        )
        if media_input
        else embeds.new_zeros((1, 0, embeds.size(-1)))
    )
    sources = torch.cat([embeds, stacked], dim=1).reshape(
        embeds.size(1) + media_tokens,
        embeds.size(-1),
    )
    position, offset = _destination_positions(widths, expanded_length)
    modality_at = modality_index[position]
    occurrence = torch.zeros(sequence_length, dtype=torch.int64, device=row.device)
    for index in range(len(MODALITIES)):
        is_modality = modality_index == index
        occurrence = torch.where(
            is_modality,
            torch.cumsum(is_modality.to(torch.int64), dim=0) - 1,
            occurrence,
        )
    within_media = occurrence[position] * widths[position] + offset
    media_row = bases[modality_at.clamp_min(0)] + embeds.size(1) + within_media
    source_row = torch.where(modality_at >= 0, media_row, position)
    return sources.index_select(0, source_row).unsqueeze(0).to(dtype=embeds.dtype)


def build_media_positions_mask(
    encoder: MultimodalEncoder,
    input_ids: torch.Tensor,
    placeholder_ids: Mapping[str, int],
) -> torch.Tensor:
    r"""
    Returns a ``[1, expanded]`` mask for the positions media occupies.

    True marks a position that came from a modality tower, so a training loop can
    set labels there to ``-100`` and supervise only the text. The mask is computed
    on the *expanded* sequence, matching :func:`build_interleaved_embeds` per
    position.
    """

    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids must be a torch.Tensor")
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.dim() != 2 or input_ids.size(0) != 1:
        raise ValueError("input_ids must have shape [sequence] or [1, sequence]")
    lookup = _placeholder_lookup(placeholder_ids)
    row = input_ids[0]
    modality_index, widths, _, expanded_length = _placeholder_widths(encoder, row, lookup)
    if expanded_length == 0:
        return torch.zeros((1, 0), dtype=torch.bool, device=row.device)
    position, _ = _destination_positions(widths, expanded_length)
    return (modality_index[position] >= 0).unsqueeze(0)
