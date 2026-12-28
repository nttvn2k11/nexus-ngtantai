r"""Constants, placeholder tokens, and shared protocols for the multimodal towers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import torch


class _EmbeddingModel(Protocol):
    embed_tokens: Callable[[torch.Tensor], torch.Tensor]


MODALITIES: tuple[str, ...] = ("image", "video", "audio")


PLACEHOLDER_TOKENS: dict[str, str] = {
    "image": "<|image|>",
    "video": "<|video|>",
    "audio": "<|audio|>",
}


def placeholder_token(modality: str) -> str:
    """Return placeholder tokens for ``modality``."""

    if modality not in PLACEHOLDER_TOKENS:
        raise ValueError(
            f"unsupported modality: {modality!r}; expected one of {sorted(MODALITIES)}"
        )
    return PLACEHOLDER_TOKENS[modality]


def placeholder_token_id(tokenizer: Any, modality: str) -> int | None:
    r"""
    Resolves the placeholder id of ``modality`` in ``tokenizer``.

    ``None`` means the tokenizer has no such entry, which is how a text-only
    implementation reports about itself: the caller falls back to prefix
    conditioning instead of joining an id that would encode back to something
    different.
    """

    token = placeholder_token(modality)
    token_to_id = getattr(tokenizer, "token_to_id", None)
    if not callable(token_to_id):
        return None
    value: Any = token_to_id(token)
    return None if value is None else int(value)


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
