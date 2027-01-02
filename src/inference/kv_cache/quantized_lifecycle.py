"""Initialization, configuration, allocation, and attributes of KVQuantizedCache."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

import torch

from inference.kv_cache.constants import _PAGED_TILE_TOKENS
from inference.kv_cache.quantized_codec import _QuantizedCodecMixin
from inference.kv_cache.streaming import KVGroupTable, LayerKVMapping


class _QuantizedCacheKwargs(TypedDict):
    num_layers: int
    num_kv_heads: int
    block_size: int
    dtype: torch.dtype
    device: torch.device | str
    max_blocks: int | None
    growth_factor: float
    quantization: str
    scale_group_size: int
    cross_layer_mode: str
    sliding_window: int | None
    use_hadamard: bool
    per_token_scale: bool


class _QuantizedStateMixin(_QuantizedCodecMixin):
    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dimension: int,
        block_size: int = 16,
        dtype: torch.dtype | str = torch.bfloat16,
        device: torch.device | str = "cpu",
        max_blocks: int | None = None,
        growth_factor: float = 2.0,
        quantization: str | torch.dtype = "int8",
        mode: str | None = None,
        scale_group_size: int = 32,
        cross_layer_mode: str = "FULL",
        sliding_window: int | None = None,
        tile_tokens: int = _PAGED_TILE_TOKENS,
        latent_width: int | None = None,
        decoupled_width: int | None = None,
        use_hadamard: bool = False,
        per_token_scale: bool = False,
    ) -> None:
        if mode is not None:
            quantization = mode
        if isinstance(quantization, torch.dtype):
            if quantization == torch.int8:
                quantization = "int8"
            elif quantization == torch.uint8:
                quantization = "fp4"
            else:
                raise ValueError("quantization dtype must be torch.int8 or torch.uint8")
        if not isinstance(quantization, str):
            raise TypeError("quantization must be a string or storage dtype")
        normalized = self._normalize_quantization(quantization)

        if isinstance(dtype, str):
            dtype_key = self._quantization_name(dtype)
            if dtype_key is not None:
                normalized = dtype_key
                dtype = torch.bfloat16
            else:
                dtype_names = {
                    "fp32": torch.float32,
                    "float32": torch.float32,
                    "bf16": torch.bfloat16,
                    "bfloat16": torch.bfloat16,
                    "fp16": torch.float16,
                    "float16": torch.float16,
                }
                normalized_dtype = dtype.lower().replace("-", "")
                if normalized_dtype not in dtype_names:
                    raise ValueError(f"unsupported cache dtype: {dtype}")
                dtype = dtype_names[normalized_dtype]
        if dtype not in {torch.float32, torch.bfloat16, torch.float16}:
            raise ValueError("dtype must be a floating-point dequantization dtype")
        if scale_group_size not in {16, 32}:
            raise ValueError("scale_group_size must be 16 or 32")
        cross_layer_mode = cross_layer_mode.upper()
        if cross_layer_mode not in {"FULL", "REUSE", "REINDEX"}:
            raise ValueError("cross_layer_mode must be FULL, REUSE, or REINDEX")
        if sliding_window is not None and sliding_window <= 0:
            raise ValueError("sliding_window must be positive")

        super().__init__(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dimension=head_dimension,
            block_size=block_size,
            dtype=dtype,
            device=device,
            max_blocks=max_blocks,
            growth_factor=growth_factor,
            tile_tokens=tile_tokens,
        )
        self.latent_width = latent_width
        self.decoupled_width = decoupled_width
        self._latent_cache = None
        self.quantization = normalized
        self.quantization_mode = normalized
        self._values_per_byte = {"int8": 1, "fp8": 1, "fp4": 2, "fp2": 4}[normalized]
        self._scale_dtype = torch.float16
        if use_hadamard and (head_dimension <= 0 or (head_dimension & (head_dimension - 1)) != 0):
            raise ValueError(
                f"use_hadamard=True requires power-of-2 head_dimension, got {head_dimension}"
            )
        self.use_hadamard = bool(use_hadamard)
        self.per_token_scale = bool(per_token_scale)
        self.scale_group_size = scale_group_size
        self.cross_layer_mode = cross_layer_mode
        self.sliding_window = sliding_window
        self._packed_head_dimension = (
            head_dimension + self._values_per_byte - 1
        ) // self._values_per_byte
        self._scale_groups = (head_dimension + scale_group_size - 1) // scale_group_size
        self._pool: torch.Tensor | None = None
        self._scales: torch.Tensor | None = None
        if latent_width is not None or decoupled_width is not None:
            if (
                latent_width is None
                or decoupled_width is None
                or latent_width <= 0
                or decoupled_width <= 0
            ):
                raise ValueError("latent_width and decoupled_width must both be positive")
            self._ensure_latent_cache()

    def _ensure_latent_cache(self) -> None:
        if self._latent_cache is not None or self.latent_width is None:
            return
        assert self.decoupled_width is not None
        common: _QuantizedCacheKwargs = {
            "num_layers": self.num_layers,
            "num_kv_heads": 1,
            "block_size": self.block_size,
            "dtype": self.dtype,
            "device": self.device,
            "max_blocks": self.max_blocks,
            "growth_factor": self.growth_factor,
            "quantization": self.quantization,
            "scale_group_size": self.scale_group_size,
            "cross_layer_mode": self.cross_layer_mode,
            "sliding_window": self.sliding_window,
            "use_hadamard": self.use_hadamard,
            "per_token_scale": self.per_token_scale,
        }
        self._latent_cache = (
            type(self)(**common, head_dimension=self.latent_width),
            type(self)(**common, head_dimension=self.decoupled_width),
        )
        if self._group_table:
            for cache in self._latent_cache:
                cache.configure_layer_groups(
                    mapping=dict(self.layer_to_group),
                    modes=dict(self.layer_modes),
                )

    @staticmethod
    def _quantization_name(value: str) -> str | None:
        key = value.lower().replace("-", "").replace("_", "")
        if key in {"fp8", "fp8e4m3", "e4m3", "f8"}:
            return "fp8"
        if key in {"int8", "i8"}:
            return "int8"
        if key in {"fp4", "fp4e2m1", "e2m1", "int4", "i4"}:
            return "fp4"
        if key in {"fp2", "i2"}:
            return "fp2"
        return None

    @staticmethod
    def _normalize_quantization(value: str) -> str:
        name = _QuantizedStateMixin._quantization_name(value)
        if name is None:
            raise ValueError(f"unsupported KV quantization: {value}")
        return name

    def _sync_latent_state(self) -> None:
        if self._latent_cache is None:
            return
        primary, secondary = self._latent_cache
        assert primary._next_block == secondary._next_block
        assert primary._lengths == secondary._lengths
        cache = primary
        self._block_tables = cache._block_tables
        self._table_versions = cache._table_versions
        self._lengths = cache._lengths
        self._window_starts = cache._window_starts
        self._free_blocks = cache._free_blocks
        self._refcounts = cache._refcounts
        self._next_block = cache._next_block
        self._capacity = cache._capacity
        self.peak_blocks = max(cache.peak_blocks, secondary.peak_blocks)

    def configure_layer_groups(
        self,
        mapping: Mapping[int, int] | Sequence[int] | LayerKVMapping | None = None,
        modes: Mapping[int, str] | None = None,
    ) -> KVGroupTable:
        table = super().configure_layer_groups(mapping, modes)
        if self._latent_cache is not None:
            for cache in self._latent_cache:
                cache.configure_layer_groups(mapping, modes)
        return table

    def allocate(self, num_sequences: int) -> None:
        self._ensure_latent_cache()
        super().allocate(num_sequences)
        if self._latent_cache is not None:
            for cache in self._latent_cache:
                cache.allocate(num_sequences)
            self._sync_latent_state()

    def reserve_for_length(self, sequence_id: int, length: int) -> int:
        if self._latent_cache is None:
            return super().reserve_for_length(sequence_id, length)
        reserved = self._latent_cache[0].reserve_for_length(sequence_id, length)
        self._latent_cache[1].reserve_for_length(sequence_id, length)
        self._sync_latent_state()
        return reserved

    def retain_blocks(self, block_ids: Sequence[int]) -> int:
        if self._latent_cache is None:
            return super().retain_blocks(block_ids)
        retained = self._latent_cache[0].retain_blocks(block_ids)
        self._latent_cache[1].retain_blocks(block_ids)
        self._sync_latent_state()
        return retained

    def release_blocks(self, block_ids: Sequence[int]) -> int:
        if self._latent_cache is None:
            return super().release_blocks(block_ids)
        released = self._latent_cache[0].release_blocks(block_ids)
        self._latent_cache[1].release_blocks(block_ids)
        self._sync_latent_state()
        return released

    def attach_blocks(self, sequence_id: int, block_ids: Sequence[int], length: int) -> int:
        if self._latent_cache is None:
            return super().attach_blocks(sequence_id, block_ids, length)
        attached = self._latent_cache[0].attach_blocks(sequence_id, block_ids, length)
        self._latent_cache[1].attach_blocks(sequence_id, block_ids, length)
        self._sync_latent_state()
        return attached

    def free(self, sequence_id: int) -> None:
        if self._latent_cache is not None:
            for cache in self._latent_cache:
                cache.free(sequence_id)
            self._sync_latent_state()
            return
        super().free(sequence_id)

    def free_all(self) -> None:
        if self._latent_cache is not None:
            self._drop_external_owners()
            for cache in self._latent_cache:
                cache._padding_block = self._padding_block
                cache.free_all()
            self._sync_latent_state()
            return
        super().free_all()
        if self._scales is not None:
            self._scales.fill_(1.0)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "sliding_window":
            latent_cache = self.__dict__.get("_latent_cache")
            if latent_cache is not None:
                for cache in latent_cache:
                    cache.sliding_window = value

    def evict_sliding_window(self, sequence_id: int, window: int | None = None) -> int:
        if self._latent_cache is None:
            return super().evict_sliding_window(sequence_id, window)
        effective_window = self.sliding_window if window is None else window
        dropped = self._latent_cache[0].evict_sliding_window(sequence_id, effective_window)
        self._latent_cache[1].evict_sliding_window(sequence_id, effective_window)
        self._sync_latent_state()
        return dropped

    @property
    def storage_block_shape(self) -> tuple[int, int, int, int, int]:
        return (
            self.num_groups,
            2,
            self.num_kv_heads,
            self.block_size,
            self._packed_head_dimension,
        )

    @property
    def storage_dtype(self) -> torch.dtype:
        if self.quantization == "fp8":
            return torch.uint8
        return torch.uint8 if self._values_per_byte > 1 else torch.int8

    @property
    def quantized_pool(self) -> torch.Tensor | None:
        return self._pool

    @property
    def quantized(self) -> torch.Tensor | None:
        return self._pool

    @property
    def scales(self) -> torch.Tensor | None:
        return self._scales

    @property
    def bytes_per_block(self) -> int:
        if self._latent_cache is not None:
            return sum(cache.bytes_per_block for cache in self._latent_cache)
        data_elements = (
            self.num_groups * 2 * self.num_kv_heads * self.block_size * self._packed_head_dimension
        )
        scale_tokens = self.block_size if self.per_token_scale else 1
        scale_elements = self.num_groups * 2 * self.num_kv_heads * scale_tokens * self._scale_groups
        return (
            data_elements * self.storage_dtype.itemsize
            + scale_elements * self._scale_dtype.itemsize
        )

    @property
    def mla_bytes_per_token(self) -> float:
        if self._latent_cache is None:
            return 0.0
        return sum(cache.bytes_per_block for cache in self._latent_cache) / self.block_size

    @property
    def mla_payload_width(self) -> int | None:
        if self._latent_cache is None:
            return None
        assert self.latent_width is not None
        assert self.decoupled_width is not None
        return self.latent_width + self.decoupled_width

    def _ensure_capacity(self, required: int) -> None:
        if self._latent_cache is not None:
            return
        if required <= self._capacity:
            return
        if self.max_blocks is not None and required > self.max_blocks:
            raise MemoryError("quantized paged KV cache block limit exceeded")
        target = max(required, math.ceil(self._capacity * self.growth_factor))
        if self.max_blocks is not None:
            target = min(target, self.max_blocks)
        pool = torch.zeros(
            (target, *self.storage_block_shape),
            device=self.device,
            dtype=self.storage_dtype,
        )
        scale_tokens = self.block_size if self.per_token_scale else 1
        scales = torch.ones(
            (
                target,
                self.num_groups,
                2,
                self.num_kv_heads,
                scale_tokens,
                self._scale_groups,
            ),
            device=self.device,
            dtype=self._scale_dtype,
        )
        if self._capacity and self._pool is not None and self._scales is not None:
            pool[: self._capacity].copy_(self._pool)
            scales[: self._capacity].copy_(self._scales)
        self._pool = pool
        self._scales = scales
        self._capacity = target

    def _reserve(self, count: int) -> list[int]:
        if self._latent_cache is not None:
            blocks = self._latent_cache[0]._reserve(count)
            self._latent_cache[1]._reserve(count)
            self._sync_latent_state()
            return blocks
        blocks = super()._reserve(count)
        if blocks and self._pool is not None and self._scales is not None:
            index = torch.as_tensor(blocks, dtype=torch.long, device=self._pool.device)
            self._pool.index_fill_(0, index, 0.0)
            self._scales.index_fill_(0, index, 1.0)
        return blocks
