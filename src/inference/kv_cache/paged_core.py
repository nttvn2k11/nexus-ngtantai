"""Block pool, page table, and block allocation for PagedKVCache."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import torch

from inference.kv_cache.constants import (
    _PAGED_TILE_TOKENS,
)
from inference.kv_cache.paged_state import _PagedState
from inference.kv_cache.streaming import (
    KVCacheStats,
    KVGroup,
    KVGroupTable,
    LayerKVMapping,
    _LatentKVPayload,
    _PagePlan,
)


class _PagedCoreMixin(_PagedState):
    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dimension: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        max_blocks: int | None = None,
        growth_factor: float = 2.0,
        latent_width: int | None = None,
        decoupled_width: int | None = None,
        tile_tokens: int = _PAGED_TILE_TOKENS,
    ) -> None:
        if num_layers <= 0 or num_kv_heads <= 0 or head_dimension <= 0 or block_size <= 0:
            raise ValueError("cache dimensions and block_size must be positive")
        if tile_tokens < 0:
            raise ValueError("tile_tokens must be non-negative")
        if max_blocks is not None and max_blocks <= 0:
            raise ValueError("max_blocks must be positive when provided")
        if growth_factor < 1.0:
            raise ValueError("growth_factor must be at least 1.0")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dimension = head_dimension
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)
        self.max_blocks = max_blocks
        self.growth_factor = growth_factor
        if (latent_width is None) != (decoupled_width is None) or (
            latent_width is not None
            and decoupled_width is not None
            and (latent_width <= 0 or decoupled_width <= 0)
        ):
            raise ValueError(
                "latent_width and decoupled_width must both be positive or both be omitted"
            )
        self.latent_width = latent_width
        self.decoupled_width = decoupled_width
        self.tile_tokens = tile_tokens
        self.sliding_window: int | None = None
        self._pool: torch.Tensor | None = None
        self._capacity = 0
        self._block_tables: list[list[int]] = []
        self._table_versions: list[int] = []
        self._lengths: list[int] = []
        self._window_starts: list[int] = []
        self._free_blocks: dict[int, None] = {}
        self._refcounts: list[int] = []
        self._next_block = 0
        self.peak_blocks = 0
        self._padding_block: int | None = None
        self._latent_compressed: torch.Tensor | None = None
        self._latent_decoupled: torch.Tensor | None = None
        self._group_table: KVGroupTable | None = None
        self.layer_to_group: dict[int, int] = {}
        self._offsets_cache: dict[int, torch.Tensor] = {}
        self._page_plan_cache: OrderedDict[tuple[object, ...], _PagePlan] = OrderedDict()
        self._page_table_cache: OrderedDict[tuple[object, ...], torch.Tensor] = OrderedDict()
        self._page_plan_cache_lock = threading.Lock()
        self._external_owners: list[Callable[[], None]] = []

    def configure_layer_groups(
        self,
        mapping: Mapping[int, int] | Sequence[int] | LayerKVMapping | None = None,
        modes: Mapping[int, str] | None = None,
    ) -> KVGroupTable:
        if self._capacity or self._next_block:
            raise RuntimeError("layer groups must be configured before cache allocation")
        if isinstance(mapping, LayerKVMapping):
            modes = mapping.modes or modes
            mapping = mapping.layer_to_group
        mode_map: Mapping[int, str] = modes or {}
        groups: list[KVGroup] = []
        layer_map: dict[int, int] = {}
        metadata: dict[int, int] = {}
        if mapping is None:
            for layer in range(self.num_layers):
                mode = str(mode_map.get(layer, "FULL")).upper()
                if mode == "REUSE" and groups:
                    gid = layer_map[layer - 1]
                elif mode == "REINDEX" and groups:
                    gid = layer_map[layer - 1]
                    metadata[layer] = layer
                elif mode == "FULL":
                    gid = len(groups)
                    groups.append(KVGroup(gid, (layer,), mode))
                else:
                    raise ValueError("group mode must be FULL, REUSE, or REINDEX")
                layer_map[layer] = gid
                if layer not in groups[gid].layers:
                    groups[gid].layers = (*groups[gid].layers, layer)
        else:
            vals = mapping.items() if isinstance(mapping, Mapping) else enumerate(mapping)
            layer_map = {int(k): int(v) for k, v in vals}
            if set(layer_map) != set(range(self.num_layers)):
                raise ValueError("mapping must specify every layer")
            group_ids = sorted(set(layer_map.values()))
            if group_ids != list(range(len(group_ids))):
                raise ValueError(
                    f"layer mapping group ids must be contiguous from zero: got {group_ids}"
                )
            groups = [
                KVGroup(
                    i,
                    tuple(
                        layer_index
                        for layer_index in range(self.num_layers)
                        if layer_map[layer_index] == i
                    ),
                )
                for i in group_ids
            ]
            metadata = {}
        self._group_table = KVGroupTable(groups, layer_map, metadata)
        self.layer_to_group = layer_map
        return self._group_table

    def set_layer_mode(self, layer_index: int, mode: str) -> KVGroupTable:
        modes = dict.fromkeys(range(self.num_layers), "FULL")
        modes[layer_index] = mode
        return self.configure_layer_groups(modes=modes)

    def get_kv_group(self, layer_index: int) -> KVGroup:
        self._ensure_layer(layer_index)
        if self._group_table is None:
            return KVGroup(layer_index, (layer_index,), "FULL")
        return self._group_table.group_for(layer_index)

    @property
    def group_table(self) -> KVGroupTable | None:
        return self._group_table

    @property
    def layer_to_index_group(self) -> dict[int, int]:
        return dict(self._group_table.metadata_groups) if self._group_table else {}

    @property
    def group_to_layers(self) -> dict[int, tuple[int, ...]]:
        if self._group_table is None:
            return {i: (i,) for i in range(self.num_layers)}
        return self._group_table.group_to_layers

    @property
    def num_groups(self) -> int:
        return self._group_table.num_groups if self._group_table else self.num_layers

    def _layer_pool(self, layer_index: int) -> torch.Tensor:
        pool = self._pool
        if pool is None:
            raise RuntimeError("paged KV cache is not allocated")
        return pool[:, self.layer_to_group.get(layer_index, layer_index)]

    def _is_group_alias(self, layer_index: int) -> bool:
        table = self._group_table
        if table is None or not table.groups:
            return False
        group = table.groups[self.layer_to_group[layer_index]]
        return len(group.layers) > 1 and layer_index != group.layers[0]

    @property
    def block_shape(self) -> tuple[int, int, int, int, int]:
        return (self.num_groups, 2, self.num_kv_heads, self.block_size, self.head_dimension)

    @property
    def bytes_per_block(self) -> int:
        elements = 1
        for size in self.block_shape:
            elements *= size
        return elements * self.dtype.itemsize

    @property
    def num_sequences(self) -> int:
        return len(self._lengths)

    @property
    def used_blocks(self) -> int:
        return self._next_block - len(self._free_blocks)

    @property
    def shared_blocks(self) -> int:
        return sum(1 for count in self._refcounts if count > 1)

    @property
    def stats(self) -> KVCacheStats:
        logical_tokens = sum(self._lengths)
        metadata_bytes = (
            self._next_block * 8
            + sum(len(table) for table in self._block_tables) * 8
            + len(self._lengths) * 8
        )
        persistent_bytes = self.used_blocks * self.bytes_per_block
        return KVCacheStats(
            used_blocks=self.used_blocks,
            total_blocks=self._next_block,
            sequences=self.num_sequences,
            peak_blocks=self.peak_blocks,
            free_blocks=len(self._free_blocks),
            shared_blocks=self.shared_blocks,
            capacity_blocks=self._capacity,
            bytes_per_block=self.bytes_per_block,
            persistent_bytes=persistent_bytes,
            logical_tokens=logical_tokens,
            bytes_per_token=(
                self.used_blocks * self.bytes_per_block / logical_tokens if logical_tokens else 0.0
            ),
            metadata_bytes=metadata_bytes,
            total_bytes=persistent_bytes + metadata_bytes,
            num_groups=self.num_groups,
            group_bytes=(
                self.used_blocks * self.bytes_per_block // self.num_layers
                if self._group_table
                else self.used_blocks * self.bytes_per_block
            ),
        )

    def iter_blocks(self, sequence_id: int, layer_index: int) -> Any:
        self._ensure_sequence(sequence_id)
        self._ensure_layer(layer_index)
        length = self._lengths[sequence_id]
        base = self._window_starts[sequence_id]
        for index, block_id in enumerate(self._block_tables[sequence_id]):
            valid = min(self.block_size, length - (base + index * self.block_size))
            if valid <= 0:
                break
            yield block_id, self._layer_pool(layer_index)[block_id], valid

    def page_table(self, sequence_id: int) -> tuple[torch.Tensor, int]:
        self._ensure_sequence(sequence_id)
        return torch.as_tensor(
            self._block_tables[sequence_id],
            dtype=torch.int64,
            device=self.device,
        ), self._lengths[sequence_id]

    def allocate(self, num_sequences: int) -> None:
        if num_sequences < 0:
            raise ValueError("num_sequences must be non-negative")
        while self.num_sequences < num_sequences:
            self._block_tables.append([])
            self._lengths.append(0)
            self._window_starts.append(0)
            self._table_versions.append(0)

    def sequence_length(self, sequence_id: int) -> int:
        self._ensure_sequence(sequence_id)
        return self._lengths[sequence_id]

    def block_table(self, sequence_id: int) -> list[int]:
        self._ensure_sequence(sequence_id)
        return list(self._block_tables[sequence_id])

    def blocks_for_length(self, length: int) -> int:
        if length <= 0:
            return 0
        return (length + self.block_size - 1) // self.block_size

    def reserve_for_length(self, sequence_id: int, length: int) -> int:
        self._ensure_sequence(sequence_id)
        if length < 0:
            raise ValueError("length must be non-negative")
        required = self.blocks_for_length(max(0, length - self._window_starts[sequence_id]))
        missing = required - len(self._block_tables[sequence_id])
        if missing > 0:
            self._block_tables[sequence_id].extend(self._reserve(missing))
            self._bump_table_version(sequence_id)
        return missing

    def _ensure_sequence(self, sequence_id: int) -> None:
        if sequence_id < 0 or sequence_id >= self.num_sequences:
            raise IndexError("sequence_id is not allocated")

    def _ensure_layer(self, layer_index: int) -> None:
        if layer_index < 0 or layer_index >= self.num_layers:
            raise IndexError("layer_index is out of range")

    def _ensure_capacity(self, required: int) -> None:
        if required <= self._capacity:
            return
        if self.max_blocks is not None and required > self.max_blocks:
            raise MemoryError("paged KV cache block limit exceeded")
        target = max(required, math.ceil(self._capacity * self.growth_factor))
        if self.max_blocks is not None:
            target = min(target, self.max_blocks)
        physical_layers = self.num_groups
        pool = torch.zeros(
            (target, physical_layers, 2, self.num_kv_heads, self.block_size, self.head_dimension),
            device=self.device,
            dtype=self.dtype,
        )
        if self._capacity:
            assert self._pool is not None
            pool[: self._capacity].copy_(self._pool)
        self._pool = pool
        if self.latent_width is not None:
            assert self.decoupled_width is not None
            compressed = torch.zeros(
                (target, physical_layers, self.block_size, self.latent_width),
                device=self.device,
                dtype=self.dtype,
            )
            rope = torch.zeros(
                (target, physical_layers, self.block_size, self.decoupled_width),
                device=self.device,
                dtype=self.dtype,
            )
            if self._capacity:
                assert self._latent_compressed is not None
                assert self._latent_decoupled is not None
                compressed[: self._capacity].copy_(self._latent_compressed)
                rope[: self._capacity].copy_(self._latent_decoupled)
            self._latent_compressed, self._latent_decoupled = compressed, rope
        self._capacity = target

    def _reserve(self, count: int) -> list[int]:
        if count <= 0:
            return []
        if count > len(self._free_blocks):
            needed = count - len(self._free_blocks)
            self._ensure_capacity(self._next_block + needed)
            for _ in range(needed):
                self._free_blocks[self._next_block] = None
                self._next_block += 1
            self._refcounts.extend([0] * needed)
        selected = [self._free_blocks.popitem()[0] for _ in range(count)]
        selected.reverse()
        for block_id in selected:
            self._refcounts[block_id] = 1
        self.peak_blocks = max(self.peak_blocks, self.used_blocks)
        return selected

    def _release(self, block_id: int) -> None:
        if block_id == self._padding_block:
            return
        if self._refcounts[block_id] <= 0:
            raise ValueError(f"block {block_id} released more times than it was retained")
        remaining = self._refcounts[block_id] - 1
        if remaining > 0:
            self._refcounts[block_id] = remaining
            return
        self._refcounts[block_id] = 0
        self._free_blocks[block_id] = None

    def _ensure_padding_block(self) -> int:
        if self._padding_block is not None:
            if self._padding_block < self._next_block:
                return self._padding_block
            self._padding_block = None
        [self._padding_block] = self._reserve(1)
        return self._padding_block

    def retain_blocks(self, block_ids: Sequence[int]) -> int:
        for block_id in block_ids:
            if block_id < 0 or block_id >= self._next_block:
                raise IndexError("block_id is not allocated")
        for block_id in block_ids:
            previous = self._refcounts[block_id]
            self._refcounts[block_id] = previous + 1
            if previous == 0:
                self._free_blocks.pop(block_id, None)
        return len(block_ids)

    def release_blocks(self, block_ids: Sequence[int]) -> int:
        for block_id in block_ids:
            if block_id < 0 or block_id >= self._next_block:
                raise IndexError("block_id is not allocated")
        distinct = list(dict.fromkeys(block_ids))
        for block_id in distinct:
            self._release(block_id)
        return len(distinct)

    def attach_blocks(self, sequence_id: int, block_ids: Sequence[int], length: int) -> int:
        self._ensure_sequence(sequence_id)
        if length < 0:
            raise ValueError("length must be non-negative")
        if self._block_tables[sequence_id]:
            raise ValueError("attach_blocks requires an empty sequence")
        required = self.blocks_for_length(length)
        if len(block_ids) < required:
            raise ValueError("block_ids does not cover the requested length")
        if required == 0:
            return 0
        selected = list(block_ids[:required])
        self.retain_blocks(selected)
        self._block_tables[sequence_id] = selected
        self._bump_table_version(sequence_id)
        self._lengths[sequence_id] = length
        self.peak_blocks = max(self.peak_blocks, self.used_blocks)
        return required

    def _copy_on_write(self, sequence_id: int, block_index: int) -> int:
        table = self._block_tables[sequence_id]
        block_id = table[block_index]
        if self._refcounts[block_id] <= 1:
            return block_id
        private_block = self._reserve(1)[0]
        if self._latent_compressed is not None:
            assert self._latent_decoupled is not None
            self._latent_compressed[private_block].copy_(self._latent_compressed[block_id])
            self._latent_decoupled[private_block].copy_(self._latent_decoupled[block_id])
        else:
            pool = self._pool
            if pool is None:
                raise RuntimeError("paged KV cache is not allocated")
            pool[private_block].copy_(pool[block_id])
        table[block_index] = private_block
        self._bump_table_version(sequence_id)
        self._release(block_id)
        return private_block

    def _normalize_latent_payload(
        self,
        key: torch.Tensor | _LatentKVPayload,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(key, (tuple, list)) or len(key) != 2:
            raise ValueError("MLA append expects (compressed, key_rope)")
        assert self.decoupled_width is not None
        compressed, rope = cast(tuple[torch.Tensor, torch.Tensor], key)
        for payload, width, name in (
            (compressed, self.latent_width, "compressed"),
            (rope, self.decoupled_width, "key_rope"),
        ):
            if payload.dim() == 2 and payload.shape[0] == width and payload.shape[1] == width:
                raise ValueError(
                    f"MLA {name} payload is square ({width} by {width}), so its "
                    "orientation is ambiguous: pass the unambiguous "
                    f"[1, tokens, {width}] form"
                )
        if compressed.dim() == 3:
            if compressed.size(0) != 1:
                raise ValueError("MLA append expects one sequence at a time")
            compressed = compressed[0].transpose(0, 1)
        if rope.dim() == 3:
            if rope.size(0) != 1:
                raise ValueError("MLA append expects one sequence at a time")
            rope = rope[0].transpose(0, 1)
        if compressed.dim() != 2 or rope.dim() != 2:
            raise ValueError("MLA payload must be [latent_width,T] and [decoupled_width,T]")
        if compressed.shape[0] != self.latent_width and compressed.shape[1] == self.latent_width:
            compressed = compressed.transpose(0, 1)
        if rope.shape[0] != self.decoupled_width and rope.shape[1] == self.decoupled_width:
            rope = rope.transpose(0, 1)
        if (
            compressed.shape[0] != self.latent_width
            or rope.shape[0] != self.decoupled_width
            or compressed.shape[1] != rope.shape[1]
        ):
            raise ValueError("MLA payload must be [latent_width,T] and [decoupled_width,T]")
        return compressed, rope
