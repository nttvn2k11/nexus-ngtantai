"""Block read/write and lifecycle management for KVQuantizedCache."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast, overload

import torch

from inference.kv_cache.paged import PagedKVCache
from inference.kv_cache.quantized_state import _QuantizedState
from inference.kv_cache.streaming import (
    _LatentKVPayload,
)
from model.attention import PagedAttentionUnsupported


class _QuantizedOpsMixin(_QuantizedState, PagedKVCache):
    def _read_block(self, block_id: int, layer_index: int) -> torch.Tensor:
        if self._pool is None or self._scales is None:
            raise RuntimeError("quantized KV cache is not allocated")
        return self._dequantize_stored(
            self._layer_pool(layer_index)[block_id],
            self._scales[block_id, self.layer_to_group.get(layer_index, layer_index)],
        )

    def _read_pages(self, block_ids: torch.Tensor, layer_index: int) -> torch.Tensor:
        if self._pool is None or self._scales is None:
            raise RuntimeError("quantized KV cache is not allocated")
        group = self.layer_to_group.get(layer_index, layer_index)
        stored = self._layer_pool(layer_index).index_select(0, block_ids)
        scales = self._scales[block_ids, group]
        return self._dequantize_stored(stored, scales)

    def _read_tile_pages(
        self,
        block_ids: torch.Tensor,
        layer_index: int,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._pool is None or self._scales is None:
            raise RuntimeError("quantized KV cache is not allocated")
        rows, pages = block_ids.shape
        flat_ids = block_ids.reshape(-1)
        group = self.layer_to_group.get(layer_index, layer_index)
        if self.head_dimension % self.scale_group_size == 0:
            stored = self._layer_pool(layer_index).index_select(0, flat_ids).transpose(0, 1)
            scales = self._scales[flat_ids, group].transpose(0, 1)
            packed = self._scale_values(
                self._unpack_values(stored),
                scales,
                out_dtype=out_dtype,
            )
        else:
            stored = self._layer_pool(layer_index).index_select(0, flat_ids)
            scales = self._scales[flat_ids, group]
            packed = (
                self._dequantize_stored(
                    stored,
                    scales,
                    out_dtype=out_dtype,
                )
                .transpose(0, 1)
                .contiguous()
            )
        key = packed[0].view(rows, pages, self.num_kv_heads, self.block_size, self.head_dimension)
        value = packed[1].view(rows, pages, self.num_kv_heads, self.block_size, self.head_dimension)
        return key, value

    def _read_latent_pages(
        self,
        block_ids: torch.Tensor,
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._latent_cache is None:
            raise PagedAttentionUnsupported("quantized cache has no latent KV pages to read")
        compressed, rope = self._latent_cache
        return (
            compressed._read_pages(block_ids, layer_index)[:, 0, 0],
            rope._read_pages(block_ids, layer_index)[:, 0, 0],
        )

    def iter_blocks(self, sequence_id: int, layer_index: int) -> Any:
        self._ensure_sequence(sequence_id)
        self._ensure_layer(layer_index)
        length = self._lengths[sequence_id]
        if self._scales is None:
            raise RuntimeError("quantized KV cache is not allocated")
        physical_start = self._window_starts[sequence_id]
        for index, block_id in enumerate(self._block_tables[sequence_id]):
            valid = min(self.block_size, length - (physical_start + index * self.block_size))
            if valid <= 0:
                break
            yield (
                block_id,
                self._layer_pool(layer_index)[block_id],
                self._scales[block_id, self.layer_to_group.get(layer_index, layer_index)],
                valid,
            )

    def attention_pages(self, sequence_id: int, layer_index: int) -> Any:
        if self._latent_cache is not None:
            return zip(
                self._latent_cache[0].iter_blocks(sequence_id, layer_index),
                self._latent_cache[1].iter_blocks(sequence_id, layer_index),
                strict=True,
            )
        return self.iter_blocks(sequence_id, layer_index)

    def _write_block(self, block_id: int, layer_index: int, values: torch.Tensor) -> None:
        if self._pool is None or self._scales is None:
            raise RuntimeError("quantized KV cache is not allocated")
        stored, scale = self._quantize_values(values)
        gid = self.layer_to_group.get(layer_index, layer_index)
        self._layer_pool(layer_index)[block_id] = stored
        self._scales[block_id, gid] = scale

    @overload
    def append(
        self,
        sequence_id: int,
        layer_index: int,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        advance: bool | None = ...,
    ) -> None: ...

    @overload
    def append(
        self,
        sequence_id: int,
        layer_index: int,
        key: _LatentKVPayload,
        value: None = ...,
        *,
        advance: bool | None = ...,
    ) -> None: ...

    def append(
        self,
        sequence_id: int,
        layer_index: int,
        key: torch.Tensor | _LatentKVPayload,
        value: torch.Tensor | None = None,
        *,
        advance: bool | None = None,
    ) -> None:
        if self._latent_cache is not None:
            compressed, rope = self._normalize_latent_payload(key)
            compressed = compressed.transpose(0, 1).unsqueeze(0)
            rope = rope.transpose(0, 1).unsqueeze(0)
            self._latent_cache[0].append(
                sequence_id,
                layer_index,
                compressed,
                compressed,
                advance=advance,
            )
            self._latent_cache[1].append(sequence_id, layer_index, rope, rope, advance=advance)
            self._sync_latent_state()
            return
        if value is None:
            raise ValueError("value is required for the shared-KV cache")
        key = cast(torch.Tensor, key)
        value = cast(torch.Tensor, value)
        self._ensure_sequence(sequence_id)
        self._ensure_layer(layer_index)
        if self._is_group_alias(layer_index):
            if advance is None:
                advance = layer_index == 0
            if advance:
                self._lengths[sequence_id] = max(self._lengths[sequence_id], key.size(-2))
            return
        if key.dim() == 4:
            if key.size(0) != 1:
                raise ValueError("append accepts one sequence at a time")
            key = key[0]
            value = value[0]
        if key.dim() != 3 or value.dim() != 3:
            raise ValueError("key and value must have shape [K, T, D] or [1, K, T, D]")
        if key.size(0) != self.num_kv_heads or key.size(2) != self.head_dimension:
            raise ValueError("key shape does not match cache dimensions")
        if value.shape != key.shape:
            raise ValueError("key and value shapes must match")
        token_count = key.size(1)
        if token_count == 0:
            return
        if advance is None:
            advance = layer_index == 0
        offset = self._lengths[sequence_id]
        if not advance:
            offset = max(0, offset - token_count)
        offset, key, value, token_count = self._skip_evicted(
            sequence_id,
            offset,
            token_count,
            key,
            value,
        )
        table = self._block_tables[sequence_id]
        required = self.blocks_for_length(
            max(0, offset + token_count - self._window_starts[sequence_id])
        )
        missing = required - len(table)
        if missing > 0:
            table.extend(self._reserve(missing))
            self._bump_table_version(sequence_id)
        if self._pool is None or self._scales is None:
            raise RuntimeError("quantized KV cache is not allocated")

        position = 0
        while position < token_count:
            block_index, in_block = divmod(offset, self.block_size)
            if in_block == 0 and token_count - position >= self.block_size:
                full_blocks = (token_count - position) // self.block_size
                written = full_blocks * self.block_size
                key_blocks = key[:, position : position + written].reshape(
                    self.num_kv_heads,
                    full_blocks,
                    self.block_size,
                    self.head_dimension,
                )
                value_blocks = value[:, position : position + written].reshape(
                    self.num_kv_heads,
                    full_blocks,
                    self.block_size,
                    self.head_dimension,
                )
                block_values = torch.stack(
                    (
                        key_blocks.permute(1, 0, 2, 3),
                        value_blocks.permute(1, 0, 2, 3),
                    ),
                    dim=1,
                )
                stored, scale = self._quantize_values(block_values)
                block_ids = torch.as_tensor(
                    self._private_block_ids(sequence_id, block_index, full_blocks),
                    dtype=torch.long,
                    device=self.device,
                )
                gid = self.layer_to_group.get(layer_index, layer_index)
                self._layer_pool(layer_index).index_copy_(0, block_ids, stored)
                self._scales[block_ids, gid] = scale
                position += written
                offset += written
                continue
            take = min(self.block_size - in_block, token_count - position)
            block_id = self._private_block_id(sequence_id, block_index)
            old_values = self._read_block(block_id, layer_index)
            old_values[0, :, in_block : in_block + take].copy_(key[:, position : position + take])
            old_values[1, :, in_block : in_block + take].copy_(value[:, position : position + take])
            self._write_block(block_id, layer_index, old_values)
            position += take
            offset += take
        self._lengths[sequence_id] = offset
        self.peak_blocks = max(self.peak_blocks, self.used_blocks)

    def append_batch(
        self,
        sequence_ids: Sequence[int],
        layer_index: int,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        advance: bool | None = None,
    ) -> None:
        for row, sequence_id in enumerate(sequence_ids):
            self.append(sequence_id, layer_index, key[row], value[row], advance=advance)

    def get(self, sequence_id: int, layer_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._latent_cache is not None:
            c, _ = self._latent_cache[0].get(sequence_id, layer_index)
            r, _ = self._latent_cache[1].get(sequence_id, layer_index)
            return c[0].transpose(0, 1), r[0].transpose(0, 1)
        key, value, _ = self.get_batch([sequence_id], layer_index)
        return key[0], value[0]

    def get_batch(
        self,
        sequence_ids: Sequence[int],
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        if self._latent_cache is not None:
            compressed, _, latent_lengths = self._latent_cache[0].get_batch(
                sequence_ids,
                layer_index,
            )
            rope, _, _ = self._latent_cache[1].get_batch(sequence_ids, layer_index)
            return compressed[:, 0], rope[:, 0], latent_lengths
        self._ensure_layer(layer_index)
        sequence_ids = list(sequence_ids)
        rows = len(sequence_ids)
        lengths: list[int] = []
        retained_lengths: list[int] = []
        for sequence_id in sequence_ids:
            self._ensure_sequence(sequence_id)
            lengths.append(self._lengths[sequence_id])
            retained_lengths.append(
                max(0, self._lengths[sequence_id] - self._window_starts[sequence_id])
            )
        max_length = max(lengths, default=0)
        if max_length == 0:
            empty = torch.empty(
                rows,
                self.num_kv_heads,
                0,
                self.head_dimension,
                device=self.device,
                dtype=self.dtype,
            )
            return empty, empty.clone(), lengths
        if self._pool is None or self._scales is None:
            raise RuntimeError("quantized KV cache is not allocated")
        blocks_needed = max(
            (self.blocks_for_length(length) for length in retained_lengths),
            default=0,
        )
        if not blocks_needed:
            empty = torch.zeros(
                (rows, self.num_kv_heads, max_length, self.head_dimension),
                device=self.device,
                dtype=self.dtype,
            )
            return empty, empty.clone(), lengths
        index = self._block_index(sequence_ids, blocks_needed)
        gid = self.layer_to_group.get(layer_index, layer_index)
        gathered = self._layer_pool(layer_index).index_select(0, index.reshape(-1))
        if self._values_per_byte == 1:
            stored = gathered.view(
                rows,
                blocks_needed,
                2,
                self.num_kv_heads,
                self.block_size,
                self.head_dimension,
            )
        else:
            stored = gathered.view(
                rows,
                blocks_needed,
                2,
                self.num_kv_heads,
                self.block_size,
                self._packed_head_dimension,
            )
        scales = (
            self._scales[:, gid]
            .index_select(0, index.reshape(-1))
            .view(
                rows,
                blocks_needed,
                2,
                self.num_kv_heads,
                self.block_size if getattr(self, "per_token_scale", False) else 1,
                self._scale_groups,
            )
        )
        dense = self._dequantize_stored(stored, scales)
        full_length = blocks_needed * self.block_size
        key_full = (
            dense[:, :, 0]
            .permute(0, 2, 1, 3, 4)
            .reshape(rows, self.num_kv_heads, full_length, self.head_dimension)
        )
        value_full = (
            dense[:, :, 1]
            .permute(0, 2, 1, 3, 4)
            .reshape(rows, self.num_kv_heads, full_length, self.head_dimension)
        )
        if max_length == full_length and all(
            retained_length == max_length for retained_length in retained_lengths
        ):
            return key_full, value_full, lengths
        key = torch.zeros(
            (rows, self.num_kv_heads, max_length, self.head_dimension),
            device=self.device,
            dtype=self.dtype,
        )
        value = torch.zeros_like(key)
        for row, (sequence_id, retained_length) in enumerate(
            zip(sequence_ids, retained_lengths, strict=True)
        ):
            valid = min(
                retained_length,
                min(len(self._block_tables[sequence_id]), blocks_needed) * self.block_size,
            )
            if valid:
                key[row, :, :valid].copy_(key_full[row, :, :valid])
                value[row, :, :valid].copy_(value_full[row, :, :valid])
        return key, value, lengths

    def _copy_on_write(self, sequence_id: int, block_index: int) -> int:
        table = self._block_tables[sequence_id]
        block_id = table[block_index]
        if self._refcounts[block_id] <= 1:
            return block_id
        private_block = self._reserve(1)[0]
        assert self._pool is not None
        assert self._scales is not None
        self._pool[private_block].copy_(self._pool[block_id])
        self._scales[private_block].copy_(self._scales[block_id])
        table[block_index] = private_block
        self._bump_table_version(sequence_id)
        self._release(block_id)
        return private_block

    def copy_prefix(self, source_id: int, target_id: int) -> None:
        if self._latent_cache is not None:
            for cache in self._latent_cache:
                cache.copy_prefix(source_id, target_id)
            self._sync_latent_state()
            return
        self._ensure_sequence(source_id)
        self._ensure_sequence(target_id)
        if self._block_tables[target_id]:
            raise ValueError("copy_prefix requires an empty target sequence")
        length = self._lengths[source_id]
        source_start = self._window_starts[source_id]
        required = self.blocks_for_length(max(0, length - source_start))
        if required == 0:
            self._lengths[target_id] = length
            self._window_starts[target_id] = source_start
            return
        source_blocks = self._block_tables[source_id][:required]
        target_blocks = self._reserve(required)
        assert self._pool is not None
        assert self._scales is not None
        source_index = torch.as_tensor(source_blocks, dtype=torch.long, device=self.device)
        target_index = torch.as_tensor(target_blocks, dtype=torch.long, device=self.device)
        for group_index in range(self.num_groups):
            self._pool[:, group_index].index_copy_(
                0,
                target_index,
                self._pool[:, group_index].index_select(0, source_index),
            )
            self._scales[:, group_index].index_copy_(
                0,
                target_index,
                self._scales[:, group_index].index_select(0, source_index),
            )
        self._block_tables[target_id].extend(target_blocks)
        self._bump_table_version(target_id)
        self._lengths[target_id] = length
        self._window_starts[target_id] = source_start
        self.peak_blocks = max(self.peak_blocks, self.used_blocks)

    def clear(self) -> None:
        if self._latent_cache is not None:
            for cache in self._latent_cache:
                cache.clear()
            self._latent_cache = None
        super().clear()
        self._scales = None
