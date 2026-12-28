"""Block read/write (allocate, append, get, copy-on-write) for PagedKVCache."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast, overload

import torch

from inference.kv_cache.paged_state import _PagedState
from inference.kv_cache.streaming import (
    PagedAttentionSupport,
    _LatentKVPayload,
)


class _PagedAccessMixin(_PagedState):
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
        self._ensure_sequence(sequence_id)
        self._ensure_layer(layer_index)
        if self._is_group_alias(layer_index):
            if advance is None:
                advance = layer_index == 0
            if advance and value is not None:
                token_count = cast(torch.Tensor, key).size(-2)
                self._lengths[sequence_id] = max(self._lengths[sequence_id], token_count)
            return
        if self.latent_width is not None:
            latent_width = self.latent_width
            decoupled_width = self.decoupled_width
            assert decoupled_width is not None
            group = self.layer_to_group.get(layer_index, layer_index)
            compressed, rope = self._normalize_latent_payload(key)
            token_count = compressed.size(1)
            if token_count == 0:
                return
            if advance is None:
                advance = layer_index == 0
            offset = (
                self._lengths[sequence_id]
                if advance
                else max(0, self._lengths[sequence_id] - token_count)
            )
            offset, compressed, rope, token_count = self._skip_evicted(
                sequence_id,
                offset,
                token_count,
                compressed,
                rope,
            )
            if token_count <= 0:
                return
            required = self.blocks_for_length(
                max(0, offset + token_count - self._window_starts[sequence_id])
            )
            missing = required - len(self._block_tables[sequence_id])
            if missing > 0:
                self._block_tables[sequence_id].extend(self._reserve(missing))
                self._bump_table_version(sequence_id)
            assert self._latent_compressed is not None
            assert self._latent_decoupled is not None
            position = 0
            while position < token_count:
                block_index, in_block = divmod(offset + position, self.block_size)
                if in_block == 0 and token_count - position >= self.block_size:
                    full_blocks = (token_count - position) // self.block_size
                    written = full_blocks * self.block_size
                    block_ids = torch.as_tensor(
                        [
                            self._private_block_id(sequence_id, block_index + step)
                            for step in range(full_blocks)
                        ],
                        dtype=torch.long,
                        device=self.device,
                    )
                    compressed_blocks = compressed[:, position : position + written].transpose(0, 1)
                    rope_blocks = rope[:, position : position + written].transpose(0, 1)
                    self._latent_compressed[:, group].index_copy_(
                        0,
                        block_ids,
                        compressed_blocks.reshape(full_blocks, self.block_size, latent_width),
                    )
                    self._latent_decoupled[:, group].index_copy_(
                        0,
                        block_ids,
                        rope_blocks.reshape(full_blocks, self.block_size, decoupled_width),
                    )
                    position += written
                    continue
                take = min(self.block_size - in_block, token_count - position)
                block_id = self._private_block_id(sequence_id, block_index)
                stop = position + take
                self._latent_compressed[block_id, group, in_block : in_block + take].copy_(
                    compressed[:, position:stop].transpose(0, 1)
                )
                self._latent_decoupled[block_id, group, in_block : in_block + take].copy_(
                    rope[:, position:stop].transpose(0, 1)
                )
                position = stop
            self._lengths[sequence_id] = offset + token_count
            return
        if value is None:
            raise ValueError("value is required for the shared-KV cache")
        key = cast(torch.Tensor, key)
        value = cast(torch.Tensor, value)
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
        if token_count <= 0:
            return
        table = self._block_tables[sequence_id]
        required = self.blocks_for_length(
            max(0, offset + token_count - self._window_starts[sequence_id])
        )
        missing = required - len(table)
        if missing > 0:
            table.extend(self._reserve(missing))
            self._bump_table_version(sequence_id)
        if self._pool is None:
            raise RuntimeError("paged KV cache is not allocated")
        position = 0
        while position < token_count:
            block_index, in_block = divmod(offset, self.block_size)
            take = min(self.block_size - in_block, token_count - position)
            if in_block == 0 and token_count - position >= self.block_size:
                full_blocks = (token_count - position) // self.block_size
                block_id_list = self._private_block_ids(sequence_id, block_index, full_blocks)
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
                self._layer_pool(layer_index).index_copy_(
                    0,
                    torch.as_tensor(block_id_list, dtype=torch.long, device=self.device),
                    torch.stack(
                        (key_blocks.permute(1, 0, 2, 3), value_blocks.permute(1, 0, 2, 3)),
                        dim=1,
                    ).to(dtype=self.dtype),
                )
                position += written
                offset += written
                continue
            block_id = self._private_block_id(sequence_id, block_index)
            block = self._layer_pool(layer_index)[block_id]
            block[0, :, in_block : in_block + take].copy_(key[:, position : position + take])
            block[1, :, in_block : in_block + take].copy_(value[:, position : position + take])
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
        rows = len(sequence_ids)
        if rows == 0:
            return
        if self.latent_width is not None:
            for row, sequence_id in enumerate(sequence_ids):
                self.append(
                    sequence_id,
                    layer_index,
                    cast("tuple[torch.Tensor, torch.Tensor]", key[row]),
                    None,
                    advance=advance,
                )
            return
        if key.dim() != 4 or value.dim() != 4:
            raise ValueError("append_batch expects rank-4 [rows, K, T, D] tensors")
        if key.size(0) != rows or value.shape != key.shape:
            raise ValueError("append_batch expects one key and value row per sequence")
        if key.size(1) != self.num_kv_heads or key.size(3) != self.head_dimension:
            raise ValueError("key shape does not match cache dimensions")
        token_count = key.size(2)
        if token_count == 0:
            return
        if advance is None:
            advance = layer_index == 0
        if (
            token_count != 1
            or rows < 2
            or len(set(sequence_ids)) != rows
            or self._is_group_alias(layer_index)
        ):
            for row, sequence_id in enumerate(sequence_ids):
                self.append(sequence_id, layer_index, key[row], value[row], advance=advance)
            return
        self._ensure_layer(layer_index)
        offsets: list[int] = []
        block_indexes: list[int] = []
        slots: list[int] = []
        for sequence_id in sequence_ids:
            self._ensure_sequence(sequence_id)
            offset = self._lengths[sequence_id]
            if not advance:
                offset = max(0, offset - token_count)
            if offset < self._window_starts[sequence_id]:
                for row, other in enumerate(sequence_ids):
                    self.append(other, layer_index, key[row], value[row], advance=advance)
                return
            block_index, slot = divmod(offset, self.block_size)
            offsets.append(offset)
            block_indexes.append(block_index)
            slots.append(slot)
        block_ids: list[int] = []
        for sequence_id, offset, block_index in zip(
            sequence_ids,
            offsets,
            block_indexes,
            strict=True,
        ):
            required = self.blocks_for_length(
                max(0, offset + token_count - self._window_starts[sequence_id])
            )
            table = self._block_tables[sequence_id]
            missing = required - len(table)
            if missing > 0:
                table.extend(self._reserve(missing))
                self._bump_table_version(sequence_id)
            block_ids.append(self._private_block_id(sequence_id, block_index))
        if self._pool is None:
            raise RuntimeError("paged KV cache is not allocated")
        pool = self._layer_pool(layer_index)
        index = torch.as_tensor(block_ids, dtype=torch.long, device=self.device)
        slot_index = torch.as_tensor(slots, dtype=torch.long, device=self.device)
        pool[index, 0, :, slot_index, :] = key[:, :, 0, :].to(dtype=self.dtype)
        pool[index, 1, :, slot_index, :] = value[:, :, 0, :].to(dtype=self.dtype)
        for sequence_id, offset in zip(sequence_ids, offsets, strict=True):
            self._lengths[sequence_id] = offset + token_count
        self.peak_blocks = max(self.peak_blocks, self.used_blocks)

    def _skip_evicted(
        self,
        sequence_id: int,
        offset: int,
        token_count: int,
        first: torch.Tensor,
        second: torch.Tensor,
    ) -> tuple[int, torch.Tensor, torch.Tensor, int]:
        retained_start = self._window_starts[sequence_id]
        if offset >= retained_start:
            return offset, first, second, token_count
        skip = min(retained_start - offset, token_count)
        return (
            offset + skip,
            first[:, skip:],
            second[:, skip:],
            token_count - skip,
        )

    def _private_block_ids(self, sequence_id: int, block_index: int, count: int) -> list[int]:
        if count <= 0:
            return []
        window_base = self._window_starts[sequence_id] // self.block_size
        first = block_index - window_base
        table = self._block_tables[sequence_id]
        candidate = table[first : first + count]
        if len(candidate) == count and max(self._refcounts[block] for block in candidate) <= 1:
            return candidate
        return [self._private_block_id(sequence_id, block_index + step) for step in range(count)]

    def _private_block_id(self, sequence_id: int, block_index: int) -> int:
        block_index -= self._window_starts[sequence_id] // self.block_size
        block_id = self._block_tables[sequence_id][block_index]
        if self._refcounts[block_id] > 1:
            return self._copy_on_write(sequence_id, block_index)
        return block_id

    def get(self, sequence_id: int, layer_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_sequence(sequence_id)
        self._ensure_layer(layer_index)
        length = self._lengths[sequence_id]
        if self.latent_width is not None:
            assert self.decoupled_width is not None
            if length == 0:
                return (
                    torch.empty(
                        self.latent_width,
                        0,
                        device=self.device,
                        dtype=self.dtype,
                    ),
                    torch.empty(
                        self.decoupled_width,
                        0,
                        device=self.device,
                        dtype=self.dtype,
                    ),
                )
            compressed, rope, _ = self.get_batch([sequence_id], layer_index)
            return compressed[0].transpose(0, 1), rope[0].transpose(0, 1)
        key, value, _ = self.get_batch([sequence_id], layer_index)
        return key[0], value[0]

    def get_batch(
        self,
        sequence_ids: Sequence[int],
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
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
        if self.latent_width is not None:
            assert self.decoupled_width is not None
            if max_length == 0:
                return (
                    torch.empty(
                        (rows, 0, self.latent_width),
                        device=self.device,
                        dtype=self.dtype,
                    ),
                    torch.empty(
                        (rows, 0, self.decoupled_width),
                        device=self.device,
                        dtype=self.dtype,
                    ),
                    lengths,
                )
            compressed = torch.zeros(
                (rows, max_length, self.latent_width),
                device=self.device,
                dtype=self.dtype,
            )
            rope = torch.zeros(
                (rows, max_length, self.decoupled_width),
                device=self.device,
                dtype=self.dtype,
            )
            blocks_needed = max(
                (self.blocks_for_length(length) for length in retained_lengths),
                default=0,
            )
            if blocks_needed:
                assert self._latent_compressed is not None
                assert self._latent_decoupled is not None
                index = self._block_index(sequence_ids, blocks_needed)
                layer = self.layer_to_group.get(layer_index, layer_index)
                gathered_compressed = self._latent_compressed[:, layer].index_select(
                    0,
                    index.reshape(-1),
                )
                gathered_decoupled = self._latent_decoupled[:, layer].index_select(
                    0,
                    index.reshape(-1),
                )
                gathered_compressed = gathered_compressed.view(
                    rows,
                    blocks_needed * self.block_size,
                    self.latent_width,
                )
                gathered_decoupled = gathered_decoupled.view(
                    rows,
                    blocks_needed * self.block_size,
                    self.decoupled_width,
                )
                for row, (sequence_id, retained_length) in enumerate(
                    zip(sequence_ids, retained_lengths, strict=True)
                ):
                    valid = min(
                        retained_length,
                        min(len(self._block_tables[sequence_id]), blocks_needed) * self.block_size,
                    )
                    if valid:
                        compressed[row, :valid].copy_(gathered_compressed[row, :valid])
                        rope[row, :valid].copy_(gathered_decoupled[row, :valid])
            return compressed, rope, lengths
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
        gathered = self._layer_pool(layer_index).index_select(0, index.reshape(-1))
        dense = gathered.view(
            rows,
            blocks_needed,
            2,
            self.num_kv_heads,
            self.block_size,
            self.head_dimension,
        )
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

    def attention_pages(self, sequence_id: int, layer_index: int) -> Any:
        return self.iter_blocks(sequence_id, layer_index)

    def retained_range(self, sequence_id: int) -> tuple[int, int]:
        self._ensure_sequence(sequence_id)
        return self._window_starts[sequence_id], self._lengths[sequence_id]

    def retained_start(self, sequence_id: int) -> int:
        return self.retained_range(sequence_id)[0]

    def paged_attention_support(self) -> PagedAttentionSupport:
        if self.latent_width is not None:
            return PagedAttentionSupport(
                available=False,
                reason=(
                    "latent (MLA) pages store a compressed KV pair, so paged attention "
                    "needs a caller-supplied key/value projection"
                ),
                page_size=self.block_size,
                requires_latent_projection=True,
            )
        return PagedAttentionSupport(available=True, page_size=self.block_size)
