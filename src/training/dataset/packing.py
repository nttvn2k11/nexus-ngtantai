"""Pack token sequences, collate batches, and build DataLoader."""

from __future__ import annotations

import json
from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from pathlib import Path
from typing import Any, cast

import torch
from torch.utils.data import DataLoader, IterableDataset

from training.dataset.records import (
    DatasetRecord,
    DatasetStats,
    PackedSequence,
    PackedTensors,
    RecordSource,
    TokenizedRecord,
    iter_tokenized_records,
)


def pack_sequences(
    sequences: Iterable[TokenizedRecord | PackedSequence | Sequence[int] | Mapping[str, Any]],
    sequence_length: int,
    *,
    eos_token_id: int | None = None,
    pad_token_id: int = 0,
    drop_remainder: bool = False,
    include_metadata: bool = True,
) -> Iterator[PackedSequence]:
    """Pack variable-length token streams into fixed-length causal-LM samples.

    Records that do not declare ``segment_ids`` get an auto-assigned id, chosen to
    not collide with any declared id in the same sample -- even when a record that
    declares arrives later. Caller-declared ids (even within a source
    ``PackedSequence``) are preserved bit-for-bit: segment comparison only matters
    within a sample, so auto-assigned ids need not be globally unique, only unique
    within the sample containing them.
    """

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    buffer: list[int] = []
    mask_buffer: list[int] = []
    loss_mask_buffer: list[int] = []
    metadata: list[dict[str, Any]] = []
    segment_ids: list[int] = []
    segment_counter = 0
    buffer_declared: set[int] = set()
    buffer_auto: set[int] = set()

    def reset_segment_namespaces() -> None:
        nonlocal buffer_declared, buffer_auto
        buffer_declared = set()
        buffer_auto = set()

    def allocate_auto_segment() -> int:
        nonlocal segment_counter
        while segment_counter in buffer_declared:
            segment_counter += 1
        value = segment_counter
        segment_counter += 1
        buffer_auto.add(value)
        return value

    def repair_auto_collisions(declared: set[int]) -> None:
        """Renumber auto-assigned ids already in buffer if a record declares a collision.

        Declared ids are kept bit-for-bit, so auto-assigned ids yield. Every position
        carrying a duplicate value in the buffer is auto-assigned: a declared id only
        enters the buffer after colliding auto-assigned ids have been renumbered.
        """

        nonlocal segment_counter
        for value in sorted(declared & buffer_auto):
            while (
                segment_counter in buffer_declared
                or segment_counter in declared
                or segment_counter in buffer_auto
            ):
                segment_counter += 1
            replacement = segment_counter
            segment_counter += 1
            for index, existing in enumerate(segment_ids):
                if existing == value:
                    segment_ids[index] = replacement
            buffer_auto.discard(value)
            buffer_auto.add(replacement)

    def emit() -> PackedSequence | None:
        nonlocal buffer, mask_buffer, loss_mask_buffer, metadata, segment_ids
        if not buffer:
            return None
        length = len(buffer)
        if length < sequence_length:
            if drop_remainder:
                buffer = []
                mask_buffer = []
                loss_mask_buffer = []
                metadata = []
                segment_ids = []
                reset_segment_namespaces()
                return None
            buffer.extend([int(pad_token_id)] * (sequence_length - length))
            mask_buffer.extend([0] * (sequence_length - length))
            loss_mask_buffer.extend([0] * (sequence_length - length))
            if include_metadata:
                metadata.extend({} for _ in range(sequence_length - length))
            segment_ids.extend([-1] * (sequence_length - length))
        input_ids = buffer[:sequence_length]
        attention_mask = mask_buffer[:sequence_length]
        loss_mask = loss_mask_buffer[:sequence_length]
        labels = [token if keep else -100 for token, keep in zip(input_ids, loss_mask, strict=True)]
        item_metadata = metadata[:sequence_length] if include_metadata else []
        result = PackedSequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            segment_ids=segment_ids[:sequence_length],
            metadata=item_metadata,
        )
        buffer = []
        mask_buffer = []
        loss_mask_buffer = []
        metadata = []
        segment_ids = []
        reset_segment_namespaces()
        return result

    ids: Sequence[int]
    source_mask: Sequence[int] | None
    source_loss_mask: Sequence[int] | None
    item_metadata: list[dict[str, Any]]
    source_segments: list[int]
    for value in sequences:
        declared_segments = False
        source_loss_mask = None
        if isinstance(value, PackedSequence):
            ids = value.input_ids
            source_mask = value.attention_mask
            source_loss_mask = [0 if label == -100 else 1 for label in value.labels]
            item_metadata = value.metadata
            source_segments = list(value.segment_ids)
            declared_segments = True
        elif isinstance(value, TokenizedRecord):
            ids = value.input_ids
            source_mask = value.attention_mask
            source_loss_mask = value.loss_mask
            item_metadata = [dict(value.metadata)] if value.metadata else [{}]
            source_segments = []
        elif isinstance(value, Mapping):
            ids = value.get("input_ids", value.get("ids", []))
            source_mask = value.get("attention_mask")
            source_loss_mask = value.get("loss_mask")
            item_metadata = [dict(value.get("metadata", {}))] if value.get("metadata") else [{}]
            declared = [int(item) for item in value.get("segment_ids", [])]
            if declared and len(declared) != len(ids):
                raise ValueError(
                    f"record {value.get('id', '<unknown>')!r} carries {len(declared)} "
                    f"segment ids for {len(ids)} tokens"
                )
            source_segments = declared
            declared_segments = bool(declared)
        elif isinstance(value, (str, bytes, DatasetRecord)):
            raise TypeError(
                "raw text records must be tokenized before packing; pass a tokenizer to "
                "PackedTokenDataset or use iter_tokenized_records"
            )
        else:
            ids = value
            source_mask = None
            item_metadata = [{}]
            source_segments = []
        ids = [int(token) for token in ids]
        source_mask = [int(v) for v in (source_mask if source_mask is not None else [1] * len(ids))]
        if len(source_mask) != len(ids):
            raise ValueError("attention_mask must have the same length as input_ids")
        if source_loss_mask is not None:
            resolved_loss_mask = [int(v) for v in source_loss_mask]
            if len(resolved_loss_mask) != len(ids):
                raise ValueError("loss_mask must have the same length as input_ids")
        else:
            resolved_loss_mask = list(source_mask)
        if not ids:
            continue
        if declared_segments:
            repair_auto_collisions(set(source_segments))
        else:
            source_segments = [allocate_auto_segment()] * len(ids)
        if eos_token_id is not None:
            ids = [*ids, int(eos_token_id)]
            source_mask = [*source_mask, 1]
            resolved_loss_mask = [
                *resolved_loss_mask,
                resolved_loss_mask[-1] if source_loss_mask is not None else 1,
            ]
            item_metadata = [*item_metadata, {}]
            source_segments = [*source_segments, source_segments[-1] if source_segments else 0]
        cursor = 0
        while cursor < len(ids):
            remaining = sequence_length - len(buffer)
            take = min(remaining, len(ids) - cursor)
            buffer.extend(ids[cursor : cursor + take])
            mask_buffer.extend(source_mask[cursor : cursor + take])
            loss_mask_buffer.extend(resolved_loss_mask[cursor : cursor + take])
            taken_segments = source_segments[cursor : cursor + take]
            segment_ids.extend(taken_segments)
            if declared_segments:
                buffer_declared.update(taken_segments)
            else:
                buffer_auto.update(taken_segments)
            if include_metadata:
                if len(item_metadata) == 1:
                    metadata.extend([dict(item_metadata[0])] * take)
                else:
                    start = min(cursor, max(0, len(item_metadata) - 1))
                    stop = min(cursor + take, len(item_metadata))
                    chunk = item_metadata[start:stop]
                    if len(chunk) < take:
                        chunk = [*chunk, *({} for _ in range(take - len(chunk)))]
                    metadata.extend(dict(item) for item in chunk)
            cursor += take
            if len(buffer) == sequence_length:
                packed = emit()
                if packed is not None:
                    yield packed
    packed = emit()
    if packed is not None:
        yield packed


class PackedTokenDataset(IterableDataset[PackedSequence]):
    """Iterable dataset that packs tokenized records on the worker process."""

    def __init__(
        self,
        sequences: RecordSource | Iterable[TokenizedRecord | Sequence[int] | Mapping[str, Any]],
        sequence_length: int,
        *,
        tokenizer: Any | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int = 0,
        drop_remainder: bool = False,
        rank: int = 0,
        world_size: int = 1,
        include_metadata: bool = False,
    ) -> None:
        self.sequences = sequences
        self.sequence_length = sequence_length
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.drop_remainder = drop_remainder
        self.rank = rank
        self.world_size = max(1, world_size)
        self.epoch = 0
        self.include_metadata = include_metadata

    def set_epoch(self, epoch: int) -> None:
        """Record epoch so successive reads follow a different shard order."""

        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch must be an integer")
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def __iter__(self) -> Iterator[PackedSequence]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1
        total_shards = self.world_size * num_workers
        shard = (self.rank * num_workers + worker_id + self.epoch) % total_shards
        source = self.sequences
        if callable(source) and not isinstance(source, (str, Path)):
            source = source()
        if self.tokenizer is not None:
            if isinstance(source, (str, Path)):
                from training.dataset.records import iter_records

                raw_stream: Iterable[Any] = iter_records(source)
            elif isinstance(source, Mapping):
                raw_stream = [source]
            else:
                raw_stream = cast(Iterable[Any], source)

            def sharded_raw() -> Iterator[Any]:
                for index, record in enumerate(raw_stream):
                    if index % total_shards == shard:
                        yield record

            sharded: Iterable[Any] = iter_tokenized_records(
                cast(RecordSource, sharded_raw()),
                self.tokenizer,
            )
        else:
            records = cast(Iterable[Any], source)

            def sharded_records() -> Iterator[Any]:
                for index, record in enumerate(records):
                    if index % total_shards == shard:
                        yield record

            sharded = sharded_records()

        yield from pack_sequences(
            sharded,
            self.sequence_length,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            drop_remainder=self.drop_remainder,
            include_metadata=self.include_metadata,
        )

    def __len__(self) -> int:
        """Estimated sample count, used only for progress reporting.

        Streaming sources have no fixed length (records are packed as they flow through,
        and each epoch reads a rotated shard), so this number is an estimate derived from
        the record count when it can be counted.
        """

        if isinstance(self.sequences, Sequence) and not isinstance(self.sequences, (str, bytes)):
            total = self._count_tokens(self.sequences)
            if total is None:
                return 0
            return max(1, total // (self.sequence_length * self.world_size))
        return 0

    @staticmethod
    def _count_tokens(sequences: Any) -> int | None:
        """Total token count of countable records, ``None`` when not derivable."""

        try:
            items = list(sequences)
        except TypeError:
            return None
        total = 0
        for item in items:
            if isinstance(item, TokenizedRecord):
                total += len(item.input_ids)
            elif isinstance(item, Mapping):
                ids = item.get("input_ids", item.get("ids"))
                if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
                    return None
                total += len(ids)
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                total += len(item)
            else:
                return None
        return total


StreamingTokenDataset = PackedTokenDataset
TokenizedDataset = PackedTokenDataset


def _stack_or_pad(tensors: Sequence[torch.Tensor], pad_value: int) -> torch.Tensor:
    """Stack 1-D tensors into a batch, padding only when lengths truly differ.

    A packed batch usually has all samples the same length (the packer drops the
    remainder), and ``pad_sequence`` copies all data just to pad something that
    needs no padding. ``torch.stack`` builds a 2-D tensor in a single pass.
    """

    width = tensors[0].numel()
    rows = list(tensors)
    if all(tensor.numel() == width for tensor in rows[1:]):
        return torch.stack(rows)
    return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=pad_value)


def collate_packed_sequences(
    batch: Sequence[PackedSequence | Mapping[str, Any] | torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert packed samples into padded tensors for causal LM.

    ``attention_mask`` and ``segment_ids`` are only emitted when they carry
    information. A fully valid batch and a sample with just one document need no
    mask at all, and dropping them lets the model keep a single causal attention
    path instead of materializing a special ``[batch, 1, sequence, sequence]`` mask,
    which is activation overhead for long training sequences.
    """

    if not batch:
        raise ValueError("cannot collate an empty batch")
    if isinstance(batch[0], PackedTensors):
        tensor_batch = cast(Sequence[PackedTensors], batch)
        width = int(tensor_batch[0].input_ids.numel())
        if any(int(item.input_ids.numel()) != width for item in tensor_batch):
            raise ValueError("packed tensor rows in a batch must share one length")
        device = tensor_batch[0].input_ids.device

        def stack_optional(
            values: Sequence[torch.Tensor | None],
            default: int,
        ) -> torch.Tensor | None:
            if all(value is None for value in values):
                return None
            rows = [
                value
                if value is not None
                else torch.full((width,), default, dtype=torch.long, device=device)
                for value in values
            ]
            return torch.stack([row.long() for row in rows])

        stacked: dict[str, torch.Tensor] = {
            "input_ids": torch.stack([item.input_ids.long() for item in tensor_batch]),
            "labels": torch.stack([item.labels.long() for item in tensor_batch]),
        }
        mask = stack_optional([item.attention_mask for item in tensor_batch], 1)
        if mask is not None and bool((mask == 0).any()):
            stacked["attention_mask"] = mask
        segments = stack_optional([item.segment_ids for item in tensor_batch], 0)
        if segments is not None and _has_document_boundaries(segments):
            stacked["segment_ids"] = segments
        return stacked
    if isinstance(batch[0], PackedSequence):
        packed_batch = cast(Sequence[PackedSequence], batch)
        if len({len(item.input_ids) for item in packed_batch}) == 1:
            uniform: dict[str, torch.Tensor] = {
                "input_ids": torch.tensor(
                    [item.input_ids for item in packed_batch],
                    dtype=torch.long,
                ),
                "labels": torch.tensor([item.labels for item in packed_batch], dtype=torch.long),
            }
            if any(0 in item.attention_mask for item in packed_batch):
                uniform["attention_mask"] = torch.tensor(
                    [item.attention_mask for item in packed_batch],
                    dtype=torch.long,
                )
            if any(
                item.segment_ids and min(item.segment_ids) != max(item.segment_ids)
                for item in packed_batch
            ):
                uniform["segment_ids"] = torch.tensor(
                    [item.segment_ids for item in packed_batch],
                    dtype=torch.long,
                )
            return uniform
        input_ids = [torch.tensor(item.input_ids, dtype=torch.long) for item in packed_batch]
        attention_mask = [
            torch.tensor(item.attention_mask, dtype=torch.long) for item in packed_batch
        ]
        labels = [torch.tensor(item.labels, dtype=torch.long) for item in packed_batch]
        segment_ids = [torch.tensor(item.segment_ids, dtype=torch.long) for item in packed_batch]
        has_segment_ids = True
    else:
        input_ids = []
        attention_mask = []
        labels = []
        segment_ids = []
        has_segment_ids = False
        for item in batch:
            if isinstance(item, torch.Tensor):
                ids = item
                if ids.ndim == 2:
                    ids = ids[0]
                elif ids.ndim != 1:
                    raise ValueError(
                        f"expected a 1D or single-sample 2D tensor, got shape {tuple(ids.shape)}"
                    )
                mask = torch.ones_like(ids, dtype=torch.long)
                target = ids.clone()
                segments = torch.zeros_like(ids, dtype=torch.long)
            elif isinstance(item, Mapping):
                ids = torch.as_tensor(item.get("input_ids", item.get("ids")), dtype=torch.long)
                if ids.ndim == 2:
                    ids = ids[0]
                elif ids.ndim != 1:
                    raise ValueError(f"expected 1D input_ids, got shape {tuple(ids.shape)}")
                mask = torch.as_tensor(
                    item.get("attention_mask", torch.ones_like(ids)),
                    dtype=torch.long,
                )
                if mask.ndim == 2:
                    mask = mask[0]
                elif mask.ndim != 1:
                    raise ValueError(f"expected 1D attention_mask, got shape {tuple(mask.shape)}")
                target = torch.as_tensor(item.get("labels", ids.clone()), dtype=torch.long)
                if target.ndim == 2:
                    target = target[0]
                elif target.ndim != 1:
                    raise ValueError(f"expected 1D labels, got shape {tuple(target.shape)}")
                target = target.clone()
                if target.size() != ids.size():
                    raise ValueError(
                        f"labels have {target.numel()} entries for {ids.numel()} input_ids"
                    )
                declared = item.get("segment_ids")
                has_declared = declared is not None and (
                    declared.numel() > 0
                    if isinstance(declared, torch.Tensor)
                    else len(declared) > 0
                )
                if has_declared:
                    has_segment_ids = True
                    segments = torch.as_tensor(declared, dtype=torch.long)
                    if segments.ndim == 2:
                        segments = segments[0]
                    elif segments.ndim != 1:
                        raise ValueError(
                            f"expected 1D segment_ids, got shape {tuple(segments.shape)}"
                        )
                    if segments.size() != ids.size():
                        raise ValueError(
                            f"segment_ids have {segments.numel()} entries for "
                            f"{ids.numel()} input_ids"
                        )
                else:
                    segments = torch.zeros_like(ids, dtype=torch.long)
            else:
                raise TypeError(f"unsupported batch item: {type(item)!r}")
            input_ids.append(ids)
            attention_mask.append(mask)
            labels.append(target)
            segment_ids.append(segments)
    result: dict[str, torch.Tensor] = {
        "input_ids": _stack_or_pad(input_ids, 0),
        "labels": _stack_or_pad(labels, -100),
    }
    padded_mask = _stack_or_pad(attention_mask, 0)
    if bool((padded_mask == 0).any()):
        result["attention_mask"] = padded_mask
    if has_segment_ids:
        padded_segments = _stack_or_pad(segment_ids, -1)
        if _has_document_boundaries(padded_segments):
            result["segment_ids"] = padded_segments
    return result


def _has_document_boundaries(segment_ids: torch.Tensor) -> bool:
    """Tell whether packed samples contain more than one document segment.

    A pack where every position shares one segment id has no document boundaries to
    split on, so the model can skip the two-dimensional segment mask. Padding
    positions carry ``-1`` and are thus counted as boundaries whenever a pack is cut.
    """

    if segment_ids.numel() == 0:
        return False
    return bool((segment_ids != segment_ids[..., :1]).any())


collate_tokenized = collate_packed_sequences


def create_dataloader(
    dataset: IterableDataset[Any],
    *,
    batch_size: int = 1,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
) -> DataLoader[Any]:
    """Wrap a streaming dataset in a ``DataLoader`` with packed collate.

    ``prefetch_factor`` is the number of microbatches each worker prepares ahead
    before the training loop asks for them. It only matters with workers, so the
    value is only passed down in that case: ``DataLoader`` rejects it with
    ``num_workers=0``.
    """

    options: dict[str, Any] = {}
    if num_workers > 0 and prefetch_factor is not None:
        options["prefetch_factor"] = prefetch_factor
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        collate_fn=collate_packed_sequences,
        **options,
    )


def write_metadata(
    path: str | Path,
    stats: DatasetStats,
    *,
    sources: Mapping[str, Any] | None = None,
) -> Path:
    """Write a small sidecar file recording the source of a filtered stream."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"stats": stats.as_dict()}
    if sources is not None:
        payload["sources"] = dict(sources)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return output


__all__ = [
    "PackedTokenDataset",
    "StreamingTokenDataset",
    "TokenizedDataset",
    "collate_packed_sequences",
    "collate_tokenized",
    "create_dataloader",
    "pack_sequences",
    "write_metadata",
]
