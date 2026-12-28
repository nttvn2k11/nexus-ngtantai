r"""
Cache packed tokens as a memory-mapped file.

The default training path tokenizes and re-packs the corpus every epoch, on every worker: a
corpus read a second time costs just as much as the first. Caching here turns the packed output
into an immutable on-disk snapshot -- every later epoch is just an ``mmap`` and a copy of each
row.

The snapshot is tied to three things that determine its contents: ``sequence_length`` ,
``eos_token_id`` /``pad_token_id`` and the tokenizer fingerprint. Changing any of them and
reusing the old cache would silently train on tokens from a different tokenizer, so the manifest
refuses instead of guessing.

Format ``nexus-packed-v1`` : ``manifest.json`` plus per-shard ``.npy`` files. ``input_ids`` is
always present; ``attention_mask`` is only written when a shard has masked positions;
``segment_ids`` is only written when a shard has document boundaries. ``labels`` is not stored:
it is derived from the mask on read, using the ``token if mask else -100`` convention.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from training.dataset import (
    PackedSequence,
    PackedTensors,
    RecordSource,
    iter_tokenized_records,
    pack_sequences,
)

FORMAT_VERSION = "nexus-packed-v1"
DEFAULT_SHARD_SEQUENCES = 4096
_IGNORE_INDEX = -100
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def tokenizer_fingerprint(tokenizer: Any | None) -> str | None:
    r"""
    SHA256 fingerprint of the tokenizer, or ``None`` when it cannot be determined.

    The ``tokenizers`` backend's ``to_str()`` serializes the whole model and post processor;
    that is the most complete identifier. When the backend has none, the triple
    ``(vocab_size, eos, pad)`` still distinguishes most tokenizer changes.
    """

    if tokenizer is None:
        return None
    backend = getattr(tokenizer, "tokenizer", tokenizer)
    to_str = getattr(backend, "to_str", None)
    if callable(to_str):
        try:
            payload = to_str()
        except Exception:  # pragma: no cover
            payload = None
        if isinstance(payload, str) and payload:
            return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    parts = [
        getattr(tokenizer, "vocab_size", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
    ]
    if all(part is None for part in parts):
        return None
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


def build_packed_cache(
    records: RecordSource | Iterable[Any],
    output_dir: str | Path,
    *,
    sequence_length: int,
    tokenizer: Any | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int = 0,
    shard_sequences: int = DEFAULT_SHARD_SEQUENCES,
    overwrite: bool = False,
    source: str | None = None,
) -> dict[str, Any]:
    r"""
    Pack a record stream into a cache directory and return the manifest.

    Only full samples are written (``drop_remainder=True``): the cache has no padding, so
    ``attention_mask`` appears only when the record itself declares masked tokens. Writing to a
    temporary directory at the same level and then ``os.replace`` ensures an interrupted run
    does not leave a half-built cache under a valid name.
    """

    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
        raise TypeError("sequence_length must be an integer")
    if sequence_length <= 1:
        raise ValueError("sequence_length must be at least 2")
    if isinstance(shard_sequences, bool) or not isinstance(shard_sequences, int):
        raise TypeError("shard_sequences must be an integer")
    if shard_sequences <= 0:
        raise ValueError("shard_sequences must be positive")
    output = Path(output_dir)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"packed cache already exists: {output}; pass overwrite=True to rebuild it"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.parent / f".{output.name}.tmp-{os.getpid()}"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)

    fingerprint = tokenizer_fingerprint(tokenizer)
    source_description = source if source is not None else _describe_source(records)
    tokenized = iter_tokenized_records(records, tokenizer)
    sequences = pack_sequences(
        tokenized,
        sequence_length,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        drop_remainder=True,
        include_metadata=False,
    )

    shards: list[dict[str, Any]] = []
    total = 0
    rows: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = []

    def flush() -> None:
        nonlocal rows, total
        if not rows:
            return
        index = len(shards)
        name = f"shard-{index:05d}"
        has_mask = any(mask is not None for _, mask, _, _ in rows)
        has_segments = any(segments is not None for _, _, segments, _ in rows)
        has_loss_mask = any(loss_mask is not None for _, _, _, loss_mask in rows)
        np.save(temp / f"{name}.input_ids.npy", np.stack([row[0] for row in rows]))
        if has_mask:
            ones = np.ones(sequence_length, dtype=np.int32)
            np.save(
                temp / f"{name}.attention_mask.npy",
                np.stack([row[1] if row[1] is not None else ones for row in rows]),
            )
        if has_segments:
            zeros = np.zeros(sequence_length, dtype=np.int32)
            np.save(
                temp / f"{name}.segment_ids.npy",
                np.stack([row[2] if row[2] is not None else zeros for row in rows]),
            )
        if has_loss_mask:
            ones = np.ones(sequence_length, dtype=np.int32)
            np.save(
                temp / f"{name}.loss_mask.npy",
                np.stack(
                    [
                        row[3] if row[3] is not None else (row[1] if row[1] is not None else ones)
                        for row in rows
                    ]
                ),
            )
        shard_entry: dict[str, Any] = {
            "name": name,
            "count": len(rows),
            "has_attention_mask": has_mask,
            "has_segment_ids": has_segments,
        }
        if has_loss_mask:
            shard_entry["has_loss_mask"] = True
        shards.append(shard_entry)
        total += len(rows)
        rows = []

    try:
        for sequence in sequences:
            rows.append(_row_arrays(sequence))
            if len(rows) >= shard_sequences:
                flush()
        flush()
        if total == 0:
            raise ValueError(
                f"dataset produced no full sequence of {sequence_length} tokens; lower "
                "sequence_length or add more data"
            )
        manifest = {
            "format_version": FORMAT_VERSION,
            "sequence_length": sequence_length,
            "dtype": "int32",
            "count": total,
            "tokens": total * sequence_length,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "tokenizer_sha256": fingerprint,
            "source": source_description,
            "shards": shards,
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        backup: Path | None = None
        if output.exists():
            backup = output.parent / f".{output.name}.old-{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            os.replace(output, backup)
        try:
            os.replace(temp, output)
        except BaseException:
            if backup is not None:
                os.replace(backup, output)
            raise
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
        return manifest
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def _row_arrays(
    sequence: PackedSequence,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    r"""
    Convert a packed sample into int32 rows, dropping columns that carry no information.

    Returns ``(input_ids, attention_mask | None, segment_ids | None, loss_mask | None)``.
    ``loss_mask`` is only emitted when ``labels`` masks tokens that ``attention_mask`` keeps
    visible (for example, chat SFT prompts that must be attended to without contributing loss).
    """

    ids = np.asarray(sequence.input_ids, dtype=np.int64)
    if ids.size and (int(ids.min()) < _INT32_MIN or int(ids.max()) > _INT32_MAX):
        raise ValueError(
            f"token id outside the int32 range of the packed cache format: "
            f"min={int(ids.min())} max={int(ids.max())}"
        )
    mask_values = np.asarray(sequence.attention_mask, dtype=np.int64)
    mask = mask_values.astype(np.int32) if bool((mask_values == 0).any()) else None
    label_values = np.asarray(sequence.labels, dtype=np.int64)
    loss_values = (label_values != _IGNORE_INDEX).astype(np.int64)
    loss_mask = (
        loss_values.astype(np.int32)
        if not np.array_equal(loss_values, (mask_values != 0).astype(np.int64))
        else None
    )
    segment_values = np.asarray(sequence.segment_ids, dtype=np.int64)
    segments = (
        segment_values.astype(np.int32)
        if segment_values.size and np.unique(segment_values).size > 1
        else None
    )
    return ids.astype(np.int32), mask, segments, loss_mask


def _describe_source(records: Any) -> str | None:
    if isinstance(records, (str, Path)):
        return str(records)
    paths = getattr(records, "paths", None)
    if isinstance(paths, Sequence):
        return json.dumps([str(path) for path in paths])
    return None


class CachedPackedDataset(Dataset[PackedTensors]):
    r"""
    Map-style dataset over a ``nexus-packed-v1`` cache.

    A shard is only ``mmap`` ed when its first row is queried. ``__getstate__`` drops the open
    handles so pickling to a DataLoader worker does not drag along the open files; the worker
    re-opens its own shard.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        manifest_path = self.path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"packed cache manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, Mapping):
            raise ValueError(f"packed cache manifest must be a JSON object: {manifest_path}")
        self._manifest: dict[str, Any] = dict(manifest)
        if self._manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"unsupported packed cache format {self._manifest.get('format_version')!r}; "
                f"expected {FORMAT_VERSION!r}"
            )
        sequence_length = self._manifest.get("sequence_length")
        if not isinstance(sequence_length, int) or sequence_length < 2:
            raise ValueError("packed cache manifest has an invalid sequence_length")
        shards = self._manifest.get("shards")
        if not isinstance(shards, list):
            raise ValueError("packed cache manifest has no shard list")
        starts: list[int] = []
        running = 0
        for entry in shards:
            if not isinstance(entry, Mapping):
                raise ValueError("packed cache shard entry must be a JSON object")
            name = entry.get("name")
            if not isinstance(name, str) or not name or Path(name).name != name:
                raise ValueError(f"packed cache shard has an invalid name: {name!r}")
            count = entry.get("count")
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError(f"packed cache shard {name!r} has an invalid count")
            starts.append(running)
            running += count
        declared = self._manifest.get("count")
        if declared != running:
            raise ValueError(
                f"packed cache manifest declares {declared!r} sequences but its shards "
                f"hold {running}"
            )
        self._shards = [dict(entry) for entry in shards]
        self._starts = starts
        self._arrays: dict[int, dict[str, np.ndarray]] = {}

    @property
    def sequence_length(self) -> int:
        return int(self._manifest["sequence_length"])

    @property
    def tokenizer_sha256(self) -> str | None:
        value = self._manifest.get("tokenizer_sha256")
        return value if isinstance(value, str) else None

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    def __len__(self) -> int:
        return int(self._manifest["count"])

    def _shard_arrays(self, index: int) -> dict[str, np.ndarray]:
        cached = self._arrays.get(index)
        if cached is not None:
            return cached
        entry = self._shards[index]
        base = self.path / str(entry["name"])
        arrays: dict[str, np.ndarray] = {}
        names = ["input_ids"]
        if entry.get("has_attention_mask"):
            names.append("attention_mask")
        if entry.get("has_segment_ids"):
            names.append("segment_ids")
        if entry.get("has_loss_mask"):
            names.append("loss_mask")
        for name in names:
            array_path = base.with_name(f"{base.name}.{name}.npy")
            if not array_path.is_file():
                raise FileNotFoundError(f"packed cache shard file missing: {array_path}")
            array = np.load(array_path, mmap_mode="c", allow_pickle=False)
            if array.ndim != 2 or array.shape[1] != self.sequence_length:
                raise ValueError(
                    f"packed cache shard {array_path.name} has shape {array.shape}; "
                    f"expected rows of {self.sequence_length}"
                )
            if array.shape[0] != int(entry["count"]):
                raise ValueError(
                    f"packed cache shard {array_path.name} holds {array.shape[0]} rows; "
                    f"manifest says {entry['count']}"
                )
            arrays[name] = array
        self._arrays[index] = arrays
        return arrays

    def __getitem__(self, index: int) -> PackedTensors:
        length = len(self)
        if index < 0:
            index += length
        if index < 0 or index >= length:
            raise IndexError(f"packed cache index out of range: {index} of {length}")
        shard = _locate(self._starts, index)
        local = index - self._starts[shard]
        arrays = self._shard_arrays(shard)
        input_ids = torch.from_numpy(np.array(arrays["input_ids"][local])).long()
        mask = None
        if "attention_mask" in arrays:
            mask = torch.from_numpy(np.array(arrays["attention_mask"][local])).long()
        if "loss_mask" in arrays:
            loss_mask = torch.from_numpy(np.array(arrays["loss_mask"][local])).long()
            labels = input_ids.masked_fill(loss_mask == 0, _IGNORE_INDEX)
        elif mask is not None:
            labels = input_ids.masked_fill(mask == 0, _IGNORE_INDEX)
        else:
            labels = input_ids.clone()
        segments = None
        if "segment_ids" in arrays:
            segments = torch.from_numpy(np.array(arrays["segment_ids"][local])).long()
        return PackedTensors(
            input_ids=input_ids,
            labels=labels,
            attention_mask=mask,
            segment_ids=segments,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_arrays"] = {}
        return state

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        self.__dict__.update(state)
        self._arrays = {}


def _locate(starts: Sequence[int], index: int) -> int:
    low = 0
    high = len(starts) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if starts[middle] <= index:
            low = middle
        else:
            high = middle - 1
    return low


__all__ = [
    "CachedPackedDataset",
    "DEFAULT_SHARD_SEQUENCES",
    "FORMAT_VERSION",
    "build_packed_cache",
    "tokenizer_fingerprint",
]
