"""Record types, streaming read, filtering, and deduplication of training data."""

from __future__ import annotations

import hashlib
import json
from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias, cast

import torch

from training.chat import CHATML_END, CHATML_START

Record: TypeAlias = "DatasetRecord | TokenizedRecord | Mapping[str, Any] | str"
RecordSource: TypeAlias = str | Path | Iterable[Record] | Callable[[], Iterable[Record]]

_TEXT_KEYS = ("text", "content", "document", "prompt", "data")
_ID_KEYS = ("input_ids", "ids")
_RESERVED_ID_KEYS = frozenset({"input_ids", "ids", "attention_mask"})

SUPERVISED_ROLES = frozenset({"assistant", "model"})

_DEFAULT_CHAT_ROLE_LABELS = {"assistant": "model"}


@dataclass
class DatasetRecord:
    """A raw document and its source metadata."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    record_id: str | None = None

    def __post_init__(self) -> None:
        self.text = str(self.text)
        self.metadata = dict(self.metadata)
        if self.record_id is None:
            self.record_id = self.metadata.get("id") or self.metadata.get("record_id")


@dataclass
class TokenizedRecord:
    """Token IDs of a document or an example."""

    input_ids: Sequence[int]
    metadata: dict[str, Any] = field(default_factory=dict)
    record_id: str | None = None
    attention_mask: Sequence[int] | None = None
    loss_mask: Sequence[int] | None = None

    def __post_init__(self) -> None:
        self.input_ids = [int(value) for value in self.input_ids]
        if self.attention_mask is not None:
            self.attention_mask = [int(value) for value in self.attention_mask]
        if self.loss_mask is not None:
            self.loss_mask = [int(value) for value in self.loss_mask]
            if len(self.loss_mask) != len(self.input_ids):
                raise ValueError("loss_mask must have the same length as input_ids")
        self.metadata = dict(self.metadata)
        if self.record_id is None:
            self.record_id = self.metadata.get("id") or self.metadata.get("record_id")


@dataclass
class PackedSequence:
    """A fixed-length sequence concatenated from one or more tokenized records."""

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    segment_ids: list[int] = field(default_factory=list)
    metadata: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        length = len(self.input_ids)
        if len(self.attention_mask) != length:
            raise ValueError(
                f"attention_mask has {len(self.attention_mask)} entries for {length} input_ids"
            )
        if len(self.labels) != length:
            raise ValueError("labels must have the same length as input_ids")
        if not self.segment_ids:
            self.segment_ids = [0] * length
        if len(self.segment_ids) != length:
            raise ValueError("segment_ids must have the same length as input_ids")

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "labels": self.labels,
            "segment_ids": self.segment_ids,
            "metadata": self.metadata,
        }


@dataclass
class PackedTensors:
    """A packed sample already in tensor form, not via Python lists.

    This is the form the memory-mapped cache emits: a row read from ``.npy`` is
    already numeric, so building a list per token just to have collate convert it
    back to tensors is two extra trips per token per epoch. ``labels`` is always
    present because the cache derives it from ``attention_mask`` at read time.
    """

    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor | None = None
    segment_ids: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.input_ids.ndim != 1:
            raise ValueError(f"input_ids must be 1-D, got shape {tuple(self.input_ids.shape)}")
        if self.labels.shape != self.input_ids.shape:
            raise ValueError(
                f"labels have shape {tuple(self.labels.shape)} for input_ids "
                f"{tuple(self.input_ids.shape)}"
            )
        for name in ("attention_mask", "segment_ids"):
            value = getattr(self, name)
            if value is not None and value.shape != self.input_ids.shape:
                raise ValueError(
                    f"{name} has shape {tuple(value.shape)} for input_ids "
                    f"{tuple(self.input_ids.shape)}"
                )


@dataclass
class DatasetStats:
    """Counters gathered while filtering and deduplicating a stream.

    ``tokens`` adds token count of tokenized records with **character count** of raw
    text (a convention pinned by tests), so it is not a pure token unit when the
    stream mixes both record types.
    """

    total: int = 0
    kept: int = 0
    filtered: int = 0
    duplicates: int = 0
    tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "total": self.total,
            "kept": self.kept,
            "filtered": self.filtered,
            "duplicates": self.duplicates,
            "tokens": self.tokens,
        }


@dataclass(frozen=True)
class DatasetFilter:
    """Record filter with a conservative bias, used before tokenization or packing.

    ``min_tokens``/``max_tokens`` need real token counts: records already carrying
    ids are counted directly, raw text needs ``tokenizer``, and when the count is
    unknown an error is raised rather than silently passing.
    """

    min_tokens: int = 0
    max_tokens: int | None = None
    min_characters: int = 0
    max_characters: int | None = None
    allowed_sources: frozenset[str] = frozenset()
    required_fields: frozenset[str] = frozenset()
    tokenizer: Any | None = None

    def __call__(self, record: DatasetRecord | TokenizedRecord | Mapping[str, Any] | str) -> bool:
        if isinstance(record, Mapping):
            text = _mapping_text(record)
            metadata = dict(record)
        elif isinstance(record, str):
            text = record
            metadata = {}
        else:
            text = getattr(record, "text", "")
            metadata = getattr(record, "metadata", {})
        if _as_tokenized_record(record) is None:
            if len(text) < self.min_characters:
                return False
            if self.max_characters is not None and len(text) > self.max_characters:
                return False
        if self.required_fields and any(field not in metadata for field in self.required_fields):
            return False
        if self.allowed_sources:
            source = metadata.get("source") or metadata.get("dataset")
            if source not in self.allowed_sources:
                return False
        if self.min_tokens or self.max_tokens is not None:
            token_count = self._token_count(record, text)
            if token_count < self.min_tokens:
                return False
            if self.max_tokens is not None and token_count > self.max_tokens:
                return False
        return True

    def _token_count(
        self,
        record: DatasetRecord | TokenizedRecord | Mapping[str, Any] | str,
        text: str,
    ) -> int:
        """Count tokens explicitly; an unknown count is never considered sufficient."""

        tokenized = _as_tokenized_record(record)
        if tokenized is not None:
            return len(tokenized.input_ids)
        if self.tokenizer is None:
            raise ValueError(
                "min_tokens/max_tokens filtering requires tokenized records; pass a "
                "DatasetFilter with tokenizer=<tokenizer> or pre-tokenize the stream with "
                "iter_tokenized_records"
            )
        return len(_encode_ids(self.tokenizer, text))


def _mapping_text(value: Mapping[str, Any]) -> str:
    for key in _TEXT_KEYS:
        if key in value:
            return str(value[key])
    return ""


def _tokenized_from_mapping(value: Mapping[str, Any]) -> TokenizedRecord | None:
    input_ids: Any = None
    for key in _ID_KEYS:
        if key in value:
            input_ids = value[key]
            break
    if input_ids is None:
        return None
    return TokenizedRecord(
        input_ids=input_ids,
        metadata={key: item for key, item in value.items() if key not in _RESERVED_ID_KEYS},
        record_id=value.get("id", value.get("record_id")),
        attention_mask=value.get("attention_mask"),
    )


def _as_tokenized_record(value: Any) -> TokenizedRecord | None:
    """Return the token view of ``value`` or ``None`` when it has not been pre-tokenized."""

    if isinstance(value, TokenizedRecord):
        return value
    if isinstance(value, Mapping):
        return _tokenized_from_mapping(value)
    if isinstance(value, torch.Tensor):
        if value.ndim != 1:
            return None
        return TokenizedRecord(input_ids=value.tolist())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return TokenizedRecord(input_ids=value)
    return None


def _encode_ids(tokenizer: Any, text: str, *, add_special_tokens: bool = False) -> list[int]:
    if tokenizer is None:
        raise TypeError("tokenizer is required for raw text records")
    encoded: Any
    if hasattr(tokenizer, "encode"):
        encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    elif callable(tokenizer):
        encoded = tokenizer(text)
    else:
        raise TypeError("tokenizer must expose encode() or be callable")
    if hasattr(encoded, "ids"):
        return [int(value) for value in encoded.ids]
    if isinstance(encoded, Mapping):
        return [int(value) for value in encoded.get("input_ids", encoded.get("ids", []))]
    return [int(value) for value in encoded]


def _coerce_record(value: Record) -> DatasetRecord | TokenizedRecord:
    if isinstance(value, (DatasetRecord, TokenizedRecord)):
        return value
    if isinstance(value, str):
        return DatasetRecord(text=value)
    if isinstance(value, Mapping):
        tokenized = _tokenized_from_mapping(value)
        if tokenized is not None:
            return tokenized
        text = _mapping_text(value)
        if not text:
            raise ValueError(
                f"training record {value.get('id', '<no id>')!r} has none of "
                f"{', '.join(repr(key) for key in _TEXT_KEYS)}: {dict(value)!r}"
            )
        return DatasetRecord(
            text=text,
            metadata={key: item for key, item in value.items() if key not in set(_TEXT_KEYS)},
            record_id=value.get("id", value.get("record_id")),
        )
    tokenized = _as_tokenized_record(value)
    if tokenized is not None:
        return tokenized
    return DatasetRecord(
        text=str(getattr(value, "text", "")),
        metadata=dict(getattr(value, "metadata", {})),
        record_id=getattr(value, "record_id", None),
    )


def iter_records(source: RecordSource) -> Iterator[DatasetRecord | TokenizedRecord]:
    """Emit records from JSONL/JSON/text paths, iterables, or factories.

    Records already carrying token ids are passed through as
    :class:`TokenizedRecord` rather than being collapsed into empty text.
    """

    if callable(source) and not isinstance(source, (str, Path, Mapping)):
        source = source()
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
                    yield _coerce_record(value)
            return
        if path.suffix.lower() == ".json":
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
            values = value if isinstance(value, list) else [value]
            for item in values:
                yield _coerce_record(item)
            return
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield DatasetRecord(text=line.rstrip("\n"))
            return
    if isinstance(source, Mapping):
        yield _coerce_record(cast(Record, source))
        return
    for value in source:  # type: ignore[union-attr]
        yield _coerce_record(value)  # type: ignore[arg-type]


def iter_tokenized_records(
    source: RecordSource,
    tokenizer: Any | None = None,
    *,
    add_special_tokens: bool = False,
    batch_size: int = 1,
) -> Iterator[TokenizedRecord]:
    """Emit pre-tokenized records, or lazily tokenize raw records.

    Records are always emitted in stream order: pre-tokenized records pass straight
    through, not pushed ahead of buffered text.
    """

    def from_raw(record: DatasetRecord | TokenizedRecord) -> TokenizedRecord:
        text = record.text if isinstance(record, DatasetRecord) else ""
        return TokenizedRecord(
            input_ids=_encode_ids(tokenizer, text, add_special_tokens=add_special_tokens),
            metadata=dict(record.metadata),
            record_id=record.record_id,
        )

    if callable(source) and not isinstance(source, (str, Path, Mapping)):
        source = source()
    if isinstance(source, (str, Path)):
        raw_records: Iterable[Any] = iter_records(source)
    elif isinstance(source, Mapping):
        raw_records = [source]
    else:
        raw_records = cast(Iterable[Any], source)
    buffer: list[TokenizedRecord] = []
    for record in raw_records:
        item: TokenizedRecord | None
        if isinstance(record, DatasetRecord):
            item, buffered = from_raw(record), True
        else:
            item = _as_tokenized_record(record)
            if item is None:
                item, buffered = from_raw(_coerce_record(cast(Record, record))), True
            else:
                buffered = False
        if buffered:
            buffer.append(item)
            if len(buffer) >= batch_size:
                yield from buffer
                buffer.clear()
            continue
        if buffer:
            yield from buffer
            buffer.clear()
        yield item
    yield from buffer


def render_chat_record(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    bos_token: str = "<bos>",
    start_token: str = CHATML_START,
    end_token: str = CHATML_END,
    supervised_roles: frozenset[str] = SUPERVISED_ROLES,
    role_labels: Mapping[str, str] | None = None,
) -> TokenizedRecord:
    """Tokenize a chat and keep loss only on supervised turns.

    Each turn is rendered in ChatML: open marker, content, close marker. Unlike a
    single string, content is tokenized **separately per turn**: markers are special
    tokens so a single ``encode`` could turn them into plain text, after which the
    boundary between two turns is no longer readable from token ids to mask loss.

    ``role_labels`` remaps role names when writing to the sequence. Some datasets
    write the assistant turn as ``model``, others use ``assistant``; left unchanged,
    the model sees two spellings for the same turn and must learn both.

    A turn with no content (markers only) is still kept: it is part of the sample
    the model will see at generation time, so omitting it would skew the sequence
    distribution.
    """

    if not messages:
        raise ValueError("a chat record needs at least one message")

    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise TypeError("render_chat_record needs a tokenizer with an encode method")

    labels = dict(role_labels or {})

    bos_id = None
    token_to_id = getattr(tokenizer, "token_to_id", None)
    if callable(token_to_id):
        bos_id = token_to_id(bos_token)

    ids: list[int] = []
    mask: list[int] = []
    if bos_id is not None:
        ids.append(int(cast(Any, bos_id)))
        mask.append(0)

    for message in messages:
        role = str(message.get("role", ""))
        if not role:
            raise ValueError("every message needs a role")
        content = message.get("content")
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            parts = [
                str(item.get("text", "")).strip()
                for item in content
                if isinstance(item, Mapping) and item.get("type") == "text"
            ]
            text = "".join(parts)
        else:
            raise ValueError(f"message content must be a string or a list of parts: {role}")
        supervised = role in supervised_roles
        label = labels.get(role, role)

        for piece in (f"{start_token}{label}\n", text, f"{end_token}\n"):
            if not piece:
                continue
            raw_tokens: Any = encode(piece, add_special_tokens=False)
            encoded = [int(token) for token in raw_tokens]
            if not encoded:
                continue
            ids.extend(encoded)
            mask.extend([1 if supervised else 0] * len(encoded))

    return TokenizedRecord(
        input_ids=ids,
        attention_mask=[1] * len(ids),
        loss_mask=mask,
    )


class FileTokenRecords:
    """Record source built from dataset files, iterable and pickleable.

    A DataLoader worker receives the dataset via pickle, so a closure over parsed
    files cannot be sent to it: ``num_workers: 2`` -- default in every shipped
    config -- has already failed with "Can't pickle local object ... tokenized_records"
    on the first real training run. Keeping paths and tokenizer instead makes each
    worker re-read the files, just as a streaming dataset does.

    This class lives here instead of in the CLI because the cache builder and
    benchmark tools also need to read exactly those formats; a second copy would
    drift as soon as a format is added.
    """

    def __init__(
        self,
        paths: Sequence[Path],
        tokenizer: Any,
        *,
        chat_role_labels: Mapping[str, str] | None = None,
    ) -> None:
        self.paths = [Path(path) for path in paths]
        self.tokenizer = tokenizer
        self.chat_role_labels = dict(
            _DEFAULT_CHAT_ROLE_LABELS if chat_role_labels is None else chat_role_labels
        )

    def _record(self, value: Any, path: Path) -> Any:
        if isinstance(value, Mapping) and "input_ids" in value:
            metadata = value.get("metadata")
            attention_mask = value.get("attention_mask")
            if attention_mask is not None and len(attention_mask) != len(value["input_ids"]):
                raise ValueError(
                    f"record {value.get('id', '<unknown>')!r} carries {len(attention_mask)} "
                    f"attention_mask entries for {len(value['input_ids'])} input_ids"
                )
            loss_mask = value.get("loss_mask")
            if loss_mask is not None and len(loss_mask) != len(value["input_ids"]):
                raise ValueError(
                    f"record {value.get('id', '<unknown>')!r} carries {len(loss_mask)} "
                    f"loss_mask entries for {len(value['input_ids'])} input_ids"
                )
            return TokenizedRecord(
                input_ids=list(value["input_ids"]),
                metadata=dict(metadata) if isinstance(metadata, Mapping) else {},
                record_id=value.get("id", value.get("record_id")),
                attention_mask=attention_mask,
                loss_mask=loss_mask,
            )
        if isinstance(value, Mapping) and "messages" in value:
            if self.tokenizer is None:
                raise ValueError(f"a tokenizer is required for chat dataset {path}")
            metadata = value.get("metadata")
            record = render_chat_record(
                value["messages"],
                self.tokenizer,
                role_labels=self.chat_role_labels,
            )
            record.metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
            return record
        if isinstance(value, Mapping):
            text = next(
                (
                    str(value[key])
                    for key in ("text", "content", "document", "prompt")
                    if value.get(key) is not None
                ),
                "",
            )
        else:
            text = str(value)
        if self.tokenizer is None:
            raise ValueError(f"a tokenizer is required for text dataset {path}")
        return TokenizedRecord(input_ids=self.tokenizer.encode(text, add_special_tokens=False))

    def records_for(self, selected: Sequence[Path]) -> Generator[Any, None, None]:
        for path in selected:
            if path.suffix.lower() == ".jsonl":
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            yield self._record(json.loads(line), path)
            elif path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                values = payload if isinstance(payload, list) else [payload]
                for value in values:
                    yield self._record(value, path)
            else:
                if self.tokenizer is None:
                    raise ValueError(f"a tokenizer is required for text dataset {path}")
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            yield TokenizedRecord(
                                input_ids=self.tokenizer.encode(
                                    line.strip(),
                                    add_special_tokens=False,
                                )
                            )

    def __call__(self) -> Generator[Any, None, None]:
        return self.records_for(self.paths)


def default_dedup_key(record: DatasetRecord | TokenizedRecord | Mapping[str, Any] | str) -> str:
    if isinstance(record, DatasetRecord):
        value = record.text
    elif isinstance(record, TokenizedRecord):
        value = repr(list(record.input_ids))
    elif isinstance(record, Mapping):
        text = _mapping_text(record)
        if text:
            value = text
        else:
            ids = None
            for key in _ID_KEYS:
                if key in record:
                    ids = record[key]
                    break
            value = repr(list(ids)) if ids is not None else ""
    else:
        value = record
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def filter_and_deduplicate(
    records: Iterable[DatasetRecord | TokenizedRecord | Mapping[str, Any] | str],
    *,
    predicate: Callable[[DatasetRecord | TokenizedRecord | Mapping[str, Any] | str], bool]
    | None = None,
    key_fn: Callable[[DatasetRecord | TokenizedRecord | Mapping[str, Any] | str], str]
    | None = None,
    deduplicate: bool = True,
    stats: DatasetStats | None = None,
    metadata_key: str = "dataset",
) -> Iterator[DatasetRecord | TokenizedRecord | Mapping[str, Any] | str]:
    r"""Filter records and optionally annotate or drop exact duplicate matches."""

    counters = stats if stats is not None else DatasetStats()
    seen: set[str] = set()
    key = key_fn or default_dedup_key
    for record in records:
        counters.total += 1
        if predicate is not None and not predicate(record):
            counters.filtered += 1
            continue
        identity = key(record)
        if deduplicate and identity in seen:
            counters.duplicates += 1
            continue
        if deduplicate:
            seen.add(identity)
        if isinstance(record, (DatasetRecord, TokenizedRecord)):
            record.metadata.setdefault(metadata_key, {})
            record.metadata[metadata_key]["duplicate_checked"] = True
        elif isinstance(record, Mapping):
            mutable_record = cast(MutableMapping[str, Any], record)
            mutable_record.setdefault(metadata_key, {})
            if isinstance(mutable_record[metadata_key], dict):
                mutable_record[metadata_key]["duplicate_checked"] = True
        counters.kept += 1
        if isinstance(record, TokenizedRecord):
            counters.tokens += len(record.input_ids)
        elif isinstance(record, DatasetRecord):
            counters.tokens += len(record.text)
        yield record


def apply_filter(
    records: Iterable[DatasetRecord | TokenizedRecord | Mapping[str, Any] | str],
    dataset_filter: DatasetFilter | None = None,
    *,
    stats: DatasetStats | None = None,
) -> Iterator[DatasetRecord | TokenizedRecord | Mapping[str, Any] | str]:
    if dataset_filter is None:
        yield from records
        return
    yield from filter_and_deduplicate(
        records,
        predicate=dataset_filter,
        stats=stats,
        deduplicate=False,
    )
