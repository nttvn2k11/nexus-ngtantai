"""Streaming dataset, filtering, deduplication, and packed sequences.

The public surface includes record types and filter/deduplicate ops from
:mod:`~training.dataset.records`, plus packed datasets, collate, and DataLoader from
:mod:`~training.dataset.packing`.
"""

from __future__ import annotations

from training.dataset.packing import (
    PackedTokenDataset,
    StreamingTokenDataset,
    TokenizedDataset,
    collate_packed_sequences,
    collate_tokenized,
    create_dataloader,
    pack_sequences,
    write_metadata,
)
from training.dataset.records import (
    SUPERVISED_ROLES,
    DatasetFilter,
    DatasetRecord,
    DatasetStats,
    FileTokenRecords,
    PackedSequence,
    PackedTensors,
    Record,
    RecordSource,
    TokenizedRecord,
    apply_filter,
    default_dedup_key,
    filter_and_deduplicate,
    iter_records,
    iter_tokenized_records,
    render_chat_record,
)

__all__ = [
    "SUPERVISED_ROLES",
    "DatasetFilter",
    "DatasetRecord",
    "DatasetStats",
    "FileTokenRecords",
    "PackedSequence",
    "PackedTensors",
    "PackedTokenDataset",
    "Record",
    "RecordSource",
    "StreamingTokenDataset",
    "TokenizedDataset",
    "TokenizedRecord",
    "apply_filter",
    "collate_packed_sequences",
    "collate_tokenized",
    "create_dataloader",
    "default_dedup_key",
    "filter_and_deduplicate",
    "iter_records",
    "iter_tokenized_records",
    "pack_sequences",
    "render_chat_record",
    "write_metadata",
]
