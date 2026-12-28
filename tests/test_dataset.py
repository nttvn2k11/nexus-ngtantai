r"""Tests for dataset packaging, tokenization, and dataloader helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from torch.utils.data import IterableDataset

from training.dataset import (
    DatasetFilter,
    DatasetRecord,
    PackedSequence,
    PackedTokenDataset,
    RecordSource,
    TokenizedRecord,
    collate_packed_sequences,
    create_dataloader,
    iter_records,
    iter_tokenized_records,
    pack_sequences,
)


class _WhitespaceTokenizer:
    r"""A minimal stub tokenizer that maps each word to a stable id."""

    _ids = {"alpha": 5, "beta": 6, "gamma": 7}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [self._ids[word] for word in text.split()]


def test_pack_sequences_basic() -> None:
    records = [
        TokenizedRecord(input_ids=[1, 2, 3]),
        TokenizedRecord(input_ids=[4, 5]),
    ]
    packed = list(pack_sequences(records, sequence_length=8))
    assert len(packed) == 1
    assert packed[0].input_ids[:6] == [1, 2, 3, 4, 5, 0]
    assert packed[0].labels[:5] == [1, 2, 3, 4, 5]
    assert packed[0].segment_ids[:6] == [0, 0, 0, 1, 1, -1]


def test_pack_sequences_preserves_attention_masks() -> None:
    packed = list(
        pack_sequences(
            [TokenizedRecord(input_ids=[1, 2, 3], attention_mask=[1, 0, 1])],
            sequence_length=4,
        )
    )[0]
    assert packed.attention_mask == [1, 0, 1, 0]
    assert packed.labels == [1, -100, 3, -100]


def test_pack_sequences_overflow() -> None:
    records = [TokenizedRecord(input_ids=list(range(10)))]
    packed = list(pack_sequences(records, sequence_length=4))
    assert len(packed) == 3
    assert all(len(p.input_ids) == 4 for p in packed)


def test_packed_sequence_labels_causal() -> None:
    seq = PackedSequence(
        input_ids=[1, 2, 3, 4],
        attention_mask=[1, 1, 1, 1],
        labels=[2, 3, 4, -100],
    )
    assert seq.labels == [2, 3, 4, -100]


def test_dataset_filter_min_length() -> None:
    records = [
        TokenizedRecord(input_ids=[1, 2]),
        TokenizedRecord(input_ids=[3]),
    ]
    filter_fn = DatasetFilter(min_tokens=2)
    filtered = [r for r in records if filter_fn(r)]
    assert len(filtered) == 1
    assert filtered[0].input_ids == [1, 2]


def test_collate_packed_sequences() -> None:
    batch = [
        PackedSequence(
            input_ids=[1, 2, 3, 0],
            attention_mask=[1, 1, 1, 0],
            labels=[2, 3, 4, -100],
        ),
        PackedSequence(
            input_ids=[4, 5, 0, 0],
            attention_mask=[1, 1, 0, 0],
            labels=[5, -100, -100, -100],
        ),
    ]
    result = collate_packed_sequences(batch)
    assert result["input_ids"].shape == (2, 4)
    assert result["labels"].shape == (2, 4)
    assert "attention_mask" in result


def test_create_dataloader(tmp_path: Path) -> None:
    records = [TokenizedRecord(input_ids=[1, 2, 3, 4])]
    dataset = PackedTokenDataset(records, sequence_length=4)
    dataloader = create_dataloader(dataset, batch_size=2, num_workers=0)
    batches = list(dataloader)
    assert len(batches) == 1
    assert "input_ids" in batches[0]


def test_iter_records_keeps_pretokenized_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"input_ids": [7, 8, 9], "source": "shard-a"}),
                json.dumps({"text": "hello world", "source": "shard-b"}),
            ]
        ),
        encoding="utf-8",
    )
    records = list(iter_records(path))
    assert isinstance(records[0], TokenizedRecord)
    assert list(records[0].input_ids) == [7, 8, 9]
    assert records[0].metadata["source"] == "shard-a"
    assert isinstance(records[1], DatasetRecord)
    assert records[1].text == "hello world"


def test_iter_records_keeps_pretokenized_iterable() -> None:
    records = list(iter_records([TokenizedRecord(input_ids=[4, 5]), "plain text"]))
    assert isinstance(records[0], TokenizedRecord)
    assert list(records[0].input_ids) == [4, 5]
    assert isinstance(records[1], DatasetRecord)
    assert records[1].text == "plain text"


def test_iter_tokenized_records_uses_json_input_ids_without_tokenizer(tmp_path: Path) -> None:
    path = tmp_path / "packed.json"
    path.write_text(
        json.dumps([{"input_ids": [1, 2], "id": "a"}, {"input_ids": [3], "id": "b"}]),
        encoding="utf-8",
    )
    records = list(iter_tokenized_records(path))
    assert [list(record.input_ids) for record in records] == [[1, 2], [3]]
    assert [record.record_id for record in records] == ["a", "b"]


def test_iter_tokenized_records_keeps_callable_source_order() -> None:
    source = lambda: [  # noqa: E731
        "alpha beta",
        TokenizedRecord(input_ids=[1, 2]),
        "gamma",
        {"input_ids": [3, 4], "id": "c"},
    ]
    records = list(
        iter_tokenized_records(cast("RecordSource", source), _WhitespaceTokenizer(), batch_size=3)
    )
    assert [list(record.input_ids) for record in records] == [
        [5, 6],
        [1, 2],
        [7],
        [3, 4],
    ]


def test_iter_tokenized_records_accepts_token_id_sequences() -> None:
    records = list(
        iter_tokenized_records(cast("RecordSource", [[1, 2, 3]]), _WhitespaceTokenizer())
    )
    assert [list(record.input_ids) for record in records] == [[1, 2, 3]]


def test_packed_dataset_keeps_token_id_sequences_with_tokenizer() -> None:
    dataset = PackedTokenDataset([[1, 2, 3, 4]], 4, tokenizer=_WhitespaceTokenizer())
    packed = list(dataset)
    assert len(packed) == 1
    assert packed[0].input_ids == [1, 2, 3, 4]


def test_dataset_filter_rejects_unknown_token_counts() -> None:
    strict = DatasetFilter(min_tokens=2)
    with pytest.raises(ValueError, match="requires tokenized records"):
        strict(DatasetRecord(text="raw text without tokens"))
    with pytest.raises(ValueError, match="requires tokenized records"):
        strict("raw text without tokens")


def test_dataset_filter_counts_raw_text_with_tokenizer() -> None:
    tokenizing_filter = DatasetFilter(min_tokens=2, max_tokens=2, tokenizer=_WhitespaceTokenizer())
    assert tokenizing_filter(DatasetRecord(text="alpha beta")) is True
    assert tokenizing_filter(DatasetRecord(text="alpha")) is False
    assert tokenizing_filter(DatasetRecord(text="alpha beta gamma")) is False


def test_dataset_filter_token_count_ignores_token_bounds_when_unset() -> None:
    permissive = DatasetFilter()
    assert permissive(DatasetRecord(text="raw text")) is True


def test_collate_omits_masks_that_carry_no_information() -> None:
    single = [
        PackedSequence(
            input_ids=[1, 2, 3, 4],
            attention_mask=[1, 1, 1, 1],
            labels=[2, 3, 4, -100],
            segment_ids=[0, 0, 0, 0],
        )
    ]
    result = collate_packed_sequences(single)
    assert set(result) == {"input_ids", "labels"}
    assert "attention_mask" not in result
    assert "segment_ids" not in result

    padded = [
        PackedSequence(
            input_ids=[1, 2, 3, 0],
            attention_mask=[1, 1, 1, 0],
            labels=[2, 3, 4, -100],
            segment_ids=[0, 0, 0, -1],
        )
    ]
    padded_result = collate_packed_sequences(padded)
    assert padded_result["attention_mask"].tolist() == [[1, 1, 1, 0]]
    assert padded_result["segment_ids"].tolist() == [[0, 0, 0, -1]]


def test_collate_keeps_segments_for_multi_document_packs() -> None:
    packed = list(
        pack_sequences(
            [TokenizedRecord(input_ids=[1, 2]), TokenizedRecord(input_ids=[3, 4])],
            sequence_length=4,
        )
    )[0]
    result = collate_packed_sequences([packed])
    assert result["segment_ids"].tolist() == [packed.segment_ids]
    assert "attention_mask" not in result


def test_packed_dataset_tokenizes_raw_text_from_a_streaming_dataset() -> None:
    class _TextStream(IterableDataset[str]):
        def __iter__(self):
            yield "alpha beta"
            yield "gamma"

    dataset = PackedTokenDataset(_TextStream(), 4, tokenizer=_WhitespaceTokenizer())
    packed = list(dataset)
    assert len(packed) == 1
    assert packed[0].input_ids == [5, 6, 7, 0]
    with pytest.raises(TypeError, match="raw text records must be tokenized"):
        list(PackedTokenDataset(_TextStream(), 4))


def test_packed_dataset_keeps_pretokenized_records_from_a_streaming_dataset() -> None:
    class _TokenStream(IterableDataset[list[int]]):
        def __iter__(self):
            yield [1, 2, 3, 4]

    dataset = PackedTokenDataset(_TokenStream(), 4, tokenizer=_WhitespaceTokenizer())
    packed = list(dataset)
    assert packed[0].input_ids == [1, 2, 3, 4]


def test_packed_dataset_defaults_to_no_per_token_metadata() -> None:
    dataset = PackedTokenDataset([[1, 2, 3, 4]], 4)
    assert dataset.include_metadata is False
    packed = list(dataset)
    assert packed[0].metadata == []

    with_metadata = PackedTokenDataset([[1, 2, 3, 4]], 4, include_metadata=True)
    assert list(with_metadata)[0].metadata != []


def _shard_stream(
    rank: int, epoch: int, records: list[list[int]], world_size: int = 2
) -> list[int]:
    dataset = PackedTokenDataset(records, sequence_length=1, world_size=world_size, rank=rank)
    dataset.set_epoch(epoch)
    return [packed.input_ids[0] for packed in dataset]


def test_packed_dataset_shards_are_disjoint_across_ranks() -> None:
    records = [[index] for index in range(8)]
    assert _shard_stream(0, 0, records) == [0, 2, 4, 6]
    assert _shard_stream(1, 0, records) == [1, 3, 5, 7]


def test_packed_dataset_rotates_shards_between_epochs() -> None:
    records = [[index] for index in range(8)]
    assert _shard_stream(0, 1, records) == [1, 3, 5, 7]
    assert _shard_stream(1, 1, records) == [0, 2, 4, 6]
    for epoch in (0, 1, 2, 3):
        combined = _shard_stream(0, epoch, records) + _shard_stream(1, epoch, records)
        assert sorted(combined) == list(range(8))


def test_packed_dataset_set_epoch_validates_input() -> None:
    dataset = PackedTokenDataset([[1, 2]], 2)
    with pytest.raises(TypeError):
        dataset.set_epoch(True)
    with pytest.raises(ValueError):
        dataset.set_epoch(-1)
    dataset.set_epoch(3)
    assert dataset.epoch == 3
