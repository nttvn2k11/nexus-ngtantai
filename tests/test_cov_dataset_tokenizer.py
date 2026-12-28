r"""
Tests the rarely-exercised branches of ``training.dataset`` and ``training.tokenizer``.

The easy paths are covered by ``test_dataset.py``/``test_tokenizer.py``; everything
here targets branches the main test suite never touches: mismatched masks,
corrupt records, unknown record sources, metadata alignment when packing,
collate error handling, and the tokenizer's file-loading surfaces with its
fallback backend.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from training import tokenizer as tokenizer_module
from training.dataset import (
    DatasetFilter,
    DatasetRecord,
    DatasetStats,
    PackedSequence,
    PackedTokenDataset,
    TokenizedRecord,
    apply_filter,
    collate_packed_sequences,
    default_dedup_key,
    filter_and_deduplicate,
    iter_records,
    iter_tokenized_records,
    pack_sequences,
    write_metadata,
)
from training.dataset import records as dataset_module
from training.tokenizer import (
    SimpleTokenizer,
    TokenizerConfig,
    TokenizerTrainer,
    build_tokenizer,
    nexusTokenizer,
    train_tokenizer,
)

requires_backend = pytest.mark.skipif(
    tokenizer_module.Tokenizer is None, reason="the tokenizers package is required"
)


class _WordTokenizer:
    r"""A stable word-to-id mapping, used where only the ids matter."""

    _IDS = {"alpha": 5, "beta": 6, "gamma": 7}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [self._IDS[word] for word in text.split()]


class _IdsEncoding:
    """Stand-in for ``tokenizers.Encoding``, which exposes ``.ids``."""

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _StubBackend:
    r"""A backend that returns a fixed shape from ``encode``/``encode_batch``."""

    def __init__(self, vocab: dict[str, int], result: Any = None, batch: Any = None) -> None:
        self.vocab = vocab
        self.result = result
        self.batch = batch if batch is not None else []
        self.calls: list[Any] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> Any:
        self.calls.append((text, add_special_tokens))
        return self.result

    def encode_batch(self, texts: Any, add_special_tokens: bool = True) -> Any:
        self.calls.append((list(texts), add_special_tokens))
        return self.batch

    def token_to_id(self, token: str) -> int | None:
        return self.vocab.get(token)

    def id_to_token(self, token_id: int) -> str | None:
        for token, value in self.vocab.items():
            if value == token_id:
                return token
        return None

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return len(self.vocab) + int(with_added_tokens)


class _DuckRecord:
    r"""An object that isn't a dataset but still looks like a record."""

    def __init__(self) -> None:
        self.text = "duck text"
        self.metadata = {"kind": "duck"}
        self.record_id = "duck-1"


def _trained_simple_tokenizer() -> SimpleTokenizer:
    tokenizer = SimpleTokenizer(TokenizerConfig(vocab_size=64, min_frequency=1))
    tokenizer.train_from_iterator(["a b c", "a b d"])
    return tokenizer


def test_a_packed_sequence_refuses_to_guess_a_mismatched_attention_mask() -> None:
    r"""
    The mask decides which tokens the model attends to, so its length must not be guessed.

    Before, it was either binarized, truncated to the token count, or zero-padded
    as needed, and the record still looked valid. The ``labels`` and
    ``segment_ids`` checks alongside it had rejected mismatched lengths from the
    start; the mask was the only field where guessing was the least safe option.
    """

    with pytest.raises(ValueError, match="attention_mask has 4 entries for 3 input_ids"):
        PackedSequence(input_ids=[1, 2, 3], attention_mask=[2, 0, 5, 9], labels=[1, 2, 3])
    with pytest.raises(ValueError, match="attention_mask has 1 entries for 3 input_ids"):
        PackedSequence(input_ids=[1, 2, 3], attention_mask=[1], labels=[1, 2, 3])


def test_a_well_formed_attention_mask_is_kept_verbatim() -> None:
    r"""Non-binary values survive: strictness is about length, not content."""

    packed = PackedSequence(input_ids=[1, 2, 3], attention_mask=[1, 0, 2], labels=[1, 2, 3])
    assert packed.attention_mask == [1, 0, 2]


def test_packed_sequence_rejects_misaligned_labels_and_segments() -> None:
    with pytest.raises(ValueError, match="labels must have the same length"):
        PackedSequence(input_ids=[1, 2], attention_mask=[1, 1], labels=[1])
    with pytest.raises(ValueError, match="segment_ids must have the same length"):
        PackedSequence(input_ids=[1, 2], attention_mask=[1, 1], labels=[1, 2], segment_ids=[0])


def test_packed_sequence_to_dict_round_trips_every_field() -> None:
    packed = PackedSequence(
        input_ids=[1, 2], attention_mask=[1, 1], labels=[1, 2], metadata=[{"doc": "a"}]
    )
    assert packed.to_dict() == {
        "input_ids": [1, 2],
        "attention_mask": [1, 1],
        "labels": [1, 2],
        "segment_ids": [0, 0],
        "metadata": [{"doc": "a"}],
    }


def test_dataset_stats_as_dict_reports_every_counter() -> None:
    stats = DatasetStats(total=5, kept=3, filtered=1, duplicates=1, tokens=9)
    assert stats.as_dict() == {
        "total": 5,
        "kept": 3,
        "filtered": 1,
        "duplicates": 1,
        "tokens": 9,
    }


def test_dataset_filter_reads_text_and_metadata_from_mappings() -> None:
    record_filter = DatasetFilter(min_characters=5, required_fields=frozenset({"source"}))
    for key in ("text", "content", "document", "prompt", "data"):
        assert record_filter({key: "hello", "source": "s"}) is True, key
    assert record_filter({"title": "hello", "source": "s"}) is False
    assert dataset_module._mapping_text({"title": "hello"}) == ""
    assert dataset_module._mapping_text({"data": 7}) == "7"


def test_dataset_filter_enforces_character_bounds() -> None:
    record_filter = DatasetFilter(min_characters=3, max_characters=5)
    assert record_filter("ab") is False
    assert record_filter("abc") is True
    assert record_filter("abcdef") is False


def test_dataset_filter_requires_every_declared_field() -> None:
    record_filter = DatasetFilter(required_fields=frozenset({"source", "license"}))
    assert record_filter({"text": "hello", "source": "s"}) is False
    assert record_filter({"text": "hello", "source": "s", "license": "cc"}) is True


def test_dataset_filter_allowed_sources_fall_back_to_the_dataset_key() -> None:
    record_filter = DatasetFilter(allowed_sources=frozenset({"shard-a"}))
    assert record_filter({"text": "hi", "source": "shard-a"}) is True
    assert record_filter({"text": "hi", "dataset": "shard-a"}) is True
    assert record_filter({"text": "hi", "dataset": "shard-b"}) is False
    assert record_filter({"text": "hi"}) is False


def test_iter_records_reads_token_tensors_and_duck_typed_objects() -> None:
    one_dimensional = list(iter_records([torch.tensor([4, 5, 6])]))
    assert isinstance(one_dimensional[0], TokenizedRecord)
    assert list(one_dimensional[0].input_ids) == [4, 5, 6]

    two_dimensional = list(iter_records([torch.tensor([[1, 2], [3, 4]])]))
    assert isinstance(two_dimensional[0], DatasetRecord)
    assert two_dimensional[0].text == ""
    assert dataset_module._as_tokenized_record(torch.tensor([[1, 2], [3, 4]])) is None

    duck = list(iter_records([_DuckRecord()]))
    assert duck[0].text == "duck text"
    assert duck[0].metadata == {"kind": "duck"}
    assert duck[0].record_id == "duck-1"


def test_encode_ids_accepts_callable_and_object_backends() -> None:
    assert dataset_module._encode_ids(lambda text: [len(text)], "abc") == [3]
    assert dataset_module._encode_ids(_StubBackend({}, _IdsEncoding([7, 8])), "abc") == [7, 8]
    assert dataset_module._encode_ids(_StubBackend({}, {"input_ids": [1, 2]}), "abc") == [1, 2]
    assert dataset_module._encode_ids(_StubBackend({}, {"ids": [5]}), "abc") == [5]


def test_encode_ids_rejects_a_missing_or_incapable_tokenizer() -> None:
    with pytest.raises(TypeError, match="tokenizer is required"):
        dataset_module._encode_ids(None, "abc")
    with pytest.raises(TypeError, match="must expose encode"):
        dataset_module._encode_ids(42, "abc")
    with pytest.raises(TypeError, match="tokenizer is required"):
        list(iter_tokenized_records(["alpha"], None))


def test_iter_tokenized_records_tokenizes_text_from_a_mapping_source() -> None:
    records = list(iter_tokenized_records({"text": "alpha beta"}, _WordTokenizer()))
    assert [list(record.input_ids) for record in records] == [[5, 6]]

    from_dataclass = list(iter_tokenized_records([DatasetRecord(text="gamma")], _WordTokenizer()))
    assert [list(record.input_ids) for record in from_dataclass] == [[7]]


def test_iter_records_reads_text_files_and_mapping_sources(tmp_path: Path) -> None:
    path = tmp_path / "corpus.txt"
    path.write_text("one\n\ntwo\n", encoding="utf-8")
    assert [record.text for record in iter_records(path)] == ["one", "two"]
    assert [record.text for record in iter_records(str(path))] == ["one", "two"]

    single_object = tmp_path / "one.json"
    single_object.write_text(json.dumps({"text": "solo"}), encoding="utf-8")
    assert [record.text for record in iter_records(single_object)] == ["solo"]

    from_mapping = list(iter_records({"text": "hi", "source": "s"}))
    assert from_mapping[0].text == "hi"
    assert from_mapping[0].metadata == {"source": "s"}

    from_callable = list(iter_records(lambda: ["a", "b"]))
    assert [record.text for record in from_callable] == ["a", "b"]


def test_iter_records_skips_blank_lines_and_reports_bad_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"text": "ok"}\n\nnot json\n', encoding="utf-8")
    records = iter_records(path)
    assert next(records).text == "ok"
    with pytest.raises(ValueError, match=r"invalid JSONL at .*corpus\.jsonl:3") as excinfo:
        next(records)
    assert isinstance(excinfo.value.__cause__, json.JSONDecodeError)


def test_default_dedup_key_agrees_across_record_shapes() -> None:
    text_key = hashlib.sha256(b"hello").hexdigest()
    ids_key = hashlib.sha256(repr([1, 2]).encode("utf-8")).hexdigest()
    assert default_dedup_key(DatasetRecord(text="hello")) == text_key
    assert default_dedup_key("hello") == text_key
    assert default_dedup_key({"text": "hello"}) == text_key
    assert default_dedup_key(TokenizedRecord(input_ids=[1, 2])) == ids_key
    assert default_dedup_key({"input_ids": [1, 2]}) == ids_key
    assert text_key != ids_key
    assert len(default_dedup_key("café")) == 64


def test_filter_and_deduplicate_counts_tokens_and_annotates_records() -> None:
    stats = DatasetStats()
    kept = list(
        filter_and_deduplicate(
            [DatasetRecord(text="abc"), DatasetRecord(text="abc"), TokenizedRecord([1, 2, 3]), "s"],
            stats=stats,
        )
    )
    assert len(kept) == 3
    assert stats.as_dict() == {
        "total": 4,
        "kept": 3,
        "filtered": 0,
        "duplicates": 1,
        "tokens": 6,
    }
    assert kept[0].metadata["dataset"] == {"duplicate_checked": True}
    assert kept[1].metadata["dataset"] == {"duplicate_checked": True}
    assert kept[2] == "s"


def test_filter_and_deduplicate_applies_a_predicate_without_a_shared_stats_object() -> None:
    kept = list(
        filter_and_deduplicate(
            [{"text": "aa", "k": 1}, {"text": "b", "k": 2}],
            predicate=lambda record: len(str(record["text"])) > 1,
        )
    )
    assert [record["text"] for record in kept] == ["aa"]
    assert kept[0]["dataset"] == {"duplicate_checked": True}


def test_filter_and_deduplicate_leaves_a_non_dict_annotation_untouched() -> None:
    record = {"text": "aa", "dataset": "corpus-a"}
    assert list(filter_and_deduplicate([record])) == [record]
    assert record["dataset"] == "corpus-a"


def test_filter_and_deduplicate_key_and_dedup_switches() -> None:
    stats = DatasetStats()
    kept = list(filter_and_deduplicate(["aa", "aa", "bb"], key_fn=lambda r: r[0], stats=stats))
    assert kept == ["aa", "bb"]
    assert stats.duplicates == 1

    permissive = DatasetStats()
    assert list(filter_and_deduplicate(["a", "a"], deduplicate=False, stats=permissive)) == [
        "a",
        "a",
    ]
    assert permissive.duplicates == 0


def test_apply_filter_passes_records_through_untouched_without_a_filter() -> None:
    records = [DatasetRecord(text="a"), DatasetRecord(text="a")]
    stats = DatasetStats()
    assert list(apply_filter(records, None, stats=stats)) == records
    assert stats.as_dict() == {
        "total": 0,
        "kept": 0,
        "filtered": 0,
        "duplicates": 0,
        "tokens": 0,
    }


def test_apply_filter_filters_without_deduplicating() -> None:
    stats = DatasetStats()
    kept = list(apply_filter(["a", "abc", "ab"], DatasetFilter(min_characters=2), stats=stats))
    assert kept == ["abc", "ab"]
    assert (stats.kept, stats.filtered, stats.duplicates) == (2, 1, 0)


def test_pack_sequences_rejects_a_non_positive_length() -> None:
    for length in (0, -3):
        with pytest.raises(ValueError, match="sequence_length must be positive"):
            list(pack_sequences([[1, 2]], length))


def test_pack_sequences_drops_a_short_final_pack() -> None:
    assert list(pack_sequences([[1, 2, 3]], 8, drop_remainder=True)) == []
    assert list(pack_sequences([[1, 2], [3]], 4, drop_remainder=True)) == []
    assert list(pack_sequences([[1, 2], [3]], 4, drop_remainder=True, include_metadata=True)) == []
    assert len(list(pack_sequences([[1, 2], [3]], 4))) == 1


def test_pack_sequences_repacks_packed_samples_and_pads_their_metadata() -> None:
    source = PackedSequence(
        input_ids=[1, 2, 3, 4],
        attention_mask=[1, 1, 1, 1],
        labels=[9, 9, 9, 9],
        segment_ids=[7, 7, 7, 7],
        metadata=[{"a": 1}, {"b": 2}],
    )
    packed = list(pack_sequences([source], 4, include_metadata=True))[0]
    assert packed.input_ids == [1, 2, 3, 4]
    assert packed.attention_mask == [1, 1, 1, 1]
    assert packed.labels == [1, 2, 3, 4]
    assert packed.segment_ids == [7, 7, 7, 7]
    assert packed.metadata == [{"a": 1}, {"b": 2}, {}, {}]


def test_pack_sequences_appends_eos_inside_the_source_segment() -> None:
    source = PackedSequence(
        input_ids=[1, 2],
        attention_mask=[1, 1],
        labels=[1, 2],
        segment_ids=[7, 7],
        metadata=[{"n": 1}, {"n": 2}],
    )
    packed = list(pack_sequences([source], 3, eos_token_id=9, include_metadata=True))[0]
    assert packed.input_ids == [1, 2, 9]
    assert packed.attention_mask == [1, 1, 1]
    assert packed.labels == [1, 2, 9]
    assert packed.segment_ids == [7, 7, 7]
    assert packed.metadata == [{"n": 1}, {"n": 2}, {}]


def test_pack_sequences_reads_mappings_and_plain_id_sequences() -> None:
    from_ids_key = list(
        pack_sequences([{"ids": [1, 2], "metadata": {"src": "a"}}], 2, include_metadata=True)
    )[0]
    assert from_ids_key.input_ids == [1, 2]
    assert from_ids_key.attention_mask == [1, 1]
    assert from_ids_key.segment_ids == [0, 0]
    assert from_ids_key.metadata == [{"src": "a"}, {"src": "a"}]

    explicit = list(
        pack_sequences([{"input_ids": [3, 4], "attention_mask": [1, 0], "segment_ids": [5, 6]}], 2)
    )[0]
    assert explicit.segment_ids == [5, 6]
    assert explicit.labels == [3, -100]

    assert list(pack_sequences([[], TokenizedRecord(input_ids=[]), {"input_ids": []}], 4)) == []
    assert list(pack_sequences([[], [1, 2]], 2))[0].input_ids == [1, 2]


def test_pack_sequences_keeps_declared_ids_distinct_from_an_earlier_auto_id() -> None:
    r"""
    A record with a declared id that arrives later must not share an id with a self-assigned
    document.

    The declared id is preserved, so the other side is the auto id. Otherwise two
    different documents would share a segment and a cross-document mask so that
    they could see each other.
    """

    packed = list(
        pack_sequences(
            [
                [1, 2],
                {"input_ids": [3, 4], "segment_ids": [0, 0]},
            ],
            4,
        )
    )[0]
    assert packed.segment_ids[2:] == [0, 0]
    assert packed.segment_ids[:2] == [1, 1]
    assert len(set(packed.segment_ids)) == 2


def test_pack_sequences_skips_declared_ids_when_allocating_an_auto_id() -> None:
    r"""The reverse: an auto id that arrives later must also avoid a declared id."""

    packed = list(
        pack_sequences(
            [
                {"input_ids": [1], "segment_ids": [1]},
                [2],
                [3],
            ],
            4,
        )
    )[0]
    assert packed.segment_ids == [1, 0, 2, -1]


def test_a_record_cut_across_packs_keeps_its_auto_id_reserved() -> None:
    r"""
    The tail of a long record opened by a new pack must still register its id.

    The previous pack's auto id is no longer in the namespace once that pack is
    emitted; if the tail doesn't re-register, a later declared record with the same
    value won't see the collision.
    """

    packed = list(
        pack_sequences(
            [
                [1, 2, 3, 4, 5, 6],
                {"input_ids": [7], "segment_ids": [0]},
            ],
            4,
        )
    )
    assert packed[0].segment_ids == [0, 0, 0, 0]
    assert packed[1].segment_ids == [1, 1, 0, -1]


def test_pack_sequences_rejects_a_misaligned_attention_mask() -> None:
    with pytest.raises(ValueError, match="attention_mask must have the same length"):
        list(pack_sequences([{"input_ids": [1, 2], "attention_mask": [1]}], 4))
    with pytest.raises(ValueError, match="attention_mask must have the same length"):
        list(pack_sequences([TokenizedRecord(input_ids=[1, 2], attention_mask=[1, 1, 1])], 4))


def test_packed_dataset_resolves_a_callable_source() -> None:
    dataset = PackedTokenDataset(lambda: [[1, 2, 3, 4]], 4)
    assert [packed.input_ids for packed in dataset] == [[1, 2, 3, 4]]


def test_collate_rejects_an_empty_batch() -> None:
    with pytest.raises(ValueError, match="cannot collate an empty batch"):
        collate_packed_sequences([])


def test_collate_builds_labels_from_plain_token_tensors() -> None:
    result = collate_packed_sequences([torch.tensor([1, 2, 3]), torch.tensor([[4, 5]])])
    assert result["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert result["labels"].tolist() == [[1, 2, 3], [4, 5, -100]]
    assert result["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert "segment_ids" not in result


def test_collate_reads_mask_and_labels_from_mappings() -> None:
    result = collate_packed_sequences(
        [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 0, 1], "labels": [1, 2, 3]},
            {"ids": [[4, 5]]},
        ]
    )
    assert result["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert result["attention_mask"].tolist() == [[1, 0, 1], [1, 1, 0]]
    assert result["labels"].tolist() == [[1, 2, 3], [4, 5, -100]]

    two_dimensional_mask = collate_packed_sequences(
        [{"input_ids": [1, 2], "attention_mask": [[1, 0]]}]
    )
    assert two_dimensional_mask["attention_mask"].tolist() == [[1, 0]]

    two_dimensional_labels = collate_packed_sequences([{"input_ids": [[1, 2]], "labels": [[7, 8]]}])
    assert two_dimensional_labels["labels"].tolist() == [[7, 8]]


def test_collate_refuses_labels_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="labels have 2 entries for 3 input_ids"):
        collate_packed_sequences([{"input_ids": [1, 2, 3], "labels": [9, 9]}])


def test_collate_rejects_malformed_batch_items() -> None:
    with pytest.raises(ValueError, match="expected a 1D or single-sample 2D tensor"):
        collate_packed_sequences([torch.zeros(2, 2, 2, dtype=torch.long)])
    with pytest.raises(ValueError, match="expected 1D input_ids"):
        collate_packed_sequences([{"input_ids": torch.zeros(2, 2, 2, dtype=torch.long)}])
    with pytest.raises(ValueError, match="expected 1D attention_mask"):
        collate_packed_sequences(
            [{"input_ids": [1, 2], "attention_mask": torch.zeros(1, 2, 2, dtype=torch.long)}]
        )
    with pytest.raises(ValueError, match="expected 1D labels"):
        collate_packed_sequences(
            [{"input_ids": [1, 2], "labels": torch.zeros(1, 2, 2, dtype=torch.long)}]
        )
    with pytest.raises(TypeError, match="unsupported batch item"):
        collate_packed_sequences([(1, 2, 3)])


def test_collate_of_an_empty_sample_omits_every_optional_tensor() -> None:
    result = collate_packed_sequences([torch.zeros(0, dtype=torch.long)])
    assert result["input_ids"].shape == (1, 0)
    assert result["labels"].shape == (1, 0)
    assert "attention_mask" not in result
    assert "segment_ids" not in result


def test_write_metadata_records_stats_and_sources(tmp_path: Path) -> None:
    stats = DatasetStats(total=4, kept=2, filtered=1, duplicates=1, tokens=10)
    with_sources = write_metadata(
        tmp_path / "nested" / "meta.json", stats, sources={"shard-a": {"rows": 4}}
    )
    payload = with_sources.read_text(encoding="utf-8")
    parsed = json.loads(payload)
    assert parsed["stats"] == stats.as_dict()
    assert parsed["sources"] == {"shard-a": {"rows": 4}}
    assert payload == json.dumps(parsed, indent=2, sort_keys=True)

    plain = write_metadata(tmp_path / "plain.json", DatasetStats())
    assert json.loads(plain.read_text(encoding="utf-8")) == {
        "stats": {"total": 0, "kept": 0, "filtered": 0, "duplicates": 0, "tokens": 0}
    }


def test_tokenizer_config_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        TokenizerConfig(vocab_size=0)
    with pytest.raises(ValueError, match="min_frequency must be non-negative"):
        TokenizerConfig(min_frequency=-1)


def test_simple_tokenizer_stops_at_the_configured_vocab_size() -> None:
    tokenizer = SimpleTokenizer(TokenizerConfig(vocab_size=6, min_frequency=1))
    tokenizer.train_from_iterator(["a b c d e f"])
    assert tokenizer.vocab_size == tokenizer.get_vocab_size() == 6
    assert tokenizer.token_to_id("a") is not None
    assert tokenizer.token_to_id("b") is not None
    assert tokenizer.token_to_id("c") is None


def test_simple_tokenizer_encode_batch_matches_single_encodes() -> None:
    tokenizer = _trained_simple_tokenizer()
    texts = ["a b", "b", "zzz"]
    assert tokenizer.encode_batch(texts) == [tokenizer.encode(text) for text in texts]
    assert tokenizer.encode_batch(texts, add_special_tokens=False) == [
        tokenizer.encode(text, add_special_tokens=False) for text in texts
    ]
    assert len(tokenizer.encode_batch(texts)[0]) == 4


def test_simple_tokenizer_decode_skips_specials_and_bounds_ids() -> None:
    tokenizer = _trained_simple_tokenizer()
    with_specials = tokenizer.encode("a b")
    assert tokenizer.decode(with_specials) == "a b"
    assert tokenizer.decode(with_specials, skip_special_tokens=False) == "[BOS] a b [EOS]"
    assert tokenizer.decode([0, 99_999, -1], skip_special_tokens=False) == "[PAD] [UNK] [UNK]"


def test_simple_tokenizer_tokenize_and_id_lookups() -> None:
    tokenizer = _trained_simple_tokenizer()
    assert tokenizer.tokenize("a zz") == ["a", "[UNK]"]
    assert tokenizer.token_to_id("a") is not None
    assert tokenizer.token_to_id("not-in-vocab") is None
    assert tokenizer.id_to_token(tokenizer.token_to_id("a") or -1) == "a"
    assert tokenizer.id_to_token(99_999) is None
    assert tokenizer.id_to_token(-1) is None


@requires_backend
def test_nexus_save_writes_a_sidecar_next_to_a_named_file(tmp_path: Path) -> None:
    tokenizer = build_tokenizer(TokenizerConfig(vocab_size=32))
    assert isinstance(tokenizer, nexusTokenizer)
    target = tmp_path / "sub" / "tok.json"
    written = tokenizer.save(target, metadata={"step": 3})
    assert written == target
    assert target.exists()
    payload = json.loads((tmp_path / "sub" / "tok.json.metadata.json").read_text("utf-8"))
    assert payload["backend"] == "tokenizers"
    assert payload["config"]["vocab_size"] == 32
    assert payload["metadata"] == {"step": 3}


def test_nexus_load_requires_the_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(tokenizer_module, "Tokenizer", None)
    with pytest.raises(RuntimeError, match="the tokenizers package is not available"):
        nexusTokenizer.load(tmp_path)


def test_nexus_call_forwards_to_encode() -> None:
    backend = _StubBackend({}, [4, 5])
    wrapper = nexusTokenizer(backend)
    assert wrapper("alpha", add_special_tokens=False) == [4, 5]
    assert backend.calls == [("alpha", False)]


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (_IdsEncoding([3, 4]), [3, 4]),
        ({"input_ids": [1, 2]}, [1, 2]),
        ({"ids": [5]}, [5]),
        ([7, 8], [7, 8]),
    ],
)
def test_nexus_encode_unwraps_every_backend_shape(result: Any, expected: list[int]) -> None:
    wrapper = nexusTokenizer(_StubBackend({}, result))
    assert wrapper.encode("text") == expected
    assert wrapper.encode(7) == expected


def test_nexus_encode_batch_unwraps_every_backend_shape() -> None:
    backend = _StubBackend({}, batch=[_IdsEncoding([1, 2]), {"ids": [3]}, [4, 5]])
    wrapper = nexusTokenizer(backend)
    assert wrapper.encode_batch(["a", "b", "c"]) == [[1, 2], [3], [4, 5]]
    assert backend.calls == [(["a", "b", "c"], True)]
    wrapper.encode_batch([1, 2], add_special_tokens=False)
    assert backend.calls[-1] == (["1", "2"], False)


def test_nexus_vocab_helpers_delegate_to_the_backend() -> None:
    wrapper = nexusTokenizer(_StubBackend({"[BOS]": 0, "[EOS]": 1}))
    assert wrapper.id_to_token(1) == "[EOS]"
    assert wrapper.id_to_token(99) is None
    assert wrapper.get_vocab_size(with_added_tokens=False) == 2
    assert wrapper.get_vocab_size() == 3
    assert wrapper.vocab_size == 3


def test_special_token_ids_skip_unconfigured_and_unresolved_names() -> None:
    config = SimpleNamespace(pad_token=None, eos_token="[EOS]", unk_token="[UNK]")
    wrapper = nexusTokenizer(_StubBackend({"[EOS]": 1, "[UNK]": 0}), config=config)
    assert wrapper.pad_token_id == 1
    assert wrapper.unk_token_id == 0
    assert wrapper.bos_token_id == 1
    assert wrapper.eos_token_id == 1

    empty = nexusTokenizer(
        _StubBackend({}), config=SimpleNamespace(unk_token=None, pad_token=None, bos_token=None)
    )
    assert empty.unk_token_id is None


def test_iter_training_texts_reads_files_directories_and_json(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha\n\nbeta\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "c.jsonl").write_text(
        '{"text": "gamma"}\nnot json\n{"content": "delta"}\n7\n', encoding="utf-8"
    )
    (docs / "d.json").write_text('["epsilon", {"text": "zeta"}]', encoding="utf-8")
    (docs / "e.json").write_text('{"text": "eta"}', encoding="utf-8")
    (docs / "skip.md").write_text("ignored", encoding="utf-8")

    assert list(tokenizer_module._iter_training_texts(str(tmp_path / "a.txt"))) == [
        "alpha",
        "beta",
    ]
    assert sorted(tokenizer_module._iter_training_texts(docs)) == sorted(
        ["gamma", "not json", "delta", "7", "epsilon", "zeta", "eta"]
    )
    assert list(
        tokenizer_module._iter_training_texts([tmp_path / "a.txt", tmp_path / "a.txt"])
    ) == ["alpha", "beta", "alpha", "beta"]
    assert list(tokenizer_module._iter_training_texts(["alpha beta", "gamma"])) == [
        "alpha beta",
        "gamma",
    ]
    assert list(tokenizer_module._iter_training_texts(iter(["x", "y"]))) == ["x", "y"]


def test_hf_tokenizer_config_is_ignored_when_unusable(tmp_path: Path) -> None:
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}", encoding="utf-8")
    config_path = tmp_path / "tokenizer_config.json"

    assert tokenizer_module._config_from_hf_tokenizer_config(tokenizer_path) is None

    config_path.write_text("{not json", encoding="utf-8")
    assert tokenizer_module._config_from_hf_tokenizer_config(tokenizer_path) is None

    config_path.write_text("[1, 2]", encoding="utf-8")
    assert tokenizer_module._config_from_hf_tokenizer_config(tokenizer_path) is None

    config_path.unlink()
    config_path.mkdir()
    assert tokenizer_module._config_from_hf_tokenizer_config(tokenizer_path) is None


def test_hf_tokenizer_config_collects_added_special_tokens(tmp_path: Path) -> None:
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "additional_special_tokens": [
                    {"__type": "AddedToken", "content": "<|sep|>"},
                    None,
                    "<|mask|>",
                ]
            }
        ),
        encoding="utf-8",
    )
    config = tokenizer_module._config_from_hf_tokenizer_config(tokenizer_path)
    assert config is not None
    assert config.special_tokens == ("[PAD]", "[UNK]", "[BOS]", "[EOS]", "<|sep|>", "<|mask|>")
    assert (config.unk_token, config.pad_token) == ("[UNK]", "[PAD]")


def test_apply_special_tokens_needs_a_vocabulary_and_a_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Recorder:
        def __init__(self, vocab: dict[str, int]) -> None:
            self.vocab = vocab
            self.post_processor: Any = None

        def token_to_id(self, token: str) -> int | None:
            return self.vocab.get(token)

    without_backend = _Recorder({"[BOS]": 0, "[EOS]": 1})
    monkeypatch.setattr(tokenizer_module, "processors", None)
    tokenizer_module._apply_special_tokens(without_backend, TokenizerConfig())
    assert without_backend.post_processor is None

    monkeypatch.undo()
    installed = _Recorder({"[BOS]": 0, "[EOS]": 1})
    tokenizer_module._apply_special_tokens(installed, TokenizerConfig())
    assert installed.post_processor is not None

    missing = _Recorder({"[UNK]": 0})
    tokenizer_module._apply_special_tokens(missing, TokenizerConfig())
    assert missing.post_processor is None


def test_load_tokenizer_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="tokenizer not found"):
        tokenizer_module.load_tokenizer(tmp_path / "absent" / "tok.json")


@requires_backend
def test_nexus_load_reads_a_named_file_and_its_sidecar(tmp_path: Path) -> None:
    tokenizer = build_tokenizer(TokenizerConfig(vocab_size=32, min_frequency=1))
    assert isinstance(tokenizer, nexusTokenizer)
    target = tmp_path / "tok.json"
    tokenizer.save(target, metadata={"step": 5})
    restored = nexusTokenizer.load(target)
    assert isinstance(restored, nexusTokenizer)
    assert restored.metadata["step"] == 5
    assert restored.config.vocab_size == 32
    assert restored.vocab_size == tokenizer.vocab_size


def test_decoder_lookup_needs_the_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokenizer_module, "decoders", None)
    assert tokenizer_module._decoder_for_config(TokenizerConfig()) is None


def test_wordlevel_model_needs_no_decoder() -> None:
    assert tokenizer_module._decoder_for_config(TokenizerConfig(model_type="wordlevel")) is None


def test_build_tokenizer_falls_back_to_the_simple_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("Tokenizer", "models", "trainers"):
        monkeypatch.setattr(tokenizer_module, name, None)
    tokenizer = build_tokenizer(TokenizerConfig(vocab_size=64))
    assert isinstance(tokenizer, SimpleTokenizer)
    assert tokenizer.config.vocab_size == 64


@requires_backend
def test_punctuation_and_wordlevel_backends_are_wired_up() -> None:
    punctuation = build_tokenizer(TokenizerConfig(pretokenizer="punctuation"))
    assert isinstance(punctuation, nexusTokenizer)
    assert type(punctuation.tokenizer.pre_tokenizer).__name__ == "Punctuation"

    word_level = build_tokenizer(TokenizerConfig(model_type="wordlevel"))
    assert isinstance(word_level, nexusTokenizer)
    assert type(word_level.tokenizer.model).__name__ == "WordLevel"
    trainer = tokenizer_module._trainer_for_config(TokenizerConfig(model_type="wordlevel"))
    assert type(trainer).__name__ == "WordLevelTrainer"


@requires_backend
def test_lowercase_config_installs_a_normalizer() -> None:
    lowered = build_tokenizer(TokenizerConfig(lowercase=True))
    assert isinstance(lowered, nexusTokenizer)
    assert lowered.tokenizer.normalizer is not None
    assert build_tokenizer(TokenizerConfig()).tokenizer.normalizer is None  # type: ignore[union-attr]


def test_trainer_lookup_requires_the_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokenizer_module, "trainers", None)
    with pytest.raises(RuntimeError, match="the tokenizers package is not available"):
        tokenizer_module._trainer_for_config(TokenizerConfig())


def test_train_tokenizer_persists_a_simple_tokenizer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("Tokenizer", "models", "trainers"):
        monkeypatch.setattr(tokenizer_module, name, None)

    target = tmp_path / "simple"
    tokenizer = train_tokenizer(
        ["a b", "b c"], TokenizerConfig(vocab_size=32, min_frequency=1), target
    )
    assert isinstance(tokenizer, SimpleTokenizer)
    assert tokenizer.token_to_id("a") is not None
    assert (target / "tokenizer.json").exists()
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["backend"] == "simple"
    assert metadata["metadata"]["trained_from"] == "<iterator>"

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("x y z\n", encoding="utf-8")
    named = train_tokenizer(corpus, TokenizerConfig(vocab_size=32, min_frequency=1))
    assert isinstance(named, SimpleTokenizer)
    assert named.token_to_id("x") is not None


def test_tokenizer_trainer_reuses_its_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("Tokenizer", "models", "trainers"):
        monkeypatch.setattr(tokenizer_module, name, None)
    config = TokenizerConfig(vocab_size=32, min_frequency=1)
    trainer = TokenizerTrainer(config)
    assert trainer.config is config
    assert TokenizerTrainer().config.vocab_size == 32_768
    tokenizer = trainer.train(["x y"], tmp_path / "trained")
    assert isinstance(tokenizer, SimpleTokenizer)
    assert (tmp_path / "trained" / "tokenizer.json").exists()


_ROUND_TRIP_TEXTS = [
    "",
    "a",
    "the quick brown fox",
    "hello world of tokenization",
    "tokenization tokenizer",
    "café naïve",
    "中文测试",
]

_SIMPLE_ROUND_TRIP_TEXTS = ["", "a", "a b", "b a c", "c d", "a b d"]


@pytest.fixture(scope="module")
def bpe_tokenizer() -> nexusTokenizer:
    corpus = [
        "the quick brown fox jumps over the lazy dog",
        "hello world of tokenization",
        "a b c d e f g h",
    ] * 20
    tokenizer = train_tokenizer(
        corpus, TokenizerConfig(vocab_size=64, min_frequency=1, model_type="bpe")
    )
    assert isinstance(tokenizer, nexusTokenizer)
    return tokenizer


@pytest.mark.parametrize("text", _SIMPLE_ROUND_TRIP_TEXTS)
def test_simple_tokenizer_round_trips_trained_words(text: str) -> None:
    tokenizer = _trained_simple_tokenizer()
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert ids == tokenizer.encode(text, add_special_tokens=False)
    assert tokenizer.decode(ids) == text
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_simple_tokenizer_drops_out_of_vocabulary_words() -> None:
    tokenizer = _trained_simple_tokenizer()
    assert tokenizer.encode("a unicorn", add_special_tokens=False) == [
        tokenizer.token_to_id("a") or 0,
        tokenizer.token_to_id("[UNK]") or 0,
    ]
    assert tokenizer.decode(tokenizer.encode("a unicorn", add_special_tokens=False)) == "a"


@requires_backend
@pytest.mark.parametrize("text", ["", "a", "the quick brown fox", "hello world of tokenization"])
def test_bpe_encode_is_pure_and_decodes_back_to_the_input(
    bpe_tokenizer: nexusTokenizer, text: str
) -> None:
    first = bpe_tokenizer.encode(text, add_special_tokens=False)
    assert first == bpe_tokenizer.encode(text, add_special_tokens=False)
    assert bpe_tokenizer.decode(first) == text
    assert bpe_tokenizer.decode(bpe_tokenizer.encode(text)) == text


@pytest.fixture(scope="module")
def byte_bpe_tokenizer() -> nexusTokenizer:
    corpus = [
        "the quick brown fox jumps over the lazy dog",
        "hello world of tokenization",
        "a b c d e f g h",
    ] * 20
    tokenizer = train_tokenizer(
        corpus,
        TokenizerConfig(vocab_size=400, model_type="bpe", pretokenizer="byte", byte_fallback=True),
    )
    assert isinstance(tokenizer, nexusTokenizer)
    return tokenizer


@requires_backend
@pytest.mark.parametrize("text", _ROUND_TRIP_TEXTS)
def test_byte_level_bpe_round_trips_unicode(byte_bpe_tokenizer: nexusTokenizer, text: str) -> None:
    ids = byte_bpe_tokenizer.encode(text, add_special_tokens=False)
    assert ids == byte_bpe_tokenizer.encode(text, add_special_tokens=False)
    decoded = byte_bpe_tokenizer.decode(ids)
    assert decoded.strip() == text
    assert "▁" not in decoded
    assert "Ġ" not in decoded


def test_a_null_source_falls_back_to_the_dataset_name() -> None:
    r"""
    A JSON record with an optional ``source`` that is null is still usable.

    ``metadata.get("source", metadata.get("dataset"))`` only falls back when the
    key is absent. A record carrying ``"source": null`` next to a valid
    ``"dataset"`` still has the key present, so the dataset name is ignored and
    the record is dropped from the mixture without any error. Silently losing a
    line is a significant kind of breakage: the run ends with a smaller dataset
    than the one on disk.
    """

    allowed = DatasetFilter(allowed_sources={"wiki"})
    assert allowed({"text": "hi", "source": "wiki"})
    assert allowed({"text": "hi", "dataset": "wiki"})
    assert allowed({"text": "hi", "source": None, "dataset": "wiki"})
    assert allowed({"text": "hi", "source": "", "dataset": "wiki"})
    assert not allowed({"text": "hi", "source": None})
    assert not allowed({"text": "hi", "source": None, "dataset": "other"})
