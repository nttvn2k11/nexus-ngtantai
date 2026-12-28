r"""
Tests for role-aware loss masking in dialogue data.

Without this layer an SFT dataset is treated as plain text: the model learns
the question too, then generates extra fake dialogue turns. The four tests
below block exactly the four ways that feature can silently break.

"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.dataset import FileTokenRecords, TokenizedRecord, pack_sequences, render_chat_record
from training.dataset.records import _DEFAULT_CHAT_ROLE_LABELS


class _ChatTokenizer:
    r"""
    Stub tokenizer with the three special tokens dialogue uses.

    ``token_to_id`` returns ids for the markers, while ``encode`` splits on
    whitespace -- enough to count tokens and to check that markers are not lost.

    """

    _special = {"<bos>": 2, "<|im_start|>": 105, "<|im_end|>": 106}
    _words = {"alpha": 5, "beta": 6, "gamma": 7, "delta": 8}
    _roles = {"user": 20, "model": 21, "system": 22, "assistant": 23}

    def token_to_id(self, token: str) -> int | None:
        return self._special.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        pieces = text.replace("<", " <").replace(">", "> ").split()
        ids: list[int] = []
        for piece in pieces:
            if piece in self._special:
                ids.append(self._special[piece])
            elif piece in self._words:
                ids.append(self._words[piece])
            elif piece in ("user", "model", "system", "assistant"):
                ids.append(self._roles[piece])
            else:
                raise AssertionError(f"stub tokenizer does not know token {piece!r}")
        return ids


def _messages() -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "alpha beta"},
        {"role": "assistant", "content": "gamma delta"},
    ]


def test_chat_record_masks_user_turn_but_keeps_assistant() -> None:
    record = render_chat_record(_messages(), _ChatTokenizer())
    assert len(record.input_ids) == len(record.loss_mask or [])
    assert record.attention_mask == [1] * len(record.input_ids), (
        "every real prompt and completion token must remain visible to attention"
    )
    mask = record.loss_mask
    assert mask is not None

    assert mask[0] == 0, "BOS is a shared prefix and belongs to no turn"

    user_positions = [
        index
        for index, token in enumerate(record.input_ids)
        if token in (_ChatTokenizer._words["alpha"], _ChatTokenizer._words["beta"])
    ]
    assert user_positions, "user content must remain in the sequence"
    assert all(mask[index] == 0 for index in user_positions)

    assistant_positions = [
        index
        for index, token in enumerate(record.input_ids)
        if token in (_ChatTokenizer._words["gamma"], _ChatTokenizer._words["delta"])
    ]
    assert assistant_positions
    assert all(mask[index] == 1 for index in assistant_positions)


def test_chat_record_renders_markers_as_special_tokens() -> None:
    record = render_chat_record(_messages(), _ChatTokenizer())
    assert record.input_ids.count(105) == 2
    assert record.input_ids.count(106) == 2
    decoded = _decode_stub(record.input_ids)
    assert "user" in decoded
    assert "assistant" in decoded


def test_chat_record_maps_assistant_label_to_match_sft_data() -> None:
    r"""
    A record labeled "assistant" must be written as "model".

    The Vienexus SFT data writes answer turns as "model". Writing both ways makes
    the model see two labels for one turn and learn both.

    """
    messages = [
        {"role": "user", "content": "alpha"},
        {"role": "assistant", "content": "beta"},
    ]
    plain = _decode_stub(render_chat_record(messages, _ChatTokenizer()).input_ids)
    assert "assistant" in plain, "without relabeling, assistant must remain"

    mapped = _decode_stub(
        render_chat_record(
            messages, _ChatTokenizer(), role_labels=_DEFAULT_CHAT_ROLE_LABELS
        ).input_ids
    )
    assert "model" in mapped
    assert "assistant" not in mapped


def _decode_stub(ids: list[int]) -> str:
    special = {2: "<bos>", 105: "<|im_start|>", 106: "<|im_end|>"}
    roles = {20: "user", 21: "model", 22: "system", 23: "assistant"}
    words = {5: "alpha", 6: "beta", 7: "gamma", 8: "delta"}
    return " ".join(
        special.get(value) or roles.get(value) or words.get(value, "?") for value in ids
    )


def test_chat_record_masks_assistant_when_named_model() -> None:
    messages = [
        {"role": "user", "content": "alpha"},
        {"role": "model", "content": "beta"},
    ]
    record = render_chat_record(messages, _ChatTokenizer())
    mask = record.loss_mask
    assert mask is not None
    beta = [i for i, token in enumerate(record.input_ids) if token == 6]
    assert beta and all(mask[index] == 1 for index in beta)
    assert record.attention_mask == [1] * len(record.input_ids)


def test_chat_record_rejects_empty_message_list() -> None:
    with pytest.raises(ValueError, match="at least one message"):
        render_chat_record([], _ChatTokenizer())


def test_chat_record_rejects_message_without_role() -> None:
    with pytest.raises(ValueError, match="role"):
        render_chat_record([{"content": "alpha"}], _ChatTokenizer())


def test_file_token_records_reads_messages_format(tmp_path: Path) -> None:
    path = tmp_path / "chat.jsonl"
    path.write_text(json.dumps({"messages": _messages()}) + "\n", encoding="utf-8")
    records = list(FileTokenRecords([path], _ChatTokenizer()).records_for([path]))
    assert len(records) == 1
    record = records[0]
    assert isinstance(record, TokenizedRecord)
    mask = record.loss_mask
    assert mask is not None
    assert 0 in mask and 1 in mask, "must have both masked positions and positions that carry loss"
    assert record.attention_mask == [1] * len(record.input_ids)


def test_packing_keeps_supervised_mask_aligned_with_labels() -> None:
    r"""The loss mask must survive packing while real prompt tokens stay visible to attention."""
    record = render_chat_record(_messages(), _ChatTokenizer())
    packed = list(pack_sequences([record], 128, eos_token_id=1, pad_token_id=0))
    assert len(packed) == 1
    sequence = packed[0]
    assert len(sequence.input_ids) == 128

    real_tokens = len(record.input_ids) + 1  # +1 for eos_token_id
    assert sequence.attention_mask[:real_tokens] == [1] * real_tokens
    assert sequence.attention_mask[real_tokens:] == [0] * (128 - real_tokens)
    assert record.loss_mask is not None
    for index, (token_id, keep, label) in enumerate(
        zip(
            record.input_ids,
            record.loss_mask,
            sequence.labels[: len(record.input_ids)],
            strict=True,
        )
    ):
        assert (label == -100) == (keep == 0), f"loss mask mismatch at position {index}"
        if keep == 1:
            assert label == token_id, "loss positions must keep the target token"
    assert all(label == -100 for label in sequence.labels[real_tokens:])
    assert any(label != -100 for label in sequence.labels)
