r"""Tests for training and saving a tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training import tokenizer as tokenizer_module
from training.tokenizer import (
    SimpleTokenizer,
    TokenizerConfig,
    build_tokenizer,
    load_tokenizer,
    nexusTokenizer,
    save_tokenizer,
    train_tokenizer,
)

_SUBSET_WORDS = [
    "tokenization of tokens",
    "the tokenizer tokenizes text",
    "tokenization tokenizer tokenizes",
    "text tokens tokenizer tokenization",
] * 5


def test_tokenizer_config_validation() -> None:
    config = TokenizerConfig()
    assert config.vocab_size == 32_768
    assert config.model_type == "BPE"
    with pytest.raises(ValueError, match="unsupported tokenizer model_type"):
        TokenizerConfig(model_type="invalid")  # type: ignore[arg-type]


def test_tokenizer_config_special_tokens() -> None:
    with pytest.raises(ValueError, match="special_tokens must include"):
        TokenizerConfig(special_tokens=("[PAD]", "[UNK]"))  # type: ignore[arg-type]


def test_simple_tokenizer_train_and_encode() -> None:
    tokenizer = SimpleTokenizer(TokenizerConfig(vocab_size=64, min_frequency=1))
    tokenizer.train_from_iterator(["hello world", "hello there", "world"])
    encoded = tokenizer.encode("hello world")
    assert encoded[0] == tokenizer._token_to_id[tokenizer.config.bos_token]
    assert encoded[-1] == tokenizer._token_to_id[tokenizer.config.eos_token]
    unk_id = tokenizer._token_to_id[tokenizer.config.unk_token]
    assert tokenizer.encode("unknownword")[1] == unk_id


def test_simple_tokenizer_save_and_load(tmp_path: Path) -> None:
    tokenizer = SimpleTokenizer(TokenizerConfig(vocab_size=128, min_frequency=1))
    tokenizer.train_from_iterator(["a b c"])
    path = tmp_path / "tok.json"
    save_tokenizer(tokenizer, path)
    restored = load_tokenizer(path)
    assert restored.encode("a b") == tokenizer.encode("a b")


def test_save_tokenizer_round_trip_json(tmp_path: Path) -> None:
    tokenizer = SimpleTokenizer()
    path = tmp_path / "tok2.json"
    save_tokenizer(tokenizer, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "config" in data
    assert "token_to_id" in data


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
@pytest.mark.parametrize("model_type", ["BPE", "WordPiece"])
def test_default_tokenizer_decodes_subwords_without_separator_noise(model_type: str) -> None:
    tokenizer = train_tokenizer(
        _SUBSET_WORDS,
        TokenizerConfig(vocab_size=30, min_frequency=1, model_type=model_type),
    )
    ids = tokenizer.encode("tokenization tokenizer", add_special_tokens=False)
    assert len(ids) > 2
    assert tokenizer.decode(ids) == "tokenization tokenizer"


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
def test_byte_level_pretokenizer_gets_byte_level_decoder() -> None:
    tokenizer = build_tokenizer(TokenizerConfig(pretokenizer="byte", continuing_subword_prefix=""))
    assert isinstance(tokenizer, nexusTokenizer)
    assert type(tokenizer.tokenizer.decoder).__name__ == "ByteLevel"


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
def test_build_tokenizer_passes_byte_fallback_to_model_and_decoder() -> None:
    tokenizer = build_tokenizer(
        TokenizerConfig(pretokenizer="byte", byte_fallback=True, continuing_subword_prefix="")
    )
    assert isinstance(tokenizer, nexusTokenizer)
    assert tokenizer.tokenizer.model.byte_fallback is True
    decoder = tokenizer.tokenizer.decoder
    assert type(decoder).__name__ == "Sequence"
    assert "ByteFallback" in repr(decoder)
    assert "ByteLevel" in repr(decoder)


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
def test_byte_level_pretokenizer_does_not_leak_subword_markers() -> None:
    r"""A BPE model must not add the ``▁`` marker that its ByteLevel input never had."""
    tokenizer = train_tokenizer(
        _SUBSET_WORDS,
        TokenizerConfig(vocab_size=30, min_frequency=1, model_type="BPE", pretokenizer="byte"),
    )
    assert isinstance(tokenizer, nexusTokenizer)
    encoded = tokenizer.tokenizer.encode("tokenization tokenizer", add_special_tokens=False)
    assert "▁" not in "".join(encoded.tokens)
    assert tokenizer.decode(encoded.ids).strip() == "tokenization tokenizer"


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
def test_unigram_tokenizer_decodes_word_boundaries() -> None:
    tokenizer = train_tokenizer(
        _SUBSET_WORDS,
        TokenizerConfig(vocab_size=64, min_frequency=1, model_type="unigram"),
    )
    assert isinstance(tokenizer, nexusTokenizer)
    assert type(tokenizer.tokenizer.decoder).__name__ == "Metaspace"
    ids = tokenizer.encode("tokenization tokenizer", add_special_tokens=False)
    assert len(ids) > 2
    assert tokenizer.decode(ids) == "tokenization tokenizer"


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
def test_bpe_byte_fallback_represents_unseen_bytes() -> None:
    tokenizer = train_tokenizer(
        _SUBSET_WORDS,
        TokenizerConfig(
            vocab_size=400,
            min_frequency=1,
            model_type="BPE",
            pretokenizer="byte",
            byte_fallback=True,
        ),
    )
    assert isinstance(tokenizer, nexusTokenizer)
    vocabulary = tokenizer.tokenizer.get_vocab()
    assert all(f"<0x{value:02X}>" in vocabulary for value in range(256))
    encoded = tokenizer.tokenizer.encode("café", add_special_tokens=False)
    assert "<0xC3>" in encoded.tokens
    assert tokenizer.decode(encoded.ids).strip() == "café"
    with pytest.raises(ValueError, match="byte_fallback is not supported"):
        TokenizerConfig(model_type="wordpiece", byte_fallback=True)


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
def test_nexus_tokenize_returns_surface_tokens() -> None:
    tokenizer = train_tokenizer(_SUBSET_WORDS, TokenizerConfig(vocab_size=64, min_frequency=1))
    assert isinstance(tokenizer, nexusTokenizer)
    tokens = tokenizer.tokenize("tokenization tokenizer")
    assert tokens and all(isinstance(token, str) for token in tokens)
    assert tokenizer.config.bos_token not in tokens
    assert tokenizer.config.eos_token not in tokens
    assert tokenizer.decode(tokenizer.encode("tokenization tokenizer", False)) == (
        "tokenization tokenizer"
    )


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
def test_encode_add_special_tokens_wraps_with_bos_and_eos() -> None:
    tokenizer = train_tokenizer(_SUBSET_WORDS, TokenizerConfig(vocab_size=64, min_frequency=1))
    assert isinstance(tokenizer, nexusTokenizer)
    plain = tokenizer.encode("tokenization tokenizer", add_special_tokens=False)
    with_specials = tokenizer.encode("tokenization tokenizer", add_special_tokens=True)
    assert with_specials == [tokenizer.bos_token_id, *plain, tokenizer.eos_token_id]
    assert tokenizer.decode(with_specials) == "tokenization tokenizer"


def test_load_tokenizer_reads_hf_tokenizer_config_special_tokens(tmp_path: Path) -> None:
    tokenizer = train_tokenizer(_SUBSET_WORDS, TokenizerConfig(vocab_size=32, min_frequency=1))
    assert isinstance(tokenizer, nexusTokenizer)
    tokenizer.tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": tokenizer.config.bos_token,
                "eos_token": tokenizer.config.eos_token,
                "pad_token": tokenizer.config.pad_token,
                "unk_token": None,
                "model_max_length": 4096,
            }
        ),
        encoding="utf-8",
    )
    restored = load_tokenizer(tmp_path)
    assert isinstance(restored, nexusTokenizer)
    assert restored.bos_token_id == tokenizer.bos_token_id
    assert restored.eos_token_id == tokenizer.eos_token_id
    assert restored.pad_token_id == tokenizer.pad_token_id
    assert restored.unk_token_id == tokenizer.unk_token_id


def test_load_tokenizer_handles_added_token_config_entries(tmp_path: Path) -> None:
    tokenizer = train_tokenizer(_SUBSET_WORDS, TokenizerConfig(vocab_size=32, min_frequency=1))
    assert isinstance(tokenizer, nexusTokenizer)
    tokenizer.tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": {"__type": "AddedToken", "content": tokenizer.config.bos_token},
                "eos_token": {"__type": "AddedToken", "content": tokenizer.config.eos_token},
                "pad_token": {"__type": "AddedToken", "content": tokenizer.config.pad_token},
            }
        ),
        encoding="utf-8",
    )
    restored = load_tokenizer(tmp_path)
    assert isinstance(restored, nexusTokenizer)
    assert restored.bos_token_id == tokenizer.bos_token_id
    assert restored.eos_token_id == tokenizer.eos_token_id
    assert restored.pad_token_id == tokenizer.pad_token_id


def test_nexus_metadata_takes_precedence_over_hf_tokenizer_config(tmp_path: Path) -> None:
    tokenizer = train_tokenizer(_SUBSET_WORDS, TokenizerConfig(vocab_size=32, min_frequency=1))
    assert isinstance(tokenizer, nexusTokenizer)
    directory = tmp_path / "tok"
    save_tokenizer(tokenizer, directory)
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": tokenizer.config.unk_token, "pad_token": None}),
        encoding="utf-8",
    )
    restored = load_tokenizer(directory)
    assert isinstance(restored, nexusTokenizer)
    assert restored.eos_token_id == tokenizer.eos_token_id


@pytest.mark.skipif(tokenizer_module.Tokenizer is None, reason="the tokenizers package is required")
def test_special_token_ids_fall_back_to_declared_alternatives() -> None:
    backend = tokenizer_module.Tokenizer(
        tokenizer_module.models.WordLevel(
            vocab={"[UNK]": 0, "[BOS]": 1, "[EOS]": 2},
            unk_token="[UNK]",
        )
    )
    wrapper = nexusTokenizer.from_backend(backend, config=TokenizerConfig())
    assert wrapper.token_to_id("[PAD]") is None
    assert wrapper.pad_token_id == 2
    assert wrapper.eos_token_id == 2
    assert wrapper.unk_token_id == 0


def test_wordpiece_rejects_the_byte_pretokenizer_instead_of_decoding_wrong_text() -> None:
    r"""
    ByteLevel word markers and WordPiece's ``##`` continuations cannot round-trip together.

    Only ByteLevel leaves the ``##`` prefixes in the decoded text, and joining the two
    decoders through ``decoders.Sequence`` flattens the token boundaries that WordPiece
    needs, so the word markers end up jammed together. Both paths produce wrong decoded
    text, so this combination is refused at construction time.

    """

    with pytest.raises(ValueError, match="byte pre-tokenizer cannot be combined"):
        TokenizerConfig(model_type="wordpiece", pretokenizer="byte")


def test_byte_fallback_requires_a_pretokenizer_that_can_round_trip_it() -> None:
    r"""
    A BPE model must not get byte fallback under a pretokenizer with no markers.

    Whitespace- and punctuation-based pretokenizers never emit the ``▁`` word marker that
    the BPE prefix was built from, so the trained tokenizer learns pieces like
    ``▁<char>``. Byte fallback expands an out-of-vocabulary piece among those into raw
    bytes, the word marker reappears mid-token where the decoder cannot strip it, and the
    round trip returns ``caf▁é`` instead of ``café``. Only a byte-level pretokenizer keeps
    its marker in a form the decoder can undo, so that is the only combination offered.

    """

    for pretokenizer in ("whitespace", "punctuation"):
        with pytest.raises(ValueError, match="byte_fallback requires pretokenizer='byte'"):
            TokenizerConfig(model_type="bpe", pretokenizer=pretokenizer, byte_fallback=True)

    tokenizer = train_tokenizer(
        ["the quick brown fox jumps", "hello world"] * 40 + ["café"],
        TokenizerConfig(vocab_size=300, model_type="bpe", pretokenizer="byte", byte_fallback=True),
    )
    for text in ("the quick brown fox", "中文", "café"):
        decoded = tokenizer.decode(
            tokenizer.encode(text, add_special_tokens=False), skip_special_tokens=True
        )
        assert "▁" not in decoded
        assert "Ġ" not in decoded


def test_encoded_ids_fast_path_matches_raw_ids_and_copies() -> None:
    pytest.importorskip("tokenizers")
    tokenizer = train_tokenizer(
        _SUBSET_WORDS,
        TokenizerConfig(vocab_size=128, model_type="BPE", pretokenizer="byte"),
    )
    texts = _SUBSET_WORDS[:8]
    expected = [list(encoded.ids) for encoded in tokenizer.tokenizer.encode_batch(texts)]

    got = tokenizer.encode_batch(texts)
    assert got == expected
    assert all(type(token) is int for row in got for token in row)

    got[0].append(10_000)
    assert tokenizer.encode_batch(texts[:1]) == expected[:1]


def test_encoded_ids_handles_mapping_tuple_and_string_ids() -> None:
    assert tokenizer_module._encoded_ids({"input_ids": [1, 2, 3]}) == [1, 2, 3]
    assert tokenizer_module._encoded_ids({"ids": (4, 5)}) == [4, 5]
    assert tokenizer_module._encoded_ids(["6", "7"]) == [6, 7]
