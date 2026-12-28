r"""Train and save a tokenizer, including the optional ``tokenizers`` backend."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from training.tokenizer_core import SimpleTokenizer, TokenizerConfig

Tokenizer: Any
models: Any
normalizers: Any
pre_tokenizers: Any
trainers: Any
decoders: Any
processors: Any

try:
    import tokenizers as _tokenizers

    Tokenizer = _tokenizers.Tokenizer
    models = _tokenizers.models
    normalizers = _tokenizers.normalizers
    pre_tokenizers = _tokenizers.pre_tokenizers
    trainers = _tokenizers.trainers
    decoders = _tokenizers.decoders
    processors = _tokenizers.processors
except (ImportError, OSError, AttributeError):  # pragma: no cover
    Tokenizer = None
    models = None
    normalizers = None
    pre_tokenizers = None
    trainers = None
    decoders = None
    processors = None


def _encoded_ids(encoded: Any) -> list[int]:
    r"""Extract token ids from a backend encoding without a per-token ``int()``.

    The Rust backend already returns Python integers, so copying the sequence
    (``list``) is much cheaper than rebuilding it with ``int(item)`` per token.
    The conversion fallback keeps the wrapper usable with backends that return
    numeric strings or other integer-like objects.
    """

    if hasattr(encoded, "ids"):
        value = encoded.ids
    elif isinstance(encoded, Mapping):
        value = encoded.get("input_ids", encoded.get("ids", []))
    else:
        value = encoded
    if isinstance(value, (list, tuple)):
        if value and type(value[0]) is not int:
            return [int(item) for item in value]
        return list(value)
    return [int(item) for item in value]


class nexusTokenizer:
    r"""A stable wrapper around tokenizers.Tokenizer with metadata helpers."""

    def __init__(
        self,
        tokenizer: Any,
        config: TokenizerConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.config = config or TokenizerConfig()
        self.metadata = dict(metadata or {})

    @classmethod
    def from_backend(
        cls,
        tokenizer: Any,
        config: TokenizerConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> nexusTokenizer:
        return cls(tokenizer, config=config, metadata=metadata)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        encoded = self.tokenizer.encode(str(text), add_special_tokens=add_special_tokens)
        return _encoded_ids(encoded)

    def encode_batch(
        self,
        texts: Sequence[str],
        add_special_tokens: bool = True,
    ) -> list[list[int]]:
        encoded_batch = self.tokenizer.encode_batch(
            [str(text) for text in texts],
            add_special_tokens=add_special_tokens,
        )
        return [_encoded_ids(encoded) for encoded in encoded_batch]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(
            [int(value) for value in ids],
            skip_special_tokens=skip_special_tokens,
        )

    def tokenize(self, text: str) -> list[str]:
        encoded = self.tokenizer.encode(str(text), add_special_tokens=False)
        return [str(token) for token in encoded.tokens]

    def token_to_id(self, token: str) -> int | None:
        value = self.tokenizer.token_to_id(token)
        return None if value is None else int(value)

    def id_to_token(self, token_id: int) -> str | None:
        return self.tokenizer.id_to_token(int(token_id))

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return int(self.tokenizer.get_vocab_size(with_added_tokens=with_added_tokens))

    @property
    def vocab_size(self) -> int:
        return self.get_vocab_size()

    def _special_token_id(self, *names: str) -> int | None:
        r"""Find the first configured special token present in the vocabulary."""

        for name in names:
            token = getattr(self.config, name, None)
            if token is None:
                continue
            value = self.token_to_id(token)
            if value is not None:
                return value
        return None

    @property
    def pad_token_id(self) -> int | None:
        return self._special_token_id("pad_token", "eos_token", "unk_token")

    @property
    def unk_token_id(self) -> int | None:
        return self._special_token_id("unk_token")

    @property
    def bos_token_id(self) -> int | None:
        return self._special_token_id("bos_token", "eos_token")

    @property
    def eos_token_id(self) -> int | None:
        return self._special_token_id("eos_token", "bos_token", "unk_token")

    def save(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> Path:
        output = Path(path)
        if output.suffix == "" or output.is_dir():
            output.mkdir(parents=True, exist_ok=True)
            tokenizer_path = output / "tokenizer.json"
            metadata_path = output / "metadata.json"
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            tokenizer_path = output
            metadata_path = output.with_suffix(output.suffix + ".metadata.json")
        self.tokenizer.save(str(tokenizer_path))
        payload = {
            "backend": "tokenizers",
            "config": asdict(self.config),
            "metadata": {**self.metadata, **dict(metadata or {})},
        }
        metadata_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return tokenizer_path

    @classmethod
    def load(cls, path: str | Path) -> nexusTokenizer:
        if Tokenizer is None:
            raise RuntimeError("the tokenizers package is not available")
        source = Path(path)
        if source.is_dir():
            tokenizer_path = source / "tokenizer.json"
            metadata_path = source / "metadata.json"
        else:
            tokenizer_path = source
            metadata_path = source.with_suffix(source.suffix + ".metadata.json")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        metadata_payload = {}
        if metadata_path.exists():
            metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        config_payload = metadata_payload.get("config", {})
        if config_payload:
            config = TokenizerConfig(**dict(config_payload))
        else:
            config = _config_from_hf_tokenizer_config(tokenizer_path) or TokenizerConfig()
        return cls(tokenizer, config=config, metadata=dict(metadata_payload.get("metadata", {})))

    def __call__(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.encode(text, add_special_tokens=add_special_tokens)


def _record_text(value: Mapping[str, Any], source: Path) -> str:
    r"""
    Extract the training text from a JSON record, or say clearly what is missing.

    Previously it returned ``""`` for a record with neither of the two keys above,
    which meant injecting a blank line into the corpus, so training silently
    learned on nothing instead of naming the file.

    """

    for key in ("text", "content"):
        if key in value:
            return str(value[key])
    raise ValueError(f"{source}: JSON record has neither 'text' nor 'content': {dict(value)!r}")


def _iter_training_texts(
    texts: Iterable[str] | str | Path | list[str] | tuple[str, ...],
) -> Iterator[str]:
    if isinstance(texts, (str, Path)):
        paths: list[str | Path] = [texts]
    elif isinstance(texts, (list, tuple)):
        values = list(texts)
        is_path = [bool(values) and Path(str(item)).exists() for item in values]
        if any(is_path):
            for item, path_like in zip(values, is_path, strict=True):
                if path_like:
                    yield from _iter_training_texts(item)
                else:
                    yield str(item)
            return
        yield from (str(text) for text in values)
        return
    else:
        yield from (str(text) for text in texts)
        return
    for path_value in paths:
        path = Path(path_value)
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and child.suffix.lower() in {".txt", ".jsonl", ".json"}:
                    yield from _iter_training_texts(child)
            continue
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        try:
                            value = json.loads(line)
                        except json.JSONDecodeError:
                            yield line.rstrip("\n")
                        else:
                            if isinstance(value, Mapping):
                                yield _record_text(value, path)
                            else:
                                yield str(value)
            continue
        if path.suffix.lower() == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            values = value if isinstance(value, list) else [value]
            for item in values:
                if isinstance(item, Mapping):
                    yield _record_text(item, path)
                else:
                    yield str(item)
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield line.rstrip("\n")


def _token_content(value: Any) -> str | None:
    r"""Normalize a Hugging Face special token entry to text."""

    if isinstance(value, Mapping):
        value = value.get("content")
    if value is None:
        return None
    return str(value)


def _config_from_hf_tokenizer_config(tokenizer_path: Path) -> TokenizerConfig | None:
    r"""Read the special tokens from the standard HF ``tokenizer_config.json``."""

    config_path = tokenizer_path.parent / "tokenizer_config.json"
    if not config_path.exists():
        return None
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    base = TokenizerConfig()
    selected: dict[str, str] = {}
    for name, default in (
        ("unk_token", base.unk_token),
        ("pad_token", base.pad_token),
        ("bos_token", base.bos_token),
        ("eos_token", base.eos_token),
    ):
        content = _token_content(payload.get(name))
        selected[name] = content if content is not None else default
    extra: list[str] = []
    for value in payload.get("additional_special_tokens") or ():
        content = _token_content(value)
        if content is not None:
            extra.append(content)
    required = {
        selected["unk_token"],
        selected["pad_token"],
        selected["bos_token"],
        selected["eos_token"],
    }
    special_tokens: list[str] = []
    for token in (*base.special_tokens, *extra, *sorted(required)):
        if token not in special_tokens:
            special_tokens.append(token)
    return TokenizerConfig(
        special_tokens=tuple(special_tokens),
        unk_token=selected["unk_token"],
        pad_token=selected["pad_token"],
        bos_token=selected["bos_token"],
        eos_token=selected["eos_token"],
    )


def _subword_affixes(config: TokenizerConfig) -> tuple[str, str]:
    r"""
    Return ``(continuing_subword_prefix, end_of_word_suffix)`` for the model.

    If a pre-tokenizer already marks word boundaries in its output, don't add a
    second one: ``pre_tokenizers.ByteLevel`` emits ``Ġ`` and the matching
    ``decoders.ByteLevel`` turns it back into a space, so a model ``▁`` prefix
    would split the vocabulary on a mark that the input never contains.
    This function is shared by both model and trainer so the two don't drift.

    """

    if config.pretokenizer == "byte":
        return "", ""
    return config.continuing_subword_prefix, config.end_of_word_suffix


def _decoder_for_config(config: TokenizerConfig) -> Any:
    r"""
    Pick a decoder that matches the pre-tokenizer and the subword model.

    The backend default joins tokens with a separator, which is wrong for subword
    models: it inserts a space into the middle of a word and leaves the byte-level
    markers in place. Word-level models keep the default because their tokens are
    already whole words.

    """

    if decoders is None:
        return None
    model_type = config.model_type.lower()
    decoder: Any
    if config.pretokenizer == "byte":
        decoder = decoders.ByteLevel()
    elif model_type == "bpe":
        decoder = decoders.WordPiece(prefix=config.continuing_subword_prefix, cleanup=False)
    elif model_type == "wordpiece":
        decoder = decoders.WordPiece(prefix="##", cleanup=False)
    elif model_type == "unigram":
        decoder = decoders.Metaspace(
            replacement=config.continuing_subword_prefix,
            prepend_scheme="first",
        )
    else:
        return None
    if config.byte_fallback:
        return decoders.Sequence([decoders.ByteFallback(), decoder])
    return decoder


def _apply_special_tokens(tokenizer: Any, config: TokenizerConfig) -> None:
    r"""
    Install the BOS/EOS post-processor that ``add_special_tokens=True`` requires.

    Without it, the backend ignores the flag and returns identical ids in both cases.

    """

    if processors is None:
        return
    bos_id = tokenizer.token_to_id(config.bos_token)
    eos_id = tokenizer.token_to_id(config.eos_token)
    if bos_id is None or eos_id is None:
        return
    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{config.bos_token} $A {config.eos_token}",
        pair=f"{config.bos_token} $A {config.bos_token} $B {config.eos_token}",
        special_tokens=[
            (config.bos_token, int(bos_id)),
            (config.eos_token, int(eos_id)),
        ],
    )


def _seed_byte_alphabet(tokenizer: Any) -> Any:
    r"""
    Add ``<0x00>``..``<0xFF>`` to a trained BPE so byte fallback works.

    ``trainers.BpeTrainer`` has no ``byte_fallback`` option (even if passed it is
    ignored) and its ``initial_alphabet`` keeps only the first character of each
    entry, so byte tokens can only be added to the vocabulary after training. The
    tokenizer sidesteps its own serialization, which preserves the normalizer,
    pre-tokenizer, decoder, and post-processor.

    """

    payload = json.loads(tokenizer.to_str())
    vocabulary: dict[str, int] = payload["model"]["vocab"]
    next_id = max(vocabulary.values(), default=-1) + 1
    for value in range(256):
        token = f"<0x{value:02X}>"
        if token not in vocabulary:
            vocabulary[token] = next_id
            next_id += 1
    payload["model"]["byte_fallback"] = True
    return Tokenizer.from_str(json.dumps(payload, ensure_ascii=False))


def build_tokenizer(config: TokenizerConfig | None = None) -> nexusTokenizer | SimpleTokenizer:
    selected = config or TokenizerConfig()
    if Tokenizer is None or models is None or trainers is None:
        return SimpleTokenizer(selected)
    normalizer = normalizers.Lowercase() if selected.lowercase else None
    model_type = selected.model_type.lower()
    pretokenizer: Any
    if selected.pretokenizer == "byte":
        pretokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    elif model_type == "unigram":
        pretokenizer = pre_tokenizers.Metaspace(replacement=selected.continuing_subword_prefix)
    elif selected.pretokenizer == "punctuation":
        pretokenizer = pre_tokenizers.Punctuation()
    else:
        pretokenizer = pre_tokenizers.Whitespace()
    model: Any
    if model_type == "bpe":
        prefix, suffix = _subword_affixes(selected)
        model = models.BPE(
            unk_token=selected.unk_token,
            continuing_subword_prefix=prefix,
            end_of_word_suffix=suffix,
            fuse_unk=True,
            byte_fallback=selected.byte_fallback,
        )
    elif model_type == "wordpiece":
        model = models.WordPiece(unk_token=selected.unk_token)
    elif model_type == "wordlevel":
        model = models.WordLevel(unk_token=selected.unk_token)
    else:
        model = models.Unigram()
    tokenizer = Tokenizer(model)
    if normalizer is not None:
        tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = pretokenizer
    tokenizer.decoder = _decoder_for_config(selected)
    _apply_special_tokens(tokenizer, selected)
    return nexusTokenizer(tokenizer, config=selected)


def train_tokenizer(
    texts: Iterable[str] | str | Path,
    config: TokenizerConfig | None = None,
    save_path: str | Path | None = None,
    *,
    length: int | None = None,
) -> nexusTokenizer | SimpleTokenizer:
    r"""Train a tokenizer from a path or an iterator and optionally save it."""

    selected = config or TokenizerConfig()
    tokenizer = build_tokenizer(selected)
    iterator = _iter_training_texts(texts)
    if isinstance(tokenizer, SimpleTokenizer):
        tokenizer.train_from_iterator(iterator, length=length)
    else:
        tokenizer.tokenizer.train_from_iterator(
            iterator,
            trainer=_trainer_for_config(selected),
            length=length,
        )
        if selected.byte_fallback:
            tokenizer.tokenizer = _seed_byte_alphabet(tokenizer.tokenizer)
        _apply_special_tokens(tokenizer.tokenizer, selected)
    if save_path is not None:
        save_tokenizer(
            tokenizer,
            save_path,
            metadata={
                "trained_from": str(texts) if isinstance(texts, (str, Path)) else "<iterator>"
            },
        )
    return tokenizer


def _trainer_for_config(config: TokenizerConfig) -> Any:
    if trainers is None:
        raise RuntimeError("the tokenizers package is not available")
    special_tokens = [str(token) for token in config.special_tokens]
    if config.model_type.lower() == "bpe":
        prefix, suffix = _subword_affixes(config)
        return trainers.BpeTrainer(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            special_tokens=special_tokens,
            continuing_subword_prefix=prefix,
            end_of_word_suffix=suffix,
            show_progress=False,
        )
    if config.model_type.lower() == "wordpiece":
        return trainers.WordPieceTrainer(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            special_tokens=special_tokens,
            show_progress=False,
        )
    if config.model_type.lower() == "wordlevel":
        return trainers.WordLevelTrainer(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            special_tokens=special_tokens,
            show_progress=False,
        )
    return trainers.UnigramTrainer(
        vocab_size=config.vocab_size,
        special_tokens=special_tokens,
        unk_token=config.unk_token,
        show_progress=False,
    )


def load_tokenizer(path: str | Path) -> nexusTokenizer | SimpleTokenizer:
    source = Path(path)
    metadata_path = (
        source / "metadata.json"
        if source.is_dir()
        else source.with_suffix(source.suffix + ".metadata.json")
    )
    if metadata_path.exists():
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if payload.get("backend") == "simple":
            return SimpleTokenizer.load(source / "tokenizer.json" if source.is_dir() else source)
    if Tokenizer is not None and (
        (source.is_dir() and (source / "tokenizer.json").exists()) or source.is_file()
    ):
        return nexusTokenizer.load(source)
    raise FileNotFoundError(f"tokenizer not found: {source}")


def save_tokenizer(
    tokenizer: nexusTokenizer | SimpleTokenizer,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    if isinstance(tokenizer, SimpleTokenizer):
        output = Path(path)
        if output.suffix == "" or output.is_dir():
            output.mkdir(parents=True, exist_ok=True)
            tokenizer_path = output / "tokenizer.json"
            metadata_path = output / "metadata.json"
        else:
            tokenizer_path = output
            metadata_path = output.with_suffix(output.suffix + ".metadata.json")
        tokenizer.save(tokenizer_path)
        metadata_path.write_text(
            json.dumps(
                {
                    "backend": "simple",
                    "config": asdict(tokenizer.config),
                    "metadata": dict(metadata or {}),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return tokenizer_path
    return tokenizer.save(path, metadata=metadata)


class TokenizerTrainer:
    r"""A reusable trainer object for applications that train multiple tokenizers."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()

    def train(
        self,
        texts: Iterable[str] | str | Path,
        save_path: str | Path | None = None,
        *,
        length: int | None = None,
    ) -> nexusTokenizer | SimpleTokenizer:
        return train_tokenizer(texts, self.config, save_path, length=length)


__all__ = [
    "SimpleTokenizer",
    "TokenizerConfig",
    "TokenizerTrainer",
    "build_tokenizer",
    "load_tokenizer",
    "nexusTokenizer",
    "save_tokenizer",
    "train_tokenizer",
]
