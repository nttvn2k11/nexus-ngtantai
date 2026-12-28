"""Simple pure-Python tokenizer and tokenizer configuration."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TokenizerConfig:
    """Configuration for a BPE/WordPiece tokenizer."""

    vocab_size: int = 32_768
    min_frequency: int = 2
    special_tokens: tuple[str, ...] = ("[PAD]", "[UNK]", "[BOS]", "[EOS]")
    model_type: str = "BPE"
    lowercase: bool = False
    byte_fallback: bool = False
    continuing_subword_prefix: str = "▁"
    end_of_word_suffix: str = ""
    unk_token: str = "[UNK]"
    pad_token: str = "[PAD]"
    bos_token: str = "[BOS]"
    eos_token: str = "[EOS]"
    pretokenizer: str = "whitespace"

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.min_frequency < 0:
            raise ValueError("min_frequency must be non-negative")
        if self.model_type.lower() not in {"bpe", "wordpiece", "unigram", "wordlevel"}:
            raise ValueError(f"unsupported tokenizer model_type: {self.model_type}")
        if self.byte_fallback and self.model_type.lower() != "bpe":
            raise ValueError(f"byte_fallback is not supported by the {self.model_type} model type")
        if self.byte_fallback and self.pretokenizer != "byte":
            raise ValueError(
                "byte_fallback requires pretokenizer='byte'; the "
                f"{self.pretokenizer!r} pre-tokenizer cannot round trip it"
            )
        if self.pretokenizer == "byte" and self.model_type.lower() == "wordpiece":
            raise ValueError(
                "the byte pre-tokenizer cannot be combined with the wordpiece model "
                "type; use pretokenizer='whitespace' or model_type='bpe'"
            )
        special_tokens = tuple(self.special_tokens)
        required = {self.unk_token, self.pad_token, self.bos_token, self.eos_token}
        if not required.issubset(special_tokens):
            raise ValueError(
                "special_tokens must include unk_token, pad_token, bos_token, and eos_token"
            )
        object.__setattr__(self, "special_tokens", special_tokens)


class SimpleTokenizer:
    """Small deterministic replacement used when the tokenizers package is unavailable."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: list[str] = []
        for token in self.config.special_tokens:
            self._add_token(token)
        self._unk_id = self._token_to_id[self.config.unk_token]

    def _add_token(self, token: str) -> int:
        if token not in self._token_to_id:
            self._token_to_id[token] = len(self._id_to_token)
            self._id_to_token.append(token)
        return self._token_to_id[token]

    def train_from_iterator(self, texts: Iterable[str], length: int | None = None) -> None:
        del length
        counts: dict[str, int] = {}
        for text in texts:
            for token in str(text).split():
                counts[token] = counts.get(token, 0) + 1
        ordered = sorted(counts, key=lambda token: (-counts[token], token))
        for token in ordered:
            if len(self._id_to_token) >= self.config.vocab_size:
                break
            if counts[token] >= self.config.min_frequency:
                self._add_token(token)
        while len(self._id_to_token) < min(self.config.vocab_size, 256):
            character = chr(0x100 + len(self._id_to_token))
            self._add_token(character)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self._token_to_id.get(token, self._unk_id) for token in str(text).split()]
        if add_special_tokens:
            ids = [
                self._token_to_id[self.config.bos_token],
                *ids,
                self._token_to_id[self.config.eos_token],
            ]
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        add_special_tokens: bool = True,
    ) -> list[list[int]]:
        return [self.encode(text, add_special_tokens=add_special_tokens) for text in texts]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        special = set(self.config.special_tokens)
        tokens = []
        for value in ids:
            token = (
                self._id_to_token[int(value)]
                if 0 <= int(value) < len(self._id_to_token)
                else self.config.unk_token
            )
            if skip_special_tokens and token in special:
                continue
            tokens.append(token)
        return " ".join(tokens)

    def tokenize(self, text: str) -> list[str]:
        return [
            self._id_to_token[self._token_to_id.get(token, self._unk_id)]
            for token in str(text).split()
        ]

    def token_to_id(self, token: str) -> int | None:
        return self._token_to_id.get(token)

    def id_to_token(self, token_id: int) -> str | None:
        if 0 <= int(token_id) < len(self._id_to_token):
            return self._id_to_token[int(token_id)]
        return None

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        del with_added_tokens
        return len(self._id_to_token)

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_token)

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": "simple",
            "config": asdict(self.config),
            "token_to_id": self._token_to_id,
        }
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SimpleTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        config = TokenizerConfig(**dict(payload.get("config", {})))
        instance = cls(config)
        instance._token_to_id = {
            str(key): int(value) for key, value in payload.get("token_to_id", {}).items()
        }
        instance._id_to_token = [""] * len(instance._token_to_id)
        seen: set[int] = set()
        for token, token_id in instance._token_to_id.items():
            if token_id in seen:
                raise ValueError(
                    f"token ids must be unique; id {token_id} is claimed by both "
                    f"{instance._id_to_token[token_id]!r} and {token!r}"
                )
            seen.add(token_id)
            if not 0 <= token_id < len(instance._id_to_token):
                raise ValueError(
                    f"token {token!r} has id {token_id} outside the contiguous range "
                    f"0..{len(instance._id_to_token) - 1}; token ids must be a dense "
                    "permutation of the vocabulary"
                )
            instance._id_to_token[token_id] = token
        if len(seen) != len(instance._id_to_token):
            raise ValueError(
                "token ids must be a dense permutation of the vocabulary; "
                f"{len(instance._id_to_token) - len(seen)} id(s) have no token"
            )
        instance._unk_id = instance._token_to_id[instance.config.unk_token]
        return instance
