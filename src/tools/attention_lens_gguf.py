r"""
GGUF dissection + attention lens tool (no model file needed).

Pure helpers: byte-level GPT-2 BPE, ChatML prompt rendering, tensor classification, bits/weights
per GGUF
block size, attention metrics and token ranks.
Every function here works on plain numpy/torch data and does not read model files.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

ArrayLike = np.ndarray | Sequence[float] | Any


def _bytes_to_unicode() -> dict[int, str]:
    r"""Maps every byte (0..255) to a unique unicode character (GPT-2)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


class Gpt2Bpe:
    r"""Byte-level GPT-2 BPE with special-token splitting support."""

    def __init__(
        self,
        tokens: Sequence[str],
        merges: Sequence[str],
        encoder: dict[str, int] | None = None,
    ) -> None:
        self.tokens = list(tokens)
        self.encoder = {t: i for i, t in enumerate(self.tokens)}
        self.decoder = {i: t for t, i in self.encoder.items()}

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        self.bpe_ranks = {pair: rank for rank, pair in enumerate(merges)}

        self.special_tokens: dict[str, int] = dict(encoder or {})
        self._special_decoder: dict[int, str] = {
            int(token_id): token for token, token_id in self.special_tokens.items()
        }

        self._special_pattern = None
        if self.special_tokens:
            pattern = "|".join(
                re.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True)
            )
            self._special_pattern = re.compile(f"({pattern})")

    def _bpe(self, piece: str) -> list[int]:
        r"""Encodes a plain text chunk (containing no special token) into ids."""
        if piece == "":
            return []
        symbols = [self.byte_encoder[b] for b in piece.encode("utf-8")]
        while True:
            pairs = set(zip(symbols, symbols[1:], strict=False))
            best_rank = None
            best_pair = None
            for a, b in pairs:
                rank = self.bpe_ranks.get(a + " " + b)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            merged: list[str] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return [self.encoder[s] for s in symbols]

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if self._special_pattern is None:
            return self._bpe(text)
        ids: list[int] = []
        for part in self._special_pattern.split(text):
            if part == "":
                continue
            if part in self.special_tokens:
                ids.append(int(self.special_tokens[part]))
            else:
                ids.extend(self._bpe(part))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        parts: list[str] = []
        byte_buf: list[int] = []

        def flush_bytes() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_id in ids:
            token_id = int(raw_id)
            special = self._special_decoder.get(token_id)
            if special is not None:
                flush_bytes()
                parts.append(special)
                continue
            tok = self.decoder[token_id]
            for ch in tok:
                byte_buf.append(self.byte_decoder[ch])
        flush_bytes()
        return "".join(parts)


def render_prompt(reader: Any, text: str, system: str | None = None) -> str:
    r"""
    Builds a ChatML prompt: system + user + generation prompt for assistant.

    The template is taken from ``reader.fields["tokenizer.chat_template"]`` ; if it is a literal
    Jinja expression
    (``{{ '...' }}``) the literal string is extracted, the ``SYS`` placeholder is replaced with
    the system
    content, and it is joined with the user and assistant turns.

    """
    template = ""
    fields = getattr(reader, "fields", None)
    if isinstance(fields, dict) and "tokenizer.chat_template" in fields:
        field = fields["tokenizer.chat_template"]
        contents = getattr(field, "contents", None)
        template = contents() if callable(contents) else str(field)
    if not template:
        template = getattr(reader, "template", "") or ""

    sys_text = "SYS" if system is None else str(system)

    template_str = str(template)
    m = re.match(
        r"^\s*\{\{\s*(?:'((?:\\.|[^'\\])*)'|\"((?:\\.|[^\"\\])*)\")\s*\}\}\s*$",
        template_str,
        flags=re.DOTALL,
    )
    if m:
        literal = m.group(1) if m.group(1) is not None else m.group(2)
        literal = literal.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")
    elif "{%" in template_str or "{{" in template_str:
        literal = ""
    else:
        literal = template_str.strip()
        literal = literal.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")

    if "SYS" in literal:
        system_part = literal.replace("SYS", sys_text, 1)
    else:
        system_part = literal
        if system is not None:
            system_part = f"<|im_start|>system\n{sys_text}<|im_end|>\n" + system_part

    user_part = f"<|im_start|>user\n{text}<|im_end|>\n"
    assistant_part = "<|im_start|>assistant\n"
    return system_part + user_part + assistant_part


def classify(name: str) -> str:
    r"""Returns the tensor's role based on its GGUF name."""
    n = name.lower()
    if "token_embd" in n:
        return "embedding"
    if (
        n == "output.weight"
        or n.endswith(".output.weight")
        or n == "lm_head.weight"
        or n.endswith(".lm_head.weight")
    ):
        return "unembedding"
    if "attn_norm" in n or "ffn_norm" in n or n.endswith("_norm.weight"):
        return "norm"
    if "attn_q" in n:
        return "attn_q"
    if "attn_k" in n or "attn_v" in n or "attn_kv" in n:
        return "attn_kv"
    if "attn_output" in n or "attn_out" in n or "attn_o" in n:
        return "attn_o"
    if "ffn_down" in n:
        return "ffn_down"
    if "ffn_up" in n:
        return "ffn_up"
    if "ffn_gate" in n:
        return "ffn_gate"
    return "other"


_FALLBACK_QUANT_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    9: (32, 40),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    30: (1, 2),
}


def _quant_sizes() -> dict[int, tuple[int, int]]:
    try:
        from gguf import GGML_QUANT_SIZES

        return {int(k): (int(v[0]), int(v[1])) for k, v in GGML_QUANT_SIZES.items()}
    except Exception:
        return dict(_FALLBACK_QUANT_SIZES)


def _bits_per_weight(qtype: Any) -> float:
    r"""Average bits per weight for a GGUF quantization type."""
    try:
        key = int(qtype)
    except (TypeError, ValueError):
        value = getattr(qtype, "value", None)
        key = int(value) if value is not None else -1
    sizes = _quant_sizes()
    elems, nbytes = sizes.get(key, (1, 1))
    return float(nbytes) * 8.0 / float(elems)


def _block_bytes(qtype: Any) -> int:
    r"""Number of bytes of a block for a quantization type (used by block_scale_stats)."""
    try:
        key = int(qtype)
    except (TypeError, ValueError):
        value = getattr(qtype, "value", None)
        key = int(value) if value is not None else -1
    sizes = _quant_sizes()
    return int(sizes.get(key, (1, 1))[1])


def attention_metrics(raw: ArrayLike) -> dict[str, np.ndarray]:
    r"""
    Computes entropy, attention sink and expected distance from an attention matrix.

    ``raw`` has shape (B, H, T, T) and is already probabilities (summing to 1 along the last
    axis).
    Each metric is returned with shape (B, H).

    """
    p = np.asarray(raw, dtype=np.float64)
    if p.ndim != 4:
        raise ValueError(f"attention_metrics expects a 4D tensor (B, H, T, T), got {p.shape}")
    p = np.clip(p, 0.0, None)
    total = p.sum(axis=-1, keepdims=True)
    valid = total[..., 0] > 0
    p = np.where(total > 0, p / np.where(total > 0, total, 1.0), 0.0)
    valid_count = np.maximum(valid.sum(axis=-1), 1)

    logp = np.log(np.where(p > 0, p, 1.0))
    row_entropy = -(p * logp).sum(axis=-1)
    entropy = np.where(valid, row_entropy, 0.0).sum(axis=-1) / valid_count

    sink = np.where(valid, p[..., 0], 0.0).sum(axis=-1) / valid_count

    t = p.shape[-1]
    pos = np.arange(t, dtype=np.float64)
    dist = np.abs(pos[:, None] - pos[None, :])
    row_distance = (p * dist).sum(axis=-1)
    distance = np.where(valid, row_distance, 0.0).sum(axis=-1) / valid_count

    return {
        "entropy": entropy,
        "sink": sink,
        "distance": distance,
    }


def top_k(logits: ArrayLike, k: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Returns (indices, values) of the k largest logits per row."""
    x = np.asarray(logits)
    idx = np.argsort(-x, axis=-1, kind="stable")[..., :k]
    values = np.take_along_axis(x, idx, axis=-1)
    return idx, values


def top_k_probs(logits: ArrayLike, k: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Full softmax probability of the k largest logits (not renormalized)."""
    x = np.asarray(logits, dtype=np.float64)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    probs = e / e.sum(axis=-1, keepdims=True)
    idx, _ = top_k(x, k)
    picked = np.take_along_axis(probs, idx, axis=-1)
    return idx, picked


def rank_of(logits: ArrayLike, targets: ArrayLike) -> np.ndarray:
    r"""Rank (1-indexed) of the target token by descending logits, per row."""
    x = np.asarray(logits, dtype=np.float64)
    tgt = np.asarray(targets).astype(np.int64)
    ranks = []
    for row, target in zip(x, tgt, strict=True):
        target_val = row[target]
        ranks.append(int((row > target_val).sum()) + 1)
    return np.asarray(ranks, dtype=np.int64)


_BLOCK_SCALE_LAYOUTS: dict[int, tuple[int, int | None, str]] = {
    2: (0, None, "<e"),  # Q4_0: fp16 d at offset 0
    3: (0, 2, "<e"),  # Q4_1: fp16 d, m at offset 0, 2
    6: (0, None, "<e"),  # Q5_0: fp16 d at offset 0
    7: (0, 2, "<e"),  # Q5_1: fp16 d, m at offset 0, 2
    8: (0, None, "<e"),  # Q8_0: fp16 d at offset 0
    10: (80, 82, "<e"),  # Q2_K: fp16 d, dmin at offset 80, 82
    11: (108, None, "<e"),  # Q3_K: fp16 d at offset 108
    12: (0, 2, "<e"),  # Q4_K: fp16 d, dmin at offset 0, 2
    13: (0, 2, "<e"),  # Q5_K: fp16 d, dmin at offset 0, 2
    14: (208, None, "<e"),  # Q6_K: fp16 d at offset 208
    15: (0, None, "<f"),  # Q8_K: fp32 d at offset 0
}


def block_scale_stats(tensor: Any) -> dict[str, float]:
    r"""
    Reads block scale (and ``dmin`` / ``m`` when present) for supported GGML quant types.

    Supports ``Q4_0``, ``Q4_1``, ``Q5_0``, ``Q5_1``, ``Q8_0``, ``Q2_K``, ``Q3_K``,
    ``Q4_K``, ``Q5_K``, ``Q6_K``, and ``Q8_K`` using their actual block byte offsets.
    """
    qtype = tensor.tensor_type
    try:
        key = int(qtype)
    except (TypeError, ValueError):
        value = getattr(qtype, "value", None)
        key = int(value) if value is not None else -1
    layout = _BLOCK_SCALE_LAYOUTS.get(key)
    if layout is None:
        raise ValueError(f"block_scale_stats does not support quantization type {qtype!r}")
    d_offset, m_offset, fmt = layout
    field_size = 4 if fmt == "<f" else 2
    block_bytes = _block_bytes(qtype)
    data = np.asarray(tensor.data, dtype=np.uint8).reshape(-1)
    n_blocks = data.size // block_bytes if block_bytes > 0 else 0

    scales: list[float] = []
    ratios: list[float] = []
    for i in range(n_blocks):
        block = data[i * block_bytes : (i + 1) * block_bytes]
        if block.size < d_offset + field_size:
            continue
        d_bytes = block[d_offset : d_offset + field_size].tobytes()
        d = float(np.frombuffer(d_bytes, dtype=fmt, count=1)[0])
        if m_offset is not None and block.size >= m_offset + field_size:
            m_bytes = block[m_offset : m_offset + field_size].tobytes()
            dmin = float(np.frombuffer(m_bytes, dtype=fmt, count=1)[0])
            ratios.append(dmin / d if d != 0 else 0.0)
        else:
            ratios.append(0.0)
        scales.append(abs(d))

    if not scales:
        return {
            "blocks": n_blocks,
            "scale_abs_p50": 0.0,
            "min_over_scale_p50": 0.0,
            "scale_abs_min": 0.0,
            "scale_abs_max": 0.0,
        }

    s = np.asarray(scales, dtype=np.float64)
    r = np.asarray(ratios, dtype=np.float64)
    return {
        "blocks": int(len(s)),
        "scale_abs_p50": float(np.percentile(s, 50)),
        "min_over_scale_p50": float(np.percentile(r, 50)),
        "scale_abs_min": float(s.min()),
        "scale_abs_max": float(s.max()),
    }
