r"""Packaged string dataset for FastTune."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import torch
from torch.utils.data import Dataset


class PackedSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Document-aware sequence packer for pretraining and ChatML SFT.

    Always emits per-document ``segment_ids`` and reset ``position_ids`` so
    attention and RoPE never bleed across concatenated conversations, and masks
    cross-boundary causal shift labels.

    Modes:
    - ``"stream"`` (default, backward-compatible): concatenates token streams
      into exact ``seq_len`` blocks with per-document ``segment_ids`` and
      per-segment reset ``position_ids``.
    - ``"document"`` (recommended for SFT/chat): greedily packs whole samples
      without splitting conversations across block boundaries (samples longer
      than ``seq_len`` are truncated cleanly), padding trailing slots with
      ``attention_mask=0`` and ``labels=-100``.
    """

    def __init__(
        self,
        samples: Iterable[Sequence[int] | Mapping[str, Sequence[int]]],
        *,
        seq_len: int,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        pack_mode: str = "stream",
    ) -> None:
        if seq_len <= 1:
            raise ValueError(f"seq_len must be > 1, got {seq_len}")
        if pack_mode not in {"stream", "document"}:
            raise ValueError(f"pack_mode must be 'stream' or 'document', got {pack_mode!r}")
        self.seq_len = seq_len
        self.pack_mode = pack_mode
        pad_id = (
            int(pad_token_id)
            if pad_token_id is not None
            else (int(eos_token_id) if eos_token_id is not None else 0)
        )

        normalized: list[tuple[list[int], list[int]]] = []
        for sample in samples:
            if isinstance(sample, Mapping):
                ids = [int(t) for t in sample["input_ids"]]
                raw_labels = sample.get("labels")
                labels = [int(t) for t in raw_labels] if raw_labels is not None else list(ids)
            else:
                ids = [int(t) for t in sample]
                labels = list(ids)
            if not ids:
                continue
            if len(labels) != len(ids):
                raise ValueError(
                    f"labels length ({len(labels)}) must match input_ids length ({len(ids)})"
                )
            if eos_token_id is not None and ids[-1] != eos_token_id:
                eos_label = int(eos_token_id) if labels[-1] != -100 else -100
                ids.append(int(eos_token_id))
                labels.append(eos_label)
            normalized.append((ids, labels))

        self.blocks_ids: list[torch.Tensor] = []
        self.blocks_labels: list[torch.Tensor] = []
        self.blocks_segments: list[torch.Tensor] = []
        self.blocks_positions: list[torch.Tensor] = []
        self.blocks_masks: list[torch.Tensor] = []

        if pack_mode == "stream":
            self._build_stream_blocks(normalized, seq_len)
        else:
            self._build_document_blocks(normalized, seq_len, pad_id)

    def _build_stream_blocks(
        self,
        normalized: list[tuple[list[int], list[int]]],
        seq_len: int,
    ) -> None:
        flat_ids: list[int] = []
        flat_labels: list[int] = []
        flat_docs: list[int] = []

        for doc_idx, (ids, labels) in enumerate(normalized):
            flat_ids.extend(ids)
            flat_labels.extend(labels)
            flat_docs.extend([doc_idx] * len(ids))

        n_blocks = len(flat_ids) // seq_len
        for idx in range(n_blocks):
            start = idx * seq_len
            end = start + seq_len
            b_ids = flat_ids[start:end]
            b_labs = list(flat_labels[start:end])
            raw_docs = flat_docs[start:end]

            b_segs: list[int] = [0] * seq_len
            b_pos: list[int] = [0] * seq_len
            seg = 0
            pos = 0
            for i in range(seq_len):
                if i > 0 and raw_docs[i] != raw_docs[i - 1]:
                    seg += 1
                    pos = 0
                    b_labs[i] = -100
                b_segs[i] = seg
                b_pos[i] = pos
                pos += 1

            if not self._has_supervised_shift(b_labs, b_segs):
                continue
            self.blocks_ids.append(torch.tensor(b_ids, dtype=torch.long))
            self.blocks_labels.append(torch.tensor(b_labs, dtype=torch.long))
            self.blocks_segments.append(torch.tensor(b_segs, dtype=torch.long))
            self.blocks_positions.append(torch.tensor(b_pos, dtype=torch.long))
            self.blocks_masks.append(torch.ones(seq_len, dtype=torch.long))

    def _build_document_blocks(
        self,
        normalized: list[tuple[list[int], list[int]]],
        seq_len: int,
        pad_id: int,
    ) -> None:
        docs: list[tuple[list[int], list[int]]] = []
        for ids, labels in normalized:
            if len(ids) > seq_len:
                ids = ids[:seq_len]
                labels = labels[:seq_len]
            if len(ids) < 2:
                continue
            if not any(lab != -100 for lab in labels[1:]):
                continue
            docs.append((ids, labels))

        order = sorted(range(len(docs)), key=lambda i: len(docs[i][0]), reverse=True)
        bins: list[list[int]] = []
        rem: list[int] = []
        for idx in order:
            dlen = len(docs[idx][0])
            placed = False
            for b_i, space in enumerate(rem):
                if space >= dlen:
                    bins[b_i].append(idx)
                    rem[b_i] -= dlen
                    placed = True
                    break
            if not placed:
                bins.append([idx])
                rem.append(seq_len - dlen)

        for doc_indices in bins:
            b_ids: list[int] = []
            b_labs: list[int] = []
            b_segs: list[int] = []
            b_pos: list[int] = []
            b_mask: list[int] = []

            for seg_id, doc_idx in enumerate(doc_indices):
                ids, labels = docs[doc_idx]
                doc_labs = list(labels)
                doc_labs[0] = -100
                b_ids.extend(ids)
                b_labs.extend(doc_labs)
                b_segs.extend([seg_id] * len(ids))
                b_pos.extend(range(len(ids)))
                b_mask.extend([1] * len(ids))

            pad_len = seq_len - len(b_ids)
            if pad_len > 0:
                pad_seg = len(doc_indices)
                b_ids.extend([pad_id] * pad_len)
                b_labs.extend([-100] * pad_len)
                b_segs.extend([pad_seg] * pad_len)
                b_pos.extend([0] * pad_len)
                b_mask.extend([0] * pad_len)

            if not self._has_supervised_shift(b_labs, b_segs):
                continue
            self.blocks_ids.append(torch.tensor(b_ids, dtype=torch.long))
            self.blocks_labels.append(torch.tensor(b_labs, dtype=torch.long))
            self.blocks_segments.append(torch.tensor(b_segs, dtype=torch.long))
            self.blocks_positions.append(torch.tensor(b_pos, dtype=torch.long))
            self.blocks_masks.append(torch.tensor(b_mask, dtype=torch.long))

    @staticmethod
    def _has_supervised_shift(labels: list[int], segments: list[int]) -> bool:
        for i in range(1, len(labels)):
            if labels[i] != -100 and segments[i] == segments[i - 1]:
                return True
        return False

    def __len__(self) -> int:
        return len(self.blocks_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.blocks_ids[index],
            "labels": self.blocks_labels[index],
            "segment_ids": self.blocks_segments[index],
            "position_ids": self.blocks_positions[index],
            "attention_mask": self.blocks_masks[index],
        }
