"""FastTune for nexus models: config, dataset, engine, and high-speed LoRA."""

from __future__ import annotations

from training.fast_tune.config import (
    FastTuneConfig,
    FastTuneResult,
    build_fast_optimizer,
    configure_fast_backend,
)
from training.fast_tune.dataset import PackedSequenceDataset
from training.fast_tune.engine import FastTuneEngine
from training.fast_tune.lora import FastLoRALinear, inject_fast_lora, merge_and_fold_all

__all__ = [
    "FastLoRALinear",
    "FastTuneConfig",
    "FastTuneEngine",
    "FastTuneResult",
    "PackedSequenceDataset",
    "build_fast_optimizer",
    "configure_fast_backend",
    "inject_fast_lora",
    "merge_and_fold_all",
]
