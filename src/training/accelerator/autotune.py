r"""Autotune microbatch and report speed for training.accelerator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from model.config import TrainingConfig
from training.accelerator.hardware import detect_hardware
from training.accelerator.presets import SpeedPreset, apply_speed_preset
from training.accelerator.runtime import configure_backends
from training.accelerator.tuning import (
    _is_out_of_memory,
    _measure_window,
    _release_memory,
    _resize_batch,
    _restore_auxiliary,
    _restore_state,
    _snapshot_auxiliary,
    _snapshot_state,
    _to_device,
)


def _default_candidates(max_batch: int = 64) -> tuple[int, ...]:
    sizes: list[int] = []
    size = 1
    while size <= max_batch:
        sizes.append(size)
        size *= 2
    return tuple(sizes)


def candidate_batches(effective_batch: int, max_batch: int = 64) -> tuple[int, ...]:
    r"""
    Microbatches that preserve the effective batch when multiplied by accumulation.

    Only divisors of ``effective_batch`` split evenly into an integer accumulation, so ``max``
    can change how the work is divided without changing the token budget of a step.
    """

    if isinstance(effective_batch, bool) or not isinstance(effective_batch, int):
        raise TypeError("effective_batch must be an integer")
    if effective_batch <= 0:
        raise ValueError("effective_batch must be positive")
    limit = min(int(max_batch), effective_batch)
    return tuple(size for size in range(1, limit + 1) if effective_batch % size == 0)


def autotune_micro_batch(
    trainer: Any,
    batch: Mapping[str, Any],
    *,
    candidates: Sequence[int] | None = None,
    max_batch: int = 64,
    repeats: int = 2,
    warmup: int = 1,
    device: torch.device | str | None = None,
) -> BatchTuneResult:
    r"""
    Choose the microbatch size for the highest throughput, not just for fitting in memory.

    Two different answers: the batch that fits VRAM best is not necessarily the fastest batch (a
    larger batch can push kernels past an efficiency threshold, or slow the step down due to
    cache misses), and with gradient accumulation a smaller batch is often faster on the same
    token budget. This function measures real tokens/second for a few sizes and returns the
    fastest one.

    The probe only runs forward and backward -- no optimizer step, so weights do not change; the
    Trainer's counters are snapshotted and returned unchanged after each trial. Call it before
    ``train()`` : it needs a real sample batch (``input_ids`` plus any accompanying fields) from
    the same dataset the run will use.
    """

    selected_device = (
        torch.device(device)
        if device is not None
        else torch.device(getattr(trainer, "device", "cpu"))
    )
    template = _to_device(batch, selected_device)
    sizes = tuple(candidates) if candidates is not None else _default_candidates(max_batch)
    state = _snapshot_state(trainer.state)
    auxiliary = _snapshot_auxiliary(trainer, selected_device)
    window = type(trainer)._train_window
    tried: dict[int, float] = {}
    best_size = 0
    best_rate = 0.0
    reason = "no candidate fit"
    try:
        for size in sizes:
            resized = _resize_batch(template, int(size))
            try:
                seconds = _measure_window(
                    window,
                    trainer,
                    resized,
                    selected_device,
                    repeats,
                    warmup,
                )
            except Exception as error:
                tried[int(size)] = 0.0
                reason = (
                    f"out of memory at batch_size={size}"
                    if _is_out_of_memory(error)
                    else f"{type(error).__name__} at batch_size={size}"
                )
                trainer.optimizer.zero_grad(set_to_none=True)
                _restore_state(trainer.state, state)
                _restore_auxiliary(trainer, auxiliary)
                _release_memory(selected_device)
                break
            tokens = int(size) * int(resized["input_ids"].shape[-1])
            rate = tokens / max(seconds, 1e-9)
            tried[int(size)] = round(rate, 2)
            if rate > best_rate:
                best_size, best_rate = int(size), rate
                reason = "ok"
            trainer.optimizer.zero_grad(set_to_none=True)
            _restore_state(trainer.state, state)
            _restore_auxiliary(trainer, auxiliary)
    finally:
        trainer.optimizer.zero_grad(set_to_none=True)
        _restore_state(trainer.state, state)
        _restore_auxiliary(trainer, auxiliary)
    return BatchTuneResult(
        batch_size=best_size,
        tokens_per_second=round(best_rate, 2),
        tried=tried,
        reason=reason,
    )


def report_speed_settings(
    config: TrainingConfig,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    r"""Snapshot what a run is currently using, so two runs can be compared."""

    profile = detect_hardware(device)
    return {
        "hardware": profile.summary(),
        "mixed_precision": config.mixed_precision,
        "compile_model": config.compile_model,
        "compile_mode": config.compile_mode,
        "compile_dynamic": config.compile_dynamic,
        "activation_checkpointing": config.activation_checkpointing,
        "batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "autotune_batch": config.autotune_batch,
        "sequence_length": config.sequence_length,
        "num_workers": config.num_workers,
        "prefetch_factor": config.prefetch_factor,
        "prefetch_batches": config.prefetch_batches,
        "recommended_preset": SpeedPreset.detect(profile).name,
    }


accelerate_config = apply_speed_preset


set_torch_backends_for_speed = configure_backends


@dataclass(frozen=True)
class BatchTuneResult:
    r"""Result of one probe: the fastest size, and every size that was tried."""

    batch_size: int
    tokens_per_second: float
    tried: dict[int, float]
    reason: str
