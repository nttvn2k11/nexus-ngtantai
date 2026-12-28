r"""
A thin entry point for maximum-speed runs: set a preset and hand everything to Trainer.

This module is deliberately thin. Every mechanism -- packed cache, prefetch,
compile, microbatch autotune -- lives in ``training.cache``, ``training.prefetch``,
``training.accelerator`` and ``training.trainer.trainer``; here there is only one
wrapper so users don't need to know which preset is "fastest" or where the
report reads from.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from model.config import TrainingConfig, load_config, nexusConfig
from training.trainer.trainer import TrainingResult, train_from_config


def _with_speed_preset(
    config: nexusConfig | TrainingConfig | Mapping[str, Any] | str | Path,
    preset: str,
) -> nexusConfig | TrainingConfig | Mapping[str, Any]:
    r"""A copy of ``config`` with ``speed_preset`` set."""

    if isinstance(config, (str, Path)):
        config = load_config(config)
    if isinstance(config, nexusConfig):
        return replace(config, training=replace(config.training, speed_preset=preset))
    if isinstance(config, TrainingConfig):
        return replace(config, speed_preset=preset)
    if isinstance(config, Mapping):
        payload = dict(config)
        training = dict(payload.get("training") or {})
        training["speed_preset"] = preset
        payload["training"] = training
        return payload
    raise TypeError(f"unsupported config type: {type(config)!r}")


def maximize_training_speed(
    dataset: Any,
    config: nexusConfig | TrainingConfig | Mapping[str, Any] | str | Path,
    *,
    tokenizer: Any | None = None,
    resume: bool = False,
    preset: str = "max",
    **trainer_kwargs: Any,
) -> TrainingResult:
    r"""
    Run one training pass under a speed preset (default ``max``).

    ``preset`` is set on the config and then ``train_from_config`` applies it
    before building the Trainer -- the right order for fields such as
    ``compile_model`` and the loader workers. Re-running on the same
    dataset/config yields the same batch split.

    """

    tuned = _with_speed_preset(config, preset)
    return train_from_config(
        tuned,
        dataset=dataset,
        tokenizer=tokenizer,
        resume=resume,
        **trainer_kwargs,
    )


def turbo_report(result: TrainingResult) -> dict[str, Any]:
    r"""Flatten ``result.speed`` into a printable or JSON-writable dict."""

    speed = result.speed or {}
    throughput = speed.get("throughput") or {}
    return {
        "preset": speed.get("preset"),
        "compile": speed.get("compile"),
        "autotune": speed.get("autotune"),
        "steps": result.global_step,
        "tokens_seen": result.tokens_seen,
        "elapsed_seconds": result.elapsed_seconds,
        "tokens_per_second": throughput.get("tokens_per_second"),
        "step_seconds_p50": throughput.get("step_seconds_p50"),
        "step_seconds_p95": throughput.get("step_seconds_p95"),
        "device_peak_memory_bytes": throughput.get("device_peak_memory_bytes"),
        "metered_steps": throughput.get("steps"),
        "hardware": speed.get("hardware"),
        "notes": speed.get("notes"),
    }


__all__ = ["maximize_training_speed", "turbo_report"]
