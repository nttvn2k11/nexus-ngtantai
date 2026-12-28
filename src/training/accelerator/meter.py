r"""Measure throughput, stability, and a fast path for the training loop."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any

import torch

from training.accelerator.hardware import HardwareProfile
from training.accelerator.presets import SpeedPreset
from training.accelerator.runtime import StepSample
from training.accelerator.tuning import _is_out_of_memory, _release_memory


class ThroughputMeter:
    r"""
    Measure tokens/second per step without any device synchronization.

    This is the difference from ``time.time()`` around a step: every number here comes from the
    host (window token counters, ``perf_counter`` ), so the measurement cost is two clock calls
    per step instead of one ``tensor.item()`` per microbatch -- that synchronization on the GPU
    is enough to slow down exactly what is being measured.
    """

    def __init__(self, window: int = 50, ema_decay: float = 0.1) -> None:
        self.window = max(1, int(window))
        self.ema_decay = min(max(float(ema_decay), 0.0), 1.0)
        self._samples: deque[StepSample] = deque(maxlen=self.window)
        self._pending_tokens: int | None = None
        self._pending_started = 0.0
        self._ema: float | None = None
        self.total_tokens = 0
        self.total_seconds = 0.0
        self.applied_steps = 0
        self.dropped_windows = 0

    def start_window(self, tokens: int) -> None:
        if self._pending_tokens is not None:
            self.dropped_windows += 1
        self._pending_tokens = max(0, int(tokens))
        self._pending_started = time.perf_counter()

    def end_window(self, applied: bool) -> StepSample | None:
        if self._pending_tokens is None:
            return None
        tokens = self._pending_tokens
        started = self._pending_started
        self._pending_tokens = None
        seconds = max(time.perf_counter() - started, 1e-9)
        sample = StepSample(tokens=tokens, seconds=seconds, applied=bool(applied))
        self._samples.append(sample)
        self.total_tokens += tokens
        self.total_seconds += seconds
        if applied:
            self.applied_steps += 1
        instant = sample.tokens_per_second
        self._ema = (
            instant
            if self._ema is None
            else ((1.0 - self.ema_decay) * self._ema + self.ema_decay * instant)
        )
        return sample

    @property
    def tokens_per_second(self) -> float:
        if not self._samples:
            return 0.0
        tokens = sum(sample.tokens for sample in self._samples)
        seconds = sum(sample.seconds for sample in self._samples)
        return tokens / max(seconds, 1e-9)

    @property
    def recent_tokens_per_second(self) -> float:
        r"""Weighted recent average: the number reflects the next step."""

        return float(self._ema or 0.0)

    def report(self) -> dict[str, Any]:
        samples = list(self._samples)
        seconds = [sample.seconds for sample in samples]
        tokens = [sample.tokens for sample in samples if sample.tokens > 0]
        return {
            "steps": len(samples),
            "applied_steps": self.applied_steps,
            "tokens_per_second": round(self.tokens_per_second, 2),
            "tokens_per_second_recent": round(self.recent_tokens_per_second, 2),
            "tokens_per_step": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
            "step_seconds_p50": round(_percentile(seconds, 50.0), 6),
            "step_seconds_p95": round(_percentile(seconds, 95.0), 6),
            "total_tokens": self.total_tokens,
            "total_seconds": round(self.total_seconds, 3),
            "dropped_windows": self.dropped_windows,
            "device_peak_memory_bytes": _peak_memory(),
        }


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * min(max(quantile, 0.0), 100.0) / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _peak_memory() -> int | None:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return int(torch.cuda.max_memory_allocated())
    return None


@dataclass
class StabilityGuard:
    r"""
    Detect anomalous steps and lower the learning rate instead of letting the run diverge.

    Two signals are looked at: gradient norm and loss of the window. Both are compared against a
    running average of *clean* steps -- anomalous values are not written into the comparison
    baseline, otherwise one spike would raise the baseline and hide the next spike.

    The response is to reduce the learning rate geometrically (floor ``min_lr_scale`` ) and
    gradually recover after each clean step. This is an intentional departure from "skip step":
    skipping does not fix the cause, while lowering the rate does, and the cost of one slow step
    is small compared to a run that has to be started over.
    """

    spike_factor: float = 6.0
    loss_spike_factor: float = 2.5
    min_lr_scale: float = 0.25
    decay: float = 0.5
    recovery: float = 0.02
    warmup_steps: int = 10
    ema_decay: float = 0.9
    oom_retries: int = 1
    grad_reference: float | None = None
    loss_reference: float | None = None
    lr_scale: float = 1.0
    clean_steps: int = 0
    spikes: int = 0
    non_finite: int = 0
    oom_recoveries: int = 0
    last_event: str | None = None

    def note_oom_retry(self) -> None:
        self.oom_recoveries += 1
        self.last_event = "oom_recovered"

    def _ema(self, previous: float, value: float) -> float:
        return self.ema_decay * previous + (1.0 - self.ema_decay) * value

    def observe(self, loss: float, grad_norm: float, applied: bool) -> str | None:
        r"""Record a step; return the event name if that step is anomalous."""

        if not applied:
            return None
        if not math.isfinite(loss) or not math.isfinite(grad_norm):
            self.non_finite += 1
            self.last_event = "non_finite"
            return "non_finite"
        self.clean_steps += 1
        if grad_norm <= 0.0:
            return None
        if self.grad_reference is None:
            self.grad_reference = grad_norm
            self.loss_reference = loss if math.isfinite(loss) else None
            return None
        if self.clean_steps <= self.warmup_steps:
            self.grad_reference = self._ema(self.grad_reference, grad_norm)
            if self.loss_reference is not None:
                self.loss_reference = self._ema(self.loss_reference, loss)
            return None

        event: str | None = None
        if grad_norm > self.spike_factor * self.grad_reference:
            event = "grad_spike"
        elif (
            self.loss_reference is not None and loss > self.loss_spike_factor * self.loss_reference
        ):
            event = "loss_spike"
        if event is not None:
            self.spikes += 1
            self.last_event = event
            self.lr_scale = max(self.min_lr_scale, self.lr_scale * self.decay)
            return event

        self.grad_reference = self._ema(self.grad_reference, grad_norm)
        if self.loss_reference is not None:
            self.loss_reference = self._ema(self.loss_reference, loss)
        self.lr_scale = min(1.0, self.lr_scale + self.recovery * (1.0 - self.lr_scale))
        return None

    def report(self) -> dict[str, Any]:
        return {
            "clean_steps": self.clean_steps,
            "spikes": self.spikes,
            "non_finite": self.non_finite,
            "oom_recoveries": self.oom_recoveries,
            "lr_scale": round(self.lr_scale, 4),
            "grad_reference": None
            if self.grad_reference is None
            else round(self.grad_reference, 6),
            "loss_reference": None
            if self.loss_reference is None
            else round(self.loss_reference, 6),
            "last_event": self.last_event,
        }


class FastPath:
    r"""
    State of an acceleration already set up on a Trainer.

    Keeps everything needed to read results (``report()``) and to undo it (``uninstall()``),
    because hooks are attached to *instances*, not to classes: a second Trainer in the same
    process must not inherit this Trainer's clock.
    """

    def __init__(
        self,
        trainer: Any,
        profile: HardwareProfile,
        preset: SpeedPreset,
        meter: ThroughputMeter,
        guard: StabilityGuard,
        settings: dict[str, Any],
    ) -> None:
        self.trainer = trainer
        self.profile = profile
        self.preset = preset
        self.meter = meter
        self.guard = guard
        self.settings = settings
        self.notes: list[str] = []
        self._installed: list[tuple[str, Any]] = []
        self._applied_scale = 1.0

    def install(self) -> FastPath:
        r"""
        Attach the clock and guard to the loop that is currently running.

        The attach point is ``_train_window`` : both ``train()`` and ``train_step`` pass through
        it, so a hook there sees exactly one accumulation window regardless of whether the
        caller drives the loop itself or lets the Trainer drive it.
        """

        trainer = self.trainer
        window_name = "_train_window"
        if not callable(getattr(trainer, window_name, None)):
            window_name = "train_step"
        original_window = getattr(trainer, window_name)
        original_step = trainer.optimizer_step
        setattr(trainer, window_name, _window_wrapper(original_window, self))
        trainer.optimizer_step = _step_wrapper(original_step, self)
        self._installed = [(window_name, original_window), ("optimizer_step", original_step)]
        return self

    def uninstall(self) -> None:
        for name, original in self._installed:
            setattr(self.trainer, name, original)
        self._installed = []

    def _apply_lr_scale(self) -> None:
        r"""
        Set the effective learning rate to ``lr of schedule * guard.lr_scale``.

        The position matters: the hook runs *after* ``optimizer_step`` , i.e. after the
        scheduler has just written this step's original learning rate. That is why the factor is
        re-applied every step, right on top of the just-written value, rather than accumulating.
        """

        scale = self.guard.lr_scale
        if scale == 1.0 and self._applied_scale == 1.0:
            return
        managed = getattr(self.trainer, "scheduler", None) is not None
        for group in self.trainer.optimizer.param_groups:
            if managed:
                group["lr"] = group["lr"] * scale
            else:
                group["lr"] = group["lr"] * (scale / self._applied_scale)
        self._applied_scale = scale

    def report(self) -> dict[str, Any]:
        return {
            "preset": self.preset.name,
            "hardware": self.profile.summary(),
            "settings": dict(self.settings),
            "compile": getattr(self.trainer, "compile_status", self.settings.get("compile")),
            "compile_verified": getattr(self.trainer, "compile_verified", None),
            "compile_error": getattr(self.trainer, "compile_error", None),
            "autotune": getattr(self.trainer, "autotune_report", None),
            "throughput": self.meter.report(),
            "stability": self.guard.report(),
            "notes": list(self.notes),
        }

    def annotate(self) -> None:
        r"""Add the things worth saying that a number cannot say."""

        config = getattr(self.trainer, "config", None)
        if config is not None and getattr(config, "activation_checkpointing", False):
            self.notes.append(
                "activation checkpointing is on: every block is recomputed, and that is the "
                "largest speed cost left; turn it off when the model fits in memory"
            )
        if self.profile.device_type == "cpu" and not self.profile.bf16:
            self.notes.append("this CPU reports no bf16 support, so the run stays in fp32")
        compiled = getattr(self.trainer, "compile_status", self.settings.get("compile"))
        if compiled not in {"compiled", "already", "off", "deferred:autotune"}:
            self.notes.append(f"torch.compile was not used ({compiled})")
        if self.settings.get("optimizer") == "foreach":
            self.notes.append("AdamW is grouped but not fused; fused needs CUDA params")


def _window_wrapper(original: Any, path: FastPath) -> Any:
    meter = path.meter
    guard = path.guard
    trainer = path.trainer

    @wraps(original)
    def wrapper(batches: Any) -> Any:
        sequence = batches if isinstance(batches, Sequence) else [batches]
        tokens = 0
        for batch in sequence:
            if isinstance(batch, Mapping):
                ids = batch.get("input_ids")
                if isinstance(ids, torch.Tensor):
                    tokens += int(ids.numel())
        meter.start_window(tokens)
        attempts = 0
        while True:
            try:
                return original(batches)
            except Exception as error:
                if not _is_out_of_memory(error) or attempts >= guard.oom_retries:
                    raise
                attempts += 1
                trainer.optimizer.zero_grad(set_to_none=True)
                trainer.state.reset_accumulation()
                _release_memory(getattr(trainer, "device", torch.device("cpu")))
                guard.note_oom_retry()

    return wrapper


def _step_wrapper(original: Any, path: FastPath) -> Any:
    guard = path.guard
    meter = path.meter
    trainer = path.trainer

    @wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state = trainer.state
        examples = getattr(state, "running_examples", 0)
        loss = state.running_loss / examples if examples else float("nan")
        applied = bool(original(*args, **kwargs))
        meter.end_window(applied)
        guard.observe(loss, float(getattr(state, "last_grad_norm", 0.0) or 0.0), applied)
        if applied:
            path._apply_lr_scale()
        return applied

    return wrapper
