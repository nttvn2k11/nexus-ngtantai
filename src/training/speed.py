"""Thin compatibility shim for ``training.accelerator``.

This module once held a second, independent copy of ``SpeedPreset``. The two
copies diverged at exactly the most dangerous place: the one here set ``batch_size``
and ``sequence_length`` inside a "speed preset", i.e. it changed the run's token
budget rather than just how the run is computed. There is now one source of truth --
``training.accelerator`` -- and everything here is just a compatibility alias for it.

Usage:

```python
from training.trainer.trainer import Trainer
from training.speed import SpeedPreset, accelerate_trainer

trainer = Trainer(model, config)
path = accelerate_trainer(trainer, preset=SpeedPreset.detect())
print(path.report())
```
"""

from __future__ import annotations

from functools import wraps
from typing import Any

import torch

from training.accelerator import (
    SpeedPreset,
    accelerate,
    configure_backends,
    detect_hardware,
    resolve_preset,
    speed_preset_enabled,
)

__all__ = [
    "SpeedPreset",
    "accelerate_trainer",
    "apply_hardware_optimized_settings",
    "instrument_train_step",
    "speed_preset_from_config",
    "TimingProfiler",
    "wrap_torch_compile",
]


def accelerate_trainer(
    trainer: Any,
    *,
    preset: SpeedPreset | None = None,
    profile: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Enable the fast path on an already-built ``Trainer`` and return a ``FastPath``.

    The function takes the ``trainer`` itself, not its class: most of the speedup
    lies in flags on ``param_groups`` and hooks attached to the *instance*, so
    building a different Trainer loses both. ``**kwargs`` is passed straight through
    to :func:`training.accelerator.accelerate`.
    """

    return accelerate(trainer, preset=preset, profile=profile, **kwargs)


def speed_preset_from_config(
    training_config: Any,
    model_config: Any | None = None,
    *,
    profile: Any | None = None,
) -> SpeedPreset:
    """The preset the training config requests, or the hardware-matching preset.

    ``speed_preset="auto"`` (and any run not enabling a preset) returns the preset of
    the machine currently running; a specific name is honored so a run can be
    reproduced on a different machine type. ``model_config`` is kept in the signature
    for legacy call sites.
    """

    del model_config
    detected = profile or detect_hardware()
    name = getattr(training_config, "speed_preset", "off")
    if speed_preset_enabled(name):
        return resolve_preset(name, detected)
    return SpeedPreset.detect(detected)


def apply_hardware_optimized_settings(
    model: torch.nn.Module,
    config: Any | None = None,
    preset: SpeedPreset | None = None,
    *,
    profile: Any | None = None,
) -> torch.nn.Module:
    """Set the fastest operator backends and enable merged attention kernel.

    The attention flag is only enabled when SDPA actually has a merged kernel: when
    it does not, ``use_flash_attention`` does not turn off the fallback, it merely
    switches to a slower kernel, so "enabling flash" on a machine without flash is
    just a slowdown labeled as faster. ``config`` is kept in the signature for
    legacy call sites.
    """

    del config
    settings = configure_backends(profile, preset)
    selected = preset or SpeedPreset.detect(profile)
    attention = getattr(getattr(model, "config", None), "attention", None)
    if attention is not None and selected.flash_sdp and settings.get("enable_flash_sdp"):
        attention.use_flash_attention = True
    return model


def _distributed_wrapper_name(model: torch.nn.Module) -> str | None:
    names = {klass.__name__ for klass in type(model).__mro__}
    for candidate in ("FullyShardedDataParallel", "DistributedDataParallel"):
        if candidate in names:
            return candidate
    return None


def wrap_torch_compile(
    model: torch.nn.Module,
    device: torch.device | str | None = None,
    **compile_kwargs: Any,
) -> torch.nn.Module:
    """Compile module inside distributed wrapper, or refuse if not possible.

    Order matters and cannot be inverted: ``torch.compile`` must wrap the *original*
    module, then DDP/FSDP wraps the result. Compiling a module already inside
    DDP/FSDP places the gradient reduce outside the compiled graph, and there is no
    way to rebuild a sharded FSDP from the outside without the exact parameters it
    was built with. So that case is refused with instructions rather than returning
    a model that looks compiled.

    ``device`` is kept in the signature for legacy call sites; ``torch.compile`` does
    not need to know the device.
    """

    del device
    wrapper = _distributed_wrapper_name(model)
    if wrapper is not None:
        raise RuntimeError(
            f"cannot torch.compile a module already wrapped in {wrapper}; compile the "
            "inner module first and wrap the compiled module, or let Trainer do it via "
            "training.compile_model"
        )
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:  # pragma: no cover
        raise RuntimeError("this torch build has no torch.compile")
    return compile_fn(model, **compile_kwargs)  # type: ignore[return-value]


class TimingProfiler:
    """Records per-step time using CUDA events, without device synchronization.

    Each sample is a pair of recorded events; time is only read at ``report()``,
    so measurement does not interleave a ``synchronize`` between two steps.
    """

    def __init__(self) -> None:
        self._events: list[tuple[Any, Any, str]] = []

    def record(self, start_event: Any, end_event: Any, step_name: str = "step") -> None:
        self._events.append((start_event, end_event, step_name))

    def report(self) -> dict[str, Any]:
        if not self._events:
            return {"count": 0}
        elapsed = [start.elapsed_time(end) * 1000.0 for start, end, _ in self._events]
        ordered = sorted(elapsed)
        return {
            "count": len(elapsed),
            "mean_us": sum(elapsed) / len(elapsed),
            "p99_us": ordered[int(len(ordered) * 0.99)],
            "max_us": max(elapsed),
        }


def instrument_train_step(func: Any) -> Any:
    """Wrap ``train_step`` to time into the instance's ``profiler``.

    On machines without CUDA, the decorator calls the original function directly: a
    pair of events measures nothing, and constructing them just adds per-step
    overhead.
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        profiler = getattr(self, "profiler", None)
        if profiler is None or not torch.cuda.is_available():
            return func(self, *args, **kwargs)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            return func(self, *args, **kwargs)
        finally:
            end.record()
            profiler.record(start, end, step_name="train_step")

    return wrapper
