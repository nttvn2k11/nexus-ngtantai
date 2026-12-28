r"""Wrap ``torch.compile`` and the pre-compilation checks for a model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from training.accelerator.hardware import HardwareProfile, detect_hardware
from training.accelerator.meter import FastPath, StabilityGuard, ThroughputMeter
from training.accelerator.presets import SpeedPreset
from training.accelerator.runtime import configure_backends, enable_fast_optimizer
from training.accelerator.tuning import (
    _measure_window,
    _release_memory,
    _restore_auxiliary,
    _restore_state,
    _snapshot_auxiliary,
    _snapshot_state,
    _to_device,
)


def _wrapped_by_distributed(model: nn.Module) -> bool:
    names = {klass.__name__ for klass in type(model).__mro__}
    return bool(names & {"DistributedDataParallel", "FullyShardedDataParallel"})


def _compiled_already(model: Any) -> bool:
    r"""
    Tell whether ``torch.compile`` has wrapped the inner module or not.

    ``OptimizedModule`` keeps the original module in ``_orig_mod`` , but a DDP/FSDP wrapped
    around it does not propagate that attribute -- the question has to be asked on the inner
    module, otherwise an already-compiled run would be reported as not using compile, and a
    distributed wrapper would make ``accelerate`` wrongly conclude that nothing was compiled.
    """

    current = model
    for _ in range(8):
        if hasattr(current, "_orig_mod") or hasattr(current, "__torch_compile__"):
            return True
        inner = getattr(current, "_fsdp_wrapped_module", None)
        if inner is None:
            inner = getattr(current, "module", None)
        if not isinstance(inner, nn.Module) or inner is current:
            return False
        current = inner
    return False


def compile_for_speed(
    model: Any,
    *,
    mode: str = "default",
    dynamic: bool | None = None,
) -> tuple[Any, str]:
    r"""
    Wrap ``torch.compile`` after checking the cases where it is unusable.

    Returns ``(model, status)`` . On success, the first element is the compiled module;
    otherwise it is the original ``model`` and the status says why. This is public because the
    Trainer needs to compile *after* the batch probe, not when ``accelerate`` is called.
    """

    if _compiled_already(model):
        return model, "already"
    if _wrapped_by_distributed(model):
        return model, "skipped:distributed-wrapper"
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        return model, "skipped:unsupported"
    kwargs: dict[str, Any] = {"mode": mode}
    if dynamic is not None:
        kwargs["dynamic"] = dynamic
    try:
        compiled = compile_fn(model, **kwargs)
    except Exception:  # pragma: no cover
        return model, "skipped:compile-failed"
    return compiled, "compiled"


def preflight_compiled(
    trainer: Any,
    batch: Mapping[str, Any],
    *,
    device: torch.device | str | None = None,
) -> tuple[bool, str | None]:
    r"""
    Run a real window through the compiled model before the main loop.

    ``torch.compile`` builds the graph only on the first call; backend errors (missing Triton,
    inductor not supporting an op) therefore only show up when ``train()`` has gone a full
    window, mid-run, and possibly after a checkpoint has been written. This function runs
    exactly that window right there, restoring counters, RNG, model mode and gradients like the
    batch probe, then returns ``(True, None)`` or ``(False, reason)`` so the caller can decide
    to fall back to eager.

    Only forward/backward runs -- no optimizer step, so weights do not change.
    """

    selected_device = (
        torch.device(device)
        if device is not None
        else torch.device(getattr(trainer, "device", "cpu"))
    )
    prepared = _to_device(batch, selected_device)
    state = _snapshot_state(trainer.state)
    auxiliary = _snapshot_auxiliary(trainer, selected_device)
    window = type(trainer)._train_window
    try:
        _measure_window(window, trainer, prepared, selected_device, repeats=1, warmup=0)
    except Exception as error:  # noqa: BLE001
        return False, f"{type(error).__name__}: {error}"
    finally:
        trainer.optimizer.zero_grad(set_to_none=True)
        _restore_state(trainer.state, state)
        _restore_auxiliary(trainer, auxiliary)
        _release_memory(selected_device)
    return True, None


def _compile_model(
    trainer: Any,
    wanted: bool,
    mode: str,
    dynamic: bool | None = None,
) -> str:
    r"""Compile the model once it is on the device, or say why not."""

    if not wanted:
        return "off"
    model = getattr(trainer, "model", None)
    if model is None:
        return "skipped:no-model"
    config = getattr(trainer, "config", None)
    distributed = bool(getattr(getattr(trainer, "distributed", None), "is_distributed", False))
    if (
        getattr(config, "autotune_batch", False)
        and not distributed
        and not getattr(config, "fsdp_enable", False)
        and not _compiled_already(model)
    ):
        trainer._compile_pending = True
        return "deferred:autotune"
    prior = getattr(trainer, "compile_status", None)
    compiled, status = compile_for_speed(model, mode=mode, dynamic=dynamic)
    if status == "already" and prior in {"compiled", "deferred:autotune"}:
        return str(prior)
    if status == "compiled":
        trainer.model = compiled
    return status


def accelerate(
    trainer: Any,
    *,
    preset: SpeedPreset | None = None,
    profile: HardwareProfile | None = None,
    compile_model: bool | None = None,
    backends: bool = True,
    optimizer: bool = True,
    monitor: bool = True,
    guard: StabilityGuard | None = None,
    meter: ThroughputMeter | None = None,
) -> FastPath:
    r"""
    Set up the whole fast path on an already-built Trainer.

    It does not rebuild the model, touch data, or change batch size: it just sets the backend,
    enables the optimizer's fused update path, compiles when safe, and attaches the clock and
    guard. Call this function once, right after creating the Trainer and before ``train()`` .
    """

    detected = profile or detect_hardware(getattr(trainer, "device", None))
    selected = preset or SpeedPreset.detect(detected)
    settings: dict[str, Any] = {}
    if backends:
        settings.update(configure_backends(detected, selected))
    if optimizer:
        settings["optimizer"] = enable_fast_optimizer(
            trainer.optimizer,
            getattr(trainer, "device", None),
            fused=selected.fused_optimizer,
        )
    wanted = selected.compile_model if compile_model is None else bool(compile_model)
    settings["compile"] = _compile_model(
        trainer,
        bool(wanted),
        selected.compile_mode,
        selected.compile_dynamic,
    )
    trainer.compile_status = settings["compile"]
    trainer.autotune_report = None
    path = FastPath(
        trainer,
        detected,
        selected,
        meter if meter is not None else ThroughputMeter(),
        guard if guard is not None else StabilityGuard(),
        settings,
    )
    if monitor:
        path.install()
    path.annotate()
    return path
