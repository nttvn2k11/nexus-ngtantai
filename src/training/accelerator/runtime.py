r"""Configure the CUDA/allocator backend and the unified optimizer at run time."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from training.accelerator.hardware import HardwareProfile, detect_hardware
from training.accelerator.presets import SpeedPreset

_INTEROP_CONFIGURED = False
_FUSED_PROBED: dict[str, bool] = {}


_ALLOCATOR_SETTING = "expandable_segments:True"


def configure_cuda_allocator() -> str | None:
    r"""
    Set the CUDA allocator configuration before the first allocation.

    Returns the value currently in effect, or ``None`` when the machine has no CUDA.
    """

    if not torch.cuda.is_available():
        return None
    return os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", _ALLOCATOR_SETTING)


def configure_backends(
    profile: HardwareProfile | None = None,
    preset: SpeedPreset | None = None,
) -> dict[str, Any]:
    r"""
    Enable the fastest backends this machine actually has.

    Every flag is set through ``getattr`` and inside a ``try`` : a PyTorch build missing
    ``enable_flash_sdp`` must fall back to the default kernel instead of breaking the run.
    Returns what was set, so ``report()`` can say why the run is fast or slow.
    """

    detected = profile or detect_hardware()
    selected = preset or SpeedPreset.detect(detected)
    applied: dict[str, Any] = {}
    global _INTEROP_CONFIGURED

    if detected.cuda and torch.cuda.is_available():
        if detected.tf32 and selected.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            applied["tf32"] = True
        torch.backends.cudnn.benchmark = selected.cudnn_benchmark
        applied["cudnn_benchmark"] = selected.cudnn_benchmark
        toggles = {
            "enable_flash_sdp": selected.flash_sdp,
            "enable_mem_efficient_sdp": selected.mem_efficient_sdp,
            "enable_math_sdp": True,
        }
        for name, value in toggles.items():
            enable = getattr(torch.backends.cuda, name, None)
            if not callable(enable):
                continue
            try:
                enable(value)
            except (RuntimeError, AttributeError):  # pragma: no cover
                continue
            applied[name] = value
        applied["allocator"] = configure_cuda_allocator() or "not set"
    else:
        mkldnn = getattr(torch.backends, "mkldnn", None)
        if mkldnn is not None:
            mkldnn.enabled = True
            applied["mkldnn"] = True
        try:
            torch.set_flush_denormal(True)
            applied["flush_denormal"] = True
        except (RuntimeError, AttributeError):  # pragma: no cover
            pass

    try:
        torch.set_float32_matmul_precision(selected.matmul_precision)
        applied["matmul_precision"] = selected.matmul_precision
    except (RuntimeError, ValueError):  # pragma: no cover
        pass

    threads = selected.num_threads
    if threads is None and detected.device_type == "cpu":
        threads = max(1, detected.physical_cores)
    if threads is not None:
        torch.set_num_threads(max(1, int(threads)))
        applied["num_threads"] = max(1, int(threads))
    if selected.interop_threads is not None and not _INTEROP_CONFIGURED:
        try:
            torch.set_num_interop_threads(max(1, int(selected.interop_threads)))
        except RuntimeError:  # pragma: no cover
            pass
        else:
            _INTEROP_CONFIGURED = True
            applied["interop_threads"] = max(1, int(selected.interop_threads))
    return applied


def _fused_adamw_supported(device: torch.device) -> bool:
    r"""
    Test fused AdamW on a 4-element parameter and report the result.

    This is the only trustworthy probe: ``fused`` depends on the CUDA build, device
    architecture, and whether all parameters are on the GPU, and the cost of a wrong guess is an
    optimizer step throwing an error mid-run.
    """

    key = f"{device.type}:{device.index}"
    if key in _FUSED_PROBED:
        return _FUSED_PROBED[key]
    supported = False
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            probe_device = torch.device(device.type, device.index or 0)
            parameter = nn.Parameter(torch.zeros(4, device=probe_device))
            optimizer = torch.optim.AdamW([parameter], lr=1e-3, fused=True)
            parameter.grad = torch.zeros(4, device=probe_device)
            optimizer.step()
            supported = True
        # pragma: no cover
        except (RuntimeError, TypeError, ValueError):  # pragma: no cover
            supported = False
    _FUSED_PROBED[key] = supported
    return supported


def fused_adamw_available(device: torch.device | str) -> bool:
    r"""
    Public wrapper of the ``fused`` probe, for places building the optimizer.

    ``AdamW(fused=True)`` is only correct when the torch build has the kernel and all parameters
    are on the accelerator; a wrong guess costs an optimizer step throwing an error mid-run, so
    the answer always comes from a real test step.
    """

    return _fused_adamw_supported(torch.device(device))


def enable_fast_optimizer(
    optimizer: torch.optim.Optimizer,
    device: torch.device | str | None = None,
    *,
    fused: bool = True,
) -> str:
    r"""
    Enable the fused update path for the existing optimizer without rebuilding it.

    ``foreach`` /``fused`` are read back from ``param_groups`` each step, so setting the flag in
    place is enough. Rebuilding the optimizer would lose the parameter groups that the caller
    split on its own (separate weight decay, separate learning rate) and make the scheduler
    still holding pointers to the old ``param_groups`` point somewhere where nothing steps
    anymore.

    Returns ``"fused"``, ``"foreach"`` or ``"plain"``.
    """

    groups = getattr(optimizer, "param_groups", None)
    if not groups:
        return "plain"
    selected = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_fused = bool(fused) and selected.type == "cuda" and _fused_adamw_supported(selected)
    if use_fused:
        supported_dtypes = {torch.float32, torch.float16, torch.bfloat16}
        for group in groups:
            for param in group.get("params", ()):
                if not isinstance(param, torch.Tensor):
                    continue
                if param.device.type != "cuda" or param.dtype not in supported_dtypes:
                    use_fused = False
                    break
            if not use_fused:
                break
    for group in groups:
        if use_fused:
            group["foreach"] = False
            group["fused"] = True
            for param in group.get("params", ()):
                state = optimizer.state.get(param)
                if isinstance(state, dict):
                    step = state.get("step")
                    if isinstance(step, torch.Tensor) and step.device != param.device:
                        state["step"] = step.to(device=param.device, dtype=torch.float32)
        else:
            if "fused" in group:
                group["fused"] = False
            group["foreach"] = True
    return "fused" if use_fused else "foreach"


@dataclass(frozen=True)
class StepSample:
    r"""An accumulation window that has been completed, from the first forward to the optimizer
    step."""

    tokens: int
    seconds: float
    applied: bool

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / max(self.seconds, 1e-9)
