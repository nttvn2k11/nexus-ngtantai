r"""Training acceleration framework for GPU and CPU."""

from __future__ import annotations

from training.accelerator.autotune import (
    BatchTuneResult,
    accelerate_config,
    autotune_micro_batch,
    candidate_batches,
    report_speed_settings,
    set_torch_backends_for_speed,
)
from training.accelerator.compilation import (
    accelerate,
    compile_for_speed,
    preflight_compiled,
)
from training.accelerator.hardware import HardwareProfile, detect_hardware
from training.accelerator.meter import FastPath, StabilityGuard, ThroughputMeter
from training.accelerator.presets import (
    PRESET_NAMES,
    SpeedPreset,
    apply_speed_preset,
    resolve_preset,
    speed_preset_enabled,
)
from training.accelerator.runtime import (
    StepSample,
    configure_backends,
    configure_cuda_allocator,
    enable_fast_optimizer,
    fused_adamw_available,
)

__all__ = [
    "BatchTuneResult",
    "FastPath",
    "HardwareProfile",
    "PRESET_NAMES",
    "SpeedPreset",
    "StabilityGuard",
    "StepSample",
    "ThroughputMeter",
    "accelerate",
    "accelerate_config",
    "apply_speed_preset",
    "autotune_micro_batch",
    "candidate_batches",
    "compile_for_speed",
    "configure_backends",
    "configure_cuda_allocator",
    "detect_hardware",
    "enable_fast_optimizer",
    "fused_adamw_available",
    "preflight_compiled",
    "report_speed_settings",
    "resolve_preset",
    "set_torch_backends_for_speed",
    "speed_preset_enabled",
]
