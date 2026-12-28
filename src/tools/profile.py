r"""GPU and module profiling utilities."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from model.config import nexusConfig


@dataclass
class ProfileRecord:
    name: str
    status: str
    metrics: dict[str, Any]


def _cuda_metrics(device: torch.device | int | None = None) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False}
    target = (
        device
        if isinstance(device, int)
        else (
            device.index
            if isinstance(device, torch.device)
            and device.type == "cuda"
            and device.index is not None
            else 0
        )
    )
    return {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(target),
        "memory_allocated_bytes": torch.cuda.memory_allocated(target),
        "memory_reserved_bytes": torch.cuda.memory_reserved(target),
    }


def profile_forward(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    repeats: int = 10,
    warmup: int = 2,
) -> ProfileRecord:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    was_training = model.training
    model.eval()
    device = input_ids.device
    try:
        for _ in range(warmup):
            with torch.no_grad():
                model(input_ids)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(repeats):
            with torch.no_grad():
                model(input_ids)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
    finally:
        model.train(was_training)
    return ProfileRecord(
        "forward",
        "BENCHMARKED",
        {
            "repeats": repeats,
            "warmup": warmup,
            "elapsed_seconds": elapsed,
            "seconds_per_forward": elapsed / repeats,
            "batch_size": int(input_ids.size(0)) if input_ids.dim() > 0 else 1,
            "sequence_length": int(input_ids.size(1)) if input_ids.dim() > 1 else 0,
            "tokens_per_second": input_ids.numel() * repeats / max(elapsed, 1e-12),
            **_cuda_metrics(),
        },
    )


@contextmanager
def profile_module_hooks(
    model: torch.nn.Module,
    *,
    module_types: tuple[type[torch.nn.Module], ...] = (
        torch.nn.Linear,
        torch.nn.MultiheadAttention,
    ),
    limit: int | None = 50,
) -> Iterator[dict[str, float]]:
    r"""
    Times the forward pass of each module throughout the context.

    Hooks are always removed on exit, so the model is untouched::

        with profile_module_hooks(model) as timings:
            model(input_ids)

    On clean exit the mapping is rewritten in place: entries sorted by descending
    time and cut to ``limit`` items (``None`` keeps every module). The caller
    must not lose measurements, so pass ``limit=None``; either way they keep the
    object's identity.

    """

    timings: dict[str, float] = {}
    starts: dict[str, list[float]] = {}
    handles: list[Any] = []

    def make_pre_hook(name: str) -> Callable[[torch.nn.Module, tuple[Any, ...]], None]:
        def pre_hook(_module: torch.nn.Module, _inputs: tuple[Any, ...]) -> None:
            starts.setdefault(name, []).append(time.perf_counter())

        return pre_hook

    def make_hook(name: str) -> Callable[[torch.nn.Module, tuple[Any, ...], Any], None]:
        def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], _output: Any) -> None:
            pending = starts.get(name)
            if not pending:
                return
            timings[name] = timings.get(name, 0.0) + (time.perf_counter() - pending.pop())

        return hook

    for name, module in model.named_modules():
        if isinstance(module, module_types):
            handles.append(module.register_forward_pre_hook(make_pre_hook(name)))
            handles.append(module.register_forward_hook(make_hook(name)))
    try:
        yield timings
    finally:
        for handle in handles:
            handle.remove()
    ordered = sorted(timings.items(), key=lambda item: item[1], reverse=True)
    if limit is not None:
        ordered = ordered[:limit]
    timings.clear()
    timings.update(ordered)


PROFILE_MODES = ("training", "inference")


def run_profile_cli(
    config: nexusConfig,
    *,
    mode: str = "inference",
    checkpoint: str | None = None,
    model: torch.nn.Module | None = None,
    input_ids: torch.Tensor | None = None,
    output_dir: str | Path = "profile_artifacts",
    write_artifact: bool = True,
    repeats: int = 10,
) -> dict[str, Any]:
    r"""
    Profiles a real model, or explains why nothing can be measured.

    ``write_artifact`` tolerates side effects on ``output_dir`` so a caller that
    already has its own explicit output file does not also get a profile folder.

    """

    if mode not in PROFILE_MODES:
        raise ValueError(f"unsupported profile mode: {mode}")
    if (model is None) != (input_ids is None):
        raise ValueError("model and input_ids must be provided together")
    output_path = Path(output_dir)
    if write_artifact:
        if output_path.exists() and not output_path.is_dir():
            raise ValueError(f"profile artifact path is not a directory: {output_path}")
        output_path.mkdir(parents=True, exist_ok=True)
    records: list[ProfileRecord] = []
    if checkpoint is None:
        records.append(
            ProfileRecord(mode, "BENCHMARKED", {"reason": "checkpoint was not provided"})
        )
    elif not Path(checkpoint).exists():
        records.append(
            ProfileRecord(
                "checkpoint",
                "BENCHMARKED",
                {"reason": f"checkpoint does not exist: {checkpoint}"},
            )
        )
    else:
        records.append(
            ProfileRecord("checkpoint", "READY", {"path": str(Path(checkpoint).resolve())})
        )
    if model is not None and input_ids is not None:
        with profile_module_hooks(model, limit=None) as module_timings:
            record = profile_forward(model, input_ids, repeats=repeats)
        metrics = dict(record.metrics)
        forwards = int(metrics["repeats"]) + int(metrics["warmup"])
        metrics["module_seconds_total"] = dict(module_timings)
        metrics["module_seconds"] = {
            name: seconds / forwards for name, seconds in module_timings.items()
        }
        records.append(ProfileRecord(record.name, record.status, metrics))
    else:
        records.append(
            ProfileRecord(
                mode,
                "UNMEASURED",
                {"reason": "no model instance was provided to profile"},
            )
        )
    records.append(
        ProfileRecord(
            "gpu",
            "UNMEASURED",
            {"reason": "GPU device inventory is not a model timing measurement"},
        )
    )
    artifact = {
        "schema_version": 1,
        "mode": mode,
        "config": config.to_dict(),
        "records": [asdict(record) for record in records],
    }
    if write_artifact:
        (output_path / "profile.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact
