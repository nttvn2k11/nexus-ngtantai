r"""Helpers to measure and restore state for tuning/compile."""

from __future__ import annotations

import gc
import math
import random
import time
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


def _snapshot_state(state: Any) -> dict[str, Any]:
    return dict(vars(state))


def _restore_state(state: Any, snapshot: Mapping[str, Any]) -> None:
    for name, value in snapshot.items():
        setattr(state, name, value)


def _snapshot_auxiliary(trainer: Any, device: torch.device) -> dict[str, Any]:
    r"""
    Snapshot RNG, train mode, and the router accumulation that the probe will touch.

    ``TrainingState`` is not the whole state that a forward/backward changes: dropout draws from
    RNG, and each MoE layer accumulates its router load into ``_pending_load``
    /``_pending_tokens``. Not snapshotting those leaves the probe with a fake router window and
    an RNG stream already consumed before the first training step.
    """

    model = getattr(trainer, "model", None)
    snapshot: dict[str, Any] = {
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "model_in_train_mode": getattr(trainer, "_model_in_train_mode", None),
        "model_training": model.training if isinstance(model, nn.Module) else None,
        "route_state": [],
    }
    if device.type == "cuda" and torch.cuda.is_available():
        snapshot["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    if isinstance(model, nn.Module):
        for module in model.modules():
            getter = getattr(module, "pending_route_state", None)
            if not callable(getter):
                continue
            pending: Any = getter()
            if pending is None:
                continue
            load, tokens = pending
            snapshot["route_state"].append(
                (load, load.detach().clone(), tokens, tokens.detach().clone())
            )
    return snapshot


def _restore_auxiliary(trainer: Any, snapshot: Mapping[str, Any]) -> None:
    rng_state = snapshot["torch_rng_state"]
    torch.set_rng_state(rng_state.detach().to(dtype=torch.uint8, device="cpu"))
    random.setstate(snapshot["python_rng_state"])
    cuda_states = snapshot.get("cuda_rng_state_all")
    if (
        cuda_states is not None
        and torch.cuda.is_available()
        and len(cuda_states) == torch.cuda.device_count()
    ):
        torch.cuda.set_rng_state_all(
            [state.detach().to(dtype=torch.uint8, device="cpu") for state in cuda_states]
        )
    for load_buffer, load, tokens_buffer, tokens in snapshot["route_state"]:
        with torch.no_grad():
            load_buffer.copy_(load)
            tokens_buffer.copy_(tokens)
    if hasattr(trainer, "_model_in_train_mode"):
        trainer._model_in_train_mode = snapshot["model_in_train_mode"]
    model = getattr(trainer, "model", None)
    was_training = snapshot.get("model_training")
    if isinstance(model, nn.Module) and was_training is not None:
        model.train(bool(was_training))


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _measure_window(
    window: Any,
    trainer: Any,
    batch: Mapping[str, Any],
    device: torch.device,
    repeats: int,
    warmup: int,
) -> float:
    r"""Fastest time in ``repeats`` runs of a warmed-up window."""

    best = math.inf
    total = max(1, int(repeats)) + max(0, int(warmup))
    for index in range(total):
        _synchronize(device)
        started = time.perf_counter()
        window(trainer, [batch])
        _synchronize(device)
        elapsed = time.perf_counter() - started
        if index >= warmup:
            best = min(best, elapsed)
    return best


def _is_out_of_memory(error: BaseException) -> bool:
    oom = getattr(torch, "OutOfMemoryError", None)
    if isinstance(oom, type) and isinstance(error, oom):
        return True
    return "out of memory" in str(error).lower()


def _release_memory(device: torch.device | str) -> None:
    gc.collect()
    selected = torch.device(device) if not isinstance(device, torch.device) else device
    if selected.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device=device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def _resize_batch(batch: Mapping[str, Any], size: int) -> dict[str, Any]:
    r"""Clone a sample batch to ``size`` rows, keeping the remaining dimensions."""

    resized: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] > 0:
            current = int(value.shape[0])
            if current == size:
                resized[key] = value
            else:
                index = torch.arange(size, device=value.device) % current
                resized[key] = value.index_select(0, index)
        else:
            resized[key] = value
    return resized
