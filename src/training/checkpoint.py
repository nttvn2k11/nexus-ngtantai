"""Atomically written training checkpoint and format-conversion helpers."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from training.checkpoint_metadata import (
    TRAINING_STATE_FILENAME,
    CheckpointLoadResult,
    CheckpointMetadata,
    _atomic_directory,
    _canonicalize_model_state,
    _metadata_from_args,
    _publish_directory,
    _read_json,
    _resolve_checkpoint,
    _tokenizer_metadata,
    _verify_model_config,
    _verify_schedule,
    _write_json,
    _write_latest_marker,
)
from training.distributed import (
    fsdp_model_state_dict,
    fsdp_optimizer_state_dict,
    is_main_process,
    load_fsdp_optimizer_state,
    synchronize,
)


def save_checkpoint(
    model: nn.Module,
    *,
    path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    step: int = 0,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    tokenizer: Any | None = None,
    metadata: Mapping[str, Any] | CheckpointMetadata | None = None,
    sequence_length: int | None = None,
    data_mixture_version: str | None = None,
    seed: int | None = None,
    epoch: float | None = None,
    tokens_seen: int | None = None,
    dataloader_state: Mapping[str, Any] | None = None,
    training_state: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save model, optimizer, scheduler, and training metadata."""

    destination = Path(path or checkpoint_dir or f"checkpoints/checkpoint-{step:08d}")
    if destination.suffix in {".pt", ".pth", ".bin"} and path is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        model_state = fsdp_model_state_dict(model)
        optimizer_state = (
            fsdp_optimizer_state_dict(model, optimizer) if optimizer is not None else None
        )
        if not is_main_process():
            synchronize()
            return destination
        payload: dict[str, Any] = {"model": model_state}
        if optimizer_state is not None:
            payload["optimizer"] = optimizer_state
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        if training_state is not None:
            payload["training_state"] = dict(training_state)
        metadata_obj = _metadata_from_args(
            metadata,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            tokenizer=tokenizer,
            step=step,
            sequence_length=sequence_length,
            data_mixture_version=data_mixture_version,
            seed=seed,
            epoch=epoch,
            tokens_seen=tokens_seen,
            dataloader_state=dataloader_state,
            training_state=training_state,
            extra=extra,
        )
        payload["metadata"] = metadata_obj.to_dict()
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=destination.name + ".",
            suffix=".tmp",
            dir=destination.parent,
        )
        staged = Path(temporary_name)
        try:
            os.close(file_descriptor)
            torch.save(payload, staged)
            staged.replace(destination)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        synchronize()
        return destination

    destination = Path(destination)
    temporary: Path | None = None
    try:
        model_state = fsdp_model_state_dict(model)
        optimizer_state = (
            fsdp_optimizer_state_dict(model, optimizer) if optimizer is not None else None
        )
        if is_main_process():
            temporary = _atomic_directory(destination)
            torch.save(model_state, temporary / "model.pt")
            if optimizer_state is not None:
                torch.save(optimizer_state, temporary / "optimizer.pt")
            if scheduler is not None:
                torch.save(scheduler.state_dict(), temporary / "scheduler.pt")
            if training_state is not None:
                torch.save(dict(training_state), temporary / "training_state.pt")
            metadata_obj = _metadata_from_args(
                metadata,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                tokenizer=tokenizer,
                step=step,
                sequence_length=sequence_length,
                data_mixture_version=data_mixture_version,
                seed=seed,
                epoch=epoch,
                tokens_seen=tokens_seen,
                dataloader_state=dataloader_state,
                training_state=training_state,
                extra=extra,
            )
            _write_json(temporary / "metadata.json", metadata_obj.to_dict())
            if tokenizer is not None:
                _write_json(
                    temporary / "tokenizer_metadata.json",
                    _tokenizer_metadata(tokenizer) or {},
                )
        synchronize()
        if is_main_process():
            assert temporary is not None
            _publish_directory(temporary, destination)
            _write_latest_marker(destination.parent, destination)
        synchronize()
        return destination
    except BaseException:
        if temporary is not None and temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        raise


def _torch_load(
    path: Path,
    map_location: str | torch.device | None = None,
    *,
    trusted: bool = False,
) -> Any:
    """Load checkpoint, restricting unpickling to tensors and plain data.

    ``trusted=True`` selects the old behavior, which can execute arbitrary code
    inside the file, and is required for pickles containing more complex objects.
    """

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:  # pragma: no cover
        if not trusted:
            raise RuntimeError(
                f"{path} cannot be loaded safely: this torch build lacks weights_only support"
            ) from None
        return torch.load(path, map_location=map_location)
    except Exception as exc:
        if not trusted:
            raise RuntimeError(
                f"{path} could not be loaded with weights_only=True ({exc}); pass trusted=True "
                "to allow arbitrary object deserialization for checkpoints you produced"
            ) from exc
        return torch.load(path, map_location=map_location, weights_only=False)


def load_checkpoint(
    model: nn.Module,
    *,
    path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device | None = None,
    load_optimizer: bool = True,
    load_training_state: bool = True,
    load_scheduler: bool = True,
    allow_new_learning_rate: bool = False,
    strict: bool = True,
    trusted: bool = False,
) -> CheckpointLoadResult:
    """Load checkpoint and return metadata along with restored state.

    ``load_scheduler=False`` leaves the current schedule alone: a new phase starts
    its own schedule, and the state the checkpoint carries belongs to the phase it
    was written for. ``allow_new_learning_rate`` lets a new phase run at its own
    peak instead of refusing restoration just because the two peaks differ.
    """

    if map_location is None:
        parameter = next(model.parameters(), None)
        if parameter is not None:
            map_location = parameter.device

    source = _resolve_checkpoint(path, checkpoint_dir)
    training_state: Any = None
    if source.is_file():
        payload = _torch_load(source, map_location=map_location, trusted=trusted)
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"{source} holds a {type(payload).__name__}, not a state dict. "
                "Save a mapping: either model.state_dict() on its own, or a "
                "checkpoint envelope with a 'model' key."
            )
        model_state = payload.get("model", payload.get("model_state_dict", payload))
        optimizer_state = (
            payload.get("optimizer", payload.get("optimizer_state_dict"))
            if load_optimizer
            else None
        )
        scheduler_state = (
            payload.get("scheduler", payload.get("scheduler_state_dict"))
            if load_scheduler
            else None
        )
        training_state = payload.get("training_state") if load_training_state else None
        metadata = CheckpointMetadata.from_dict(payload.get("metadata"))
    else:
        model_file = source / "model.pt"
        if not model_file.exists():
            raise FileNotFoundError(
                f"checkpoint {source} holds no model.pt; it looks like a directory "
                "written by something other than save_checkpoint"
            )
        model_state = _torch_load(model_file, map_location=map_location, trusted=trusted)
        optimizer_state = (
            _torch_load(source / "optimizer.pt", map_location=map_location, trusted=trusted)
            if load_optimizer and optimizer is not None and (source / "optimizer.pt").exists()
            else None
        )
        scheduler_state = (
            _torch_load(source / "scheduler.pt", map_location=map_location, trusted=trusted)
            if load_scheduler and scheduler is not None and (source / "scheduler.pt").exists()
            else None
        )
        state_path = source / TRAINING_STATE_FILENAME
        if load_training_state and state_path.exists():
            training_state = _torch_load(state_path, map_location="cpu", trusted=trusted)
        metadata_path = source / "metadata.json"
        if not metadata_path.exists() and any(
            (source / name).exists()
            for name in ("optimizer.pt", "scheduler.pt", TRAINING_STATE_FILENAME)
        ):
            raise FileNotFoundError(
                f"training checkpoint {source} is missing metadata.json, so its step, "
                "epoch and token counts cannot be restored"
            )
        metadata = CheckpointMetadata.from_dict(
            _read_json(metadata_path) if metadata_path.exists() else None
        )
    if load_optimizer and optimizer is not None and optimizer_state is None:
        if metadata.optimizer_metadata is not None:
            raise FileNotFoundError(
                f"training checkpoint {source} is missing its optimizer state, so "
                "resuming would restart with freshly initialized moments; restore "
                "the optimizer state or call with load_optimizer=False"
            )
    _verify_schedule(
        metadata.optimizer_metadata,
        metadata.scheduler_metadata,
        optimizer if optimizer_state is not None else None,
        scheduler if scheduler_state is not None else None,
        allow_new_learning_rate=allow_new_learning_rate,
    )
    _verify_model_config(metadata.model_config, model)
    model_state = _canonicalize_model_state(model_state)
    model.load_state_dict(model_state, strict=strict)
    if optimizer is not None and optimizer_state is not None:
        load_fsdp_optimizer_state(model, optimizer, optimizer_state)
    if scheduler is not None and scheduler_state is not None:
        scheduler.load_state_dict(scheduler_state)
    return CheckpointLoadResult(
        metadata=metadata,
        path=source,
        model_state_dict=model_state,
        optimizer_state_dict=optimizer_state,
        scheduler_state_dict=scheduler_state,
        training_state=(dict(training_state) if isinstance(training_state, Mapping) else None),
    )


def latest_checkpoint(checkpoint_dir: str | Path) -> Path:
    return _resolve_checkpoint(checkpoint_dir)


def resume_from_checkpoint(
    model: nn.Module,
    checkpoint_dir: str | Path,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device | None = None,
    trusted: bool = False,
) -> CheckpointLoadResult:
    return load_checkpoint(
        model,
        checkpoint_dir=checkpoint_dir,
        optimizer=optimizer,
        scheduler=scheduler,
        map_location=map_location,
        trusted=trusted,
    )


def convert_checkpoint(
    checkpoint: str | Path,
    output: str | Path,
    *,
    target_format: str = "safetensors",
    trusted: bool = False,
) -> dict[str, Any]:
    """Convert a PyTorch checkpoint to a supported interchange format."""

    source = _resolve_checkpoint(checkpoint)
    destination = Path(output)
    (destination if not destination.suffix else destination.parent).mkdir(
        parents=True,
        exist_ok=True,
    )
    if source.is_file():
        payload = _torch_load(source, map_location="cpu", trusted=trusted)
        model_state = (
            payload.get("model", payload.get("model_state_dict", payload))
            if isinstance(payload, Mapping)
            else payload
        )
        metadata = payload.get("metadata", {}) if isinstance(payload, Mapping) else {}
    else:
        model_state = _torch_load(source / "model.pt", map_location="cpu", trusted=trusted)
        metadata = (
            _read_json(source / "metadata.json") if (source / "metadata.json").exists() else {}
        )
    model_state = _canonicalize_model_state(model_state)
    selected = target_format.lower()
    if selected in {"pytorch", "pt", "pth"}:
        target = destination if destination.suffix else destination / "model.pt"
        torch.save({"model": model_state, "metadata": metadata}, target)
        return {"format": "pytorch", "path": str(target)}
    if selected == "safetensors":
        try:
            from safetensors.torch import save_file
        except (ImportError, OSError) as exc:
            raise RuntimeError("safetensors is required for safetensors conversion") from exc
        target = destination if destination.suffix else destination / "model.safetensors"
        tensors = {
            str(key): value.contiguous()
            for key, value in model_state.items()
            if isinstance(value, torch.Tensor)
        }
        save_file(
            tensors,
            str(target),
            metadata={str(key): str(value) for key, value in metadata.items()},
        )
        return {"format": "safetensors", "path": str(target)}
    if selected == "gguf":
        raise RuntimeError("GGUF conversion requires a model-specific exporter")
    raise ValueError(f"unsupported checkpoint format: {target_format}")


class CheckpointManager:
    r"""Checkpoint helper with state for a training run."""

    def __init__(self, checkpoint_dir: str | Path, *, keep_last_n: int = 2) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.keep_last_n = max(1, keep_last_n)

    def save(
        self,
        model: nn.Module,
        *,
        step: int,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        tokenizer: Any | None = None,
        **kwargs: Any,
    ) -> Path:
        return save_checkpoint(
            model,
            checkpoint_dir=self.checkpoint_dir / f"checkpoint-{step:08d}",
            step=step,
            optimizer=optimizer,
            scheduler=scheduler,
            tokenizer=tokenizer,
            **kwargs,
        )

    def load(
        self,
        model: nn.Module,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        path: str | Path | None = None,
        **kwargs: Any,
    ) -> CheckpointLoadResult:
        return load_checkpoint(
            model,
            path=path,
            checkpoint_dir=self.checkpoint_dir if path is None else None,
            optimizer=optimizer,
            scheduler=scheduler,
            **kwargs,
        )

    def prune(self) -> list[Path]:
        r"""
        Delete the oldest checkpoints that exceed the retention window.

        A directory left behind by an interrupted save -- a temporary directory
        ``.{name}.{rand}`` or a backup ``.{name}.old-{pid}`` -- also contains ``metadata.json``
        , because the crash happened after the metadata was written. Counting those directories
        as checkpoints is exactly backwards: the retention mechanism would keep the orphan
        directory that was never published and delete a real checkpoint to make room. Only
        published names qualify.
        """

        checkpoints = sorted(
            (
                item
                for item in self.checkpoint_dir.iterdir()
                if item.is_dir()
                and not item.name.startswith(".")
                and (item / "metadata.json").exists()
            ),
            key=lambda item: (item.stat().st_mtime_ns, item.name),
        )
        removed: list[Path] = []
        for item in checkpoints[: -self.keep_last_n]:
            shutil.rmtree(item)
            removed.append(item)
        return removed


__all__ = [
    "TRAINING_STATE_FILENAME",
    "CheckpointLoadResult",
    "CheckpointManager",
    "CheckpointMetadata",
    "convert_checkpoint",
    "latest_checkpoint",
    "load_checkpoint",
    "resume_from_checkpoint",
    "save_checkpoint",
]
