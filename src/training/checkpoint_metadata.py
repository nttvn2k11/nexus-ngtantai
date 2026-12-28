"""Portable metadata type, validation, and serialization for checkpoints."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from training.tokenizer import SimpleTokenizer, nexusTokenizer

_CHECKPOINT_VERSION = "1.0"


TRAINING_STATE_FILENAME = "training_state.pt"


@dataclass
class CheckpointMetadata:
    """Portable metadata saved alongside model and optimizer state."""

    step: int = 0
    epoch: float = 0.0
    tokens_seen: int = 0
    sequence_length: int | None = None
    data_mixture_version: str | None = None
    seed: int | None = None
    model_config: dict[str, Any] | None = None
    tokenizer_metadata: dict[str, Any] | None = None
    optimizer_metadata: dict[str, Any] | None = None
    scheduler_metadata: dict[str, Any] | None = None
    dataloader_state: dict[str, Any] | None = None
    distributed: dict[str, Any] | None = None
    extra: dict[str, Any] | None = None
    created_at: str = ""
    version: str = _CHECKPOINT_VERSION

    def __post_init__(self) -> None:
        if self.extra is None:
            self.extra = {}
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> CheckpointMetadata:
        if value is None:
            return cls()
        data = dict(value)
        data.setdefault("extra", {})
        data.setdefault("created_at", "")
        data.setdefault("version", _CHECKPOINT_VERSION)
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"checkpoint metadata carries unknown fields {unknown}; "
                "the file was likely written by a newer nexus version"
            )
        return cls(**data)


@dataclass
class CheckpointLoadResult:
    metadata: CheckpointMetadata
    path: Path
    model_state_dict: dict[str, torch.Tensor]
    optimizer_state_dict: Any = None
    scheduler_state_dict: Any = None
    training_state: dict[str, Any] | None = None


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if is_dataclass(value):
        return _jsonable(asdict(cast(Any, value)))
    if isinstance(value, torch.dtype):
        return str(value)
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    return str(value)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(_jsonable(dict(value)), indent=2, sort_keys=True), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Return the module underneath DDP/FSDP/compile wrapper layers."""

    current = model
    for _ in range(8):
        inner = getattr(current, "_orig_mod", None)
        if inner is None:
            inner = getattr(current, "module", None)
        if inner is None:
            inner = getattr(current, "_fsdp_wrapped_module", None)
        if not isinstance(inner, nn.Module) or inner is current:
            break
        current = inner
    return current


def _model_config(model: nn.Module) -> dict[str, Any] | None:
    config = getattr(_unwrap_model(model), "config", None)
    if config is None:
        return None
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    if is_dataclass(config):
        return asdict(cast(Any, config))
    if isinstance(config, Mapping):
        return dict(config)
    return None


def _tokenizer_metadata(tokenizer: Any | None) -> dict[str, Any] | None:
    if tokenizer is None:
        return None
    if isinstance(tokenizer, (nexusTokenizer, SimpleTokenizer)):
        tokenizer_metadata = dict(getattr(tokenizer, "metadata", {}))
        config = getattr(tokenizer, "config", None)
        if config is not None:
            tokenizer_metadata["config"] = (
                asdict(cast(Any, config)) if is_dataclass(config) else dict(config)
            )
        tokenizer_metadata["vocab_size"] = getattr(tokenizer, "vocab_size", None)
        return tokenizer_metadata
    attributes: dict[str, Any] = {}
    for name in ("config", "metadata", "special_tokens", "vocab_size"):
        if hasattr(tokenizer, name):
            value = getattr(tokenizer, name)
            attributes[name] = _jsonable(
                value() if callable(value) and name == "vocab_size" else value
            )
    return attributes or None


def _optimizer_metadata(optimizer: torch.optim.Optimizer | None) -> dict[str, Any] | None:
    if optimizer is None:
        return None
    return {
        "class": optimizer.__class__.__name__,
        "defaults": _jsonable(optimizer.defaults),
    }


def _scheduler_metadata(scheduler: Any | None) -> dict[str, Any] | None:
    if scheduler is None:
        return None
    metadata: dict[str, Any] = {
        "class": scheduler.__class__.__name__,
        "last_epoch": getattr(scheduler, "last_epoch", None),
        "base_lrs": list(getattr(scheduler, "base_lrs", [])),
    }
    total_steps = getattr(scheduler, "_nexus_total_steps", None)
    if total_steps is not None:
        metadata["total_steps"] = int(total_steps)
    anchor = getattr(scheduler, "_nexus_anchor", None)
    if anchor is not None:
        metadata["anchor"] = [int(anchor[0]), float(anchor[1])]
    return metadata


def _atomic_directory(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=str(target.parent)))


def _publish_directory(temporary: Path, target: Path) -> None:
    backup: Path | None = None
    if target.exists():
        backup = target.with_name(f".{target.name}.old-{os.getpid()}")
        if backup.exists():
            shutil.rmtree(backup)
        target.replace(backup)
    try:
        temporary.replace(target)
    except OSError:
        if backup is not None and backup.exists() and not target.exists():
            backup.replace(target)
        raise
    else:
        if backup is not None and backup.exists():
            shutil.rmtree(backup)


def _metadata_from_args(
    metadata: Mapping[str, Any] | CheckpointMetadata | None,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    tokenizer: Any | None,
    step: int,
    sequence_length: int | None,
    data_mixture_version: str | None,
    seed: int | None,
    epoch: float | None,
    tokens_seen: int | None,
    dataloader_state: Mapping[str, Any] | None,
    training_state: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None,
) -> CheckpointMetadata:
    if isinstance(metadata, CheckpointMetadata):
        result = metadata
    else:
        result = CheckpointMetadata.from_dict(metadata)
    if step and not result.step:
        result.step = step
    if sequence_length is not None:
        result.sequence_length = sequence_length
    if data_mixture_version is not None:
        result.data_mixture_version = data_mixture_version
    if seed is not None:
        result.seed = seed
    if epoch is not None and not result.epoch:
        result.epoch = float(epoch)
    if tokens_seen is not None and not result.tokens_seen:
        result.tokens_seen = int(tokens_seen)
    if dataloader_state is not None:
        result.dataloader_state = dict(dataloader_state)
    if training_state is not None:
        files = dict(result.extra or {})
        files["training_state_file"] = TRAINING_STATE_FILENAME
        result.extra = files
    if extra is not None:
        result.extra = {**(result.extra or {}), **dict(extra)}
    result.model_config = result.model_config or _model_config(model)
    result.tokenizer_metadata = result.tokenizer_metadata or _tokenizer_metadata(tokenizer)
    result.optimizer_metadata = result.optimizer_metadata or _optimizer_metadata(optimizer)
    result.scheduler_metadata = result.scheduler_metadata or _scheduler_metadata(scheduler)
    return result


def _write_latest_marker(root: Path, checkpoint: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".LATEST.", suffix=".tmp", dir=str(root))
    staged = Path(tmp_name)
    try:
        os.close(fd)
        staged.write_text(str(checkpoint.name), encoding="utf-8")
        staged.replace(root / "LATEST")
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def _resolve_checkpoint(path: str | Path | None, checkpoint_dir: str | Path | None = None) -> Path:
    source = Path(path or checkpoint_dir or "")
    if not source.exists():
        raise FileNotFoundError(f"checkpoint not found: {source}")
    if source.is_file():
        return source
    if (source / "metadata.json").exists() or (source / "model.pt").exists():
        return source
    latest = source / "LATEST"
    if latest.exists():
        entry = latest.read_text(encoding="utf-8").strip()
        candidate = (source / entry).resolve()
        root = source.resolve()
        if candidate != root and candidate.is_relative_to(root) and candidate.exists():
            return candidate
    candidates = sorted(
        (
            item
            for item in source.iterdir()
            if item.is_dir() and not item.name.startswith(".") and (item / "metadata.json").exists()
        ),
        key=lambda item: item.stat().st_mtime_ns,
    )
    if not candidates:
        raise FileNotFoundError(f"no checkpoint metadata found under {source}")
    return candidates[-1]


def _canonicalize_model_state(model_state: Any) -> Any:
    if not isinstance(model_state, Mapping):
        return model_state
    return {
        str(key): value
        for key, value in model_state.items()
        if not any(part.startswith("_fast_") for part in str(key).split("."))
    }


def _verify_schedule(
    optimizer_metadata: Any,
    scheduler_metadata: Any,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    *,
    allow_new_learning_rate: bool = False,
) -> None:
    """Refuse to restore a schedule into objects of a different type.

    ``Optimizer.load_state_dict`` maps state by index without inspecting the class,
    so an AdamW checkpoint restored into SGD still loads every weight, keeps moment
    tensors as ordinary attributes nobody reads, and reports success.
    ``LRScheduler.load_state_dict`` restores ``last_epoch`` onto whatever object it
    is called on, while ``base_lrs`` is not part of that state -- they come from the
    constructor, so a StepLR continued from a LambdaLR checkpoint runs down a
    different learning rate path than the one it saves, off by one step with the
    exponent from the underlying instantiation. Both are recorded at every save but
    never read; this is where we read them. Check before restoring anything, so a
    single refusal leaves the run state untouched.
    """

    if optimizer is not None and isinstance(optimizer_metadata, Mapping):
        expected = optimizer_metadata.get("class")
        if expected is not None and expected != optimizer.__class__.__name__:
            raise ValueError(
                "checkpoint optimizer does not match the one it would be restored "
                f"into; checkpoint={expected}, optimizer={optimizer.__class__.__name__}"
            )
    if scheduler is not None and isinstance(scheduler_metadata, Mapping):
        expected = scheduler_metadata.get("class")
        if expected is not None and expected != scheduler.__class__.__name__:
            raise ValueError(
                "checkpoint scheduler does not match the one it would be restored "
                f"into; checkpoint={expected}, scheduler={scheduler.__class__.__name__}"
            )
        saved_lrs = list(scheduler_metadata.get("base_lrs") or [])
        base_lrs = list(getattr(scheduler, "base_lrs", None) or [])
        if saved_lrs and base_lrs and saved_lrs != base_lrs:
            if not allow_new_learning_rate:
                raise ValueError(
                    "checkpoint scheduler base learning rates do not match the ones it "
                    f"would be restored into; checkpoint={saved_lrs}, scheduler={base_lrs}"
                )


def _verify_model_config(saved: Any, model: nn.Module) -> None:
    """Refuse to load a checkpoint whose architecture does not match the target model.

    ``strict=True`` only catches tensor shape mismatches. A checkpoint written by a
    run with a different configuration — different routing, recency prior, or
    sliding window — has identical parameter shapes, so it loads cleanly and
    silently computes things it was never trained on.
    """

    current = _model_config(model)
    if not isinstance(saved, Mapping) or current is None:
        return
    differences = sorted(
        key for key in set(saved) & set(current) if _jsonable(saved[key]) != _jsonable(current[key])
    )
    if differences:
        expected = _jsonable({key: saved[key] for key in differences})
        actual = _jsonable({key: current[key] for key in differences})
        raise ValueError(
            "checkpoint architecture does not match the model it was loaded into; "
            f"differing fields: {differences} (checkpoint={expected}, model={actual})"
        )
