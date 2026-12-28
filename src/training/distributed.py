"""Distributed training utilities and parallelism."""

from __future__ import annotations

import inspect
import os
import random
from collections.abc import Callable, Iterator, MutableSequence, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Any, cast

import torch
from torch import nn

try:
    import torch.distributed as dist
except (ImportError, OSError):  # pragma: no cover
    dist = None  # type: ignore[assignment]

try:
    from torch.distributed.fsdp import CPUOffload as _CPUOffload
    from torch.distributed.fsdp import FullStateDictConfig as _FullStateDictConfig
    from torch.distributed.fsdp import FullyShardedDataParallel as _FullyShardedDataParallel
    from torch.distributed.fsdp import MixedPrecision as _MixedPrecision
    from torch.distributed.fsdp import ShardingStrategy as _ShardingStrategy
    from torch.distributed.fsdp import StateDictType as _StateDictType
except (ImportError, OSError):  # pragma: no cover
    CPUOffload: type[Any] | None = None
    FullStateDictConfig: type[Any] | None = None
    FullyShardedDataParallel: type[Any] | None = None
    MixedPrecision: type[Any] | None = None
    ShardingStrategy: type[Any] | None = None
    StateDictType: type[Any] | None = None
else:
    CPUOffload = _CPUOffload
    FullStateDictConfig = _FullStateDictConfig
    FullyShardedDataParallel = _FullyShardedDataParallel
    MixedPrecision = _MixedPrecision
    ShardingStrategy = _ShardingStrategy
    StateDictType = _StateDictType

try:
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
except (ImportError, OSError):  # pragma: no cover
    transformer_auto_wrap_policy = None  # type: ignore[assignment]

try:
    from torch.utils.checkpoint import checkpoint
except (ImportError, OSError):  # pragma: no cover
    checkpoint = None  # type: ignore[assignment]


@dataclass(frozen=True)
class DistributedEnvironment:
    """Snapshot of process group state the trainer is using."""

    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    backend: str | None = None
    device: torch.device | None = None

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1


def fsdp_is_available() -> bool:
    return FullyShardedDataParallel is not None


def distributed_is_available() -> bool:
    return dist is not None and getattr(dist, "is_available", lambda: False)()


def get_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _collective_device() -> torch.device:
    """Device for control tensors in collectives.

    Control tensors (window counters, scalars) carry no computation, so they are
    not bound to the device the model lives on -- they must match the backend:
    gloo handles CPU tensors well (int64 MIN on CUDA is invalid), nccl only handles
    CUDA tensors.
    """
    try:
        backend = (
            dist.get_backend()
            if dist is not None and dist.is_available() and dist.is_initialized()
            else None
        )
    except Exception:
        backend = None
    if backend == "nccl":
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")
    if backend:
        return torch.device("cpu")
    return get_default_device()


def set_seed(seed: int, device: torch.device | str | None = None) -> None:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device is not None and torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def initialize_distributed(
    backend: str | None = None,
    timeout_seconds: int = 30 * 60,
    init_method: str | None = None,
) -> DistributedEnvironment:
    """Initialize process group when environment variables require it."""

    if not distributed_is_available():
        return DistributedEnvironment(device=get_default_device())

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 1:
        return DistributedEnvironment(
            world_size=1,
            rank=0,
            local_rank=local_rank,
            device=get_default_device(),
        )

    device = get_default_device()
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)

    assert dist is not None
    if not dist.is_initialized():
        selected_backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
        if hasattr(dist, "is_backend_available") and not dist.is_backend_available(
            selected_backend
        ):
            raise RuntimeError(f"distributed backend is unavailable: {selected_backend}")
        method = init_method or os.environ.get("nexus_DIST_INIT_METHOD", "env://")
        dist.init_process_group(  # type: ignore[union-attr]
            backend=selected_backend,
            init_method=method,
            world_size=world_size,
            rank=rank,
            timeout=timedelta(seconds=timeout_seconds),
        )

    current_world_size = int(dist.get_world_size())  # type: ignore[union-attr]
    current_rank = int(dist.get_rank())  # type: ignore[union-attr]
    return DistributedEnvironment(
        world_size=current_world_size,
        rank=current_rank,
        local_rank=local_rank,
        backend=dist.get_backend(),  # type: ignore[union-attr]
        device=device,
    )


def get_distributed_environment() -> DistributedEnvironment:
    if dist is not None and dist.is_available() and dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = get_default_device()
        if device.type == "cuda":
            device = torch.device("cuda", local_rank)
        return DistributedEnvironment(
            world_size=dist.get_world_size(),
            rank=dist.get_rank(),
            local_rank=local_rank,
            device=device,
        )
    return DistributedEnvironment(device=get_default_device())


def is_main_process() -> bool:
    """Whether this process is the only one allowed to write checkpoints and print logs.

    With a process group, the answer is rank 0. Without a group, ``WORLD_SIZE``
    and ``RANK`` set by the launcher still decide: a worker in a multi-process run
    must not consider itself main just because the group is not yet built. Otherwise
    this is a single-process run, and a lone process is main.

    Previously the last branch contested a lock file in the machine's shared temp
    directory and held it until exit. An unrelated still-running run -- or a PID
    reassigned to another process -- would make this run return false on every save
    and silently skip all checkpoints. Without a group and without launcher
    environment variables, there are no peer processes to contest.
    """

    if dist is not None and dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world_size > 1:
        return int(os.environ.get("RANK", "0") or "0") == 0
    return True


def synchronize() -> None:
    if dist is not None and dist.is_available() and dist.is_initialized():
        dist.barrier()


def destroy_distributed() -> None:
    if dist is not None and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_mean(value: float | torch.Tensor) -> float:
    if not (dist is not None and dist.is_available() and dist.is_initialized()):
        return float(value) if not isinstance(value, torch.Tensor) else value.item()
    if isinstance(value, torch.Tensor):
        result = value.clone()
        dist.all_reduce(result, op=dist.ReduceOp.SUM)  # type: ignore[union-attr]
        result /= dist.get_world_size()  # type: ignore[union-attr]
        return result.item()
    tensor = torch.tensor(value, device=_collective_device())
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)  # type: ignore[union-attr]
    tensor /= dist.get_world_size()  # type: ignore[union-attr]
    return tensor.item()


def all_reduce_sum(value: torch.Tensor) -> torch.Tensor:
    """Sum a tensor across ranks, or return it unchanged when no process group.

    Unlike :func:`all_reduce_mean`, this keeps the tensor on device and does not
    scale, so callers can accumulate a count and divide by their own total.
    """

    if not (dist is not None and dist.is_available() and dist.is_initialized()):
        return value
    result = value.clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM)  # type: ignore[union-attr]
    return result


def all_reduce_sum_many(values: Sequence[int]) -> list[int]:
    """Sum each element across ranks, in exactly one collective.

    Counterpart of :func:`all_reduce_min_many` with addition: an accumulation
    window of N microbatches costs only one device sync, and every rank receives
    the exact global supervised-token total for each microbatch.

    Every rank must contribute the same number of elements; that is exactly what
    ``gradient_accumulation_steps`` guarantees for a window.
    """

    items = [int(value) for value in values]
    if not items or not (dist is not None and dist.is_available() and dist.is_initialized()):
        return items
    tensor = torch.tensor(items, dtype=torch.int64, device=_collective_device())
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)  # type: ignore[union-attr]
    return [int(value) for value in tensor.tolist()]


def all_reduce_min(value: int) -> int:
    """Minimum integer across ranks, or ``value`` when no process group.

    Streaming datasets cannot be buffered to equal lengths, so ranks take the
    slowest rank's count so every rank runs the same number of optimizer steps
    within an epoch.
    """

    return all_reduce_min_many([value])[0]


def all_reduce_min_many(values: Sequence[int]) -> list[int]:
    """Element-wise minimum across ranks, in exactly one collective.

    An accumulation window of N microbatches needs N synchronizations, and each
    individual ``all_reduce_min`` is one device sync: the host must wait for the
    reduce to finish before queuing the next forward, so the pipeline the window
    produces is interrupted N times per step. Sending the whole window in one
    tensor preserves the semantics (per-microbatch minimum) while paying only one
    wait.

    Every rank must contribute the same number of elements; that is exactly what
    ``gradient_accumulation_steps`` guarantees for a window.
    """

    items = [int(value) for value in values]
    if not items or not (dist is not None and dist.is_available() and dist.is_initialized()):
        return items
    tensor = torch.tensor(items, dtype=torch.int64, device=_collective_device())
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN)  # type: ignore[union-attr]
    return [int(value) for value in tensor.tolist()]


def _sharding_strategy(shard_grad_op: bool) -> Any:
    if ShardingStrategy is None:
        raise RuntimeError("torch.distributed.fsdp is not available")
    return ShardingStrategy.SHARD_GRAD_OP if shard_grad_op else ShardingStrategy.FULL_SHARD


def _fsdp_mixed_precision(mixed_precision: Any) -> Any:
    if MixedPrecision is None:
        return None
    if mixed_precision is None:
        return None
    if isinstance(mixed_precision, MixedPrecision):
        return mixed_precision
    if isinstance(mixed_precision, dict):
        return MixedPrecision(**mixed_precision)
    if isinstance(mixed_precision, torch.dtype):
        requested = mixed_precision
        return MixedPrecision(
            param_dtype=requested,
            reduce_dtype=torch.float32 if requested == torch.float16 else requested,
            buffer_dtype=requested,
        )
    param_dtype = getattr(mixed_precision, "param_dtype", None)
    reduce_dtype = getattr(mixed_precision, "reduce_dtype", None)
    buffer_dtype = getattr(mixed_precision, "buffer_dtype", None)
    return MixedPrecision(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        buffer_dtype=buffer_dtype,
    )


def wrap_fsdp(
    model: nn.Module,
    *,
    shard_grad_op: bool = True,
    mixed_precision: Any | None = None,
    cpu_offload: bool = False,
    device: torch.device | str | None = None,
    auto_wrap_policy: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> nn.Module:
    """Wrap model with FSDP when FSDP is available and a process group exists."""

    if FullyShardedDataParallel is None:
        return model
    if not (dist is not None and dist.is_available() and dist.is_initialized()):
        return model
    if isinstance(model, FullyShardedDataParallel):
        return model

    selected_device = torch.device(device) if device is not None else get_default_device()
    device_id: int | None = None
    if selected_device.type == "cuda":
        device_id = selected_device.index
        if device_id is None:
            device_id = int(os.environ.get("LOCAL_RANK", "0"))
    fsdp_kwargs: dict[str, Any] = {
        "sharding_strategy": _sharding_strategy(shard_grad_op),
        "device_id": device_id,
        "cpu_offload": CPUOffload(offload_params=True)
        if cpu_offload and CPUOffload is not None
        else None,
        "mixed_precision": _fsdp_mixed_precision(mixed_precision),
    }
    if auto_wrap_policy is None and transformer_auto_wrap_policy is not None:
        from model.layers import DecoderLayer

        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={DecoderLayer},
        )
    if auto_wrap_policy is not None:
        fsdp_kwargs["auto_wrap_policy"] = auto_wrap_policy
    fsdp_kwargs.update(kwargs)
    try:
        fsdp_kwargs["use_orig_params"] = True
        return FullyShardedDataParallel(model, **fsdp_kwargs)
    except TypeError:
        fsdp_kwargs.pop("use_orig_params", None)
        return FullyShardedDataParallel(model, **fsdp_kwargs)


@contextmanager
def full_state_dict_context(model: nn.Module) -> Iterator[None]:
    """Use full-state-dict view for FSDP checkpoint when supported."""

    if (
        FullyShardedDataParallel is not None
        and isinstance(model, FullyShardedDataParallel)
        and StateDictType is not None
        and FullStateDictConfig is not None
    ):
        config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        optim_config: Any = None
        accepts_optim_config = False
        try:
            params = inspect.signature(FullyShardedDataParallel.state_dict_type).parameters
            accepts_optim_config = len(params) >= 4 or any(
                p.kind is inspect.Parameter.VAR_POSITIONAL for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_optim_config = False
        if accepts_optim_config:
            try:
                from torch.distributed.fsdp import FullOptimStateDictConfig

                optim_config = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
            except (ImportError, OSError):
                optim_config = None
        if optim_config is not None:
            with FullyShardedDataParallel.state_dict_type(
                model,
                StateDictType.FULL_STATE_DICT,
                config,
                optim_config,
            ):
                yield
            return
        with FullyShardedDataParallel.state_dict_type(
            model,
            StateDictType.FULL_STATE_DICT,
            config,
        ):
            yield
        return

    yield


def fsdp_model_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    with full_state_dict_context(model):
        return model.state_dict()


def fsdp_optimizer_state_dict(model: nn.Module, optimizer: torch.optim.Optimizer) -> Any:
    if FullyShardedDataParallel is not None and isinstance(model, FullyShardedDataParallel):
        try:
            with full_state_dict_context(model):
                return FullyShardedDataParallel.optim_state_dict(model, optimizer)
        except (AttributeError, RuntimeError, TypeError):
            pass
    return optimizer.state_dict()


def load_fsdp_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    state_dict: Any,
) -> None:
    if FullyShardedDataParallel is not None and isinstance(model, FullyShardedDataParallel):
        try:
            with full_state_dict_context(model):
                converted = FullyShardedDataParallel.optim_state_dict_to_load(
                    model,
                    optimizer,
                    state_dict,
                )
            optimizer.load_state_dict(converted)
            return
        except (AttributeError, RuntimeError, TypeError):
            pass
    optimizer.load_state_dict(state_dict)


class CheckpointWrapper(nn.Module):
    """Checkpoint a module boundary without changing its public signature.

    This wrapper is invisible to ``state_dict``: if the wrapped module is registered
    as a child named ``module``, all its parameters serialize as
    ``...layers.0.module.attention...``, and a checkpoint written that way cannot
    be loaded back into the original architecture -- strict load reports all
    parameters missing and the stored ``module.*`` keys are surplus. Two delegation
    hooks below drop the wrapper's own name from the prefix passed through, so a
    wrapped layer and a plain layer produce identical state dicts.

    That is the value for saving; loading back is not supported. Torch builds the
    prefix when loading from the module tree, so the wrapped module's keys are
    looked up under a prefix the state did not use, and strict load reports
    missing. :func:`enable_activation_checkpointing` checkpoints exactly that
    boundary without touching the module tree, and its checkpoint saves/loads the
    round trip.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def _unwrapped_prefix(self, prefix: str) -> str:
        name = "module."
        return prefix[: -len(name)] if prefix.endswith(name) else prefix

    def state_dict(
        self,
        destination: Any = None,
        prefix: str = "",
        keep_vars: bool = False,
        **kwargs: Any,
    ) -> Any:
        base = self._unwrapped_prefix(prefix)
        if destination is None:
            return self.module.state_dict(prefix=base, keep_vars=keep_vars, **kwargs)
        return self.module.state_dict(
            destination=destination,
            prefix=base,
            keep_vars=keep_vars,
            **kwargs,
        )

    def _load_from_state_dict(
        self,
        state_dict: Any,
        prefix: str,
        local_metadata: Any,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        self.module._load_from_state_dict(
            state_dict,
            self._unwrapped_prefix(prefix),
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if not torch.is_grad_enabled() or checkpoint is None:
            return self.module(*args, **kwargs)
        try:
            return checkpoint(
                self.module,
                *args,
                use_reentrant=False,
                **kwargs,
            )
        except TypeError:
            return checkpoint(self.module, *args, **kwargs)


class _CheckpointedForward:
    """A layer ``forward`` that recomputes activations on the backward pass.

    Deliberately uses a class instead of a closure. A closure always retains the
    layer that created it, and ``copy.deepcopy`` copies the function by reference:
    a deep copy of the model still calls the *original* layer, so the copy trains
    the original and does not report its own gradients, while the model cannot be
    pickled. Bound methods are deep-copied along with the containing module, so
    keeping it as an attribute preserves both properties.
    """

    __slots__ = ("inner",)

    def __init__(self, inner: Callable[..., Any]) -> None:
        self.inner = inner

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not torch.is_grad_enabled() or checkpoint is None:
            return self.inner(*args, **kwargs)
        from model.utils import checkpoint_recomputing

        first_pass = True

        def _guarded(*call_args: Any, **call_kwargs: Any) -> Any:
            nonlocal first_pass
            if first_pass:
                first_pass = False
                return self.inner(*call_args, **call_kwargs)
            with checkpoint_recomputing():
                return self.inner(*call_args, **call_kwargs)

        if _checkpoint_accepts_use_reentrant(checkpoint):
            return checkpoint(_guarded, *args, use_reentrant=False, **kwargs)
        if kwargs:
            return self.inner(*args, **kwargs)
        return checkpoint(_guarded, *args, **kwargs)


def _checkpoint_accepts_use_reentrant(function: Any) -> bool:
    """Whether ``function`` accepts the ``use_reentrant`` flag.

    Previously people probed this flag by *calling* the function inside a ``try``
    block, which also caught any ``TypeError`` thrown by a broken layer and turned
    it into an unrelated keyword-argument error. Reading the function signature
    answers the question without running anything.
    """

    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return True
    if "use_reentrant" in parameters:
        return True
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


def enable_activation_checkpointing(
    model: nn.Module,
    layers: Sequence[nn.Module] | None = None,
) -> nn.Module:
    """Wrap decoder layers with non-reentrant activation checkpointing."""

    if checkpoint is None:
        return model
    if layers is None:
        transformer = getattr(model, "transformer", None)
        layers = getattr(transformer, "layers", None)
        if layers is None:
            layers = getattr(model, "layers", None)
    if layers is None:
        return model
    mutable_layers = cast(MutableSequence[nn.Module], layers)
    for layer in mutable_layers:
        if getattr(layer, "_nexus_checkpointed", False):
            continue
        layer.forward = _CheckpointedForward(layer.forward)  # type: ignore[method-assign]
        layer._nexus_checkpointed = True  # type: ignore[assignment]
    return model


apply_activation_checkpointing = enable_activation_checkpointing

__all__ = [
    "CheckpointWrapper",
    "DistributedEnvironment",
    "all_reduce_mean",
    "all_reduce_min",
    "all_reduce_min_many",
    "all_reduce_sum",
    "all_reduce_sum_many",
    "apply_activation_checkpointing",
    "destroy_distributed",
    "enable_activation_checkpointing",
    "fsdp_is_available",
    "fsdp_model_state_dict",
    "fsdp_optimizer_state_dict",
    "full_state_dict_context",
    "get_default_device",
    "get_distributed_environment",
    "initialize_distributed",
    "is_main_process",
    "load_fsdp_optimizer_state",
    "set_seed",
    "synchronize",
    "wrap_fsdp",
]
