"""Practical PyTorch pretraining loop with FSDP, AMP, and checkpointing."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from torch import nn
from torch.utils.data import Dataset, IterableDataset

from model.config import ModelConfig, TrainingConfig, load_config, nexusConfig
from model.core.model import nexusForCausalLM
from model.moe.moe import MoEMLP
from model.ssm import StateSpaceBlock
from training.distributed import (
    all_reduce_mean,
    all_reduce_min,
    all_reduce_sum,
    all_reduce_sum_many,
    destroy_distributed,
    set_seed,
    wrap_fsdp,
)
from training.prefetch import prefetch_to_device
from training.trainer.trainer_checkpoint import _TrainerCheckpointMixin
from training.trainer.trainer_deps import TrainerDependencies
from training.trainer.trainer_optimizer import _TrainerOptimizerMixin
from training.trainer.trainer_schedule import _TrainerScheduleMixin
from training.trainer.trainer_setup import _TrainerSetupMixin
from training.trainer.trainer_support import (
    TrainingResult,
    TrainingState,
    _accepts_supervised_count,
    _extract_ce_aux,
    _extract_loss,
    _grad_scaler,
    _model_max_positions,
    _model_vocab_size,
    _moe_layers,
    _move_batch,
    _WindowLossTally,
    autocast_context,
    build_optimizer,
    build_scheduler,
    mixed_precision_dtype,
    supervised_token_count,
    unwrap_model,
)
from training.trainer.trainer_window import _TrainerWindowMixin

try:
    from torch.distributed.fsdp import FullyShardedDataParallel as _FullyShardedDataParallel
except (ImportError, OSError):  # pragma: no cover
    FullyShardedDataParallel: type[Any] | None = None
else:
    FullyShardedDataParallel = _FullyShardedDataParallel

try:
    from torch.nn.parallel import DistributedDataParallel as _DistributedDataParallel
except (ImportError, OSError):  # pragma: no cover
    DistributedDataParallel: type[Any] | None = None
else:
    DistributedDataParallel = _DistributedDataParallel


TrainerConfig = TrainingConfig


def _is_distributed_module(model: nn.Module) -> bool:
    for wrapper in (FullyShardedDataParallel, DistributedDataParallel):
        if isinstance(wrapper, type) and isinstance(model, wrapper):
            return True
    return False


def _has_conditionally_used_parameters(model: nn.Module) -> bool:
    """Indicates whether some parameters of ``model`` may not receive gradients in a given step.

    A sparse mixture-of-experts block only runs the experts tokens are routed to,
    and a hybrid state-space block has no feed-forward at all. Both legitimately
    leave a subset of parameters missing from the autograd graph at any step, and
    DDP must be told ahead of time — this cannot be detected afterwards, and the
    error it throws is a hang or a silent drift, not a diagnosis.
    """

    return any(isinstance(module, (MoEMLP, StateSpaceBlock)) for module in model.modules())


class _TrainerDependencies:
    def accepts_supervised_count(self, model: Any) -> bool:
        return _accepts_supervised_count(model)

    def all_reduce_mean(self, value: Any) -> Any:
        return all_reduce_mean(value)

    def all_reduce_min(self, value: Any) -> Any:
        return all_reduce_min(value)

    def all_reduce_sum(self, value: Any) -> Any:
        return all_reduce_sum(value)

    def all_reduce_sum_many(self, values: Any) -> Any:
        return all_reduce_sum_many(values)

    def autocast_context(self, device: Any, mixed_precision: str) -> Any:
        return autocast_context(device, mixed_precision)

    def build_optimizer(self, *args: Any, **kwargs: Any) -> Any:
        return build_optimizer(*args, **kwargs)

    def build_scheduler(self, *args: Any, **kwargs: Any) -> Any:
        return build_scheduler(*args, **kwargs)

    def distributed_data_parallel(self) -> Any:
        return DistributedDataParallel

    def fully_sharded_data_parallel(self) -> Any:
        return FullyShardedDataParallel

    def extract_ce_aux(self, output: Any) -> Any:
        return _extract_ce_aux(output)

    def extract_loss(self, output: Any, input_ids: Any, vocab_size: int, labels: Any) -> Any:
        return _extract_loss(output, input_ids, vocab_size, labels)

    def grad_scaler(self, *args: Any, **kwargs: Any) -> Any:
        return _grad_scaler(*args, **kwargs)

    def has_conditionally_used_parameters(self, model: Any) -> bool:
        return _has_conditionally_used_parameters(model)

    def is_distributed_module(self, model: Any) -> bool:
        return _is_distributed_module(model)

    def mixed_precision_dtype(self, *args: Any, **kwargs: Any) -> Any:
        return mixed_precision_dtype(*args, **kwargs)

    def model_max_positions(self, model: Any) -> Any:
        return _model_max_positions(model)

    def model_vocab_size(self, model: Any) -> Any:
        return _model_vocab_size(model)

    def moe_layers(self, model: Any) -> Any:
        return _moe_layers(model)

    def move_batch(self, *args: Any, **kwargs: Any) -> Any:
        return _move_batch(*args, **kwargs)

    def prefetch_to_device(self, *args: Any, **kwargs: Any) -> Any:
        return prefetch_to_device(*args, **kwargs)

    def supervised_token_count(self, *args: Any, **kwargs: Any) -> Any:
        return supervised_token_count(*args, **kwargs)

    def unwrap_model(self, model: Any) -> Any:
        return unwrap_model(model)

    def window_loss_tally_class(self) -> Any:
        return _WindowLossTally

    def wrap_fsdp(self, *args: Any, **kwargs: Any) -> Any:
        return wrap_fsdp(*args, **kwargs)


class Trainer(
    _TrainerSetupMixin,
    _TrainerWindowMixin,
    _TrainerOptimizerMixin,
    _TrainerScheduleMixin,
    _TrainerCheckpointMixin,
):
    """Stateful distributed causal language model trainer."""

    _deps: TrainerDependencies = _TrainerDependencies()


def train_from_config(
    config: nexusConfig | TrainingConfig | Mapping[str, Any] | str | Path,
    *,
    dataset: Dataset[Any] | IterableDataset[Any] | None = None,
    tokenizer: Any | None = None,
    model: nn.Module | None = None,
    resume: bool = False,
    reset_step: bool = False,
    trusted: bool = False,
    **trainer_kwargs: Any,
) -> TrainingResult:
    """Load YAML config and run a practical training loop.

    ``reset_step`` starts a new phase from a resumed checkpoint: weights and
    optimizer come from it, while step, token count, and schedule restart from scratch.
    """

    if isinstance(config, (str, Path)):
        nexus_config = load_config(config)
    elif isinstance(config, nexusConfig):
        nexus_config = config
    elif isinstance(config, TrainingConfig):
        if model is None or not hasattr(model, "config"):
            raise ValueError(
                "a model with a model config is required when config is TrainingConfig"
            )
        nexus_config = nexusConfig(model=cast(ModelConfig, model.config), training=config)
    else:
        nexus_config = nexusConfig.from_dict(dict(config))
    from training.accelerator import speed_preset_enabled

    fast_path: Any | None = None
    accelerate: Any = None
    preset: Any | None = None
    profile: Any | None = None
    if speed_preset_enabled(nexus_config.training.speed_preset):
        from training.accelerator import (
            accelerate,
            apply_speed_preset,
            configure_cuda_allocator,
            detect_hardware,
            resolve_preset,
        )

        configure_cuda_allocator()
        profile = detect_hardware(trainer_kwargs.get("device"))
        preset = resolve_preset(nexus_config.training.speed_preset, profile)
        nexus_config = cast(
            nexusConfig,
            apply_speed_preset(nexus_config, preset=preset, profile=profile),
        )
    selected_model = model
    if selected_model is None:
        set_seed(nexus_config.training.seed, trainer_kwargs.get("device"))
        selected_model = nexusForCausalLM(nexus_config.model)
    if dataset is None:
        raise ValueError("dataset is required for training")
    if tokenizer is not None:
        model_vocab = getattr(nexus_config.model, "vocab_size", None)
        tokenizer_vocab = getattr(tokenizer, "vocab_size", None)
        if (
            isinstance(model_vocab, int)
            and isinstance(tokenizer_vocab, int)
            and tokenizer_vocab > model_vocab
        ):
            raise ValueError(
                f"tokenizer vocab_size ({tokenizer_vocab}) exceeds the model vocab_size "
                f"({model_vocab}); retrain the tokenizer with vocab_size <= {model_vocab} "
                "or raise the model's vocab_size"
            )
    trainer = Trainer(
        selected_model,
        nexus_config,
        tokenizer=tokenizer,
        **trainer_kwargs,
    )
    if preset is not None and accelerate is not None:
        fast_path = accelerate(trainer, preset=preset, profile=profile)
    result = trainer.train(dataset, resume=resume, reset_step=reset_step, trusted=trusted)
    if fast_path is not None:
        result.speed = fast_path.report()
    return result


def close_distributed() -> None:
    destroy_distributed()


__all__ = [
    "Trainer",
    "TrainerConfig",
    "TrainingResult",
    "TrainingState",
    "autocast_context",
    "build_optimizer",
    "build_scheduler",
    "close_distributed",
    "mixed_precision_dtype",
    "supervised_token_count",
    "train_from_config",
    "unwrap_model",
]
