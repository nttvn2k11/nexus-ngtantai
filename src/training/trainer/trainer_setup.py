r"""Prepare model, dataloader, device, and parallelism for Trainer."""

from __future__ import annotations

from collections.abc import Mapping, Sized
from typing import Any, cast

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler

from model.config import TrainingConfig, nexusConfig
from model.moe.moe import MoEMLP
from model.ssm import StateSpaceBlock
from training.checkpoint import CheckpointManager
from training.dataset import collate_packed_sequences, create_dataloader
from training.distributed import (
    DistributedEnvironment,
    enable_activation_checkpointing,
    get_default_device,
    initialize_distributed,
    set_seed,
)
from training.trainer.trainer_state import _TrainerState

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


from training.trainer.trainer_support import (
    TrainingState,
)

TrainerConfig = TrainingConfig


def _is_distributed_module(model: nn.Module) -> bool:
    for wrapper in (FullyShardedDataParallel, DistributedDataParallel):
        if isinstance(wrapper, type) and isinstance(model, wrapper):
            return True
    return False


def _has_conditionally_used_parameters(model: nn.Module) -> bool:
    r"""
    Report whether some parameters of ``model`` may not receive a gradient at a step.

    A sparse mixture-of-experts block only runs the experts that tokens are routed
    to, and a hybrid state-space layer has no feed-forward at all. Both can leave
    a subset of parameters legitimately absent from the autograd graph at any step,
    and DDP must be told in advance — this cannot be detected afterwards, and the
    error it raises is a hang or a divergence rather than a diagnosis.

    """

    return any(isinstance(module, (MoEMLP, StateSpaceBlock)) for module in model.modules())


class _TrainerSetupMixin(_TrainerState):
    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig | nexusConfig | Mapping[str, Any] | None = None,
        *,
        tokenizer: Any | None = None,
        device: torch.device | str | None = None,
        distributed: DistributedEnvironment | None = None,
        optimizer: Optimizer | None = None,
        scheduler: LRScheduler | Any | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        log_fn: Any | None = None,
    ) -> None:
        if isinstance(config, nexusConfig):
            training_config = config.training
        elif isinstance(config, Mapping):
            training_config = TrainingConfig(**dict(config))
        else:
            training_config = config or TrainingConfig()
        self.config = training_config
        if training_config.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if training_config.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.tokenizer = tokenizer
        self.log_fn = log_fn
        self._vocab_size_cache: int | None = None
        self._max_positions_cache: int | None = None
        self.device = torch.device(device) if device is not None else get_default_device()
        self.distributed = distributed or initialize_distributed()
        if (
            self.device.type == "cuda"
            and self.distributed.device is not None
            and self.distributed.device.type == "cuda"
        ):
            self.device = self.distributed.device
        set_seed(training_config.seed, self.device)
        model.to(self.device)
        self._compile_pending = False
        self.compile_status = "off"
        self.compile_verified: bool | None = None
        self.compile_error: str | None = None
        self._compile_checked = False
        self.autotune_report: dict[str, Any] | None = None
        self._autotuned = False
        if training_config.activation_checkpointing:
            if training_config.activation_checkpointing_moe_only:
                model = enable_activation_checkpointing(model, layers=self._deps.moe_layers(model))
            else:
                model = enable_activation_checkpointing(model)
        if training_config.compile_model:
            if (
                training_config.autotune_batch
                and not self.distributed.is_distributed
                and not training_config.fsdp_enable
            ):
                self._compile_pending = True
                self.compile_status = "deferred:autotune"
            else:
                from training.accelerator import compile_for_speed

                model, self.compile_status = compile_for_speed(
                    model,
                    mode=training_config.compile_mode,
                    dynamic=training_config.compile_dynamic,
                )
        if training_config.fsdp_enable:
            sharded = self._deps.wrap_fsdp(
                model,
                shard_grad_op=training_config.fsdp_shard_grad_op,
                mixed_precision=self._deps.mixed_precision_dtype(
                    training_config.mixed_precision, self.device
                ),
                device=self.device,
            )
            if sharded is model and self.distributed.is_distributed:
                raise RuntimeError(
                    "fsdp_enable is set but the model could not be wrapped in FSDP; "
                    "initialize a process group or disable fsdp_enable"
                )
            model = sharded
        elif self.distributed.is_distributed and not self._deps.is_distributed_module(model):
            if self._deps.distributed_data_parallel() is None:
                raise RuntimeError(
                    "DistributedDataParallel is unavailable but a multi-rank environment "
                    "was detected; refusing to train unsharded model copies"
                )
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            output_device = self.device.index if self.device.type == "cuda" else None
            model = self._deps.distributed_data_parallel()(
                model,
                device_ids=device_ids,
                output_device=output_device,
                broadcast_buffers=False,
                find_unused_parameters=self._deps.has_conditionally_used_parameters(model),
            )
        self.model = model
        if optimizer is not None and not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be a torch.optim.Optimizer")
        self.optimizer = (
            optimizer
            if optimizer is not None
            else self._deps.build_optimizer(self.model, training_config)
        )
        if not self.optimizer.param_groups or not any(
            parameter.requires_grad
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        ):
            raise ValueError("optimizer must contain at least one trainable parameter")
        if (
            scheduler is not None
            and getattr(scheduler, "optimizer", self.optimizer) is not self.optimizer
        ):
            raise ValueError("scheduler must be configured with the supplied optimizer")
        self.scheduler = (
            scheduler
            if scheduler is not None
            else self._deps.build_scheduler(self.optimizer, training_config)
        )
        self._scheduler_max_steps: int | None = (
            None if scheduler is not None else training_config.max_steps
        )
        self._schedule_anchor: tuple[int, float] | None = None
        self._supervised_count_model: nn.Module | None = None
        self._supervised_count_supported = False
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(
            training_config.checkpoint_dir
        )
        self.state = TrainingState()
        self._last_saved_step = -1
        self._last_logged_step = -1
        self._model_in_train_mode: bool | None = None
        self._fsdp_wrapped: bool | None = None
        self._route_bias_layers: list[nn.Module] | None = None
        fp16_amp = (
            training_config.mixed_precision.lower() in {"fp16", "float16", "amp"}
            and self.device.type == "cuda"
        )
        self.scaler = (
            self._deps.grad_scaler(fp16_amp, fsdp=True)
            if fp16_amp and self._wrapped_in_fsdp()
            else self._deps.grad_scaler(fp16_amp)
        )
        self._tally_supported: bool | None = None
        self._loader_dataset: Dataset[Any] | IterableDataset[Any] | None = None
        self._loader_generator: torch.Generator | None = None
        self._loader_sampler: Sampler[Any] | None = None

    def _model_takes_supervised_count(self) -> bool:
        r"""
        Whether the model's forward takes a supervised target count.

        The answer is cached per model: the signature is probed once, not per
        microbatch, and re-queried when the model behind the wrapper changes.

        """

        inner = self._deps.unwrap_model(self.model)
        if inner is not self._supervised_count_model:
            self._supervised_count_model = inner
            self._supervised_count_supported = self._deps.accepts_supervised_count(inner)
        return self._supervised_count_supported

    def _new_loss_tally(self) -> Any | None:
        r"""
        Accumulator for the upcoming window, or ``None`` to read losses the eager way.

        The accumulator needs a ``float64`` accumulation variable that the backend
        actually adds, stacks, and can copy back. Where that isn't possible, the
        per-microbatch eager read still holds: it costs one device synchronization
        per microbatch, which is free on CPU and not worth breaking a run on a
        backend missing that operation.

        """

        if self._tally_supported is None:
            try:
                probe = self._deps.window_loss_tally_class()(self.device)
                probe.add(torch.ones((), device=self.device), 1)
                self._tally_supported = probe.read() == (1.0, 1, 0)
            except (RuntimeError, TypeError, ValueError):
                self._tally_supported = False
        return self._deps.window_loss_tally_class()(self.device) if self._tally_supported else None

    @property
    def global_step(self) -> int:
        return self.state.global_step

    @property
    def learning_rate(self) -> float:
        values = self.scheduler.get_last_lr() if self.scheduler is not None else []
        return float(values[0]) if values else float(self.optimizer.param_groups[0]["lr"])

    def _vocab_size(self) -> int:
        r"""Determine the vocabulary size once instead of per microbatch."""

        if self._vocab_size_cache is None:
            self._vocab_size_cache = self._deps.model_vocab_size(self.model)
        return self._vocab_size_cache

    def _max_positions(self) -> int | None:
        if self._max_positions_cache is None:
            self._max_positions_cache = self._deps.model_max_positions(self.model) or 0
        return self._max_positions_cache or None

    def _check_context_length(self, input_ids: torch.Tensor) -> None:
        r"""
        Reject a microbatch whose positions the model cannot represent.

        Long-context training silently produces garbage when a packed sequence is
        longer than the configured context, so the mismatch is reported along with
        the batch length instead of surfacing as a slowly collapsing loss.

        """

        limit = self._max_positions()
        if limit is None:
            return
        sequence_length = int(input_ids.size(-1))
        if sequence_length > limit:
            raise ValueError(
                f"training batch of {sequence_length} positions exceeds the model context "
                f"length of {limit}; pack with a shorter sequence_length"
            )

    def _prefetch_options(self, num_workers: int) -> dict[str, Any]:
        r"""
        ``prefetch_factor`` for the loader, only when the loader really has workers.

        Workers pack and collate batches on a separate process; the prefetch depth
        is how many batches they prepare ahead. ``DataLoader`` rejects this argument
        with ``num_workers=0``, so it is passed as an option rather than a
        keyword that is always present.

        """

        if num_workers <= 0:
            return {}
        return {"prefetch_factor": self.config.prefetch_factor}

    def _loader(
        self,
        dataset: Dataset[Any] | IterableDataset[Any],
        *,
        keep_state: bool = True,
        num_workers: int | None = None,
        pin_memory: bool | None = None,
    ) -> DataLoader[Any]:
        r"""
        Build a loader for a dataset.

        ``num_workers``/``pin_memory`` only override the config for a one-off use —
        autotune pulls a sample batch without wanting to fork workers or hold the
        real loader's state.

        """

        workers = self.config.num_workers if num_workers is None else num_workers
        pinned = self.device.type == "cuda" if pin_memory is None else pin_memory
        self._configure_dataset(dataset)
        persistent_workers = (
            keep_state and workers > 0 and not callable(getattr(dataset, "set_epoch", None))
        )
        if keep_state:
            self._loader_dataset = dataset
        if isinstance(dataset, IterableDataset):
            if keep_state:
                self._loader_generator = None
                self._loader_sampler = None
            return create_dataloader(
                dataset,
                batch_size=self.config.batch_size,
                num_workers=workers,
                pin_memory=pinned,
                persistent_workers=persistent_workers,
                prefetch_factor=self.config.prefetch_factor,
            )
        sampler: Sampler[Any] | None = None
        if self.distributed.is_distributed and hasattr(dataset, "__len__"):
            from torch.utils.data.distributed import DistributedSampler

            sampler = DistributedSampler(
                dataset,
                num_replicas=self.distributed.world_size,
                rank=self.distributed.rank,
                shuffle=True,
                seed=self.config.seed,
                drop_last=False,
            )
            sampler.set_epoch(self.state.epoch)
        order_generator: torch.Generator | None = None
        if sampler is None:
            order_generator = torch.Generator()
            order_generator.manual_seed(self.config.seed + self.state.epoch)
            from torch.utils.data import RandomSampler

            sampler = RandomSampler(cast("Sized", dataset), generator=order_generator)
        base_generator = torch.Generator()
        base_generator.manual_seed(self.config.seed + self.state.epoch)
        if keep_state:
            self._loader_generator = order_generator
            self._loader_sampler = sampler
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            sampler=sampler,
            shuffle=False,
            generator=base_generator,
            num_workers=workers,
            pin_memory=pinned,
            persistent_workers=persistent_workers,
            collate_fn=collate_packed_sequences,
            **self._prefetch_options(workers),
        )

    def _prepare_loader_epoch(self, loader: DataLoader[Any], epoch: int) -> None:
        r"""
        Point an existing loader at the next epoch.

        The loader is built once and reused across epochs, so its workers keep a
        copy of the dataset they forked at the first epoch instead of re-copying
        the corpus every epoch -- that copy is the cost ``persistent_workers``
        exists to avoid, and rebuilding the loader throws that benefit away.

        The epoch order is still a pure function of ``(seed, epoch)``: the shuffle
        generator is reseeded to exactly the value a freshly built loader would
        use, and the distributed sampler is told the epoch. The shuffle generator
        is separate from the loader generator, so the draw used to seed workers
        cannot skew the permutation -- resumed and uninterrupted runs see the same
        examples in the same order.

        """

        dataset = self._loader_dataset
        if dataset is not None:
            self._configure_dataset(dataset)
        generator = self._loader_generator
        if generator is not None:
            generator.manual_seed(self.config.seed + epoch)
        sampler = self._loader_sampler
        set_epoch = getattr(sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

    def _configure_dataset(self, dataset: Dataset[Any] | IterableDataset[Any]) -> None:
        r"""
        Expose the rank, world size, and epoch that a streaming dataset must use.

        A streaming dataset cannot read the process group environment on its own,
        and a dataset holding a stale rank value will either double the corpus on
        every rank or, with a stale epoch, replay an identical stream.

        """

        set_epoch = getattr(dataset, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(self.state.epoch)
        if not self.distributed.is_distributed:
            return
        for attribute in ("rank", "world_size"):
            if hasattr(dataset, attribute):
                setattr(dataset, attribute, getattr(self.distributed, attribute))
