"""Save/restore checkpoint and training state of Trainer."""

from __future__ import annotations

import math
import random
import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.utils.data import Dataset, IterableDataset

from model.config import TrainingConfig
from model.moe.moe import MoEMLP
from model.ssm import StateSpaceBlock
from training.checkpoint import CheckpointMetadata
from training.distributed import (
    is_main_process,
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


class _TrainerCheckpointMixin(_TrainerState):
    def save_checkpoint(
        self,
        *,
        metadata: Mapping[str, Any] | CheckpointMetadata | None = None,
    ) -> Path:
        path = self.checkpoint_manager.save(
            self._checkpoint_module(),
            step=self.state.global_step,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            tokenizer=self.tokenizer,
            metadata=metadata,
            sequence_length=self.config.sequence_length,
            data_mixture_version=self.config.data_mixture_version,
            seed=self.config.seed,
            epoch=self.state.epoch,
            tokens_seen=self.state.tokens_seen,
            training_state=self._training_state(),
            extra={
                "global_step": self.state.global_step,
                "epoch": self.state.epoch,
                "tokens_seen": self.state.tokens_seen,
                "batches_in_epoch": self.state.batches_in_epoch,
                "min_epoch_batches": self.state.min_epoch_batches,
                "skipped_steps": self.state.skipped_steps,
                "non_finite_losses": self.state.non_finite_losses,
            },
        )
        self._last_saved_step = self.state.global_step
        if is_main_process():
            self.checkpoint_manager.prune()
        return path

    def _checkpoint_module(self) -> nn.Module:
        """Module whose state dict is the checkpoint exchange format.

        ``torch.compile`` wraps the original module in ``OptimizedModule`` and renames
        state dict keys to ``_orig_mod.*``; DDP adds ``module.``. Both are wrappers of
        the run, not part of the weights, so checkpoint is written and read through the
        inner module — otherwise a run with compile enabled would produce a checkpoint
        that ``evaluate`` or ``from_checkpoint`` cannot read, and resuming a non-compile
        run from it cannot either.

        FSDP is the exception: the sharded state dict only goes through the wrapper, and
        its own gather is what rebuilds the full vector.
        """

        if self._wrapped_in_fsdp():
            return self.model
        return self._deps.unwrap_model(self.model)

    def _training_state(self) -> dict[str, Any]:
        """Collect state a resumed run needs to continue alongside the stream.

        Gradients are intentionally absent: a checkpoint never records gradients of an
        open accumulation window, so a new window that fills partially will be dropped
        on resume instead of being applied as a partial update.
        """

        state: dict[str, Any] = {
            "global_step": self.state.global_step,
            "epoch": self.state.epoch,
            "batches_in_epoch": self.state.batches_in_epoch,
            "min_epoch_batches": self.state.min_epoch_batches,
            "tokens_seen": self.state.tokens_seen,
            "total_loss": self.state.total_loss,
            "total_tokens": self.state.total_tokens,
            "skipped_steps": self.state.skipped_steps,
            "non_finite_losses": self.state.non_finite_losses,
            "torch_rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
        }
        if self.scaler is not None:
            state["scaler_state"] = self.scaler.state_dict()
        if torch.cuda.is_available():
            state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
        if self._schedule_anchor is not None:
            state["schedule_anchor"] = [
                int(self._schedule_anchor[0]),
                float(self._schedule_anchor[1]),
            ]
        if self._autotuned:
            state["tuned_batch_size"] = int(self.config.batch_size)
            state["tuned_gradient_accumulation_steps"] = int(
                self.config.gradient_accumulation_steps
            )
        return state

    def _restore_training_state(
        self,
        training_state: Mapping[str, Any] | None,
        *,
        reset_step: bool = False,
    ) -> None:
        """Restore counters and RNG streams attached to a checkpoint.

        ``_apply_metadata`` has already handled step, epoch, and token counters from
        portable JSON metadata, so here we only take state metadata does not carry.
        """

        if not training_state:
            return
        state = self.state
        if not state.batches_in_epoch:
            state.batches_in_epoch = int(training_state.get("batches_in_epoch", 0))
        if not state.min_epoch_batches:
            state.min_epoch_batches = int(training_state.get("min_epoch_batches", 0))
        state.total_loss = float(training_state.get("total_loss", state.total_loss))
        state.total_tokens = int(training_state.get("total_tokens", state.total_tokens))
        if not state.skipped_steps:
            state.skipped_steps = int(training_state.get("skipped_steps", 0))
        anchor = training_state.get("schedule_anchor")
        if isinstance(anchor, (list, tuple)) and len(anchor) == 2:
            self._schedule_anchor = (int(anchor[0]), float(anchor[1]))
        tuned_batch = training_state.get("tuned_batch_size")
        tuned_accumulation = training_state.get("tuned_gradient_accumulation_steps")
        if (
            isinstance(tuned_batch, int)
            and not isinstance(tuned_batch, bool)
            and tuned_batch > 0
            and isinstance(tuned_accumulation, int)
            and not isinstance(tuned_accumulation, bool)
            and tuned_accumulation > 0
        ):
            recorded = tuned_batch * tuned_accumulation
            configured = self.config.batch_size * self.config.gradient_accumulation_steps
            if recorded != configured:
                if reset_step:
                    self.autotune_report = {
                        "skipped": "configured effective batch differs from the checkpoint",
                        "effective_batch": configured,
                        "checkpoint_effective_batch": recorded,
                    }
                else:
                    raise ValueError(
                        f"checkpoint was tuned to batch_size={tuned_batch} x "
                        f"gradient_accumulation_steps={tuned_accumulation} "
                        f"(effective batch {recorded}), but the configured effective batch "
                        f"is {self.config.batch_size} x "
                        f"{self.config.gradient_accumulation_steps} = {configured}; resume "
                        "with the same effective batch or pass reset_step=True to start a "
                        "new phase with the configured split"
                    )
            else:
                self.config = replace(
                    self.config,
                    batch_size=tuned_batch,
                    gradient_accumulation_steps=tuned_accumulation,
                )
                self._autotuned = True
                self.autotune_report = {
                    "batch_size": tuned_batch,
                    "gradient_accumulation_steps": tuned_accumulation,
                    "effective_batch": recorded,
                    "restored": True,
                }
        if not state.non_finite_losses:
            state.non_finite_losses = int(training_state.get("non_finite_losses", 0))
        state.reset_accumulation()
        scaler_state = training_state.get("scaler_state")
        if self.scaler is not None and isinstance(scaler_state, Mapping):
            self.scaler.load_state_dict(dict(scaler_state))
        rng_state = training_state.get("torch_rng_state")
        if isinstance(rng_state, torch.Tensor):
            torch.set_rng_state(rng_state.detach().to(dtype=torch.uint8, device="cpu"))
        python_state = training_state.get("python_rng_state")
        if isinstance(python_state, tuple) and len(python_state) == 3:
            random.setstate(cast(Any, python_state))
        cuda_states = training_state.get("cuda_rng_state_all")
        if (
            isinstance(cuda_states, (list, tuple))
            and torch.cuda.is_available()
            and len(cuda_states) == torch.cuda.device_count()
        ):
            torch.cuda.set_rng_state_all(
                [state.detach().to(dtype=torch.uint8, device="cpu") for state in cuda_states]
            )

    def _apply_metadata(self, metadata: CheckpointMetadata) -> None:
        """Restore counters attached to the checkpoint."""

        extra = metadata.extra or {}
        self.state.global_step = int(metadata.step or extra.get("global_step") or 0)
        epoch = metadata.epoch or extra.get("epoch") or 0
        self.state.epoch = math.floor(float(epoch))
        tokens_seen = metadata.tokens_seen or extra.get("tokens_seen") or 0
        self.state.tokens_seen = int(tokens_seen)
        self.state.batches_in_epoch = int(extra.get("batches_in_epoch") or 0)
        self.state.min_epoch_batches = int(extra.get("min_epoch_batches") or 0)
        self.state.skipped_steps = int(extra.get("skipped_steps") or 0)
        self.state.non_finite_losses = int(extra.get("non_finite_losses") or 0)
        self._last_saved_step = int(extra.get("last_saved_step", metadata.step or 0))
        stored_mixture = metadata.data_mixture_version
        configured_mixture = self.config.data_mixture_version
        if is_main_process() and stored_mixture != configured_mixture:
            warnings.warn(
                f"resumed a checkpoint with data_mixture_version {stored_mixture!r} but the "
                f"configured data_mixture_version is {configured_mixture!r}; the data mixture "
                "may have changed since this checkpoint was written",
                stacklevel=2,
            )

    def resume(
        self,
        path: str | Path | None = None,
        *,
        reset_step: bool = False,
        trusted: bool = False,
    ) -> CheckpointMetadata:
        """Restore a checkpoint.

        ``reset_step`` starts a new phase from it: weights and optimizer come from
        the checkpoint, while step, token count, and schedule restart from scratch.
        """

        result = self.checkpoint_manager.load(
            self._checkpoint_module(),
            path=path,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            load_scheduler=not reset_step,
            allow_new_learning_rate=reset_step,
            trusted=trusted,
        )
        self._apply_metadata(result.metadata)
        self._restore_training_state(result.training_state, reset_step=reset_step)
        if reset_step:
            self._start_new_phase(self.config.max_steps)
        else:
            self._adopt_checkpoint_schedule(result.metadata, self.config.max_steps)
        return result.metadata

    def evaluate(self, dataset: Dataset[Any] | IterableDataset[Any]) -> dict[str, float]:
        modes = [(module, module.training) for module in self.model.modules()]
        self.model.eval()
        autocast = self._deps.autocast_context(self.device, self.config.mixed_precision)
        try:
            total_loss = 0.0
            valid_tokens = 0
            loader = self._loader(dataset, keep_state=False)
            with torch.no_grad(), autocast:
                for batch in loader:
                    tensors = self._deps.move_batch(batch, self.device)
                    input_ids = tensors["input_ids"]
                    labels = tensors.get("labels", input_ids)
                    count = self._deps.supervised_token_count(labels, tensors.get("segment_ids"))
                    if count <= 0:
                        if self._wrapped_in_fsdp():
                            self.model(
                                input_ids=input_ids,
                                attention_mask=tensors.get("attention_mask"),
                                segment_ids=tensors.get("segment_ids"),
                            )
                        continue
                    output = self.model(
                        input_ids=input_ids,
                        attention_mask=tensors.get("attention_mask"),
                        segment_ids=tensors.get("segment_ids"),
                        labels=labels,
                        return_logits=False,
                    )
                    loss = self._deps.extract_loss(output, input_ids, self._vocab_size(), labels)
                    total_loss += float(loss) * count
                    valid_tokens += count
            summed = self._deps.all_reduce_sum(
                torch.tensor([total_loss, float(valid_tokens)], dtype=torch.float64)
            )
            return {
                "loss": float(summed[0]) / max(1.0, float(summed[1])),
                "examples": float(summed[1]),
            }
        finally:
            for module, mode in modes:
                module.train(mode)
            self._model_in_train_mode = None
