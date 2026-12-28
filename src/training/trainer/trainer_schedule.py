"""Trainer training loop, accumulation schedule, and epoch."""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, IterableDataset

from model.config import TrainingConfig
from model.moe.moe import MoEMLP
from model.ssm import StateSpaceBlock
from training.checkpoint import load_checkpoint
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
    TrainingResult,
)

TrainerConfig = TrainingConfig


def _is_distributed_module(model: nn.Module) -> bool:
    for wrapper in (FullyShardedDataParallel, DistributedDataParallel):
        if isinstance(wrapper, type) and isinstance(model, wrapper):
            return True
    return False


def _has_conditionally_used_parameters(model: nn.Module) -> bool:
    """Whether some parameters of ``model`` may not receive gradients on a given step.

    A sparse mixture-of-experts block only runs the experts tokens are routed to,
    and a hybrid state-space layer has no feed-forward at all. Both cause a valid
    subset of parameters to be missing from the autograd graph on any step, and DDP
    must be told ahead of time -- this cannot be detected afterward, and the error
    it throws is a hang or a mismatch rather than a diagnosis.
    """

    return any(isinstance(module, (MoEMLP, StateSpaceBlock)) for module in model.modules())


class _TrainerScheduleMixin(_TrainerState):
    def _finalize(self, checkpoints: list[Path]) -> TrainingResult:
        """Write end checkpoint so a finished run can always resume."""

        if (
            self.config.save_final_checkpoint
            and self.state.global_step > 0
            and self.state.global_step != self._last_saved_step
        ):
            checkpoints.append(self.save_checkpoint())
        return self._result(checkpoints)

    def _finish_batch_stream(self, stream: Any, checkpoints: list[Path]) -> TrainingResult:
        """Close prefetch stream then finish run.

        A ``return`` inside the loop skips the close-after-loop, letting the prefetch
        thread keep running until the generator is garbage collected -- meanwhile the run
        has already reported done. Close explicitly here so run shutdown does not depend
        on the garbage collector.
        """

        close = getattr(stream, "close", None)
        if callable(close):
            close()
        return self._finalize(checkpoints)

    def _current_multiplier(self) -> float:
        """Learning rate currently in effect, relative to peak.

        Read from the optimizer, not the schedule: after resume, the optimizer keeps the
        level the last step ran at, i.e. the level the run actually reached, regardless
        of what the schedule says it should be.
        """

        groups = self.optimizer.param_groups
        if not groups:
            return 1.0
        base = self.scheduler.base_lrs[0] if getattr(self.scheduler, "base_lrs", None) else 0.0
        current = float(groups[0].get("lr", base))
        if base <= 0.0:
            return 1.0
        return current / float(base)

    def _rebuild_schedule(self, limit: int) -> None:
        """Rebuild schedule for ``limit`` steps, keeping current learning rate.

        The rebuilt schedule starts from an anchor point, so the learning rate of the
        current run step does not shift; only the decay ahead of it changes. Step count
        and learning rate are carried over, since the rebuilt scheduler restarts its
        counter from 0 and would otherwise warm up the run again.
        """

        previous = self.scheduler
        step = int(getattr(previous, "last_epoch", 0) or 0)
        prev_base_lrs = list(getattr(previous, "base_lrs", []))
        multipliers: list[float] = []
        for index, group in enumerate(self.optimizer.param_groups):
            prev_base = float(prev_base_lrs[index]) if index < len(prev_base_lrs) else 0.0
            current = float(group.get("lr", prev_base))
            multipliers.append(current / prev_base if prev_base > 0.0 else 1.0)
        anchor = self._schedule_anchor
        self.scheduler = self._deps.build_scheduler(
            self.optimizer,
            self.config,
            max_steps=limit,
            min_lr_ratio=self.config.min_lr_ratio,
            anchor_step=None if anchor is None else anchor[0],
            anchor_value=None if anchor is None else anchor[1],
        )
        self.scheduler.last_epoch = step
        self.scheduler._step_count = int(getattr(previous, "_step_count", 1) or 1)
        self.scheduler._is_initial = False
        new_base_lrs = list(getattr(self.scheduler, "base_lrs", []))
        for index, group in enumerate(self.optimizer.param_groups):
            base = float(new_base_lrs[index]) if index < len(new_base_lrs) else 0.0
            mult = multipliers[index] if index < len(multipliers) else 1.0
            group["lr"] = base * mult
        if hasattr(self.scheduler, "_last_lr"):
            self.scheduler._last_lr = [group["lr"] for group in self.optimizer.param_groups]
        self._scheduler_max_steps = limit

    def _apply_horizon(self, limit: int) -> None:
        """Take ``limit`` as schedule horizon.

        A larger horizon anchored at the step the run has reached means the learning
        rate does not jump: the same step would correspond to a different point on the
        cosine curve drawn over the new horizon, and a run that has decayed to a quarter
        of peak would be pushed back up to five-eighths peak. The anchor is kept in
        training state, so the continuation survives checkpoint and subsequent resume.
        """

        if self._scheduler_max_steps is None or limit == self._scheduler_max_steps:
            return
        step = int(getattr(self.scheduler, "last_epoch", 0) or 0)
        warmup = min(self.config.warmup_steps, limit)
        if step >= warmup:
            self._schedule_anchor = (step, self._current_multiplier())
        self._rebuild_schedule(limit)

    def _adopt_checkpoint_schedule(self, metadata: Any, limit: int) -> None:
        """Continue the schedule the checkpoint was written under.

        The checkpoint says what horizon its schedule was drawn on. When the run gets a
        different horizon, the learning rate of the current step must stay put: a cosine
        on the new horizon maps that same step to a different point on the curve, so the
        learning rate would shift -- up, when the horizon grows -- losing precisely the
        anneal that widening was meant to achieve. Instead the schedule is anchored at
        the current step and uses the extra steps to decay further from there.
        """

        saved = getattr(metadata, "scheduler_metadata", None) or {}
        anchor = saved.get("anchor")
        if isinstance(anchor, (list, tuple)) and len(anchor) == 2:
            self._schedule_anchor = (int(anchor[0]), float(anchor[1]))
        saved_horizon = saved.get("total_steps")
        if saved_horizon is None:
            saved_horizon = self.config.max_steps
        step = int(getattr(self.scheduler, "last_epoch", 0) or 0)
        warmup = min(self.config.warmup_steps, limit)
        if int(saved_horizon) != limit:
            if step >= warmup:
                self._schedule_anchor = (step, self._current_multiplier())
            else:
                self._schedule_anchor = None
            self._rebuild_schedule(limit)
        elif self._schedule_anchor is not None:
            self._rebuild_schedule(limit)

    def _start_new_phase(self, limit: int) -> None:
        """Start a new phase from the checkpoint just loaded.

        Weights and optimizer come from the checkpoint; clock, token count, and schedule
        do not. A fine-tune phase runs its own warmup and its own cosine over its own
        step count, starting from its own peak, so the schedule is rebuilt rather than
        restored: state the checkpoint carries belongs to the phase that wrote it, and
        its step counter would anchor the new phase's warmup to the old run's step count
        -- that's how a phase asking for a 3e-4 peak ends up running at 1.4e-5, twenty
        times lower.
        """

        state = self.state
        state.global_step = 0
        state.epoch = 0
        state.batches_in_epoch = 0
        state.min_epoch_batches = 0
        state.tokens_seen = 0
        state.total_loss = 0.0
        state.total_tokens = 0
        state.skipped_steps = 0
        state.non_finite_losses = 0
        state.last_grad_norm = 0.0
        self._last_logged_step = -1
        self._last_saved_step = -1
        self._schedule_anchor = None
        peak = float(self.config.learning_rate)
        for group in self.optimizer.param_groups:
            if "initial_lr" in group:
                group["initial_lr"] = peak
            group["lr"] = peak
        self.scheduler = self._deps.build_scheduler(
            self.optimizer,
            self.config,
            max_steps=limit,
            min_lr_ratio=self.config.min_lr_ratio,
        )
        self._scheduler_max_steps = limit

    def train(
        self,
        dataset: Dataset[Any] | IterableDataset[Any],
        *,
        max_steps: int | None = None,
        resume: bool = False,
        checkpoint_every: int | None = None,
        eval_fn: Any | None = None,
        reset_step: bool = False,
        trusted: bool = False,
    ) -> TrainingResult:
        """Train until max_steps, dataset exhaustion, or asked to stop.

        ``reset_step`` starts a new phase from a resumed checkpoint: weights and optimizer
        come from it, while step, token count, and learning-rate schedule restart from
        scratch. A fine-tune phase runs its own warmup and its own cosine over its own
        step count, running at its own peak, which the checkpoint's peak need not match.
        """

        limit = max_steps if max_steps is not None else self.config.max_steps
        if limit <= 0:
            raise ValueError("max_steps must be positive")
        if reset_step and not resume:
            raise ValueError("reset_step needs a checkpoint to reset from")
        if (
            not resume
            and self.state.global_step == 0
            and self._scheduler_max_steps is not None
            and limit != self._scheduler_max_steps
        ):
            self._schedule_anchor = None
            self._rebuild_schedule(limit)
        replay_batches = 0
        if resume:
            try:
                result = load_checkpoint(
                    self._checkpoint_module(),
                    checkpoint_dir=self.checkpoint_manager.checkpoint_dir,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    load_scheduler=not reset_step,
                    allow_new_learning_rate=reset_step,
                    trusted=trusted,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"resume checkpoint does not exist: {self.checkpoint_manager.checkpoint_dir}"
                ) from exc
            else:
                self._apply_metadata(result.metadata)
                self._restore_training_state(result.training_state, reset_step=reset_step)
                if reset_step:
                    self._start_new_phase(limit)
                else:
                    self._adopt_checkpoint_schedule(result.metadata, limit)
                replay_batches = self.state.batches_in_epoch
        if self._scheduler_max_steps is not None and limit != self._scheduler_max_steps:
            self._apply_horizon(limit)
        interval = (
            checkpoint_every if checkpoint_every is not None else self.config.save_every_steps
        )
        checkpoints: list[Path] = []
        self.model.train()
        self._model_in_train_mode = True
        self._require_epoch_budget(dataset)
        self._maybe_autotune(dataset, limit)
        self._ensure_compiled(dataset)
        loader: DataLoader[Any] | None = None
        while self.state.global_step < limit:
            epoch = self.state.epoch
            if loader is None or isinstance(dataset, IterableDataset):
                loader = self._loader(dataset)
            else:
                self._prepare_loader_epoch(loader, epoch)
            sampler = getattr(loader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            epoch_budget = self._epoch_budget(dataset)
            batches_this_epoch = 0
            batches_available = 0
            replayed_this_epoch = 0
            window_batches: list[Mapping[str, Any]] = []
            batch_stream = self._deps.prefetch_to_device(
                loader,
                self.device,
                self.config.prefetch_batches or 0,
            )
            for batch in batch_stream:
                batches_available += 1
                if replay_batches > 0:
                    replay_batches -= 1
                    replayed_this_epoch += 1
                    self.state.batches_in_epoch = replayed_this_epoch + batches_this_epoch
                    continue
                if limit > 0 and self.state.global_step >= limit:
                    return self._finish_batch_stream(batch_stream, checkpoints)
                if epoch_budget is not None and (
                    replayed_this_epoch + batches_this_epoch >= epoch_budget
                ):
                    break
                batches_this_epoch += 1
                self.state.batches_in_epoch = replayed_this_epoch + batches_this_epoch
                window_batches.append(batch)
                if isinstance(batch, Mapping):
                    input_ids = batch.get("input_ids")
                    if isinstance(input_ids, torch.Tensor):
                        self.state.tokens_seen += input_ids.numel()
                if len(window_batches) < self.config.gradient_accumulation_steps:
                    continue
                self._train_window(window_batches)
                window_batches = []
                window_loss = self.state.running_loss / max(1, self.state.running_examples)
                if not self.optimizer_step():
                    continue
                if self._after_step(
                    window_loss,
                    interval=interval,
                    limit=limit,
                    checkpoints=checkpoints,
                    eval_fn=eval_fn,
                ):
                    return self._finish_batch_stream(batch_stream, checkpoints)
            close_stream = getattr(batch_stream, "close", None)
            if callable(close_stream):
                close_stream()
            if (
                self.distributed.is_distributed
                and epoch_budget is not None
                and batches_available < epoch_budget
            ):
                raise RuntimeError(
                    f"the training stream ended after {batches_available} microbatches, "
                    f"short of the epoch budget of {epoch_budget}; under distributed "
                    "training every rank must walk the same number of microbatches, so "
                    "lower training.max_batches_per_epoch, raise training.batch_size, or "
                    "add more data"
                )
            if batches_this_epoch == 0 and replay_batches == 0 and batches_available == 0:
                break
            if window_batches:
                self._train_window(window_batches)
                window_batches = []
            if self._close_accumulation_window(
                interval=interval,
                limit=limit,
                checkpoints=checkpoints,
                eval_fn=eval_fn,
            ):
                return self._finalize(checkpoints)
            self._share_epoch_budget(dataset, replayed_this_epoch + batches_this_epoch)
            self.state.epoch = epoch + 1
            self.state.batches_in_epoch = 0
        return self._finalize(checkpoints)

    def _result(self, checkpoints: list[Path]) -> TrainingResult:
        loss = (
            self.state.total_loss / self.state.total_tokens if self.state.total_tokens > 0 else None
        )
        return TrainingResult(
            global_step=self.state.global_step,
            tokens_seen=self.state.tokens_seen,
            loss=loss,
            elapsed_seconds=time.perf_counter() - self.state.started_at,
            checkpoints=checkpoints,
            epochs=self.state.epoch,
            skipped_steps=self.state.skipped_steps,
            non_finite_losses=self.state.non_finite_losses,
        )
