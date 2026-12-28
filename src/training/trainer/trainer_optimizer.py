"""Build optimizer, scheduler, and gradient update step of Trainer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.utils.data import Dataset, IterableDataset

from model.config import TrainingConfig
from model.moe.moe import MoEMLP, update_route_biases
from model.ssm import StateSpaceBlock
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
    """Whether some parameters of ``model`` may not receive gradients on a given step.

    A sparse mixture-of-experts block only runs the experts tokens are routed to,
    and a hybrid state-space layer has no feed-forward at all. Both cause a valid
    subset of parameters to be missing from the autograd graph on any step, and DDP
    must be told ahead of time -- this cannot be detected afterward, and the error
    it throws is a hang or a mismatch rather than a diagnosis.
    """

    return any(isinstance(module, (MoEMLP, StateSpaceBlock)) for module in model.modules())


class _TrainerOptimizerMixin(_TrainerState):
    def optimizer_step(self, *, clip_grad_norm: float | None = None) -> bool:
        """Apply accumulated gradients and advance the scheduler one step.

        Returns ``True`` when an optimizer step is actually applied. A window with no
        supervised tokens, or non-finite gradients, reports ``False`` and leaves the
        scheduler and global step unchanged.
        """

        if self.state.accumulated_steps <= 0:
            return self._agree_on_step(False)
        if self.state.window_tokens <= 0:
            self.optimizer.zero_grad(set_to_none=True)
            self.state.reset_accumulation()
            self.state.skipped_steps += 1
            return self._agree_on_step(False)
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        maximum = self.config.clip_grad_norm if clip_grad_norm is None else clip_grad_norm
        grad_norm, finite = self._prepare_gradients(float(self.state.window_tokens), maximum)
        can_apply = self._agree_on_step(finite)
        if can_apply:
            self.state.last_grad_norm = grad_norm
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
            else:
                self.optimizer.step()
        if self.scaler is not None:
            self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.state.reset_accumulation()
        if not can_apply:
            self.state.skipped_steps += 1
            return False
        if self.scheduler is not None:
            self.scheduler.step()
        self.state.global_step += 1
        self._update_route_biases()
        return True

    def _agree_on_step(self, applied: bool) -> bool:
        """Make the "does this window apply?" decision consistent across all ranks.

        One rank opting out is enough to opt out everywhere, so the decision is the
        minimum across ranks.
        """

        if not self.distributed.is_distributed:
            return applied
        return bool(self._deps.all_reduce_min(1 if applied else 0))

    def _update_route_biases(self) -> None:
        """Shift MoE router bias opposite to the load the step just measured.

        Balance does not need aux-loss to fix the router with a bias instead of a
        gradient, so the correction belongs to the step: it is applied after the update
        it corrects, once per step, and never on a window whose gradients are dropped.
        In distributed training, counts are summed across ranks so every rank shifts bias
        from the same global load; otherwise replicated biases would drift apart.
        """

        reducer = self._deps.all_reduce_sum if self.distributed.is_distributed else None
        if self._route_bias_layers is None:
            self._route_bias_layers = self._deps.moe_layers(self.model)
        layers = cast("Sequence[MoEMLP]", self._route_bias_layers)
        self.state.route_bias_updates += update_route_biases(layers, reducer=reducer)

    def _log(self, message: Mapping[str, Any]) -> None:
        if not is_main_process():
            return
        if self.log_fn is not None:
            self.log_fn(dict(message))
        else:
            print(message, flush=True)

    def _after_step(
        self,
        window_loss: float,
        *,
        interval: int,
        limit: int,
        checkpoints: list[Path],
        eval_fn: Any | None,
    ) -> bool:
        """Log, evaluate, and save checkpoint after a real optimizer step.

        Returns ``True`` when the required step limit has been reached.
        """

        step = self.state.global_step
        if step <= 0:
            return False
        if (
            self.config.log_every_steps > 0
            and step % max(1, self.config.log_every_steps) == 0
            and step != self._last_logged_step
        ):
            self._log(
                {
                    "step": step,
                    "loss": self._deps.all_reduce_mean(window_loss),
                    "lr": self.learning_rate,
                    "tokens": self.state.tokens_seen,
                    "skipped_steps": self.state.skipped_steps,
                    "non_finite_losses": self.state.non_finite_losses,
                    "grad_norm": self.state.last_grad_norm,
                }
            )
            self._last_logged_step = step
        if (
            eval_fn is not None
            and self.config.eval_every_steps > 0
            and step % max(1, self.config.eval_every_steps) == 0
        ):
            eval_fn(self)
        if step >= limit or (interval > 0 and step % interval == 0):
            checkpoints.append(self.save_checkpoint())
        return limit > 0 and step >= limit

    def _close_accumulation_window(
        self,
        *,
        interval: int,
        limit: int,
        checkpoints: list[Path],
        eval_fn: Any | None,
    ) -> bool:
        """Apply the remaining accumulation window instead of discarding it."""

        if self.state.accumulated_steps <= 0:
            return False
        window_loss = self.state.running_loss / max(1, self.state.running_examples)
        if not self.optimizer_step():
            return False
        return self._after_step(
            window_loss,
            interval=interval,
            limit=limit,
            checkpoints=checkpoints,
            eval_fn=eval_fn,
        )

    def _epoch_budget(self, dataset: Any = None) -> int | None:
        """Limit microbatch count to keep all ranks in sync during an epoch.

        Streaming datasets cannot be buffered to equal lengths, so ranks reach epoch
        end at different points and disagree on how many all-reduce gradients an
        epoch contains. The configured limit applies from the first epoch; without it,
        the first epoch measured pins the shared budget.

        The first measured epoch is only safe once the budget exists. Before that, each
        rank exhausts its own shard, and since per-microbatch token consensus is itself
        a collective, two ranks entering it with different counts deadlocks the reduce.
        Map-style datasets can budget from their length, so no configured limit is ever
        needed; streaming datasets cannot, and are rejected instead of hanging.
        """

        configured = self.config.max_batches_per_epoch
        if configured is not None:
            return configured
        if self.state.min_epoch_batches > 0:
            return self.state.min_epoch_batches
        if not self.distributed.is_distributed or isinstance(dataset, IterableDataset):
            return None
        if not hasattr(dataset, "__len__"):
            return None
        world = max(1, int(self.distributed.world_size))
        batch = max(1, self.config.batch_size)
        return self._deps.all_reduce_min(max(1, len(dataset) // (world * batch)))  # type: ignore[arg-type]

    def _require_epoch_budget(self, dataset: Any) -> None:
        """Reject a streaming run where ranks cannot stay in sync.

        ``_epoch_budget`` returns ``None`` for an iterable dataset under more than one
        rank, meaning each rank exhausts its own shard and disagrees on how many
        collectives it has performed. DDP expresses this as a block in the reduce until
        the group timeout, reading as a hang rather than a config error, so it is raised
        here immediately.
        """

        if not self.distributed.is_distributed or self._epoch_budget(dataset) is not None:
            return
        raise ValueError(
            "streaming datasets need training.max_batches_per_epoch so every rank "
            "runs the same number of microbatches; without it the ranks reach the "
            "per-microbatch all-reduce a different number of times and deadlock"
        )

    def _share_epoch_budget(
        self,
        dataset: Dataset[Any] | IterableDataset[Any],
        epoch_batches: int,
    ) -> None:
        """Record the slowest rank's epoch length so later epochs still match.

        ``epoch_batches`` is the loader position in the epoch -- including replayed and
        trained batches -- since that is the quantity both the budget check and
        ``batches_in_epoch`` are measured by. If only *trained* batches are recorded,
        a resumed epoch would report ``budget - replay`` as epoch length, so every
        later epoch silently trains on the smaller of the two and shrinks further on
        each resume; a fully replayed epoch reports 0, wiping the shared budget and
        dragging step-sync along with it.
        """

        if not self.distributed.is_distributed or not isinstance(dataset, IterableDataset):
            return
        self.state.min_epoch_batches = self._deps.all_reduce_min(epoch_batches)

    def _autotune_skip_reason(
        self,
        dataset: Dataset[Any] | IterableDataset[Any],
        limit: int,
    ) -> str | None:
        if not isinstance(dataset, (Dataset, IterableDataset)):
            return "dataset is not a Dataset or IterableDataset"
        if self.distributed.is_distributed:
            return "distributed run"
        if self.config.fsdp_enable or self._wrapped_in_fsdp():
            return "fsdp run"
        if self.state.global_step > 0:
            return "resumed run"
        if limit < 8:
            return "run is shorter than 8 steps"
        if isinstance(dataset, IterableDataset):
            return "streaming dataset cannot be sampled without consuming it"
        return None

    def _sample_batch(
        self,
        dataset: Dataset[Any] | IterableDataset[Any],
    ) -> Mapping[str, Any] | None:
        """A sample batch from the dataset, via a stateless minimal loader.

        No workers and no pinned memory: probing and a trial compile run only need a
        few tensors of the right shape, so a full loader here would fork workers and
        drop them right away -- exactly the cost neither measurement is willing to pay.
        """

        loader = self._loader(dataset, keep_state=False, num_workers=0, pin_memory=False)
        try:
            batch = next(iter(loader))
        except StopIteration:
            return None
        return dict(batch) if isinstance(batch, Mapping) else None

    def _maybe_autotune(self, dataset: Dataset[Any] | IterableDataset[Any], limit: int) -> None:
        """Probe fastest microbatch, keeping effective batch size.

        Only runs when ``training.autotune_batch`` is on (preset ``max`` turns it on),
        and only at the start of a new run: a resumed run already carries the batch
        size the checkpoint sealed, so re-probing just wastes time and may change how
        work is split between two legs. Candidates are divisors of
        ``batch_size * gradient_accumulation_steps``, so accumulation is recomputed to
        the winning size while total microbatches per step stay unchanged.
        """

        if not self.config.autotune_batch or self._autotuned:
            return
        reason = self._autotune_skip_reason(dataset, limit)
        if reason is not None:
            self.autotune_report = {"skipped": reason}
            return
        effective = self.config.batch_size * self.config.gradient_accumulation_steps
        from training.accelerator import autotune_micro_batch, candidate_batches

        candidates = candidate_batches(effective)
        if len(candidates) < 2:
            self.autotune_report = {
                "skipped": "effective batch has a single divisor",
                "effective_batch": effective,
            }
            return
        template = self._sample_batch(dataset)
        if template is None:
            self.autotune_report = {"skipped": "dataset produced no usable batch"}
            return
        repeats, warmup = 2, 1
        result = autotune_micro_batch(
            self,
            template,
            candidates=candidates,
            repeats=repeats,
            warmup=warmup,
            device=self.device,
        )
        report: dict[str, Any] = {
            "effective_batch": effective,
            "tokens_per_second": result.tokens_per_second,
            "tried": dict(result.tried),
            "reason": result.reason,
            "repeats": repeats,
            "warmup": warmup,
            "probe_batches": 1,
        }
        if result.tried and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        winner = int(result.batch_size)
        if winner <= 0:
            report["batch_size"] = self.config.batch_size
            report["gradient_accumulation_steps"] = self.config.gradient_accumulation_steps
            self.autotune_report = report
            return
        self.config = replace(
            self.config,
            batch_size=winner,
            gradient_accumulation_steps=effective // winner,
        )
        self._autotuned = True
        report["batch_size"] = winner
        report["gradient_accumulation_steps"] = effective // winner
        self.autotune_report = report

    def _ensure_compiled(self, dataset: Dataset[Any] | IterableDataset[Any] | None = None) -> None:
        """Compile the model exactly once, after autotune has sealed batch shape.

        When ``dataset`` is provided, the just-compiled model runs a real window right
        here: ``torch.compile`` only builds the graph on the first forward, so backend
        errors only surface then -- mid-run and possibly after a checkpoint has been
        written. A failed probe falls back to eager: compile is an acceleration, not a
        correctness condition.
        """

        if not self._compile_pending and self.compile_status not in {"compiled", "already"}:
            return
        original: nn.Module | None = None
        if self._compile_pending:
            self._compile_pending = False
            from training.accelerator import compile_for_speed

            original = self.model
            compiled, status = compile_for_speed(
                self.model,
                mode=self.config.compile_mode,
                dynamic=self.config.compile_dynamic,
            )
            self.compile_status = status
            if status not in {"compiled", "already"}:
                return
            if status == "compiled":
                self.model = compiled
        if self._compile_checked or dataset is None:
            return
        if self.distributed.is_distributed or self._wrapped_in_fsdp():
            return
        if isinstance(dataset, IterableDataset):
            return
        self._compile_checked = True
        template = self._sample_batch(dataset)
        if template is None:
            return
        from training.accelerator import preflight_compiled

        verified, error = preflight_compiled(self, template, device=self.device)
        self.compile_verified = verified
        self.compile_error = error
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        if verified:
            return
        self.model = original if original is not None else self._deps.unwrap_model(self.model)
        self.compile_status = "skipped:compile-failed"
