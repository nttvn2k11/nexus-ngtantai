"""Trainer training step window (microbatch, accumulation, logging)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

import torch
from torch import nn

from model.config import TrainingConfig
from model.moe.moe import MoEMLP
from model.ssm import StateSpaceBlock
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


class _TrainerWindowMixin(_TrainerState):
    def train_step(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Run one microbatch and accumulate its gradients.

        A single microbatch is a one-step accumulation window, so this delegates to
        :meth:`_train_window`. It remains public for callers that drive the accumulation
        loop themselves; :meth:`train` buffers a whole window so auxiliary terms are
        normalized per microbatch rather than per token.
        """

        return self._train_window([batch])

    def _train_window(self, batches: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        """Run a full accumulation window and accumulate its gradients.

        The backward pass uses per-token cross-entropy plus per-microbatch auxiliary
        loss, instead of ``loss / gradient_accumulation_steps``. :meth:`optimizer_step`
        divides the window by the supervised token count it has seen, so the update is
        a token-weighted average cross-entropy. All auxiliary terms (MoE router balance,
        MTP, indexer) are already averages, so multiplying by the same token count gives
        ``sum(N_i * g_i) / sum(N_i)`` instead of ``mean(g_i)``; multiplying by
        ``window_tokens / num_microbatches`` leaves ``mean(g_i)`` after the step
        division.
        """

        if not self._model_in_train_mode:
            self.model.train()
            self._model_in_train_mode = True
        local: list[
            tuple[
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor | None,
                int,
            ]
        ] = []
        for batch in batches:
            input_ids = batch.get("input_ids")
            if input_ids is None:
                raise KeyError("batch must contain input_ids")
            labels = batch.get("labels", input_ids)
            segment_ids = batch.get("segment_ids")
            attention_mask = batch.get("attention_mask")
            self._check_context_length(input_ids)
            local.append(
                (
                    input_ids,
                    attention_mask,
                    labels,
                    segment_ids,
                    self._deps.supervised_token_count(labels, segment_ids),
                )
            )
        counts = [item[4] for item in local]
        global_counts = (
            self._deps.all_reduce_sum_many(counts) if self.distributed.is_distributed else counts
        )
        prepared: list[
            tuple[
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor | None,
                int,
                float,
                int,
            ]
        ] = []
        for (input_ids, attention_mask, labels, segment_ids, local_count), global_count in zip(
            local,
            global_counts,
            strict=True,
        ):
            weight = 1.0
            if local_count <= 0:
                if not self.distributed.is_distributed:
                    continue
                weight = 0.0
                anchor = input_ids.size(1) - 1
                if anchor == 0:
                    input_ids = torch.cat((input_ids, input_ids[:, :1]), dim=1)
                    labels = torch.cat((labels, input_ids[:, :1]), dim=1)
                    if attention_mask is not None:
                        attention_mask = torch.cat(
                            (attention_mask, torch.ones_like(attention_mask[:, :1])),
                            dim=1,
                        )
                    if segment_ids is not None:
                        segment_ids = torch.cat((segment_ids, segment_ids[:, :1]), dim=1)
                else:
                    labels = labels.clone()
                    if segment_ids is not None and anchor > 0:
                        opens_segment = bool(segment_ids[0, anchor] != segment_ids[0, anchor - 1])
                        if opens_segment:
                            same_segment = segment_ids[0, 1:] == segment_ids[0, :-1]
                            inside = same_segment.nonzero(as_tuple=True)[0]
                            if inside.numel():
                                anchor = int(inside[-1]) + 1
                            else:
                                segment_ids = segment_ids.clone()
                                segment_ids[0, anchor] = segment_ids[0, anchor - 1]
                    labels[0, anchor] = input_ids[0, anchor]
                local_count = 1
            prepared.append(
                (input_ids, attention_mask, labels, segment_ids, local_count, weight, global_count)
            )
        if not prepared:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        window_tokens = sum(item[6] for item in prepared)
        if self.distributed.is_distributed:
            world_size = getattr(self.distributed, "world_size", 1)
        else:
            world_size = 1
        aux_scale = window_tokens / (world_size * len(prepared))
        result = torch.zeros((), device=self.device, dtype=torch.float32)
        tally = self._new_loss_tally()
        no_sync = getattr(self.model, "no_sync", None)
        if not callable(no_sync):
            no_sync = None
        autocast = self._deps.autocast_context(self.device, self.config.mixed_precision)
        takes_supervised_count = self._model_takes_supervised_count()
        for index, prepared_batch in enumerate(prepared):
            (
                batch_ids,
                batch_mask,
                batch_labels,
                batch_segments,
                supervised,
                weight,
                global_count,
            ) = prepared_batch
            device_ids = batch_ids.to(self.device, non_blocking=True)
            device_labels = batch_labels.to(self.device, non_blocking=True)
            device_mask = (
                None if batch_mask is None else batch_mask.to(self.device, non_blocking=True)
            )
            device_segments = (
                None
                if batch_segments is None
                else batch_segments.to(self.device, non_blocking=True)
            )
            if self.state.accumulated_steps == 0:
                self.optimizer.zero_grad(set_to_none=True)
            accumulate: Any = (
                no_sync() if no_sync is not None and index + 1 < len(prepared) else nullcontext()
            )
            with accumulate, autocast:
                model_inputs: dict[str, Any] = {
                    "input_ids": device_ids,
                    "attention_mask": device_mask,
                    "segment_ids": device_segments,
                    "labels": device_labels,
                    "return_logits": False,
                }
                if takes_supervised_count:
                    model_inputs["supervised_count"] = supervised
                output = self.model(**model_inputs)
                reported, scaled = self._microbatch_loss(
                    output,
                    device_ids,
                    device_labels,
                    supervised=supervised,
                    weight=weight,
                    aux_scale=aux_scale,
                )
                if self.scaler is not None:
                    self.scaler.scale(scaled).backward()
                else:
                    scaled.backward()
            self.state.accumulated_steps += 1
            self.state.window_tokens += global_count
            report_count = supervised if weight > 0.0 else 0
            if tally is None:
                detached = float(reported.detach())
                if math.isfinite(detached):
                    self.state.running_loss += detached * report_count
                    self.state.running_examples += report_count
                    self.state.total_loss += detached * report_count
                    self.state.total_tokens += report_count
                else:
                    if report_count > 0:
                        self.state.non_finite_losses += 1
            else:
                tally.add(reported.detach(), report_count)
            result = reported.detach()
        if tally is not None:
            window_loss, window_examples, diverged = tally.read()
            self.state.running_loss += window_loss
            self.state.running_examples += window_examples
            self.state.total_loss += window_loss
            self.state.total_tokens += window_examples
            self.state.non_finite_losses += diverged
        return result

    def _microbatch_loss(
        self,
        output: Any,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        *,
        supervised: int,
        weight: float,
        aux_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(reported loss, scaled loss)`` for one microbatch.

        Reported loss is the number the run logs and averages; scaled loss is what is
        differentiated. A model that does not expose separate terms falls back to the
        old scaling applied to the combined loss.
        """

        ce_loss, aux_loss = self._deps.extract_ce_aux(output)
        if ce_loss is not None and aux_loss is not None:
            return ce_loss + aux_loss, (ce_loss * supervised + aux_loss * aux_scale) * weight
        loss = self._deps.extract_loss(output, input_ids, self._vocab_size(), labels)
        return loss, loss * supervised * weight

    def _gradient_tensors(self) -> list[torch.Tensor]:
        """Present gradients, built once per use.

        Each optimizer step touches the gradient vector several times (norm, finiteness
        check, scaling, clipping). Walking ``model.parameters()`` for each is an extra
        module tree traversal per task, so the list is built once and passed down.
        """

        return [
            parameter.grad for parameter in self.model.parameters() if parameter.grad is not None
        ]

    @staticmethod
    def _stacked_norms(gradients: Sequence[torch.Tensor], order: float) -> torch.Tensor | None:
        """Order-``order`` norm of each gradient, stacked into one tensor.

        Returns ``None`` when the torch build lacks a multi-tensor kernel or refuses
        these tensors; callers then fall back to per-parameter form.
        """

        try:
            foreach_norm = getattr(torch, "_foreach_norm", None)
            if foreach_norm is None:
                raise AttributeError("_foreach_norm unavailable")
            return torch.stack(foreach_norm(list(gradients), order))
        except (AttributeError, RuntimeError, TypeError):
            return None

    @staticmethod
    def _multiply_gradients(gradients: Sequence[torch.Tensor], factor: float) -> None:
        """Multiply every gradient by ``factor`` in a single launch."""

        if factor == 1.0 or not gradients:
            return
        with torch.no_grad():
            try:
                foreach_mul_ = getattr(torch, "_foreach_mul_", None)
                if foreach_mul_ is None:
                    raise AttributeError("_foreach_mul_ unavailable")
                foreach_mul_(list(gradients), factor)
            except (AttributeError, RuntimeError, TypeError):
                for gradient in gradients:
                    gradient.mul_(factor)

    def _scale_gradients(self, factor: float) -> None:
        """Multiply every gradient by ``factor`` in a single pass.

        A multi-tensor ``mul_`` replaces one kernel launch per parameter, which is most
        of the cost of touching the whole gradient vector when a model has hundreds of
        parameters. Parameters without gradients are left untouched, and a factor of one
        is a no-op.
        """

        if factor == 1.0:
            return
        self._multiply_gradients(self._gradient_tensors(), factor)

    def _clip_grad_norm(self, maximum: float) -> float:
        """Clip gradients by their true global norm under every sharding strategy.

        ``torch.nn.utils.clip_grad_norm_`` only sees gradients this rank holds. Under
        FSDP sharding that is only a *slice* of the global vector, so each rank derives
        a different coefficient and replicas drift by exactly the amount clipping aims
        to stop. FSDP's own method all-reduces the norm first, and that is the only way
        for the threshold to mean the same on every rank.

        Returns the pre-clip global norm for logging to show how often the run is
        actually clipped.

        A non-positive ``maximum`` means "no clipping". The norm is still measured,
        since it is the logged number and an unclipped run must still show how large its
        gradients are; an infinite threshold leaves every gradient unchanged.

        The clipping itself is applied here rather than through
        ``torch.nn.utils.clip_grad_norm_``, which reads gradients a second time to
        re-measure the norm this function just measured and multiplies every gradient
        by the coefficient even when it is one. For a model with hundreds of parameter
        tensors, that is a second full gradient pass every step, and a run whose norm
        never touches the threshold never needs that multiplication.
        """

        threshold = maximum if maximum > 0 else math.inf
        if self._wrapped_in_fsdp() and self._deps.fully_sharded_data_parallel() is not None:
            fsdp = self._deps.fully_sharded_data_parallel()
            return float(fsdp.clip_grad_norm_(self.model, threshold))
        gradients = self._gradient_tensors()
        if not gradients:
            return 0.0
        total_norm = self._gradient_norm(gradients)
        value = float(total_norm)
        if value > threshold - 1e-6:
            coefficient = torch.clamp(threshold / (total_norm + 1e-6), max=1.0)
            with torch.no_grad():
                try:
                    foreach_mul_ = getattr(torch, "_foreach_mul_", None)
                    if foreach_mul_ is None:
                        raise AttributeError("_foreach_mul_ unavailable")
                    foreach_mul_(gradients, coefficient)
                except (AttributeError, RuntimeError, TypeError):
                    for gradient in gradients:
                        gradient.mul_(coefficient)
        return value

    def _gradients_are_finite(self) -> bool:
        """Whether all gradients are finite, with a single device sync.

        Each gradient is reduced to one scalar -- its largest absolute element -- and
        those scalars are checked together. The infinity norm is finite exactly when
        the tensor is finite: an ``inf`` element makes it ``inf``, a ``nan`` element
        makes it ``nan``, and nothing is squared, so unlike the L2 norm it cannot
        overflow to ``inf`` on a gradient that is merely large. A multi-tensor reduce
        and one sync replace a per-launch two-kernel-per-parameter loop that still pays
        for that one sync.
        """

        gradients = self._gradient_tensors()
        if not gradients:
            return True
        try:
            foreach_norm = getattr(torch, "_foreach_norm", None)
            if foreach_norm is None:
                raise AttributeError("_foreach_norm unavailable")
            norms = torch.stack(foreach_norm(gradients, float("inf")))
        except (AttributeError, RuntimeError, TypeError):
            pass
        else:
            return bool(torch.isfinite(norms).all())
        verdict: torch.Tensor | None = None
        for gradient in gradients:
            finite = torch.isfinite(gradient).all()
            verdict = finite if verdict is None else verdict & finite
        return True if verdict is None else bool(verdict)

    def _gradient_norm(self, gradients: Sequence[torch.Tensor]) -> torch.Tensor:
        """Global L2 norm of a gradient list, on device.

        Stacks per-tensor norms into a vector and measures that vector's norm, instead
        of flattening all gradients into one tensor: flattening copies the entire
        gradient vector every step, exactly the data this measurement only needs to
        read.
        """

        stacked = self._stacked_norms(gradients, 2.0)
        if stacked is None:
            stacked = torch.stack(
                [torch.linalg.vector_norm(gradient, 2.0) for gradient in gradients]
            )
        return torch.linalg.vector_norm(stacked, 2.0)

    def _wrapped_in_fsdp(self) -> bool:
        """Whether the model is wrapped in FSDP, answered once per run.

        This question only changes when the caller wraps the model, which happens before
        the first optimizer step; walking the whole module tree every step just to ask
        again is a traversal that never changes the answer.
        """

        if self._fsdp_wrapped is None:
            self._fsdp_wrapped = self._deps.fully_sharded_data_parallel() is not None and any(
                isinstance(module, self._deps.fully_sharded_data_parallel())
                for module in self.model.modules()
            )
        return self._fsdp_wrapped

    def _prepare_gradients(self, window_tokens: float, maximum: float) -> tuple[float, bool]:
        """Normalize, check finiteness, and clip gradients in a single read pass.

        These three were three separate passes over the full gradient vector, each with
        a device sync: one to scale, one to ask "is anything non-finite?", one to
        measure norm and clip. Here the L2 norm is measured on *unscaled* gradients and
        the division coefficient is multiplied by the clip coefficient -- multiplication
        is linear, so the norm of scaled gradients is just the measured norm times that
        coefficient. The result is one measurement, one sync, and exactly one gradient
        multiplication per step.

        Returns ``(global norm after normalization, gradients are finite)``.
        """

        if self.distributed.is_distributed:
            world_size = getattr(self.distributed, "world_size", 1)
        else:
            world_size = 1
        scale = world_size / window_tokens if window_tokens > 0 else 1.0
        threshold = maximum if maximum > 0 else math.inf
        if self._wrapped_in_fsdp() and self._deps.fully_sharded_data_parallel() is not None:
            self._scale_gradients(scale)
            fsdp = self._deps.fully_sharded_data_parallel()
            value = float(fsdp.clip_grad_norm_(self.model, threshold))
            return value, math.isfinite(value)
        gradients = self._gradient_tensors()
        if not gradients:
            return 0.0, True
        value = float(self._gradient_norm(gradients))
        if not math.isfinite(value):
            if not self._gradients_are_finite():
                return value * scale, False
            self._multiply_gradients(gradients, scale)
            scaled_norms = [
                torch.linalg.vector_norm(gradient.detach().to(torch.float64), 2.0)
                for gradient in gradients
            ]
            normalized = float(torch.linalg.vector_norm(torch.stack(scaled_norms), 2.0))
            if normalized > threshold - 1e-6:
                clip_coef = min(1.0, threshold / (normalized + 1e-6))
                self._multiply_gradients(gradients, clip_coef)
            return normalized, True
        normalized = value * scale
        coefficient = scale
        if normalized > threshold - 1e-6:
            coefficient = scale * min(1.0, threshold / (normalized + 1e-6))
        self._multiply_gradients(gradients, coefficient)
        return normalized, True
