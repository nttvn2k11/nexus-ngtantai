"""Data types, optimizer, scheduler, and device helpers for the training loop."""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR

from model.config import TrainingConfig


@dataclass
class TrainingState:
    """Mutable counters and optimization state of a training run."""

    global_step: int = 0
    epoch: int = 0
    tokens_seen: int = 0
    accumulated_steps: int = 0
    running_loss: float = 0.0
    running_examples: int = 0
    window_tokens: int = 0
    total_loss: float = 0.0
    total_tokens: int = 0
    skipped_steps: int = 0
    non_finite_losses: int = 0
    last_grad_norm: float = 0.0
    batches_in_epoch: int = 0
    min_epoch_batches: int = 0
    route_bias_updates: int = 0
    started_at: float = field(default_factory=time.perf_counter)

    def reset_accumulation(self) -> None:
        """Clear the counters of the open accumulation window."""
        self.accumulated_steps = 0
        self.running_loss = 0.0
        self.running_examples = 0
        self.window_tokens = 0


@dataclass
class TrainingResult:
    """Final result of a training run."""

    global_step: int
    tokens_seen: int
    loss: float | None
    elapsed_seconds: float
    checkpoints: list[Path] = field(default_factory=list)
    epochs: int = 0
    skipped_steps: int = 0
    non_finite_losses: int = 0
    speed: dict[str, Any] | None = None


def _fused_adamw_cpu_supported(parameters: Sequence[nn.Parameter]) -> bool:
    """Probe CPU ``fused`` AdamW with the parameter dtypes actually in use.

    Fused AdamW is much faster than the per-tensor path on CPU in current PyTorch,
    but support has varied across versions and dtypes. Build a tiny optimizer over
    one parameter per dtype and take a step; if that fails, fall back to the
    portable path instead of failing a training run.
    """

    if not parameters:
        return False
    dtypes = {parameter.dtype for parameter in parameters}
    probe = [nn.Parameter(torch.zeros(2, dtype=dtype)) for dtype in sorted(dtypes, key=str)]
    try:
        for parameter in probe:
            parameter.grad = torch.zeros_like(parameter)
        torch.optim.AdamW(probe, lr=1e-3, fused=True).step()
        return True
    except Exception:
        return False


def _optimizer_kernel_options(parameters: Sequence[nn.Parameter]) -> dict[str, Any]:
    """Merge flags the device of ``parameters`` can actually run.

    AdamW by default emits one kernel per parameter tensor; ``fused`` (one kernel
    for the whole step) and ``foreach`` (one batch of kernels) combine those. On
    models with hundreds of tensors, the optimizer step is a significant part of
    per-step time, so this is the cheapest way to regain speed. Fused AdamW is
    available on CPU in current PyTorch and measured substantially faster there;
    probe it and fall back to ``foreach``/per-tensor if the build does not support
    the parameter dtypes.
    """

    if not parameters:
        return {}
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1:
        return {}
    device = next(iter(devices))
    if device.type == "cuda" and torch.cuda.is_available():
        from training.accelerator import fused_adamw_available

        if fused_adamw_available(device):
            return {"fused": True}
        return {"foreach": True}
    if device.type == "cpu":
        if _fused_adamw_cpu_supported(parameters):
            return {"fused": True}
        return {"foreach": True}
    return {}


def build_optimizer(
    model: nn.Module,
    config: TrainingConfig | None = None,
    *,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    adam_eps: float | None = None,
    adam_betas: tuple[float, float] | None = None,
) -> AdamW:
    """Build AdamW with kernel flags suited to the model's device."""

    selected = config or TrainingConfig()
    parameters = list(model.parameters())
    return AdamW(
        parameters,
        lr=learning_rate if learning_rate is not None else selected.learning_rate,
        weight_decay=weight_decay if weight_decay is not None else selected.weight_decay,
        eps=adam_eps if adam_eps is not None else selected.adam_eps,
        betas=cast(
            tuple[float, float],
            adam_betas if adam_betas is not None else tuple(selected.adam_betas),
        ),
        **_optimizer_kernel_options(parameters),
    )


def build_scheduler(
    optimizer: Optimizer,
    config: TrainingConfig | None = None,
    *,
    max_steps: int | None = None,
    warmup_steps: int | None = None,
    min_lr_ratio: float | None = None,
    anchor_step: int | None = None,
    anchor_value: float | None = None,
) -> LambdaLR:
    """Create linear-warmup plus cosine-decay scheduler.

    ``min_lr_ratio`` is the floor cosine decays to, as a ratio of the peak. When not
    passed, the value is taken from config, so a run can be asked to anneal harder
    (smaller floor) without every call site repeating that number.

    ``anchor_step`` and ``anchor_value`` pin the schedule to a step that has already
    occurred: from that step onward, learning rate is the pinned value and decays
    toward the floor in the *remaining* steps. A run's horizon is often extended --
    the training budget runs out before the corpus and the schedule gets extra room --
    and a cosine over the full horizon answers that by shifting the learning rate of
    the current step: the same step now maps to a different point on the curve, so
    the learning rate jumps. On a run already down to a quarter of peak, extending
    the horizon pushes it back to four-fifths of peak, losing exactly the anneal
    the extension was meant to achieve. The anchor pin keeps the learning rate in
    place and uses the extra steps to decay from there.
    """

    selected = config or TrainingConfig()
    total_steps = max_steps if max_steps is not None else selected.max_steps
    warmup = warmup_steps if warmup_steps is not None else selected.warmup_steps
    if min_lr_ratio is None:
        min_lr_ratio = selected.min_lr_ratio
    if total_steps <= 0:
        raise ValueError("max_steps must be positive")
    if warmup < 0:
        raise ValueError("warmup_steps must be non-negative")
    warmup = min(warmup, total_steps)

    if anchor_step is not None and anchor_value is not None:
        anchor = int(anchor_step)
        anchor_multiplier = float(anchor_value)
        floor = min(min_lr_ratio, anchor_multiplier)

        def multiplier(step: int) -> float:
            if step <= anchor:
                return anchor_multiplier
            progress = (step - anchor) / max(1, total_steps - anchor)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return floor + (anchor_multiplier - floor) * cosine

    else:

        def multiplier(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = LambdaLR(optimizer, lr_lambda=multiplier)
    scheduler._nexus_total_steps = total_steps  # type: ignore[attr-defined]
    scheduler._nexus_anchor = (  # type: ignore[attr-defined]
        None
        if anchor_step is None or anchor_value is None
        else (int(anchor_step), float(anchor_value))
    )
    return scheduler


def mixed_precision_dtype(
    mixed_precision: str,
    device: torch.device | None = None,
) -> torch.dtype | None:
    del device
    selected = mixed_precision.lower().replace("-", "")
    if selected in {"none", "fp32", "float32"}:
        return None
    if selected in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if selected in {"fp16", "float16", "amp"}:
        return torch.float16
    raise ValueError(f"unsupported mixed_precision value: {mixed_precision}")


def autocast_context(
    device: torch.device,
    mixed_precision: str,
    *,
    enabled: bool = True,
):
    dtype = mixed_precision_dtype(mixed_precision, device)
    if dtype is None or not enabled:
        return torch.autocast(device_type=device.type, enabled=False)
    if device.type == "cpu" and dtype == torch.float16:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)


def _grad_scaler(enabled: bool, *, fsdp: bool = False) -> Any:
    if not enabled:
        return None
    if fsdp:
        try:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            return ShardedGradScaler(enabled=True)
        except (ImportError, OSError, RuntimeError, TypeError):
            pass
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def _output_field(output: Any, name: str) -> Any:
    """Read ``name`` from a mapping or from a model output's attribute passthrough."""

    if isinstance(output, Mapping):
        return output.get(name)
    return getattr(output, name, None)


def _extract_loss(
    output: Any,
    input_ids: torch.Tensor,
    vocab_size: int,
    labels: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recover next-token prediction loss from a model that does not report loss itself.

    ``labels`` carries the batch's real supervision: padding and document boundaries
    are marked ``-100`` there and nowhere else. Falling back to ``input_ids`` would
    silently score every position, a number different from corpus loss -- and,
    since call sites divide by *masked* token count, that is a ratio of two different
    quantities, not a genuine error.
    """

    loss = _output_field(output, "loss")
    if loss is not None:
        if not isinstance(loss, torch.Tensor):
            raise TypeError("model loss must be a torch.Tensor")
        return loss
    logits = _output_field(output, "logits")
    if logits is None and isinstance(output, (tuple, list)) and output:
        logits = output[0]
    if logits is None:
        raise TypeError("model output must contain loss or logits")
    targets = input_ids if labels is None else labels
    return nn.functional.cross_entropy(
        logits[..., :-1, :].contiguous().view(-1, vocab_size),
        targets[..., 1:].contiguous().view(-1),
        ignore_index=-100,
    )


def _extract_ce_aux(output: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return cross-entropy and auxiliary terms when the model publishes them.

    A model that only reports combined loss (a stub in tests, or a wrapper predating
    the split) yields ``(None, None)``, and call sites fall back to the combined loss
    multiplied by supervised token count.
    """

    ce_loss = _output_field(output, "ce_loss")
    aux_loss = _output_field(output, "aux_loss")
    if isinstance(ce_loss, torch.Tensor) and isinstance(aux_loss, torch.Tensor):
        return ce_loss, aux_loss
    return None, None


def _move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    moved: dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device=device, non_blocking=True)
    return moved


def supervised_token_count(labels: torch.Tensor, segment_ids: torch.Tensor | None = None) -> int:
    """Count the targets causal-LM loss actually averages over.

    Translation drops the first position, and packed sequences additionally drop
    every position crossing a document boundary. Accumulation weighting must use
    exactly these tokens, otherwise microbatches with long padding spans would be
    overweighted relative to tokens that actually carry gradient.
    """

    shifted = labels[..., 1:]
    if shifted.numel() == 0:
        return 0
    valid = shifted != -100
    if segment_ids is not None and tuple(segment_ids.shape) == tuple(labels.shape):
        valid = valid & (segment_ids[..., 1:] == segment_ids[..., :-1])
    return int(valid.sum())


class _WindowLossTally:
    """Device-local sum for losses reported within an accumulation window.

    ``float(loss)`` on an accelerator-resident tensor synchronizes the device, so a
    window's microbatch loop cannot queue the next forward until the previous
    backward finishes -- the pipelining that gradient accumulation windows create
    is undone one microbatch at a time. Instead, the weighted loss, its supervised
    token weight, and the non-finite microbatch count are accumulated here, and
    these three sums are only read once, when the window closes.

    Every sum is a ``float64`` scalar accumulated in order within the window, so
    the counters a checkpoint or log line receives are exactly what eager reads per
    microbatch produce, down to the last bit.
    """

    def __init__(self, device: torch.device) -> None:
        dtype = torch.float64
        self.loss = torch.zeros((), device=device, dtype=dtype)
        self.tokens = torch.zeros((), device=device, dtype=dtype)
        self.diverged = torch.zeros((), device=device, dtype=dtype)
        self._zero = torch.zeros((), device=device, dtype=dtype)
        self._one = torch.ones((), device=device, dtype=dtype)

    def add(self, loss: torch.Tensor, supervised: int) -> None:
        """Fold a microbatch's reported loss into the running sums.

        Weighting is masked, not branched: an unmasked ``nan * supervised`` would
        corrupt the accumulator for the rest of the window, so a non-finite loss
        contributes 0 via ``torch.where`` and is counted as divergent instead.
        """

        with torch.no_grad():
            value = loss.detach().to(dtype=torch.float64).reshape(())
            finite = torch.isfinite(value)
            self.loss += torch.where(finite, value * supervised, self._zero)
            self.tokens += torch.where(
                finite,
                torch.full_like(value, float(supervised)),
                self._zero,
            )
            self.diverged += torch.where(finite, self._zero, self._one)

    def read(self) -> tuple[float, int, int]:
        """``(weighted loss, supervised tokens, non-finite microbatch count)``."""

        loss, tokens, diverged = torch.stack((self.loss, self.tokens, self.diverged)).tolist()
        return float(loss), int(tokens), int(diverged)


def _moe_layers(model: nn.Module) -> list[nn.Module]:
    """The model's mixture-of-experts layers, in execution order."""

    from model.moe.moe import MoEMLP

    return [module for module in model.modules() if isinstance(module, MoEMLP)]


def _accepts_supervised_count(model: Any) -> bool:
    """Indicate whether the model's forward accepts supervised target count.

    This number lets the model avoid device synchronization every microbatch, but a
    model that does not know the parameter must still run: the trainer only passes
    it when the model's forward names it. A forward that simply swallows unknown
    keyword arguments does not count: it may forward them to a module that also
    does not know the parameter.
    """

    try:
        parameters = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False
    return "supervised_count" in parameters


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the module underneath DDP/FSDP/compile wrappers."""

    current = model
    for _ in range(8):
        inner = getattr(current, "module", None)
        if inner is None:
            inner = getattr(current, "_fsdp_wrapped_module", None)
        if inner is None:
            inner = getattr(current, "_orig_mod", None)
        if not isinstance(inner, nn.Module) or inner is current:
            break
        current = inner
    return current


def _model_vocab_size(model: nn.Module) -> int:
    config = getattr(unwrap_model(model), "config", None)
    value = getattr(config, "vocab_size", None)
    if value is not None:
        return int(value)
    embeddings = getattr(unwrap_model(model), "embed_tokens", None)
    if embeddings is not None and hasattr(embeddings, "num_embeddings"):
        return int(embeddings.num_embeddings)
    for module in unwrap_model(model).modules():
        if isinstance(module, nn.Embedding):
            return int(module.num_embeddings)
    raise ValueError("unable to determine model vocabulary size")


def _model_max_positions(model: nn.Module) -> int | None:
    """The model's configured context length, or ``None`` when unknown."""

    config = getattr(unwrap_model(model), "config", None)
    value = getattr(config, "max_context_length", None)
    if value is None:
        return None
    try:
        positions = int(value)
    except (TypeError, ValueError):
        return None
    return positions if positions > 0 else None
