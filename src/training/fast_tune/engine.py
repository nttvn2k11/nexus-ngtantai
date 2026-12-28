r"""FastTune training loop engine."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sized
from typing import Any, cast

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model.core.model import nexusForCausalLM
from training.fast_tune.config import (
    FastTuneConfig,
    FastTuneResult,
    build_fast_optimizer,
    configure_fast_backend,
)
from training.fast_tune.lora import inject_fast_lora, merge_and_fold_all


class FastTuneEngine:
    """High-throughput training & fine-tuning engine tailored for NEXUS architectures."""

    def __init__(self, model: nn.Module, config: FastTuneConfig | None = None) -> None:
        self.model = model
        self.config = config or FastTuneConfig()
        if self.config.device is not None:
            self.device = torch.device(self.config.device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.param_stats = self._prepare_model()

    def _prepare_model(self) -> dict[str, int]:
        mode = self.config.mode
        if mode not in {"lens_ced", "lora", "lora_lens_ced", "full"}:
            raise ValueError(f"Unsupported FastTuneConfig.mode: {mode!r}")

        if mode == "full":
            for p in self.model.parameters():
                p.requires_grad_(True)
        elif mode == "lens_ced":
            if isinstance(self.model, nexusForCausalLM):
                self.model.freeze_for_surgery_tuning(
                    mode="lens_ced", train_norms=self.config.train_norms
                )
            else:
                for p in self.model.parameters():
                    p.requires_grad_(False)
        else:
            for p in self.model.parameters():
                p.requires_grad_(False)
            inject_fast_lora(
                self.model,
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
                dropout=self.config.lora_dropout,
                target_suffixes=self.config.lora_targets,
            )
            if mode == "lora_lens_ced":
                scoring = (
                    self.model.config.attention.scoring
                    if isinstance(self.model, nexusForCausalLM)
                    else "angular"
                )
                lens_ced_tokens: tuple[str, ...] = (
                    "key_lens",
                    "lens_down",
                    "lens_up",
                    "lens_gate",
                    "ced_kv_proj",
                    "ced_value_lens",
                    "ced_value_down",
                    "ced_value_up",
                )
                if scoring == "angular":
                    lens_ced_tokens = (*lens_ced_tokens, "log_temperature")
                for name, p in self.model.named_parameters():
                    if any(tok in name for tok in lens_ced_tokens) or (
                        self.config.train_norms and "norm" in name
                    ):
                        p.requires_grad_(True)

        self.model.to(self.device)
        _, use_scaler = configure_fast_backend(self.device, self.config.precision)
        if use_scaler or self.config.precision == "fp16":
            for p in self.model.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.to(dtype=torch.float32)
        if self.config.activation_checkpointing:
            from training.distributed import enable_activation_checkpointing

            self.model = enable_activation_checkpointing(self.model)

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return {"trainable": trainable, "frozen": total - trainable, "total": total}

    def _lr_scale(self, step: int) -> float:
        warmup = max(0, self.config.warmup_steps)
        total = max(1, self.config.max_steps)
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _forward_kwargs(self, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "input_ids": batch["input_ids"].to(self.device, non_blocking=True),
            "labels": batch["labels"].to(self.device, non_blocking=True),
        }
        if self.config.use_chunked_loss and isinstance(self.model, nexusForCausalLM):
            kwargs["return_logits"] = False
        if self.config.isolate_documents:
            has_ssm = (
                isinstance(self.model, nexusForCausalLM)
                and getattr(self.model.config, "ssm_num_layers", 0) > 0
            )
            if "position_ids" in batch:
                kwargs["position_ids"] = batch["position_ids"].to(self.device, non_blocking=True)
            if "segment_ids" in batch and not has_ssm:
                kwargs["segment_ids"] = batch["segment_ids"].to(self.device, non_blocking=True)
            elif "attention_mask" in batch:
                attn_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                if bool((attn_mask == 0).any()):
                    kwargs["attention_mask"] = attn_mask
        return kwargs

    @torch.no_grad()
    def evaluate(
        self,
        eval_dataset: Dataset[dict[str, torch.Tensor]],
        *,
        max_batches: int = 16,
    ) -> float:
        if len(cast(Sized, eval_dataset)) == 0:
            return float("nan")
        autocast_dtype, _ = configure_fast_backend(self.device, self.config.precision)
        loader = DataLoader(
            eval_dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=False,
            drop_last=False,
            pin_memory=(self.device.type == "cuda"),
        )
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        for batch in loader:
            if max_batches > 0 and n_batches >= max_batches:
                break
            fwd = self._forward_kwargs(batch)
            if autocast_dtype is not None:
                with torch.autocast(device_type=self.device.type, dtype=autocast_dtype):
                    out = self.model(**fwd)
            else:
                out = self.model(**fwd)
            if out.loss is not None and torch.isfinite(out.loss):
                total_loss += float(out.loss.detach().item())
                n_batches += 1
        if was_training:
            self.model.train()
        return total_loss / float(max(1, n_batches))

    def train(
        self,
        dataset: Dataset[dict[str, torch.Tensor]],
        *,
        eval_dataset: Dataset[dict[str, torch.Tensor]] | None = None,
        eval_every: int = 0,
        eval_batches: int = 16,
    ) -> FastTuneResult:
        if len(cast(Sized, dataset)) == 0:
            raise ValueError("dataset must contain at least one sample")
        autocast_dtype, use_scaler = configure_fast_backend(self.device, self.config.precision)
        optimizer = build_fast_optimizer(
            self.model,
            lr=self.config.learning_rate,
            lens_lr=self.config.lens_learning_rate,
            weight_decay=self.config.weight_decay,
            device=self.device,
        )
        base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

        run_model: nn.Module = self.model
        if self.config.compile_model and hasattr(torch, "compile"):
            try:
                run_model = torch.compile(self.model, mode="reduce-overhead")  # type: ignore[assignment]
            except Exception:
                run_model = self.model

        loader = DataLoader(
            dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=(self.device.type == "cuda"),
        )
        data_iter = iter(loader)

        run_model.train()
        accum = max(1, self.config.grad_accum_steps)
        tokens_seen = 0
        loss_history: list[float] = []
        eval_history: list[tuple[int, float]] = []
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        t0 = time.perf_counter()
        for step in range(self.config.max_steps):
            scale = self._lr_scale(step)
            for group, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
                group["lr"] = base_lr * scale

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            valid_micros = 0
            for _ in range(accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    batch = next(data_iter)

                fwd = self._forward_kwargs(batch)
                tokens_seen += int(fwd["input_ids"].numel())

                if autocast_dtype is not None:
                    with torch.autocast(device_type=self.device.type, dtype=autocast_dtype):
                        out = run_model(**fwd)
                else:
                    out = run_model(**fwd)

                if out.loss is None or not torch.isfinite(out.loss):
                    continue
                loss = out.loss / float(accum)
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.detach().item())
                valid_micros += 1

            if valid_micros == 0:
                continue
            if valid_micros < accum:
                resc = float(accum) / float(valid_micros)
                for p in trainable_params:
                    if p.grad is not None:
                        p.grad.mul_(resc)
                step_loss *= resc

            if self.config.max_grad_norm > 0.0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            loss_history.append(step_loss)
            done = step + 1
            elapsed = time.perf_counter() - t0
            if self.config.log_every > 0 and (
                done == 1 or done % self.config.log_every == 0 or done == self.config.max_steps
            ):
                tps = tokens_seen / max(1e-6, elapsed)
                eta = elapsed * float(self.config.max_steps - done) / float(done)
                print(
                    f"[FastTune] step={done}/{self.config.max_steps} loss={step_loss:.4f} "
                    f"lr={base_lrs[0] * scale:.2e} toks/s={tps:.1f} "
                    f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                    flush=True,
                )
            if (
                eval_dataset is not None
                and eval_every > 0
                and (done % eval_every == 0 or done == self.config.max_steps)
            ):
                val_loss = self.evaluate(eval_dataset, max_batches=eval_batches)
                eval_history.append((done, val_loss))
                print(f"[FastTune] eval step={done} val_loss={val_loss:.4f}", flush=True)
            if self.config.max_wall_seconds > 0.0 and elapsed >= self.config.max_wall_seconds:
                print(
                    f"[FastTune] reached max_wall_seconds={self.config.max_wall_seconds:.0f}s "
                    f"at step {done}/{self.config.max_steps}; stopping cleanly for export.",
                    flush=True,
                )
                break

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        merged: dict[str, int] = {}
        if self.config.merge_on_finish:
            self.model.eval()
            merged = merge_and_fold_all(self.model)

        trainable = self.param_stats["trainable"]
        total = self.param_stats["total"]
        return FastTuneResult(
            steps=len(loss_history),
            tokens_seen=tokens_seen,
            elapsed_s=elapsed_s,
            tokens_per_sec=tokens_seen / elapsed_s,
            initial_loss=loss_history[0] if loss_history else float("nan"),
            final_loss=loss_history[-1] if loss_history else float("nan"),
            trainable_params=trainable,
            total_params=total,
            trainable_pct=100.0 * trainable / max(1, total),
            merged=merged,
            loss_history=loss_history,
            eval_history=eval_history,
        )
