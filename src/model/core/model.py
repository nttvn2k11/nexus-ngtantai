"""nexus causal language model with dense decoder layers and MoE."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from model.config import ModelConfig
from model.core.model_forward import _ModelForwardMixin
from model.core.model_generation_helpers import _ModelGenerationHelpersMixin
from model.core.model_helpers import (
    _FINISHED_ROW_FILL,
    _append_token_ids,
    _match_end_sequence,
    _stop_hit,
    _stop_mask,
    _validate_reasoning_budget,
    _validate_single_prompt,
)
from model.core.model_losses import _ModelLossesMixin
from model.embeddings import TokenEmbedding
from model.layers import Transformer
from model.mtp import MultiTokenPredictionHead
from model.normalization import residual_norm
from model.reasoning import (
    ReasoningGeneration,
    validate_marker_ids,
    validate_marker_sequences,
)
from model.sampling import sample_next_token_tensor


class nexusForCausalLM(
    _ModelForwardMixin,
    _ModelLossesMixin,
    _ModelGenerationHelpersMixin,
    nn.Module,
):
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        config: ModelConfig | Mapping[str, Any] | str | Path | None = None,
        *,
        map_location: str | torch.device | None = None,
        strict: bool = True,
        dtype: torch.dtype | str | None = None,
    ) -> nexusForCausalLM:
        """Load a nexus safetensors export alongside config according to the nexus schema.

        ``config`` can override saved architecture: a :class:`ModelConfig`, a
        mapping of the same form (:meth:`ModelConfig.to_dict`), or a path to a JSON
        file per the nexus schema. When omitted, ``config.json`` next to the checkpoint
        is read — always per the nexus schema, never an external schema.
        """

        from model.loading import load_hf_nexus_moe_safetensors

        resolved_dtype: torch.dtype | None = None
        if dtype is not None:
            if isinstance(dtype, str):
                aliases = {
                    "float": "float32",
                    "fp32": "float32",
                    "bf16": "bfloat16",
                    "fp16": "float16",
                    "half": "float16",
                }
                resolved_dtype = getattr(
                    torch,
                    aliases.get(dtype.lower(), dtype.lower()),
                    None,
                )
            else:
                resolved_dtype = dtype
            if not isinstance(resolved_dtype, torch.dtype):
                raise ValueError(f"unsupported model dtype: {dtype}")
        checkpoint_path = Path(checkpoint)
        if config is None:
            config_path = (
                checkpoint_path / "config.json"
                if checkpoint_path.is_dir()
                else checkpoint_path.parent / "config.json"
            )
            model_config = ModelConfig.from_json(config_path)
        elif isinstance(config, ModelConfig):
            model_config = config
        elif isinstance(config, (str, Path)):
            model_config = ModelConfig.from_json(config)
        else:
            model_config = ModelConfig.from_dict(config)
        with torch.device("meta"):
            model = cls(model_config)
        load_hf_nexus_moe_safetensors(
            model,
            checkpoint_path,
            map_location=map_location,
            strict=strict,
        )
        if resolved_dtype is not None:
            model.to(dtype=resolved_dtype)
        return model

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = TokenEmbedding(
            config.vocab_size,
            config.hidden_size,
            dropout=config.embedding_dropout,
            initializer_range=config.initializer_range,
            scale_embeddings=config.scaled_embeddings,
        )
        self.transformer = Transformer(config)
        self.norm = residual_norm(
            config.norm_style,
            config.hidden_size,
            config.rms_norm_eps,
            offset=config.norm_offset,
        )
        if config.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp_head: MultiTokenPredictionHead | None = (
            MultiTokenPredictionHead(config) if config.mtp_num_layers > 0 else None
        )
        self.post_init()

    def post_init(self) -> None:
        from model.moe.moe import MoEMLP

        self.apply(self._initialize_weights)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=self.config.initializer_range)
        for module in self.modules():
            if isinstance(module, MoEMLP) and module.shared_gate is not None:
                nn.init.zeros_(module.shared_gate.weight)
                nn.init.constant_(module.shared_gate.bias, float(module.shared_expert_gate_init))
        if self.mtp_head is not None:
            self.mtp_head.load_from_layers(self.transformer.layers)

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        pad_token_id: int | None = None,
        stop_token_ids: Sequence[int] = (),
        *,
        prefix_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample tokens after a text prompt, optionally conditioned by a prefix.

        ``prefix_embeds`` is a continuous prefix embedding (e.g. video features from
        :class:`~model.video.VideoEncoder`) concatenated before the first forward.
        The returned tensor always contains the text prompt plus sampled tokens; the
        prefix occupies no position in the result even though it consumes context
        length. An early-stop row keeps ``pad_token_id`` in remaining columns, or
        ``-100`` when no pad token was given -- a value no valid token id matches.
        """
        self._validate_generation_inputs(
            input_ids,
            max_new_tokens,
            temperature,
            top_p,
            pad_token_id,
            stop_token_ids,
        )
        prompt_length = input_ids.size(1)
        if prompt_length > self.config.max_context_length:
            raise ValueError("prompt length exceeds max_context_length")
        if prompt_length + max_new_tokens > self.config.max_context_length:
            raise ValueError("prompt length plus max_new_tokens exceeds max_context_length")
        prefix_length = self._validate_prefix_embeds(prefix_embeds, input_ids)
        if prefix_length and (
            prompt_length + prefix_length + max_new_tokens > self.config.max_context_length
        ):
            raise ValueError("prompt length plus prefix_embeds exceeds max_context_length")

        if max_new_tokens == 0:
            return input_ids
        batch_size, prompt_length = input_ids.shape
        fill_token_id = pad_token_id if pad_token_id is not None else _FINISHED_ROW_FILL
        generated = torch.full(
            (batch_size, prompt_length + max_new_tokens),
            fill_token_id,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        generated[:, :prompt_length] = input_ids
        stop_tensor = self._stop_token_tensor(stop_token_ids, input_ids)
        first_embeds = self._build_first_embeds(prefix_embeds, input_ids)
        cache = None
        finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
        steps_done = 0
        for step in range(max_new_tokens):
            if step > 0:
                step_input = generated[:, prompt_length + step - 1 : prompt_length + step]
                step_input = torch.where(
                    step_input == _FINISHED_ROW_FILL,
                    torch.zeros_like(step_input),
                    step_input,
                )
                output = self(step_input, past_key_values=cache, use_cache=True, logits_to_keep=1)
            elif first_embeds is not None:
                output = self(
                    inputs_embeds=first_embeds,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
            else:
                output = self(
                    generated[:, :prompt_length],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
            cache = output.past_key_values
            sampled = sample_next_token_tensor(output.logits[:, -1, :], temperature, top_p)
            active = ~finished
            generated[:, prompt_length + step] = torch.where(
                active,
                sampled,
                torch.full_like(sampled, fill_token_id),
            )
            finished |= _stop_mask(sampled, stop_tensor, pad_token_id) & active
            steps_done = step + 1
            if bool(finished.all()):
                break
        return generated[:, : prompt_length + steps_done]

    @torch.inference_mode()
    def generate_with_reasoning(
        self,
        input_ids: torch.Tensor,
        *,
        max_reasoning_tokens: int = 1024,
        max_new_tokens: int = 256,
        reasoning_end_sequences: Sequence[Sequence[int]] = (),
        answer_prefix_ids: Sequence[int] = (),
        temperature: float = 0.7,
        top_p: float = 0.95,
        pad_token_id: int | None = None,
        stop_token_ids: Sequence[int] = (),
    ) -> ReasoningGeneration:
        """Decode a chain-of-thought segment then the final answer.

        Both phases share a KV cache: the reasoning segment is generated first (capped
        by ``max_reasoning_tokens``), ``answer_prefix_ids`` are appended, and the answer
        phase then runs up to ``max_new_tokens`` steps. The reasoning phase ends early
        when the tail of the generated sequence matches one of ``reasoning_end_sequences``
        (e.g. a tokenized ``</reasoning>`` marker). When the budget runs out first,
        the first end sequence is forced so the record keeps its shape and
        ``reasoning_exhausted`` is reported as ``True``.
        """

        self._validate_generation_inputs(
            input_ids,
            max_new_tokens,
            temperature,
            top_p,
            pad_token_id,
            stop_token_ids,
        )
        _validate_single_prompt(input_ids)
        _validate_reasoning_budget(max_reasoning_tokens)
        end_sequences = validate_marker_sequences(
            reasoning_end_sequences,
            "reasoning_end_sequences",
            self.config.vocab_size,
        )
        prefix_ids = validate_marker_ids(
            answer_prefix_ids,
            "answer_prefix_ids",
            self.config.vocab_size,
        )
        prompt_length = input_ids.size(1)
        if prompt_length > self.config.max_context_length:
            raise ValueError("prompt length exceeds max_context_length")
        marker_length = max((len(sequence) for sequence in end_sequences), default=0)
        capacity = (
            prompt_length + max_reasoning_tokens + marker_length + len(prefix_ids) + max_new_tokens
        )
        if capacity > self.config.max_context_length:
            raise ValueError(
                "prompt length plus reasoning and answer budgets exceeds max_context_length"
            )

        generated = torch.empty((1, capacity), dtype=input_ids.dtype, device=input_ids.device)
        generated[:, :prompt_length] = input_ids
        cursor = prompt_length
        cache = None
        stop_tensor = self._stop_token_tensor(stop_token_ids, input_ids)
        end_tensors = [
            torch.tensor(sequence, dtype=input_ids.dtype, device=input_ids.device)
            for sequence in end_sequences
        ]
        reasoning_end = prompt_length
        reasoning_exhausted = True
        marker_ids: list[int] = []
        cached_cursor = 0
        reasoning_stop = False

        step = 0
        while step < max_reasoning_tokens:
            step_input = (
                generated[:, :prompt_length] if step == 0 else generated[:, cached_cursor:cursor]
            )
            output = self(step_input, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            cached_cursor = cursor
            sampled = sample_next_token_tensor(output.logits[:, -1, :], temperature, top_p)
            generated[:, cursor] = sampled
            cursor += 1
            step += 1
            if _stop_hit(sampled, stop_tensor, pad_token_id):
                reasoning_stop = True
                reasoning_exhausted = False
                reasoning_end = cursor - 1
                break
            matched = _match_end_sequence(generated[0, prompt_length:cursor], end_tensors)
            if matched is not None:
                reasoning_end = cursor - matched.size(0)
                marker_ids = matched.tolist()
                reasoning_exhausted = False
                break

        if reasoning_stop:
            answer_start = cursor
            finish_reason = "stop"
        else:
            if reasoning_exhausted:
                reasoning_end = cursor
                if end_tensors:
                    closing = end_tensors[0]
                    marker_ids.extend(closing.tolist())
                    cursor = _append_token_ids(generated, cursor, closing)
            if prefix_ids:
                marker_ids.extend(prefix_ids)
                cursor = _append_token_ids(
                    generated,
                    cursor,
                    torch.tensor(prefix_ids, dtype=input_ids.dtype, device=input_ids.device),
                )
            answer_start = cursor
            finish_reason = "length"
            first_answer_logits: torch.Tensor | None = None
            if cursor > cached_cursor:
                output = self(
                    generated[:, cached_cursor:cursor],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = output.past_key_values
                cached_cursor = cursor
                first_answer_logits = output.logits[:, -1, :]
            answer_steps = 0
            while answer_steps < max_new_tokens:
                if answer_steps == 0 and first_answer_logits is not None:
                    logits = first_answer_logits
                else:
                    output = self(
                        generated[:, cached_cursor:cursor],
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    cache = output.past_key_values
                    cached_cursor = cursor
                    logits = output.logits[:, -1, :]
                sampled = sample_next_token_tensor(logits, temperature, top_p)
                generated[:, cursor] = sampled
                cursor += 1
                answer_steps += 1
                if _stop_hit(sampled, stop_tensor, pad_token_id):
                    finish_reason = "stop"
                    break

        return ReasoningGeneration(
            input_ids=input_ids[0].tolist(),
            reasoning_ids=generated[0, prompt_length:reasoning_end].tolist(),
            answer_ids=generated[0, answer_start:cursor].tolist(),
            full_ids=generated[0, :cursor].tolist(),
            reasoning_exhausted=reasoning_exhausted,
            finish_reason=finish_reason,
            marker_ids=marker_ids,
        )

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def fold_for_inference(self) -> dict[str, int]:
        """Fold learned query lenses and CED value lenses into linear weights."""
        from model.attention import LensAttention

        q_folded = 0
        v_folded = 0
        for module in self.modules():
            if isinstance(module, LensAttention):
                if module.fold_q_lens():
                    q_folded += 1
                if module.fold_ced_value_lens():
                    v_folded += 1
        return {"q_folded": q_folded, "v_folded": v_folded}

    def freeze_for_surgery_tuning(
        self,
        mode: str = "lens_ced",
        *,
        train_norms: bool = False,
    ) -> dict[str, int]:
        """Freeze base weights and unfreeze only selected surgery parameters."""
        if mode not in {"lens", "ced", "lens_ced", "all"}:
            raise ValueError(f"Unsupported surgery tuning mode: {mode!r}")

        if mode == "all":
            for parameter in self.parameters():
                parameter.requires_grad_(True)
        else:
            lens_tokens: tuple[str, ...] = (
                "key_lens",
                "lens_down",
                "lens_up",
                "lens_gate",
            )
            if self.config.attention.scoring == "angular":
                lens_tokens = (*lens_tokens, "log_temperature")
            ced_tokens = (
                "ced_kv_proj",
                "ced_value_lens",
                "ced_value_down",
                "ced_value_up",
            )
            if mode == "lens":
                tokens: tuple[str, ...] = lens_tokens
            elif mode == "ced":
                tokens = ced_tokens
            else:
                tokens = lens_tokens + ced_tokens
            for name, parameter in self.named_parameters():
                should_train = any(token in name for token in tokens) or (
                    train_norms and "norm" in name
                )
                parameter.requires_grad_(should_train)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "frozen": total - trainable, "total": total}


nexusModel = nexusForCausalLM
