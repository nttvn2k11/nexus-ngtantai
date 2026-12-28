"""Context distillation loss for Knowledge-to-Parameter."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from training.knowledge_to_param.common import lora_disabled


def k2p_context_distillation_loss(
    model: nn.Module,
    *,
    teacher_input_ids: torch.Tensor,
    teacher_answer_start: int,
    student_input_ids: torch.Tensor,
    student_answer_start: int,
    answer_len: int,
    kl_weight: float = 0.5,
    temperature: float = 1.5,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Doc-to-LoRA style Context Distillation loss without duplicating the model.

    Teacher runs the frozen base weights (`lora_disabled`) WITH the document
    context (`teacher_input_ids`), while Student runs with LoRA enabled WITHOUT
    the document (`student_input_ids`). Both are aligned on the exact same
    `answer_len` supervised answer tokens:
        L = (1 - beta) * CE(student, gold) + beta * T^2 * KL(P_teacher || P_student)
    """
    if answer_len <= 0:
        raise ValueError("answer_len must be positive")
    if teacher_answer_start < 1 or student_answer_start < 1:
        raise ValueError("answer_start must be >= 1 to align next-token prediction")
    t_seq = int(teacher_input_ids.size(1))
    s_seq = int(student_input_ids.size(1))
    if teacher_answer_start + answer_len > t_seq:
        raise ValueError("teacher_answer_start + answer_len exceeds teacher_input_ids length")
    if student_answer_start + answer_len > s_seq:
        raise ValueError("student_answer_start + answer_len exceeds student_input_ids length")

    keep_t = t_seq - (teacher_answer_start - 1)
    keep_s = s_seq - (student_answer_start - 1)
    dev_type = teacher_input_ids.device.type

    def _autocast_ctx():
        if autocast_dtype is not None and dev_type in ("cuda", "cpu"):
            return torch.autocast(device_type=dev_type, dtype=autocast_dtype)
        return contextmanager(lambda: (yield))()

    with torch.no_grad(), lora_disabled(model), _autocast_ctx():
        t_out = model(
            input_ids=teacher_input_ids,
            use_cache=False,
            return_logits=True,
            logits_to_keep=keep_t,
        )
        t_logits = t_out.logits[:, :answer_len, :].float()
        t_probs = F.softmax(t_logits / temperature, dim=-1)
    del t_out, t_logits

    with _autocast_ctx():
        s_out = model(
            input_ids=student_input_ids,
            use_cache=False,
            return_logits=True,
            logits_to_keep=keep_s,
        )
    s_logits = s_out.logits[:, :answer_len, :].float()
    targets = student_input_ids[:, student_answer_start : student_answer_start + answer_len]

    ce_loss = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), targets.reshape(-1))
    s_log_probs = F.log_softmax(s_logits / temperature, dim=-1)
    kl_loss = (
        F.kl_div(s_log_probs, t_probs, reduction="batchmean")
        / float(answer_len)
        * (temperature * temperature)
    )
    total = (1.0 - kl_weight) * ce_loss + kl_weight * kl_loss
    return total, {
        "total_loss": float(total.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
    }
