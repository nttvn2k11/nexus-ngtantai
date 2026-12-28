r"""Tests for the reasoning chain configuration, its analysis and staged decoding."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import torch

from evaluation.reasoning import evaluate_gsm8k_cot, evaluate_reasoning
from model.config import ModelConfig, MoEConfig, load_config
from model.core.model import nexusForCausalLM
from model.reasoning import (
    ReasoningConfig,
    build_answer_prompt,
    build_reasoning_prompt,
    encode_marker_ids,
    extract_final_answer,
    split_reasoning_text,
    strip_answer_markers,
)
from model.sampling import sample_next_token_tensor


def _tiny_config(max_context_length: int = 128) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=max_context_length,
        embedding_dropout=0.0,
        residual_dropout=0.0,
        moe=MoEConfig(num_experts=4),
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"enable": "yes"},
        {"max_reasoning_tokens": -1},
        {"max_reasoning_tokens": 1.5},
        {"reasoning_open": ""},
        {"reasoning_open": "</reasoning>"},
        {"answer_open": "</answer>"},
        {"reasoning_close": "prefix<reasoning>"},
        {"instruction": 5},
    ],
)
def test_reasoning_config_rejects_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ReasoningConfig(**overrides)  # type: ignore[arg-type]


def test_shipped_config_loads_reasoning_section_and_round_trip() -> None:
    config = load_config(Path(__file__).parents[1] / "nexus" / "tiny_aya.yaml")
    assert config.reasoning.enable is False
    assert config.reasoning.max_reasoning_tokens == 1024
    assert config.reasoning.reasoning_open == "<reasoning>"
    restored = type(config).from_dict(config.to_dict())
    assert restored == config


def test_build_reasoning_prompt_embeds_instruction_and_markers() -> None:
    prompt = build_reasoning_prompt("What is 2+2?")
    assert "Question: What is 2+2?" in prompt
    assert prompt.rstrip().endswith("<reasoning>")
    assert "step by step" in prompt


def test_build_reasoning_prompt_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError):
        build_reasoning_prompt("   ")


def test_split_reasoning_text_with_full_markers() -> None:
    trace = split_reasoning_text("<reasoning> add 7 and 1 </reasoning>\n<answer> 8 </answer>")
    assert trace.used_reasoning is True
    assert trace.reasoning == "add 7 and 1"
    assert trace.answer == "8"
    assert extract_final_answer("<reasoning>x</reasoning><answer>42</answer>") == "42"


def test_split_reasoning_text_without_markers_reports_plain_answer() -> None:
    trace = split_reasoning_text("just the answer")
    assert trace.used_reasoning is False
    assert trace.answer == "just the answer"
    assert extract_final_answer("just the answer") == "just the answer"


def test_split_reasoning_text_missing_open_marker_uses_prefix_as_reasoning() -> None:
    trace = split_reasoning_text("because reasons </reasoning> 42")
    assert trace.used_reasoning is True
    assert trace.reasoning == "because reasons"
    assert trace.answer == "42"


def test_build_answer_prompt_does_not_duplicate_markers() -> None:
    config = ReasoningConfig()
    cot_prompt = build_reasoning_prompt("q", config)
    first = build_answer_prompt(cot_prompt, "partial", config)
    assert first.count("</reasoning>") == cot_prompt.count("</reasoning>") + 1
    assert first.count("<answer>") == cot_prompt.count("<answer>") + 1
    second = build_answer_prompt(first, "</reasoning>\n<answer>done", config)
    assert second.count("</reasoning>") == first.count("</reasoning>") + 1
    assert second.count("<answer>") == first.count("<answer>") + 1
    assert strip_answer_markers("<answer>done</answer> trailing", config) == "done"


def test_generate_with_reasoning_budget_path_forces_markers_and_segments() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_tiny_config())
    model.eval()
    prompt = torch.tensor([[1, 2, 3]])
    result = model.generate_with_reasoning(
        prompt,
        max_reasoning_tokens=4,
        max_new_tokens=3,
        temperature=0.0,
        reasoning_end_sequences=[[100, 101]],
        answer_prefix_ids=[102],
    )
    assert result.reasoning_exhausted is True
    assert result.input_ids == [1, 2, 3]
    assert len(result.reasoning_ids) == 4
    assert result.marker_ids == [100, 101, 102]
    assert result.full_ids == [
        1,
        2,
        3,
        *result.reasoning_ids,
        100,
        101,
        102,
        *result.answer_ids,
    ]
    assert len(result.answer_ids) == 3
    assert result.finish_reason == "length"
    assert result.generated_ids == result.full_ids[len(result.input_ids) :]


def test_generate_with_reasoning_stops_early_on_end_marker(monkeypatch) -> None:
    torch.manual_seed(1)
    model = nexusForCausalLM(_tiny_config())
    model.eval()
    script = [7, 8, 100, 5, 6]
    state = {"index": 0}

    def scripted_sampler(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        del temperature, top_p
        token = script[min(state["index"], len(script) - 1)]
        state["index"] += 1
        return torch.tensor([token], dtype=torch.long, device=logits.device)

    monkeypatch.setattr("model.core.model.sample_next_token_tensor", scripted_sampler)
    result = model.generate_with_reasoning(
        torch.tensor([[1, 2]]),
        max_reasoning_tokens=10,
        max_new_tokens=2,
        temperature=0.0,
        reasoning_end_sequences=[[100]],
        answer_prefix_ids=[102],
    )
    assert result.reasoning_exhausted is False
    assert result.reasoning_ids == [7, 8]
    assert result.marker_ids == [100, 102]
    assert result.full_ids == [1, 2, 7, 8, 100, 102, 5, 6]
    assert result.answer_ids == [5, 6]
    assert result.finish_reason == "length"
    assert state["index"] == len(script)


def test_generate_with_reasoning_zero_reasoning_budget_prefills_transcript() -> None:
    torch.manual_seed(2)
    model = nexusForCausalLM(_tiny_config())
    model.eval()
    result = model.generate_with_reasoning(
        torch.tensor([[1, 2, 3]]),
        max_reasoning_tokens=0,
        max_new_tokens=3,
        temperature=0.0,
        reasoning_end_sequences=[[100]],
        answer_prefix_ids=[101],
    )
    assert result.reasoning_ids == []
    assert result.reasoning_exhausted is True
    assert result.full_ids[:5] == [1, 2, 3, 100, 101]
    assert len(result.answer_ids) == 3
    ids = torch.tensor([[1, 2, 3, 100, 101]])
    expected: list[int] = []
    with torch.no_grad():
        for _ in range(3):
            next_token = int(model(ids).logits[0, -1].argmax().item())
            expected.append(next_token)
            ids = torch.cat([ids, torch.tensor([[next_token]])], dim=1)
    assert result.answer_ids == expected


def test_generate_with_reasoning_answer_stop_token(monkeypatch) -> None:
    script = [7, 6]
    state = {"index": 0}

    def scripted_sampler(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        del temperature, top_p
        token = script[min(state["index"], len(script) - 1)]
        state["index"] += 1
        return torch.tensor([token], dtype=torch.long, device=logits.device)

    monkeypatch.setattr("model.core.model.sample_next_token_tensor", scripted_sampler)
    model = nexusForCausalLM(_tiny_config())
    model.eval()
    result = model.generate_with_reasoning(
        torch.tensor([[1, 2]]),
        max_reasoning_tokens=1,
        max_new_tokens=5,
        temperature=0.0,
        reasoning_end_sequences=[[100]],
        answer_prefix_ids=[101],
        stop_token_ids=[6],
    )
    assert result.reasoning_exhausted is True
    assert result.answer_ids == [6]
    assert result.finish_reason == "stop"


def test_forced_reasoning_tokens_are_fed_through_cache(monkeypatch) -> None:
    model = nexusForCausalLM(_tiny_config())
    original_forward = model.forward
    fed_inputs: list[list[list[int]]] = []
    sample_calls = 0

    def recording_forward(*args, **kwargs):
        if args:
            input_ids = args[0]
        else:
            input_ids = kwargs.get("input_ids")
        if isinstance(input_ids, torch.Tensor):
            fed_inputs.append(input_ids.detach().cpu().tolist())
        return original_forward(*args, **kwargs)

    def scripted_sampler(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        nonlocal sample_calls
        if sample_calls == 0:
            sample_calls += 1
            return torch.tensor([3], dtype=torch.long, device=logits.device)
        return sample_next_token_tensor(logits, temperature, top_p)

    monkeypatch.setattr(model, "forward", recording_forward)
    monkeypatch.setattr("model.core.model.sample_next_token_tensor", scripted_sampler)
    result = model.generate_with_reasoning(
        torch.tensor([[1, 2]]),
        max_new_tokens=1,
        max_reasoning_tokens=1,
        reasoning_end_sequences=[(4, 5)],
        answer_prefix_ids=[6, 7],
        temperature=0.0,
    )
    expected = model.generate(
        torch.tensor([[1, 2, 3, 4, 5, 6, 7]]),
        max_new_tokens=1,
        temperature=0.0,
    )

    assert result.full_ids == [1, 2, 3, 4, 5, 6, 7, *result.answer_ids]
    assert result.answer_ids == expected[0, 7:].tolist()
    assert result.marker_ids == [4, 5, 6, 7]
    fed_tokens = [token for batch in fed_inputs for row in batch for token in row]
    marker_start = fed_tokens.index(4)
    assert fed_tokens[marker_start : marker_start + 4] == [4, 5, 6, 7]


@pytest.mark.parametrize(
    ("generation_kwargs", "terminator"),
    [({"stop_token_ids": [99]}, 99), ({"pad_token_id": 99}, 99)],
)
def test_reasoning_honors_stop_and_pad_tokens(
    monkeypatch, generation_kwargs: dict[str, Any], terminator: int
) -> None:
    model = nexusForCausalLM(_tiny_config())
    script = [5, terminator, 7, 8]
    state = {"index": 0}

    def scripted_sampler(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        del temperature, top_p
        index = state["index"]
        state["index"] += 1
        return torch.tensor(
            [script[min(index, len(script) - 1)]],
            dtype=torch.long,
            device=logits.device,
        )

    monkeypatch.setattr("model.core.model.sample_next_token_tensor", scripted_sampler)
    result = model.generate_with_reasoning(
        torch.tensor([[1, 2]]),
        max_new_tokens=3,
        max_reasoning_tokens=4,
        reasoning_end_sequences=[(3, 4)],
        answer_prefix_ids=[6],
        temperature=0.0,
        **generation_kwargs,
    )

    assert result.finish_reason == "stop"
    assert result.reasoning_exhausted is False
    assert result.reasoning_ids == [5]
    assert result.answer_ids == []
    assert result.full_ids == [1, 2, 5, terminator]
    assert result.marker_ids == []
    assert state["index"] == 2


def test_generate_with_reasoning_rejects_invalid_arguments() -> None:
    model = nexusForCausalLM(_tiny_config())
    with pytest.raises(ValueError, match="one prompt at a time"):
        model.generate_with_reasoning(torch.tensor([[1], [2]]))
    prompt = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="max_reasoning_tokens"):
        model.generate_with_reasoning(prompt, max_reasoning_tokens=-1)
    with pytest.raises(TypeError, match="max_reasoning_tokens"):
        model.generate_with_reasoning(prompt, max_reasoning_tokens=cast(int, 1.5))
    with pytest.raises(ValueError, match="within the model vocabulary"):
        model.generate_with_reasoning(prompt, reasoning_end_sequences=[[200]])
    with pytest.raises(ValueError, match="non-empty token id sequences"):
        model.generate_with_reasoning(prompt, reasoning_end_sequences=[[]])
    with pytest.raises(ValueError, match="within the model vocabulary"):
        model.generate_with_reasoning(prompt, answer_prefix_ids=[200])
    with pytest.raises(ValueError, match="reasoning and answer budgets"):
        model.generate_with_reasoning(
            torch.arange(60).unsqueeze(0),
            max_reasoning_tokens=40,
            max_new_tokens=30,
            reasoning_end_sequences=[[100, 101]],
            answer_prefix_ids=[102],
        )


def test_encode_marker_ids_supports_tokenizers_without_keyword_argument() -> None:
    class PlainTokenizer:
        def encode(self, text: str) -> list[int]:
            return [4, 5]

    assert encode_marker_ids(PlainTokenizer(), "</reasoning>") == [4, 5]


def test_encode_marker_ids_requires_usable_tokenizer() -> None:
    with pytest.raises(ValueError):
        encode_marker_ids(None, "x")

    class EmptyTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return []

    with pytest.raises(ValueError):
        encode_marker_ids(EmptyTokenizer(), "x")


def test_evaluate_gsm8k_cot_extracts_answer_and_records_reasoning() -> None:
    prompts: list[str] = []

    def answer_model(prompt: str) -> str:
        prompts.append(prompt)
        return "<reasoning> step by step </reasoning><answer>42</answer>"

    result = evaluate_gsm8k_cot(answer_model, [{"id": 1, "prompt": "What is 6*7?", "answer": "42"}])
    assert result.status == "BENCHMARKED"
    assert result.correct == 1
    assert result.total == 1
    assert "<reasoning>" in prompts[0]
    assert result.examples[0]["reasoning"] == "step by step"
    assert result.examples[0]["error"] is None


def test_evaluate_reasoning_without_cot_records_no_reasoning() -> None:
    result = evaluate_reasoning(
        "gsm", lambda prompt: "42", [{"id": 1, "prompt": "q", "answer": "42"}]
    )
    assert result.correct == 1
    assert result.examples[0]["reasoning"] is None
