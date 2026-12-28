r"""
Tests for MoE routing and load balance.

Split out from the old catch-all file ``test_advanced_features.py``. Both load
balancing strategies -- router bias that needs no auxiliary loss and capacity
routing in the style of expert choice -- were each tested there, along with
multi-token prediction and sparse attention, so a broken router test goes to
three unrelated features instead of just ``model/moe.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from model.config import ModelConfig, MoEConfig, TrainingConfig
from model.core.model import nexusForCausalLM
from model.layers import DecoderLayer
from model.moe.moe import Expert, MoEMLP, clear_inference_caches, update_route_biases
from training.trainer.trainer import Trainer


def _config(**overrides: object) -> ModelConfig:
    base: dict[str, object] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_layers": 4,
        "num_attention_heads": 4,
        "shared_kv_heads": 2,
        "head_dimension": 8,
        "intermediate_size": 64,
        "max_context_length": 128,
    }
    base.update(overrides)
    return ModelConfig(**base)  # type: ignore[arg-type]


def _biased_mlp(rate: float = 0.1) -> MoEMLP:
    mlp = MoEMLP(
        8,
        16,
        4,
        num_experts_per_tok=1,
        route_bias_enable=True,
        route_bias_rate=rate,
    )
    with torch.no_grad():
        mlp.expert_gain.zero_()
        mlp.expert_gain[0] = 10.0
    return mlp


def test_route_bias_is_a_buffer_not_a_parameter() -> None:
    r"""A bias adjusted by the gradient would be trained off by the very loss that produces it, to
    stop it being learned away."""

    mlp = _biased_mlp()
    assert mlp.route_bias is not None
    assert "route_bias" not in dict(mlp.named_parameters())
    assert not mlp.route_bias.requires_grad
    assert "route_bias" in mlp.state_dict()
    identities = {id(parameter) for parameter in mlp.parameters()}
    assert id(mlp.route_bias) not in identities


def test_route_bias_moves_against_the_measured_load() -> None:
    mlp = _biased_mlp()
    mlp.train()
    mlp(torch.randn(4, 16, 8))
    pending = mlp._pending_load
    assert pending is not None
    counts = pending.tolist()
    overloaded = [index for index, count in enumerate(counts) if count > 0]
    assert overloaded, "the collapsed router should have loaded some experts"
    assert update_route_biases(mlp) == 1
    bias = mlp.route_bias
    assert bias is not None
    total = sum(counts)
    fair = total / len(counts)
    for index, count in enumerate(counts):
        if count == fair:
            expected = 0.0
        else:
            expected = -0.1 if count > fair else 0.1
        assert bias[index].item() == pytest.approx(expected, abs=1e-6), index
    consumed = mlp._pending_load
    assert consumed is not None and mlp._pending_tokens is not None
    assert float(consumed.abs().sum()) == 0.0
    assert float(mlp._pending_tokens) == 0.0


def test_route_bias_leaves_idle_experts_unchanged_when_nothing_routed() -> None:
    mlp = _biased_mlp()
    assert mlp.update_route_bias() is False
    bias = mlp.route_bias
    assert bias is not None
    assert torch.equal(bias, torch.zeros_like(bias))


def _reference_probabilities(mlp: MoEMLP, tokens: torch.Tensor) -> torch.Tensor:
    r"""
    Router probabilities computed from the prototypes, written out in full.

    The reference deliberately does not call the layer: it recomputes the dot product
    (``cosine`` times a learned gain) from the parameters so that a test cannot pass
    by comparing the implementation with itself.
    """

    directions = torch.nn.functional.normalize(mlp.expert_prototypes.detach(), dim=-1, eps=1e-6)
    unit = torch.nn.functional.normalize(tokens.detach().to(torch.float32), dim=-1, eps=1e-6)
    logits = (unit @ directions.t()) * torch.exp(mlp.expert_gain.detach().to(torch.float32))
    return torch.softmax(logits, dim=-1)


def test_route_bias_changes_which_experts_are_selected() -> None:
    mlp = MoEMLP(
        8,
        16,
        4,
        num_experts_per_tok=1,
        route_bias_enable=True,
        route_bias_rate=0.1,
        normalize_expert_weights=True,
    )
    mlp.eval()
    route_bias = mlp.route_bias
    assert route_bias is not None
    with torch.no_grad():
        direction = torch.tensor([1.0] + [0.0] * 7, dtype=torch.float32)
        mlp.expert_prototypes.copy_(direction)
        mlp.expert_gain.copy_(torch.tensor([3.0, 2.0, 1.0, 0.0]))
        hidden = torch.tensor([[1.0] * 8, [2.0] * 8])
        probabilities = _reference_probabilities(mlp, hidden)
        before = torch.topk(probabilities, 1, dim=-1).indices.tolist()
        route_bias.copy_(torch.tensor([-10.0, -10.0, 10.0, 10.0], dtype=route_bias.dtype))
        probabilities = _reference_probabilities(mlp, hidden)
        after = torch.topk(probabilities + route_bias, 1, dim=-1).indices.tolist()
    assert before == [[0], [0]]
    assert after == [[2], [2]]


def test_route_bias_keeps_gate_weights_on_the_unbiased_softmax() -> None:
    r"""Bias selects the experts; it must not rescale the mixture they form."""

    biased = MoEMLP(8, 16, 4, num_experts_per_tok=2, route_bias_enable=True)
    bias = biased.route_bias
    assert bias is not None
    with torch.no_grad():
        bias.copy_(torch.tensor([0.0, -10.0, 10.0, 0.0]))
    hidden = torch.randn(2, 5, 8)
    biased.eval()
    logits, _, gates, indices = biased._routing(hidden.reshape(-1, 8), 2, False)
    probabilities = torch.softmax(logits.float(), dim=-1).gather(-1, indices)
    assert 1 not in set(indices.reshape(-1).tolist())
    assert torch.allclose(
        gates.float(), probabilities / probabilities.sum(-1, keepdim=True), atol=1e-5
    )


def test_route_bias_and_prototype_repulsion_are_independent() -> None:
    r"""
    Bias fixes the load; repulsion spreads the prototypes apart. Neither substitutes for the
    other.

    Two things act on different objects: the bias is shifted by the measured token
    load, while repulsion is a term in the same parameter space for every batch.
    Publishing only one of the two would leave the other problem -- a cloud of
    collapsed prototypes that no bias can separate -- unhandled.
    """

    mlp = _biased_mlp()
    mlp.train()
    mlp(torch.randn(4, 16, 8))
    assert mlp.last_prototype_repulsion is not None
    torch.testing.assert_close(mlp.last_prototype_repulsion, mlp.prototype_repulsion())
    assert mlp.update_route_bias() is True


def test_route_bias_reducer_sums_across_ranks() -> None:
    r"""Ranks that each measure only their own tokens will drift apart."""

    mlp = _biased_mlp(rate=0.1)
    mlp.train()
    mlp(torch.randn(4, 16, 8))
    pending = mlp._pending_load
    assert pending is not None
    local = pending.clone()
    doubled = update_route_biases(mlp, reducer=lambda value: value * 2)
    bias = mlp.route_bias
    assert bias is not None
    assert doubled == 1
    fair = (local * 2).sum() / len(local)
    expected = torch.where(
        local * 2 > fair,
        torch.tensor(-0.1),
        torch.where(local * 2 < fair, torch.tensor(0.1), torch.tensor(0.0)),
    )
    assert torch.allclose(bias, expected, atol=1e-6)


def test_config_rejects_bias_balancing_on_top_of_expert_choice() -> None:
    with pytest.raises(ValueError, match="redundant"):
        MoEConfig(num_experts=4, route_mode="expert_choice", route_bias_enable=True)


def test_expert_choice_respects_its_capacity() -> None:
    mlp = MoEMLP(8, 16, 4, route_mode="expert_choice", expert_choice_capacity_factor=1.0)
    assert mlp.expert_capacity(16) == 4
    assert mlp.expert_capacity(17) == 5
    assert mlp.expert_capacity(1) == 1
    assert mlp.expert_capacity(0) == 0
    mlp.train()
    with torch.no_grad():
        direction = torch.tensor([1.0] + [0.0] * 7, dtype=torch.float32)
        mlp.expert_prototypes.copy_(direction)
        mlp.expert_gain.copy_(torch.tensor([10.0, 0.0, 0.0, 0.0]))
    hidden = torch.randn(1, 16, 8)
    output = mlp(hidden)
    assert output.shape == hidden.shape
    _, _, expert_ids, token_ids, _, capacity = mlp._expert_choice_routing(
        hidden.reshape(-1, 8), False
    )
    assert capacity == 4
    assert expert_ids.numel() == 4 * 4
    for expert in range(4):
        rows = token_ids[expert_ids == expert]
        assert rows.numel() == capacity
        assert rows.unique().numel() == rows.numel()


def test_expert_choice_drops_tokens_no_expert_wanted() -> None:
    r"""Coverage is what this mode trades off, so dropped tokens must be visible."""

    mlp = MoEMLP(8, 16, 8, route_mode="expert_choice", expert_choice_capacity_factor=1.0)
    mlp.train()
    with torch.no_grad():
        direction = torch.tensor([1.0] + [0.0] * 7, dtype=torch.float32)
        mlp.expert_prototypes.copy_(torch.stack([direction] * 6 + [-direction] * 2))
        mlp.expert_gain.copy_(torch.full((8,), 5.0))
    hidden = torch.randn(1, 8, 8)
    output = mlp(hidden)
    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    _, _, _, token_ids, _, capacity = mlp._expert_choice_routing(hidden.reshape(-1, 8), False)
    routed_tokens = torch.unique(token_ids)
    assert routed_tokens.numel() <= 6 * capacity
    assert routed_tokens.numel() < hidden.shape[1]


def test_expert_choice_gates_sum_to_one_per_routed_token() -> None:
    mlp = MoEMLP(8, 16, 4, route_mode="expert_choice", expert_choice_capacity_factor=2.0)
    mlp.train()
    hidden = torch.randn(2, 7, 8)
    _, _, _, token_ids, gates, _ = mlp._expert_choice_routing(hidden.reshape(-1, 8), False)
    totals = torch.zeros(14, dtype=torch.float32)
    totals.index_add_(0, token_ids, gates.detach().float())
    routed = torch.zeros(14, dtype=torch.bool)
    routed[token_ids] = True
    assert torch.allclose(totals[routed], torch.ones(int(routed.sum())), atol=1e-5)
    assert float(totals[~routed].abs().sum()) == 0.0


def test_expert_choice_output_matches_a_hand_written_reference() -> None:
    mlp = MoEMLP(4, 8, 3, route_mode="expert_choice", expert_choice_capacity_factor=1.0)
    mlp.eval()
    with torch.no_grad():
        for expert in cast(list[Expert], list(mlp.experts)):
            for projection in (expert.gate_proj, expert.up_proj, expert.down_proj):
                weight = cast(nn.Linear, projection).weight
                weight.copy_(
                    torch.arange(weight.numel(), dtype=torch.float32).reshape(weight.shape) / 97.0
                )
    hidden = torch.randn(1, 5, 4)
    tokens = hidden.reshape(-1, 4)
    capacity = mlp.expert_capacity(5)
    probabilities = _reference_probabilities(mlp, tokens)
    selected = torch.topk(probabilities.t().contiguous(), capacity, dim=-1).indices
    gates = torch.zeros_like(probabilities)
    for index in range(3):
        rows = selected[index]
        gates[rows, index] = probabilities[rows, index]
    totals = gates.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    gates = gates / totals
    expected = torch.zeros_like(tokens)
    for index in range(3):
        rows = selected[index]
        expert_module = cast(Expert, mlp.experts[index])
        gate_out, up_out = expert_module._gate_up(tokens[rows])
        result = expert_module.down_proj(torch.nn.functional.silu(gate_out) * up_out)
        expected = expected.index_add(0, rows, result * gates[rows, index][:, None])
    with torch.no_grad():
        actual = mlp(hidden)
    assert torch.allclose(actual.reshape(-1, 4), expected, atol=1e-5)


def test_expert_choice_is_differentiable_and_reports_a_load() -> None:
    mlp = MoEMLP(8, 16, 4, route_mode="expert_choice")
    mlp.train()
    mlp.collect_router_stats = True
    hidden = torch.randn(2, 6, 8, requires_grad=True)
    output = mlp(hidden)
    output.sum().backward()
    assert hidden.grad is not None
    assert float(hidden.grad.abs().sum()) > 0.0
    assert mlp.last_load_balance_loss is not None
    assert mlp.last_router_entropy is not None


def test_expert_choice_ignores_padding_in_the_load_histogram() -> None:
    mlp = MoEMLP(8, 16, 4, route_mode="expert_choice")
    mlp.train()
    hidden = torch.randn(1, 6, 8)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0]])
    mlp(hidden, attention_mask=mask)
    load = mlp._pending_load
    assert load is None
    assert mlp.last_prototype_repulsion is None or torch.isfinite(mlp.last_prototype_repulsion)


def test_expert_choice_capacity_counts_only_the_real_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""
    Padding must not open extra slots for experts.

    Six rows with four real tokens and four experts must give capacity 1, not
    capacity 2 from a count that includes padding rows. Padding must not receive
    any mixture either.
    """

    mlp = MoEMLP(8, 16, 4, route_mode="expert_choice", expert_choice_capacity_factor=1.0)
    mlp.eval()
    hidden = torch.randn(1, 6, 8)
    valid = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.bool)
    packed_keep = (
        torch.tril(torch.ones(6, 6, dtype=torch.bool)) & valid[:, None] & valid[None, :]
    )[None, None]
    original = mlp._expert_choice_routing
    for mask in (valid[None], packed_keep):
        routed: list[int] = []

        def spy(
            tokens: torch.Tensor, training: bool, routed: list[int] = routed
        ) -> tuple[Any, ...]:
            routed.append(tokens.size(0))
            return original(tokens, training)

        with monkeypatch.context() as patch:
            patch.setattr(mlp, "_expert_choice_routing", spy)
            with torch.no_grad():
                output = mlp(hidden, attention_mask=mask)
        assert routed == [4], mask.shape
        assert output.shape == hidden.shape
        assert torch.equal(output[0, 4:], torch.zeros(2, 8))


def test_expert_choice_does_not_route_an_all_padding_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mlp = MoEMLP(8, 16, 4, route_mode="expert_choice", expert_choice_capacity_factor=1.0)
    mlp.train()
    hidden = torch.randn(1, 5, 8, requires_grad=True)
    routed: list[int] = []
    original = mlp._expert_choice_routing

    def spy(tokens: torch.Tensor, training: bool) -> tuple[Any, ...]:
        routed.append(tokens.size(0))
        return original(tokens, training)

    with monkeypatch.context() as patch:
        patch.setattr(mlp, "_expert_choice_routing", spy)
        output = mlp(hidden, attention_mask=torch.zeros(1, 5, dtype=torch.long))
    assert routed == []
    assert mlp.last_router_logits is None
    assert torch.equal(output, torch.zeros_like(hidden))
    output.sum().backward()
    assert hidden.grad is not None
    assert torch.equal(hidden.grad, torch.zeros_like(hidden))


def test_expert_choice_decode_stays_sparse_instead_of_densifying() -> None:
    r"""
    A single-token step must not assign tokens to every expert.

    Capacity is bounded by the token count, so at a decode step the rule hits
    ``capacity == token_count`` and selects the whole set of experts: a dense
    mixture with renormalized gates, costing ``num_experts`` times the expected
    cost per token. The layer instead routes per token, as the FLOP model assumes.
    """

    mlp = MoEMLP(8, 16, 4, route_mode="expert_choice", expert_choice_capacity_factor=1.25)
    assert mlp.expert_choice_top_k == 1
    assert mlp.uses_expert_choice(1) is False
    assert mlp.uses_expert_choice(4) is True
    mlp.eval()
    with torch.no_grad():
        single = torch.randn(1, 1, 8)
        _, _, _, indices = mlp._routing(single.reshape(-1, 8), mlp.expert_choice_top_k, False)
    selected = set(indices.reshape(-1).tolist())
    assert len(selected) == 1, f"a decode step must use one expert, used {sorted(selected)}"


def test_expert_choice_decode_equals_a_plain_topk_layer() -> None:
    mlp = MoEMLP(8, 16, 4, route_mode="expert_choice", expert_choice_capacity_factor=1.25)
    reference = MoEMLP(
        8,
        16,
        4,
        num_experts_per_tok=mlp.expert_choice_top_k,
        normalize_expert_weights=mlp.normalize_expert_weights,
    )
    reference.load_state_dict(mlp.state_dict())
    hidden = torch.randn(1, 1, 8)
    mlp.eval()
    reference.eval()
    with torch.no_grad():
        assert torch.allclose(mlp(hidden), reference(hidden), atol=1e-6)


def test_topk_routing_is_unchanged_by_the_new_configuration_keys() -> None:

    mlp = MoEMLP(
        8,
        16,
        4,
        num_experts_per_tok=2,
        normalize_expert_weights=True,
        route_mode="topk",
        route_bias_enable=False,
    )
    mlp.train()
    hidden = torch.randn(2, 5, 8)
    _, probabilities, gates, indices = mlp._routing(hidden.reshape(-1, 8), 2, False)
    assert mlp.route_bias is None
    assert mlp.last_prototype_repulsion is None
    assert indices.shape == (10, 2)
    expected = torch.topk(probabilities, 2, dim=-1)
    assert torch.equal(indices, expected.indices)
    normalized = expected.values / expected.values.sum(dim=-1, keepdim=True)
    assert torch.allclose(gates.float(), normalized, atol=1e-6)


def test_model_builds_moe_layers_with_the_configured_router() -> None:
    config = _config(
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=2,
            route_bias_enable=True,
            route_mode="topk",
        )
    )
    model = nexusForCausalLM(config)
    layer = model.transformer.layers[0]
    assert isinstance(layer, DecoderLayer)
    mlp = layer.mlp
    assert isinstance(mlp, MoEMLP)
    assert mlp.route_bias is not None
    assert mlp.route_mode == "topk"


def _microbatches(count: int = 2) -> Dataset[Any]:
    torch.manual_seed(7)
    return _BatchList([{"input_ids": torch.randint(0, 64, (1, 8))} for _ in range(count)])


class _BatchList(Dataset[Any]):
    r"""A fixed list of microbatches, appearing as a map-style dataset that ``train`` needs."""

    def __init__(self, batches: list[dict[str, torch.Tensor]]) -> None:
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.batches[index]


def _bias_balanced_trainer(checkpoint_dir: str) -> tuple[Trainer, nexusForCausalLM]:
    config = _config(
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=1,
            route_bias_enable=True,
            route_bias_rate=0.1,
        )
    )
    model = nexusForCausalLM(config)
    training = TrainingConfig(
        batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=1,
        warmup_steps=0,
        mixed_precision="none",
        activation_checkpointing=False,
        save_every_steps=0,
        eval_every_steps=0,
        log_every_steps=0,
        checkpoint_dir=checkpoint_dir,
    )
    return Trainer(model, training, tokenizer=None, device="cpu"), model


def test_trainer_moves_the_router_bias_once_per_applied_step(tmp_path: Path) -> None:
    trainer, model = _bias_balanced_trainer(str(tmp_path / "checkpoints"))
    mlp = model.transformer.layers[0].mlp
    assert isinstance(mlp, MoEMLP)
    trainer.train(_microbatches(), max_steps=1)
    assert trainer.state.global_step == 1
    assert trainer.state.route_bias_updates == len(
        [1 for layer in model.transformer.layers if isinstance(layer.mlp, MoEMLP)]
    )
    bias = mlp.route_bias
    assert bias is not None
    assert float(bias.abs().sum()) > 0.0
    after_first = bias.clone()
    trainer.train(_microbatches(), max_steps=2)
    assert trainer.state.route_bias_updates == 2 * len(
        [1 for layer in model.transformer.layers if isinstance(layer.mlp, MoEMLP)]
    )
    assert not torch.equal(after_first, bias)


def test_trainer_leaves_the_bias_alone_when_balancing_is_off(tmp_path: Path) -> None:
    model = nexusForCausalLM(_config(moe=MoEConfig(num_experts=4, num_experts_per_tok=1)))
    training = TrainingConfig(
        batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=1,
        warmup_steps=0,
        mixed_precision="none",
        activation_checkpointing=False,
        save_every_steps=0,
        eval_every_steps=0,
        log_every_steps=0,
        checkpoint_dir=str(tmp_path / "checkpoints"),
    )
    trainer = Trainer(model, training, tokenizer=None, device="cpu")
    trainer.train(_microbatches(), max_steps=1)
    assert trainer.state.route_bias_updates == 0


def test_trainer_trains_the_prediction_heads_through_its_own_loop(tmp_path: Path) -> None:
    r"""The heads only exist during training, so the trainer's loss is the only path that can reach
    them."""

    model = nexusForCausalLM(_config(mtp_num_layers=1, mtp_loss_weight=1.0))
    training = TrainingConfig(
        batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=1,
        warmup_steps=0,
        mixed_precision="none",
        activation_checkpointing=False,
        save_every_steps=0,
        eval_every_steps=0,
        log_every_steps=0,
        checkpoint_dir=str(tmp_path / "checkpoints"),
    )
    trainer = Trainer(model, training, tokenizer=None, device="cpu")
    head = model.mtp_head
    assert head is not None
    fusion_weight = cast(nn.Linear, head.fusion[0]).weight
    before = fusion_weight.detach().clone()
    trainer.train(_microbatches(), max_steps=1)
    assert trainer.state.global_step == 1
    assert not torch.equal(before, fusion_weight)


def test_route_bias_shrinks_the_load_spread_over_repeated_steps() -> None:
    r"""Bias is added to the selection scores, so it must push back against the busiest expert."""

    torch.manual_seed(0)
    mlp = MoEMLP(
        16, 16, num_experts=4, num_experts_per_tok=1, route_bias_enable=True, route_bias_rate=5e-3
    )
    mlp.train()
    hidden = torch.randn(256, 16)
    spreads = []
    for _ in range(8):
        with torch.no_grad():
            mlp(hidden, is_prefill=True)
        load = mlp._pending_load
        assert load is not None
        spreads.append(int(load.max() - load.min()))
        assert mlp.update_route_bias() is True
    assert max(spreads) < 200, spreads
    assert spreads[-1] < spreads[0], spreads


def test_route_bias_fair_share_scales_with_top_k() -> None:
    r"""With top-k routing, load counts assignments, so the fair share is k*T/E."""

    mlp = MoEMLP(
        16, 16, num_experts=4, num_experts_per_tok=2, route_bias_enable=True, route_bias_rate=1e-2
    )
    load = mlp._pending_load
    tokens = mlp._pending_tokens
    assert load is not None and tokens is not None
    load.copy_(torch.tensor([40.0, 40.0, 24.0, 24.0]))
    tokens.fill_(64.0)
    assert mlp.update_route_bias() is True
    bias = mlp.route_bias
    assert bias is not None
    assert bias[2].item() > 0.0 and bias[3].item() > 0.0
    assert bias[0].item() < 0.0 and bias[1].item() < 0.0


def test_a_mask_on_another_device_is_moved_to_match_the_router() -> None:
    r"""
    Routing masks and router probabilities must be on the same device.

    A mask left on another device makes the masked reduction throw, and the step dies
    on a tensor the caller has no reason to suspect. The ``meta`` device is the second
    real device that needs no accelerator, enough to put the two things on two
    different devices.
    """

    mlp = _biased_mlp()
    mlp._pending_load = torch.zeros(4)
    mlp._pending_tokens = torch.zeros(())

    probabilities = torch.tensor([[0.7, 0.3, 0.5, 0.5]], device="meta")
    mask = torch.tensor([[1, 1]], device="cpu")

    importance, valid, valid_count = mlp._load_and_importance(probabilities, mask, 2)

    assert valid is not None
    assert valid.device.type == "meta"
    assert importance.device == probabilities.device
    assert valid_count.device == probabilities.device


def test_a_mask_already_on_the_router_device_is_left_where_it_is() -> None:
    r"""The ordinary path copies nothing at all."""

    mlp = _biased_mlp()
    mlp._pending_load = torch.zeros(4)
    mlp._pending_tokens = torch.zeros(())

    probabilities = torch.tensor([[0.7, 0.3, 0.5, 0.5]])
    mask = torch.tensor([[1, 0]])

    importance, valid, valid_count = mlp._load_and_importance(probabilities, mask, 2)

    assert valid is not None
    assert valid.device == probabilities.device
    assert importance[0] == pytest.approx(0.7)
    assert importance[1] == pytest.approx(0.3)
    assert valid_count == 1


def test_leaving_serving_releases_the_fused_expert_stacks() -> None:
    r"""
    The fused stacks are a second full copy of every expert weight.

    ``_stacked_weights`` duplicates all experts and ``_router_constants`` duplicates
    the prototype table. Both are keyed by parameter version, so dropping them costs
    one rebuild only, and no training path reads them -- but a model that returns to
    training without clearing keeps that copy alive next to the gradients, optimizer
    state and activations.
    """

    torch.manual_seed(0)
    mlp = MoEMLP(32, 64, 4, num_experts_per_tok=2, route_bias_enable=True)
    mlp.eval()
    with torch.no_grad():
        mlp(torch.randn(1, 2, 32))
    assert mlp._stacked_weights() is not None
    assert mlp._stacked_cache is not None
    assert mlp._router_constants_cache is not None

    hidden = torch.randn(1, 5, 32)
    with torch.no_grad():
        served = mlp(hidden)

    mlp.train()
    assert mlp._stacked_cache is None
    assert mlp._stacked_key is None
    assert mlp._router_constants_cache is None
    assert mlp._router_constants_key is None

    mlp.eval()
    with torch.no_grad():
        re_served = mlp(hidden)
    assert torch.allclose(re_served, served, atol=1e-6)


def test_the_inference_cache_clear_walks_the_whole_module_tree() -> None:
    r"""Module-level helper for callers that cannot change the mode."""

    torch.manual_seed(0)
    container = nn.Sequential(
        MoEMLP(32, 64, 4, num_experts_per_tok=2),
        MoEMLP(32, 64, 4, num_experts_per_tok=1),
    )
    container.eval()
    for mlp in container:
        with torch.no_grad():
            mlp(torch.randn(1, 3, 32))
        assert mlp._stacked_weights() is not None

    assert clear_inference_caches(container) == 2
    assert all(mlp._stacked_cache is None for mlp in container)
    assert all(mlp._router_constants_cache is None for mlp in container)
    assert all(not mlp._expert_probe_cache for mlp in container)
    assert all(not mlp._assignment_token_cache for mlp in container)


def test_the_expert_boundaries_replace_a_second_device_transfer() -> None:
    r"""
    Present expert ids are read from the boundaries, not fetched a second time.

    The earlier dispatch read the boundaries and the unique expert ids in two separate
    device-to-host transfers, and one decode step drained two queues per MoE layer.
    The boundaries already say which experts own which rows, so the ids are read from there.
    """

    mlp = MoEMLP(32, 64, 4, num_experts_per_tok=1)
    for assignment in (
        torch.tensor([0, 0, 0, 0]),
        torch.tensor([0, 0, 3, 3]),
        torch.tensor([1, 2, 2, 3]),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([2, 2, 2, 2]),
    ):
        boundaries, expert_ids = mlp._expert_boundaries(assignment)
        assert expert_ids == sorted(assignment.unique_consecutive().tolist())
        for expert_id in expert_ids:
            assert boundaries[expert_id] == int((assignment == expert_id).nonzero()[0])
            assert boundaries[expert_id + 1] == int((assignment == expert_id).nonzero()[-1]) + 1


def test_assignment_token_ids_are_built_once_per_shape() -> None:
    r"""Every decode step asks for the same vector; one allocation serves all."""

    mlp = MoEMLP(32, 64, 4, num_experts_per_tok=2)
    device = torch.device("cpu")
    first = mlp._assignment_token_ids(4, 2, device)
    assert first.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert mlp._assignment_token_ids(4, 2, device) is first
    other = mlp._assignment_token_ids(2, 2, device)
    assert other.tolist() == [0, 0, 1, 1]
    assert other is not first
    mlp.clear_inference_caches()
    assert not mlp._assignment_token_cache


def test_a_top_one_routing_writes_the_output_instead_of_accumulating_it() -> None:
    r"""
    A token routed to an expert is written once, and that is cheaper.

    The routed output is accumulated per expert group. Top-1 routing sends each token
    to exactly one expert, so no token is written twice and the write can replace the
    accumulation -- but only in that case, and the result with the same gradients must
    be identical either way.
    """

    torch.manual_seed(0)
    mlp = MoEMLP(32, 64, 4, num_experts_per_tok=1)
    tokens = torch.randn(6, 32, requires_grad=True)
    gates = torch.ones(6)
    sorted_expert = torch.tensor([0, 0, 1, 1, 2, 3])
    sorted_token = torch.tensor([0, 3, 1, 4, 2, 5])
    shape = torch.Size([6, 32])

    written = mlp._dispatch_sorted(
        tokens, sorted_expert, sorted_token, gates, shape, one_assignment_per_token=True
    )
    accumulated = mlp._dispatch_sorted(
        tokens, sorted_expert, sorted_token, gates, shape, one_assignment_per_token=False
    )
    torch.testing.assert_close(written, accumulated, rtol=0.0, atol=0.0)

    written.sum().backward()
    written_grad = tokens.grad.clone()
    tokens.grad = None
    accumulated.sum().backward()
    assert tokens.grad is not None
    torch.testing.assert_close(written_grad, tokens.grad, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("top_k", (2, 4))
def test_decode_one_token_matches_the_sorted_dispatch(top_k: int) -> None:
    r"""
    A decode step runs each expert in turn but must match the general dispatch path.

    The decode path has only ``top_k`` assignments, so it calls each expert directly
    and sums in id order; the general path argsorts/gathers/index_adds and serves
    prefill and batches. The two paths must agree bit for bit, or a greedy answer will
    change with batch shape.
    """

    torch.manual_seed(0)
    mlp = MoEMLP(32, 64, 4, num_experts_per_tok=top_k).eval()
    tokens = torch.randn(1, 32)
    with torch.inference_mode():
        routed = mlp._routed_output(tokens)
        _, _, gates, top_indices = mlp._routing(tokens, top_k, False)
        flat_expert = top_indices.reshape(-1)
        flat_gate = gates.reshape(-1)
        assignment_tokens = mlp._assignment_token_ids(1, top_k, tokens.device)
        order = torch.argsort(flat_expert, stable=True)
        reference = mlp._dispatch_sorted(
            tokens,
            flat_expert[order],
            assignment_tokens[order],
            flat_gate[order],
            tokens.shape,
        )
    torch.testing.assert_close(routed, reference, rtol=0.0, atol=0.0)


def test_group_limited_routing_matches_topk_after_split() -> None:
    r"""Fine-grained 4x1296 -> 8x648 plus group_limited must preserve the function at init."""

    torch.manual_seed(0)
    base = MoEMLP(
        hidden_size=16,
        intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        route_mode="topk",
        route_bias_enable=True,
    )
    fine = MoEMLP(
        hidden_size=16,
        intermediate_size=4,
        num_experts=8,
        num_experts_per_tok=2,
        route_mode="group_limited",
        group_size=2,
        route_bias_enable=True,
    )
    with torch.no_grad():
        for index in range(4):
            for name in ("gate_proj", "up_proj"):
                weight = getattr(base.experts[index], name).weight
                getattr(fine.experts[2 * index], name).weight.copy_(weight[:4])
                getattr(fine.experts[2 * index + 1], name).weight.copy_(weight[4:])
            down = base.experts[index].down_proj.weight
            fine.experts[2 * index].down_proj.weight.copy_(down[:, :4])
            fine.experts[2 * index + 1].down_proj.weight.copy_(down[:, 4:])
        fine.expert_prototypes.copy_(base.expert_prototypes.repeat_interleave(2, dim=0))
        fine.expert_gain.copy_(base.expert_gain.repeat_interleave(2))
        fine.route_bias.copy_(base.route_bias.repeat_interleave(2))

    base.eval()
    fine.eval()
    inputs = torch.randn(3, 16)
    with torch.inference_mode():
        torch.testing.assert_close(fine(inputs), base(inputs), rtol=0.0, atol=1e-5)


def test_group_limited_config_validation() -> None:
    with pytest.raises(ValueError, match="group_size"):
        MoEConfig(num_experts=8, num_experts_per_tok=2, route_mode="group_limited", group_size=3)
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        MoEConfig(num_experts=8, num_experts_per_tok=5, route_mode="group_limited", group_size=2)
    MoEConfig(num_experts=8, num_experts_per_tok=2, route_mode="group_limited", group_size=2)


def test_load_balance_tensor_is_differentiable_and_opt_in() -> None:
    r"""The router keeps the balance tensor differentiable; float telemetry stays a detached
    copy."""

    mlp = MoEMLP(8, 16, 4, num_experts_per_tok=2).train()
    hidden = torch.randn(2, 6, 8, requires_grad=True)
    output = mlp(hidden)
    output.sum().backward()
    balance = mlp.last_load_balance_tensor
    assert balance is not None
    assert balance.requires_grad
    assert balance.dim() == 0
    assert mlp.last_load_balance_loss is None

    mlp.zero_grad(set_to_none=True)
    mlp.collect_router_stats = True
    hidden = torch.randn(2, 6, 8, requires_grad=True)
    mlp(hidden).sum().backward()
    assert mlp.last_load_balance_loss is not None
    assert torch.isfinite(torch.as_tensor(mlp.last_load_balance_loss))
    assert mlp.last_load_balance_tensor is not None


def test_small_assignment_order_and_boundaries_agree_with_the_general_path() -> None:
    mlp = MoEMLP(8, 16, 4, num_experts_per_tok=2)

    assignments = torch.tensor([2, 0, 2, 1, 0])
    order = mlp._stable_assignment_order(assignments)
    assert torch.equal(order, torch.argsort(assignments, stable=True))
    boundaries, expert_ids = mlp._expert_boundaries(assignments[order])
    assert boundaries == [0, 2, 3, 5, 5]
    assert expert_ids == [0, 1, 2]

    large = torch.arange(100) // 25
    assert mlp._expert_boundaries(large) == ([0, 25, 50, 75, 100], [0, 1, 2, 3])
    small = large[:64]
    assert mlp._expert_boundaries(small) == ([0, 25, 50, 64, 64], [0, 1, 2])


def test_load_balance_tensor_is_none_in_eval() -> None:
    mlp = MoEMLP(8, 16, 4, num_experts_per_tok=2)
    mlp.eval()
    with torch.no_grad():
        mlp(torch.randn(2, 6, 8))
    assert mlp.last_load_balance_tensor is None


def test_proportional_route_bias_moves_smoothly() -> None:
    """Bias scales with the step: small for small deviations, larger for larger ones (clipped)."""

    mlp = MoEMLP(
        8,
        16,
        4,
        num_experts_per_tok=1,
        route_bias_enable=True,
        route_bias_rate=0.1,
        route_bias_mode="proportional",
    )
    with torch.no_grad():
        mlp.expert_gain.zero_()
        mlp.expert_gain[0] = 10.0
    mlp.train()
    mlp(torch.randn(1, 32, 8))
    bias = mlp.route_bias
    assert bias is not None
    moved = mlp.update_route_bias()
    assert moved is True
    assert bias[0].item() < 0.0


def test_model_adds_load_balance_aux_loss() -> None:
    r"""With load_balance_coef > 0, aux_loss gains a load-balancing term."""

    config = _config(
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            dense_layers=(0,),
            load_balance_coef=0.1,
        )
    )
    model = nexusForCausalLM(config)
    model.train()
    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    output = model(input_ids, labels=input_ids)
    assert output.loss is not None
    assert output.aux_loss is not None
    assert output.load_balance_loss is not None
    torch.testing.assert_close(
        output.aux_loss, 0.1 * output.load_balance_loss, rtol=1e-5, atol=1e-6
    )
    output.loss.backward()
    for layer in model.transformer.layers[1:]:
        mlp = cast(MoEMLP, layer.mlp)
        assert mlp.expert_prototypes.grad is not None
        assert torch.isfinite(mlp.expert_prototypes.grad).all()
