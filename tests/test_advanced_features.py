r"""
Tests model features that exist as architecture, not as defaults.

Many-token prediction, block-sparse indexer targets, hybrid state-space
stacks, and two MoE load-balancing strategies all have to be enabled
explicitly. A feature nobody trained is a feature that will atrophy, so each
is tested here for the exact property that makes it worth enabling: that it
actually reaches its target, that it is initialized from something meaningful,
and that its composition rules refuse what it cannot deliver.

"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest
import torch
from torch import nn

from inference.engine.engine import InferenceEngine
from model.attention import AttentionBlock, LensAttention
from model.config import (
    AttentionConfig,
    InferenceConfig,
    ModelConfig,
    RecencyConfig,
)
from model.core.model import nexusForCausalLM
from model.ssm import SelectiveStateSpace, StateSpaceBlock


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


def _sparse_config(**overrides: object) -> ModelConfig:
    attention = AttentionConfig(
        sparse_enable=True,
        sparse_block_size=4,
        sparse_topk_blocks=2,
        sparse_local_window=8,
        sparse_index_loss_weight=0.1,
    )
    return replace(_config(num_layers=2), attention=attention, recency=RecencyConfig(mode="none"))


def test_mtp_head_is_absent_unless_configured() -> None:
    model = nexusForCausalLM(_config())
    assert model.mtp_head is None
    with torch.no_grad():
        output = model(torch.randint(0, 64, (1, 6)), labels=torch.randint(0, 64, (1, 6)))
    assert output.mtp_logits is None
    assert output.mtp_loss is None


def test_mtp_head_initializes_from_the_trailing_decoder_layers() -> None:
    r"""
    Depth ``d`` continues from decoder layer ``num_layers - d``, so it starts there.

    A fresh random head would predict from noise over tokens the main stack has
    already represented, and the copy is the only thing that makes the auxiliary
    loss carry information at step zero.

    Heads are indexed from the end of the stack going backwards. Asserting the copy
    via ``first_layer_index + offset`` cannot distinguish the two orders, and that
    expression itself let a reversed pair slip through: with two heads it compared
    head 1 against decoder layer ``num_layers - 2``, a pairing that belongs to head
    2. So here the source is stated as ``num_layers - d``.

    """

    model = nexusForCausalLM(_config(mtp_num_layers=2))
    head = model.mtp_head
    assert head is not None
    assert head.first_layer_index == model.config.num_layers - 1
    for offset, head_layer in enumerate(head.layers):
        source = model.transformer.layers[model.config.num_layers - 1 - offset]
        head_state = head_layer.state_dict()
        source_state = source.state_dict()
        assert head_state.keys() == source_state.keys()
        for name, tensor in source_state.items():
            assert torch.equal(head_state[name], tensor), name


def test_a_deeper_mtp_stack_keeps_the_contract_at_every_depth() -> None:
    r"""
    With more than two heads, the shallowest head still starts from the last block.

    The reversed pairing only matches the intended pairing at depth 1, so a
    two-head check alone would not catch it.

    """

    model = nexusForCausalLM(_config(mtp_num_layers=3))
    head = model.mtp_head
    assert head is not None
    for offset, head_layer in enumerate(head.layers):
        source = model.transformer.layers[model.config.num_layers - 1 - offset]
        assert head_layer.layer_index == source.layer_index
        head_state = head_layer.state_dict()
        source_state = source.state_dict()
        for name, tensor in source_state.items():
            assert torch.equal(head_state[name], tensor), name
    assert not torch.equal(
        head.layers[0].state_dict()["attention.attention.qkv_proj.weight"],
        head.layers[2].state_dict()["attention.attention.qkv_proj.weight"],
    )


def test_mtp_loss_is_weighted_into_the_training_objective() -> None:
    labels = torch.randint(0, 64, (2, 10))
    plain = nexusForCausalLM(_config())
    weighted = nexusForCausalLM(_config(mtp_num_layers=2, mtp_loss_weight=0.5))
    missing, unexpected = weighted.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(name.startswith("mtp_head.") for name in missing)
    plain.eval()
    weighted.eval()
    main_loss = plain(input_ids=labels, labels=labels).loss
    output = weighted(input_ids=labels, labels=labels)
    assert output.mtp_loss is not None
    assert len(output.mtp_logits) == 2
    expected = main_loss + 0.5 * output.mtp_loss
    assert torch.allclose(output.loss, expected)


def test_mtp_auxiliary_loss_sees_the_same_hidden_states_on_both_training_paths() -> None:
    r"""
    ``MultiTokenPredictionHead`` documents that it takes input before the output norm,
    so both training-path losses must pass exactly that.

    The chunked path (``return_logits=False``) passes the transformer output while
    the full-logits path passes the normalized tensor, so the MTP gradient is
    computed on different inputs and the path the trainer actually uses deviates
    from the other by about 1e-6 relatively.

    """

    model = nexusForCausalLM(_config(mtp_num_layers=1))
    model.eval()
    input_ids = torch.randint(0, 64, (1, 8))
    pre_norm = model.transformer(model.embed_tokens(input_ids)).logits
    assert not torch.allclose(pre_norm, model.norm(pre_norm))

    seen: list[torch.Tensor] = []
    auxiliary = model._auxiliary_losses  # noqa: SLF001

    def spy(output, hidden_states, ids, labels, segment_ids):  # type: ignore[no-untyped-def]
        seen.append(hidden_states.detach().clone())
        return auxiliary(output, hidden_states, ids, labels, segment_ids)

    model._auxiliary_losses = spy  # type: ignore[method-assign]
    with torch.no_grad():
        model(input_ids, labels=input_ids, return_logits=False)
        model(input_ids, labels=input_ids)
    assert len(seen) == 2
    for hidden_states in seen:
        assert torch.allclose(hidden_states, pre_norm, atol=1e-6)


def test_the_loss_chunk_budget_does_not_grow_with_the_batch() -> None:
    r"""
    Chunk logits must stay within the element budget at any batch size.

    The earlier chunk was a slice along the sequence axis, so it carried every row
    of the batch: logits materialized by the loop are ``batch * chunk * vocab``
    elements, and the budget that existed to bound exactly that product was
    promised to hold by only about a batch factor. A run with a large vocabulary
    was then killed by the OOM killer on a chunk the budget said was fine.

    """

    from model.core.model_helpers import _LOSS_CHUNK_ELEMENTS

    model = nexusForCausalLM(_config(vocab_size=4096))
    model.eval()
    shapes: list[tuple[int, ...]] = []
    project = model._project_vocab  # noqa: SLF001

    def spy(hidden_states: torch.Tensor) -> torch.Tensor:
        projected = project(hidden_states)
        shapes.append(tuple(projected.shape))
        return projected

    model._project_vocab = spy  # type: ignore[method-assign]
    hidden = torch.randn(8, 64, model.config.hidden_size)
    labels = torch.randint(0, model.config.vocab_size, (8, 64))
    with torch.no_grad():
        model._chunked_ce_and_z(hidden, labels, segment_ids=None, z_loss=True)
    assert shapes
    for shape in shapes:
        assert len(shape) == 2
        assert shape[0] * shape[1] <= _LOSS_CHUNK_ELEMENTS


def test_the_chunked_loss_matches_the_full_projection_for_a_batch() -> None:
    r"""Flattening rows must not change the loss it computes."""

    model = nexusForCausalLM(_config(vocab_size=128))
    model.eval()
    hidden = torch.randn(3, 16, model.config.hidden_size)
    labels = torch.randint(0, model.config.vocab_size, (3, 16))
    labels[0, :3] = -100
    with torch.no_grad():
        chunked, z_chunked = model._chunked_ce_and_z(  # noqa: SLF001
            hidden, labels, segment_ids=None, z_loss=True
        )
        logits = model._project_vocab(hidden[:, :-1, :])  # noqa: SLF001
        reference = torch.nn.functional.cross_entropy(
            logits.reshape(-1, model.config.vocab_size).float(),
            labels[..., 1:].reshape(-1),
            ignore_index=-100,
        )
    assert float(chunked) == pytest.approx(float(reference), rel=1e-5)
    assert z_chunked is not None


def test_mtp_loss_reaches_the_prediction_head_gradients() -> None:
    model = nexusForCausalLM(_config(mtp_num_layers=1, mtp_loss_weight=1.0))
    model.train()
    labels = torch.randint(0, 64, (1, 8))
    output = model(input_ids=labels, labels=labels, return_logits=False)
    output.loss.backward()
    head = model.mtp_head
    assert head is not None
    fusion_weight = cast(nn.Linear, head.fusion[0]).weight
    assert fusion_weight.grad is not None
    assert float(fusion_weight.grad.abs().sum()) > 0.0


def test_mtp_depths_predict_differently_further_ahead() -> None:
    r"""A head predicting token ``t + d + 1`` must not be a copy of the main head."""

    model = nexusForCausalLM(_config(mtp_num_layers=2))
    model.eval()
    labels = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        output = model(input_ids=labels, labels=labels)
    first, second = cast_tensor(output.mtp_logits[0]), cast_tensor(output.mtp_logits[1])
    assert first.shape[1] == 10
    assert second.shape[1] == 9
    assert not torch.allclose(first[:, :9], second)


def test_mtp_label_masks_stop_at_each_head_own_depth() -> None:
    r"""
    On packed input, a depth-``d`` head must not see the following document.

    The target at label index ``i`` is predicted from position ``i - d - 1``, so
    the document check must grow with depth. A single shared mask would let a
    depth-3 head supervise a target that falls into a following document.

    """

    labels = torch.arange(12).reshape(1, 12)
    segments = torch.tensor([[0] * 6 + [1] * 6])
    masks = nexusForCausalLM._mtp_label_masks(labels, 3, segments)
    assert [int(mask.sum()) for mask in masks] == [8, 6, 4]
    for depth, mask in enumerate(masks, start=1):
        for row, column in zip(*mask.nonzero(as_tuple=True), strict=True):
            assert int(segments[row, column + depth + 1]) == int(segments[row, column])


def test_mtp_ignored_labels_are_not_supervised() -> None:
    labels = torch.randint(0, 64, (1, 9))
    labels[0, 3] = -100
    masks = nexusForCausalLM._mtp_label_masks(labels, 2, None)
    assert not bool(masks[0][0, 1])
    assert not bool(masks[1][0, 0])
    assert bool(masks[0][0, 2])
    assert bool(masks[1][0, 1])


def test_generation_never_runs_the_prediction_heads() -> None:
    model = nexusForCausalLM(_config(mtp_num_layers=2))
    model.eval()
    with torch.no_grad():
        generated = model.generate(torch.randint(0, 64, (1, 5)), max_new_tokens=3)
    assert generated.shape == (1, 8)
    assert model.mtp_head is not None


def cast_tensor(value: torch.Tensor | None) -> torch.Tensor:
    assert value is not None
    return value


def test_indexer_objective_is_computed_and_weighted_when_enabled() -> None:
    r"""
    The objective must touch the total loss, or the indexer is never trained.

    Two runs on the same weights differing only in the penalty weight differ by
    exactly the weighted indexer term.

    """

    config = _sparse_config()
    weighted = nexusForCausalLM(config)
    unweighted_config = replace(
        config, attention=replace(config.attention, sparse_index_loss_weight=0.0)
    )
    unweighted = nexusForCausalLM(unweighted_config)
    unweighted.load_state_dict(weighted.state_dict())
    weighted.train()
    unweighted.train()
    labels = torch.randint(0, 64, (1, 16))
    with_term = weighted(input_ids=labels, labels=labels)
    without_term = unweighted(input_ids=labels, labels=labels)
    assert with_term.indexer_aux_loss is not None
    assert float(with_term.indexer_aux_loss.detach()) > 0.0
    assert without_term.indexer_aux_loss is None
    expected = without_term.loss + 0.1 * with_term.indexer_aux_loss
    assert torch.allclose(with_term.loss, expected)


def test_indexer_objective_trains_the_indexer_projections() -> None:
    r"""Block selection is an argmax, so this term is the indexer's only gradient."""

    model = nexusForCausalLM(_sparse_config())
    model.train()
    labels = torch.randint(0, 64, (1, 16))
    output = model(input_ids=labels, labels=labels, return_logits=False)
    output.loss.backward()
    layer = model.transformer.layers[0]
    block = cast(AttentionBlock, layer.attention)
    indexer = cast(LensAttention, block.attention).block_indexer
    assert indexer is not None
    weight = indexer.query_proj.weight
    assert weight.grad is not None
    assert float(weight.grad.abs().sum()) > 0.0


def test_indexer_objective_is_skipped_at_zero_weight() -> None:
    config = _sparse_config()
    config = replace(config, attention=replace(config.attention, sparse_index_loss_weight=0.0))
    model = nexusForCausalLM(config)
    model.train()
    labels = torch.randint(0, 64, (1, 16))
    output = model(input_ids=labels, labels=labels)
    assert output.indexer_aux_loss is None


def test_indexer_objective_is_absent_without_sparse_attention() -> None:
    model = nexusForCausalLM(_config())
    model.train()
    labels = torch.randint(0, 64, (1, 8))
    assert model(input_ids=labels, labels=labels).indexer_aux_loss is None


def _sparse_layer(block: int, top_k: int, window: int, budget: int) -> ModelConfig:
    return replace(
        _config(num_layers=1),
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(
            sparse_enable=True,
            sparse_block_size=block,
            sparse_topk_blocks=top_k,
            sparse_local_window=window,
            sparse_tile_budget=budget,
        ),
    )


def _per_query_reference(
    config: ModelConfig,
    indexer: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    r"""
    Each query attends only to the blocks it selected, one query at a time.

    Written the slow, obvious way: no shared key axis, no mask juggling, so it is
    independent of the tile gathering the implementation uses.

    """

    block_size = config.attention.sparse_block_size
    window = config.attention.sparse_local_window
    key_length = key.size(2)
    offset = key_length - query.size(2)
    heads, kv_heads = query.size(1), key.size(1)
    pooled, num_blocks = indexer.pool_keys(key, block_size)
    scores = indexer.block_scores(query, pooled, heads // kv_heads)
    forced_slots = -(-window // block_size) + 1
    selected_count = min(num_blocks, max(config.attention.sparse_topk_blocks, forced_slots))
    out = torch.zeros_like(query)
    for row in range(query.size(0)):
        for position in range(query.size(2)):
            absolute = position + offset
            first = max(0, absolute - window) // block_size
            own = absolute // block_size
            choice = scores[row, 0, position].clone()
            choice[own + 1 :] = float("-inf")
            choice[first : own + 1] = float("inf")
            keys: list[int] = []
            for block in choice.topk(selected_count).indices.tolist():
                for entry in range(block_size):
                    index = block * block_size + entry
                    if index < key_length and index <= absolute:
                        keys.append(index)
            if not keys:
                continue
            index = torch.as_tensor(keys, device=query.device)
            repeats = heads // kv_heads
            selected_key = key[row].index_select(1, index).repeat_interleave(repeats, dim=0)
            selected_value = value[row].index_select(1, index).repeat_interleave(repeats, dim=0)
            scores_row = (
                torch.einsum("hd,hnd->hn", query[row, :, position].float(), selected_key.float())
                * scale
            )
            weights = torch.softmax(scores_row, dim=-1)
            out[row, :, position] = torch.einsum("hn,hnd->hd", weights, selected_value).to(
                query.dtype
            )
    return out


@pytest.mark.parametrize(
    ("length", "block", "top_k", "window", "budget"),
    [
        (16, 4, 2, 8, 1 << 26),
        (24, 8, 2, 16, 1 << 26),
        (20, 4, 2, 8, 64),
        (33, 4, 3, 4, 1 << 20),
        (40, 8, 3, 4, 1024),
        (31, 2, 2, 2, 1 << 26),
        (20, 4, 2, 8, 5184),
        (24, 2, 2, 4, 2592),
    ],
)
def test_block_sparse_attention_matches_a_per_query_reference(
    length: int, block: int, top_k: int, window: int, budget: int
) -> None:
    r"""
    Tiling gathering must not change the keys a query attends to.

    A shared key axis is the union of what every query in the tile selected, so
    the mask must keep a block-diagonal form: repeating a row's mask would give
    every query the causality of that row, letting an early query read future keys
    that a later row brings in, and letting a query read blocks it never selected.
    Both make the result depend on the query's tile.

    """

    from model.sparse import BlockIndexer, block_sparse_attention

    torch.manual_seed(11)
    config = _sparse_layer(block, top_k, window, budget)
    heads, kv_heads, dimension = 4, 2, 8
    indexer = BlockIndexer(config)
    generator = torch.Generator().manual_seed(11)
    query = torch.randn(3, heads, length, dimension, generator=generator)
    key = torch.randn(3, kv_heads, length, dimension, generator=generator)
    value = torch.randn(3, kv_heads, length, dimension, generator=generator)
    scale = dimension**-0.5
    got = block_sparse_attention(
        config, indexer, query, key, value, None, scale, 0.0, heads // kv_heads
    )
    want = _per_query_reference(config, indexer, query, key, value, scale)
    torch.testing.assert_close(got, want, rtol=0.0, atol=1e-5)


def test_block_sparse_attention_never_reads_a_future_key() -> None:
    from model.sparse import BlockIndexer, block_sparse_attention

    torch.manual_seed(3)
    heads, kv_heads, dimension, length = 4, 2, 8, 16
    generator = torch.Generator().manual_seed(3)
    query = torch.randn(1, heads, length, dimension, generator=generator)
    key = torch.randn(1, kv_heads, length, dimension, generator=generator)
    value = torch.randn(1, kv_heads, length, dimension, generator=generator)
    scale = dimension**-0.5

    for block, top_k, window in ((2, 1, 1), (2, 2, 8), (2, 3, 8), (4, 1, 1), (4, 2, 2), (4, 3, 1)):
        config = _sparse_layer(block, top_k, window, 1 << 26)
        indexer = BlockIndexer(config)
        base = block_sparse_attention(
            config, indexer, query, key, value, None, scale, 0.0, heads // kv_heads
        )
        edited_key = key.clone()
        edited_value = value.clone()
        edited_key[:, :, 8:] = 5.0
        edited_value[:, :, 8:] = 5.0
        other = block_sparse_attention(
            config, indexer, query, edited_key, edited_value, None, scale, 0.0, heads // kv_heads
        )
        difference = (base - other)[0].abs().amax(dim=(0, 2))
        assert float(difference[:8].max()) == 0.0, (
            f"block={block} top_k={top_k} window={window}: queries below the "
            f"edit changed by {float(difference[:8].max()):.3e}"
        )


def test_block_sparse_attention_is_independent_of_the_query_tile() -> None:
    from model.sparse import BlockIndexer, block_sparse_attention

    torch.manual_seed(5)
    heads, kv_heads, dimension, length = 4, 2, 8, 20
    generator = torch.Generator().manual_seed(5)
    query = torch.randn(2, heads, length, dimension, generator=generator)
    key = torch.randn(2, kv_heads, length, dimension, generator=generator)
    value = torch.randn(2, kv_heads, length, dimension, generator=generator)
    scale = dimension**-0.5
    outputs = []
    for budget in (1, 64, 4096, 1 << 26):
        config = _sparse_layer(4, 2, 8, budget)
        outputs.append(
            block_sparse_attention(
                config, BlockIndexer(config), query, key, value, None, scale, 0.0, heads // kv_heads
            )
        )
    for other in outputs[1:]:
        torch.testing.assert_close(outputs[0], other, rtol=0.0, atol=1e-5)


def test_select_blocks_derives_the_forced_window_from_each_tile() -> None:
    r"""
    A tile's forced window comes from that tile's first query position.

    ``select_blocks`` takes the first query position of the tile as a host int so
    the caller can pull a device synchronization out of the tile loop -- which is
    only correct if that value moves with the tile. Pinning it to a history offset
    applies the first tile's window to every later tile, so those queries lose
    blocks their own window requires (starting with their own block) and the read
    set starts to depend on tile size rather than only on history.

    """

    from model.sparse import BlockIndexer, select_blocks

    torch.manual_seed(7)
    config = _sparse_layer(4, 2, 8, 1 << 26)
    heads, kv_heads, length, dimension = 4, 2, 32, 8
    indexer = BlockIndexer(config)
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(1, heads, length, dimension, generator=generator)
    key = torch.randn(1, kv_heads, length, dimension, generator=generator)
    pooled, num_blocks = indexer.pool_keys(key, config.attention.sparse_block_size)
    repetitions = heads // kv_heads
    positions = torch.arange(length)
    whole = select_blocks(config, indexer, query, pooled, positions, num_blocks, repetitions)
    for tile_size in (1, 3, 8, length):
        for start in range(0, length, tile_size):
            stop = min(length, start + tile_size)
            tiled = select_blocks(
                config,
                indexer,
                query[:, :, start:stop],
                pooled,
                positions[start:stop],
                num_blocks,
                repetitions,
                start,
            )
            torch.testing.assert_close(
                whole[:, :, start:stop],
                tiled,
                rtol=0.0,
                atol=1e-6,
                msg=f"tile={tile_size} start={start}",
            )


def test_state_space_layers_replace_attention_on_the_configured_schedule() -> None:
    config = _config(ssm_layer_step=2)
    model = nexusForCausalLM(config)
    kinds = ["ssm" if layer.is_ssm else "attention" for layer in model.transformer.layers]
    assert kinds == ["ssm", "attention", "ssm", "attention"]
    assert config.first_attention_layer == 1
    assert isinstance(model.transformer.layers[0].attention, StateSpaceBlock)
    assert model.transformer.layers[0].mlp is None
    assert model.transformer.layers[1].mlp is not None


def test_hybrid_stack_prefills_and_decodes_with_a_mixed_cache() -> None:
    model = nexusForCausalLM(_config(ssm_layer_step=2))
    model.eval()
    prompt = torch.randint(0, 64, (1, 9))
    with torch.no_grad():
        output = model(prompt, use_cache=True)
        assert len(output.past_key_values) == 4
        state, conv_tail = output.past_key_values[0]
        assert state.shape == (
            1,
            model.config.num_attention_heads,
            model.config.head_dimension,
            model.config.ssm_state_size,
        )
        assert conv_tail.shape == (1, model.config.ssm_inner_width, model.config.ssm_conv_width - 1)
        key, value = output.past_key_values[1]
        assert key.size(0) == 1 and key.size(2) == 9
        assert value.shape == key.shape
        step = model(
            torch.randint(0, 64, (1, 1)),
            past_key_values=output.past_key_values,
            use_cache=True,
        )
    assert step.logits.shape == (1, 1, 64)


def test_hybrid_stack_generates_end_to_end() -> None:
    model = nexusForCausalLM(_config(ssm_layer_step=3))
    model.eval()
    with torch.no_grad():
        generated = model.generate(torch.randint(0, 64, (1, 6)), max_new_tokens=4)
        assert torch.isfinite(model(generated).logits).all()
    assert generated.shape == (1, 10)


def test_a_pattern_layout_builds_the_hybrid_stack_it_describes() -> None:
    r"""Pattern declares a stack whose attention layer is not at layer 0."""

    config = _config(hybrid_layer_pattern="attn,ssm,ssm,attn")
    model = nexusForCausalLM(config)
    kinds = ["ssm" if layer.is_ssm else "attention" for layer in model.transformer.layers]
    assert kinds == ["attention", "ssm", "ssm", "attention"]
    assert config.ssm_num_layers == 2
    assert config.first_attention_layer == 0
    model.eval()
    with torch.no_grad():
        generated = model.generate(torch.randint(0, 64, (1, 5)), max_new_tokens=2)
    assert generated.shape == (1, 7)


def test_inference_engine_refuses_a_hybrid_stack() -> None:
    r"""Page cache gives one page of key/value per layer, so a recurrent state would be cached in
    the wrong layout and decoded as if it were a key."""

    model = nexusForCausalLM(_config(ssm_layer_step=2))
    with pytest.raises(NotImplementedError, match="state-space"):
        InferenceEngine(model.config, InferenceConfig(), model=model)
    patterned = nexusForCausalLM(_config(hybrid_layer_pattern="attn,ssm"))
    with pytest.raises(NotImplementedError, match="state-space"):
        InferenceEngine(patterned.config, InferenceConfig(), model=patterned)


def test_hybrid_stack_leaves_at_least_one_attention_layer() -> None:
    with pytest.raises(ValueError, match="at least one attention layer"):
        _config(ssm_layer_step=1)


def test_state_space_stack_runs_when_inner_width_differs_from_hidden_size() -> None:
    r"""
    The gated norm sits on the inner width, so the two widths are not forced to match.

    A default model has ``num_attention_heads * head_dimension == hidden_size``,
    and a norm built at the model width then happens to fit. Every other head
    geometry normalizes the wrong axis, and the block raises a shape error.

    """

    config = _config(num_attention_heads=4, head_dimension=16, hidden_size=48, ssm_layer_step=2)
    assert config.ssm_inner_width == 64
    assert config.ssm_inner_width != config.hidden_size
    model = nexusForCausalLM(config)
    mixer = cast(StateSpaceBlock, model.transformer.layers[0].attention).mixer
    assert isinstance(mixer, SelectiveStateSpace)
    assert tuple(mixer.norm.weight.shape) == (config.ssm_inner_width,)
    model.eval()
    with torch.no_grad():
        logits = model(torch.randint(0, config.vocab_size, (1, 7))).logits
    assert torch.isfinite(logits).all()


def test_state_space_parameter_formula_counts_the_gated_norm() -> None:
    for hidden, heads, head_dimension in ((48, 4, 16), (32, 2, 8), (64, 8, 4)):
        config = _config(
            hidden_size=hidden,
            num_attention_heads=heads,
            head_dimension=head_dimension,
            ssm_layer_step=2,
        )
        model = nexusForCausalLM(config)
        assert model.parameter_count() == config.num_parameters, (hidden, heads, head_dimension)
