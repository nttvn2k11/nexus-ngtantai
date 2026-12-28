r"""
Selective state-space layers for a hybrid attention stack.

An attention layer pays for every key it has ever seen; a state-space layer
pays for a fixed-size recurrent state. Interleaving the two keeps exact
retrieval where the model needs it, while state-space layers carry most of
the sequence length linearly.

The recurrence in the state-space form is Mamba-2 structured. An input
projection produces content, an output gate, and for each head an input
matrix, an output matrix, and a time step. A causal depthwise convolution
mixes neighboring tokens, and the scan runs in parallel across chunks: within
a chunk, decay is a masked matmul, while between chunks only a fixed-size
state is carried forward.

There is no fused kernel here, so wall-clock cost of prefill and decode
versus a selective scan kernel is still `NOT BENCHMARKED`.

"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from model.config import ModelConfig
from model.normalization import RMSNorm, ShiftRMSNorm

CacheEntry = tuple[torch.Tensor, torch.Tensor]

_MIN_LOG_STEP = -8.0
_MAX_LOG_STEP = 4.0
_SSM_CHUNK_SIZE = 64

_CAUSAL_MASK_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
    r"""Lower-triangular ``[length, length]`` mask, cached by length."""

    key = (length, device)
    cached = _CAUSAL_MASK_CACHE.get(key)
    if cached is None:
        if len(_CAUSAL_MASK_CACHE) >= 8:
            _CAUSAL_MASK_CACHE.clear()
        cached = torch.ones(length, length, device=device, dtype=torch.bool).tril()
        _CAUSAL_MASK_CACHE[key] = cached
    return cached


class SelectiveStateSpace(nn.Module):
    r"""
    A Mamba-2-style selective state-space layer.

    Its cache is ``(state, conv_state)``. Unlike K/V caches, these do not grow
    with the sequence, so a decode step overwrites rather than appends.

    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dimension = config.head_dimension
        self.state_size = config.ssm_state_size
        self.conv_width = config.ssm_conv_width
        self.chunk_size = _SSM_CHUNK_SIZE
        self.inner_width = config.ssm_inner_width
        self.in_proj = nn.Linear(
            self.hidden_size,
            2 * self.inner_width + 3 * self.num_heads,
            bias=False,
        )
        self.depthwise_conv = nn.Conv1d(
            self.inner_width,
            self.inner_width,
            kernel_size=self.conv_width,
            groups=self.inner_width,
            padding=0,
            bias=True,
        )
        self.log_state_matrix = nn.Parameter(
            torch.log(torch.arange(1, self.state_size + 1, dtype=torch.float32)).repeat(
                self.num_heads,
                1,
            )
        )
        self.skip = nn.Parameter(torch.ones(self.num_heads))
        self.norm = RMSNorm(self.inner_width, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.inner_width, self.hidden_size, bias=False)

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> CacheEntry:
        return (
            torch.zeros(
                batch,
                self.num_heads,
                self.head_dimension,
                self.state_size,
                device=device,
                dtype=dtype,
            ),
            torch.zeros(batch, self.inner_width, self.conv_width - 1, device=device, dtype=dtype),
        )

    def _split(
        self,
        projected: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Splits the input projection into ``(content, gate, b, c, log_dt)``.

        Per-head matrices and time steps arrive head-minor and are returned
        head-major so the scan sees every operand as ``[batch, heads, sequence,
        ...]`` like the rest of the model.

        """

        content, gate, state_matrix, output_matrix, log_step = projected.split(
            [
                self.inner_width,
                self.inner_width,
                self.num_heads,
                self.num_heads,
                self.num_heads,
            ],
            dim=-1,
        )
        return (
            content,
            gate,
            state_matrix.transpose(1, 2),
            output_matrix.transpose(1, 2),
            log_step.transpose(1, 2),
        )

    def _convolve(
        self,
        content: torch.Tensor,
        past: torch.Tensor | None,
        sequence_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        Causal depthwise convolution, carrying the tail over into the decode step.

        Returns activations for the new tokens plus the last ``conv_width - 1``
        columns, exactly what a following single-token step needs to continue the
        filter.

        """

        if past is not None:
            past_len = past.size(-1)
            content = torch.cat((past.to(content.dtype), content), dim=-1)
        else:
            past_len = 0
        tail = (
            content[..., -(self.conv_width - 1) :].contiguous()
            if self.conv_width > 1
            else content[..., :0].contiguous()
        )
        needed_pad = max(0, (self.conv_width - 1) - past_len)
        padded = F.pad(content, (needed_pad, 0)) if needed_pad > 0 else content
        full = self.depthwise_conv(padded)
        convolved = full[..., full.size(-1) - sequence_length :]
        if convolved.size(-1) < sequence_length:
            convolved = F.pad(convolved, (0, sequence_length - convolved.size(-1)))
        return convolved, tail

    def _scan(
        self,
        content: torch.Tensor,
        state_matrix: torch.Tensor,
        output_matrix: torch.Tensor,
        log_step: torch.Tensor,
        state: torch.Tensor,
        keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        Chunked selective scan over ``[batch, heads, sequence, head_dim]``.

        The discrete recurrence is ``h_t = exp(dt_t * A) * h_{t-1} + dt_t * b_t * x_t``
        with diagonal ``A``, and the output is ``y_t = c_t . h_t + skip * x_t``.
        Within a chunk, each position's contribution from the entering state and
        from earlier positions in the chunk is a masked matmul, so the chunk is
        computed once; the handed-off state to the next chunk, returned for the
        decode step, is exact.

        """

        batch, heads, sequence_length, _ = content.shape
        compute_dtype = torch.float64 if content.dtype == torch.float64 else torch.float32
        decay = -torch.exp(self.log_state_matrix.to(compute_dtype).clamp(max=16.0))
        step = torch.exp(log_step.to(compute_dtype).clamp(_MIN_LOG_STEP, _MAX_LOG_STEP))
        if keep is not None:
            step = step * keep[:, None, :].to(step.dtype)
        current_state = state.to(compute_dtype)
        skip = self.skip.to(compute_dtype)[None, :, None, None]
        outputs: list[torch.Tensor] = []
        for start in range(0, sequence_length, self.chunk_size):
            stop = min(sequence_length, start + self.chunk_size)
            length = stop - start
            chunk_content = content[:, :, start:stop].to(compute_dtype)
            chunk_step = step[:, :, start:stop]
            driven = (chunk_step * state_matrix[:, :, start:stop].to(compute_dtype))[
                ..., None
            ] * chunk_content
            log_decay = decay[None, :, None, :] * chunk_step[..., None]
            cumulative = torch.cumsum(log_decay, dim=-2)
            contribution = torch.einsum("bhpn,bhln->bhlp", current_state, torch.exp(cumulative))
            causal = _causal_mask(length, content.device)
            decay_pairs = (cumulative[:, :, :, None, :] - cumulative[:, :, None, :, :]).masked_fill(
                ~causal[None, None, :, :, None],
                float("-inf"),
            )
            decay_pairs = torch.exp(decay_pairs)
            contribution = contribution + torch.einsum("bhtsn,bhsp->bhtp", decay_pairs, driven)
            output = contribution * output_matrix[:, :, start:stop].to(compute_dtype).unsqueeze(-1)
            outputs.append(output + skip * chunk_content)
            final_decay = torch.exp(cumulative[:, :, -1:, :] - cumulative)
            current_state = current_state * torch.exp(cumulative[:, :, -1, :])[
                ..., None, :
            ] + torch.einsum("bhsn,bhsp->bhpn", final_decay, driven)
        if not outputs:
            return content.new_zeros(batch, heads, 0, content.size(-1)), current_state
        stacked = torch.cat(outputs, dim=2)
        return stacked.to(dtype=content.dtype), current_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: CacheEntry | None = None,
        keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, CacheEntry]:
        r"""
        Scan a chunk, advancing ``past_key_value`` by exactly its length.

        ``keep`` (``[batch, sequence]``, 1 for real tokens) makes masked positions
        inert rather than merely invisible: a zero time step writes into *nothing*
        and leaves the carried state at coefficient one, so a pad in the middle of
        a packed sequence neither adds to the state nor decays it. Only zeroing
        the hidden state still drives decay behind them.

        ponytail: the carried recurrent state is exact, but ``conv_tail`` is not
        bit-identical to a truncated sequence -- it holds the last ``conv_width``
        convolved activations, and with trailing padding that is the response
        (with zero input) of the pads rather than real content. The next chunk
        therefore sees a history of convolution width that has been zeroed out.
        Fixing that requires the tail to be indexed by the last non-mask position,
        which a gapped mask cannot express; it only matters for interleaved
        documents, which a packed training run should never do.

        """

        batch, sequence_length, _ = hidden_states.shape
        if sequence_length == 0:
            if past_key_value is None:
                past_key_value = self.initial_state(
                    batch,
                    hidden_states.device,
                    hidden_states.dtype,
                )
            return (
                hidden_states.new_zeros(batch, 0, self.hidden_size),
                past_key_value,
            )
        content, gate, state_matrix, output_matrix, log_step = self._split(
            self.in_proj(hidden_states)
        )
        if keep is not None:
            content = content * keep[..., None].to(content.dtype)
        state, conv_state = (
            self.initial_state(batch, hidden_states.device, hidden_states.dtype)
            if past_key_value is None
            else past_key_value
        )
        convolved, conv_tail = self._convolve(content.transpose(1, 2), conv_state, sequence_length)
        activated = (
            F.silu(convolved.transpose(1, 2))
            .view(batch, sequence_length, self.num_heads, self.head_dimension)
            .transpose(1, 2)
        )
        output, new_state = self._scan(
            activated,
            state_matrix,
            output_matrix,
            log_step,
            state,
            keep,
        )
        merged = output.permute(0, 2, 1, 3).reshape(batch, sequence_length, -1)
        merged = self.norm(merged * F.silu(gate))
        result = self.out_proj(merged)
        return result, (new_state.to(state.dtype), conv_tail)


class StateSpaceBlock(nn.Module):
    r"""
    Pre-norm decoder block whose child is a selective state space.

    It occupies exactly the slot of :class:`model.attention.AttentionBlock` in a
    hybrid stack, so the surrounding layer code, residual handling, and cache
    wiring stay unchanged; only the child differs.

    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.input_norm = ShiftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = SelectiveStateSpace(config)
        self.residual_dropout = nn.Dropout(config.residual_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: CacheEntry | None = None,
        use_cache: bool = False,
        keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, CacheEntry | None]:
        del attention_mask, position_ids
        residual = hidden_states
        input_norm = self.input_norm
        mixer = self.mixer
        output, cache = mixer.forward(input_norm.forward(hidden_states), past_key_value, keep)
        if self.training:
            output = self.residual_dropout(output)
        return residual + output, (cache if use_cache else None)
