# Nexus Architecture — Diagrams

This document is the visual map of Nexus: a mixture-of-experts (MoE) long-context
LLM framework for training, inference, and agent evaluation, optimized for Vietnamese.
Every diagram is Mermaid and renders on GitHub/GitLab or any Markdown viewer that
supports Mermaid (or paste it into <https://mermaid.live>).

## How to read this document

- **New to the project:** start with section 1 (system layers), then 2 (package
  dependencies), then 3 (one decoder block).
- **Training work:** section 4.
- **Serving / inference work:** sections 5, 6, and 7.
- **Extending a large class:** section 8, then
  [codebase_structure.md](codebase_structure.md).
- **Any number in a results table:** section 9 explains the labels.

## Contents

1. [System layer diagram (high-level)](#1-system-layer-diagram-high-level)
2. [Package dependencies (one-way)](#2-package-dependencies-one-way)
3. [One decoder block](#3-model-block-diagram-one-decoder-block)
4. [Training data flow](#4-training-data-flow)
5. [Inference data flow (engine)](#5-inference-data-flow-engine)
6. [HTTP server flow](#6-http-server-flow)
7. [Reasoning flow (chain-of-thought)](#7-reasoning-flow-chain-of-thought)
8. [Large-class composition: mixins, state, deps](#8-large-class-composition-mixins-state-deps)
9. [How to read result labels](#9-how-to-read-result-labels)

Related documents: [architecture_specification.md](architecture_specification.md)
(architecture guarantees and measurement status), [codebase_structure.md](codebase_structure.md)
(source layout and module conventions), and [attention_lens.html](attention_lens.html)
(the lens-attention mechanism as a standalone page).

## 1. System layer diagram (high-level)

```mermaid
flowchart TD
    subgraph User["User / CLI"]
        CLI["nexus CLI (src/llm/cli.py)"]
    end

    subgraph Train["Training (src/training/)"]
        Trainer["Trainer (src/training/trainer.py)"]
        Dataset["Dataset (src/training/dataset/)"]
        Checkpoint["Checkpoint (src/training/checkpoint.py)"]
        Tokenizer["Tokenizer (src/training/tokenizer*.py)"]
        Distributed["Distributed (src/training/distributed.py)"]
        Accelerator["Accelerator (src/training/accelerator/)"]
    end

    subgraph Infer["Inference (src/inference/)"]
        Engine["InferenceEngine (src/inference/engine.py)"]
        KVCache["KV Cache (src/inference/kv_cache/)"]
        Server["HTTP Server (src/inference/server.py)"]
        Batching["Batching (src/inference/batching.py)"]
        Speculative["Speculative (src/inference/speculative.py)"]
        Quantization["Quantization (src/inference/quantization.py)"]
    end

    subgraph Model["Model (src/model/)"]
        ModelConfig["ModelConfig (src/model/config/)"]
        Transformer["Transformer block (src/model/layers.py)"]
        Attention["Attention (src/model/attention/)"]
        MoE["MoE (src/model/moe*.py)"]
        MTP["MTP (src/model/mtp.py)"]
        CED["CED / SSM (src/model/layers.py, src/model/ssm.py)"]
        Multimodal["Multimodal & video (src/model/multimodal/, src/model/video.py)"]
        Loading["Load weights (src/model/loading.py)"]
    end

    subgraph Eval["Evaluation (src/evaluation/)"]
        Reasoning["Reasoning suite"]
        Coding["Coding suite"]
        LongCtx["Long-context suite"]
        Agent["Agent suite"]
        Perplexity["Perplexity suite"]
    end

    subgraph Tools["Operational Tools (src/tools/)"]
        Convert["GGUF / HF conversion"]
        Surgery["Surgery (lens, CED, MTP, MoE)"]
        Bench["Benchmark & profile"]
        Report["Reports (kv_cache, memory)"]
    end

    CLI --> Train
    CLI --> Infer
    CLI --> Eval
    Train --> Model
    Infer --> Model
    Eval --> Model
    Train --> Tools
    Infer --> Tools
    Model --> ModelConfig
    Transformer --> Attention
    Transformer --> MoE
    Engine --> KVCache
    Server --> Engine
```

Arrows are conceptual data/control flow between layers, not import edges. The
strict import direction is in section 2.

## 2. Package dependencies (one-way)

Arrow direction: **from a package to one it imports**. `src/model/` is the leaf and
imports only external libraries (`torch`, ...). Nothing under `src/model/` imports the
other packages, and there are no cyclic imports.

```mermaid
graph LR
    model["src/model/ (leaf)\nexternal libs only"]
    training["src/training/"]
    inference["src/inference/"]
    evaluation["src/evaluation/"]
    llm["src/llm/ (CLI)"]
    tools["src/tools/ / scripts/"]

    training --> model
    inference --> model
    evaluation --> model
    tools --> model
    tools --> training
    tools --> inference
    llm --> training
    llm --> inference
    llm --> evaluation
    llm --> tools

    style model fill:#e1f5e1,stroke:#2e7d32
    style training fill:#fff3e0,stroke:#ef6c00
    style inference fill:#e3f2fd,stroke:#1565c0
    style evaluation fill:#f3e5f5,stroke:#7b1fa2
    style llm fill:#eceff1,stroke:#455a64
    style tools fill:#fafafa,stroke:#757575
```

Notes:

- `src/llm/` imports `evaluation` and `tools` lazily inside command handlers, so the
  CLI stays lightweight when those features are not used.
- `src/inference/quantization.py` holds `nn.Linear` replacement layers (INT4/INT8)
  and does not depend backward on `engine.py`.

## 3. Model block diagram (one decoder block)

```mermaid
flowchart LR
    subgraph Block["Decoder block (src/model/layers.py)"]
        direction TB
        Input["Input hidden states"]
        Norm1["RMSNorm / shift-norm"]
        Attn["Attention block\n(src/model/attention/)"]
        Norm2["RMSNorm / shift-norm"]
        FFN["Feed-forward / MoE / SSM"]
        Res1["Residual 1"]
        Res2["Residual 2"]
        Output["Output hidden states"]
    end

    Input --> Norm1 --> Attn --> Res1 --> Norm2 --> FFN --> Res2 --> Output
    Res1 -.-> FFN
    Res2 -.-> Output

    subgraph AttnInternals["Attention Details"]
        direction LR
        QKV["Q / K / V projection"]
        Lens["Key lens (lens.py)"]
        Latent["Latent KV / MLA (mla.py)"]
        Sparse["Block-sparse (sparse.py)"]
        SDPA["Scaled dot-product attention"]
        OutProj["Output projection"]
    end

    Attn --> QKV
    QKV --> Lens
    QKV --> Latent
    QKV --> Sparse
    Lens --> SDPA
    Latent --> SDPA
    Sparse --> SDPA
    SDPA --> OutProj

    subgraph FFNInternals["FFN Details"]
        direction LR
        Router["MoE router (moe_routing.py)"]
        Dispatch["Expert dispatch (moe_dispatch.py)"]
        Experts["MoE experts (moe_expert.py)"]
        Shared["Shared expert (optional)"]
        Combine["Combine outputs"]
    end

    FFN --> Router --> Dispatch --> Experts --> Combine
    Shared -.-> Combine
```

The attention variants (lens, MLA, block-sparse) are alternative key/value paths
through the same SDPA step; they are not stacked. See
[attention_lens.html](attention_lens.html) for the lens mechanism in detail.

## 4. Training data flow

```mermaid
flowchart TD
    subgraph Data["Input Data"]
        Raw["Raw text / records"]
        Tokenizer["Tokenizer (src/training/tokenizer*.py)"]
        Packing["Packing (src/training/dataset/packing.py)"]
        Prefetch["Prefetch to device (src/training/prefetch.py)"]
    end

    subgraph TrainLoop["Trainer Loop (src/training/trainer.py)"]
        Forward["Forward pass\n(model.forward)"]
        Loss["Loss + z-loss + load-balance\n(src/model/model_losses.py)"]
        Backward["Backward pass (AMP)"]
        Optim["Optimizer + scheduler\n(src/training/trainer_optimizer.py, trainer_schedule.py)"]
        Step["optimizer.step()"]
    end

    subgraph Dist["Distributed (src/training/distributed.py)"]
        DDP["DDP / FSDP wrap"]
        AllReduce["all-reduce gradients"]
    end

    subgraph Ckpt["Checkpoint"]
        Save["Save checkpoint (src/training/checkpoint.py)"]
        Resume["Resume from checkpoint"]
    end

    Raw --> Tokenizer --> Packing --> Prefetch --> Forward
    Forward --> Loss --> Backward --> DDP
    DDP --> AllReduce --> Optim --> Step
    Step --> Save
    Resume --> Forward
```

## 5. Inference data flow (engine)

```mermaid
flowchart TD
    subgraph Request["Incoming Request"]
        Prompt["Prompt / prefix_embeds"]
        GenConfig["max_new_tokens, temperature, top_p"]
    end

    subgraph Engine["InferenceEngine (src/inference/engine.py)"]
        Scheduler["Scheduler (engine_scheduler.py)"]
        Prefill["Prefill (engine_prefill.py)"]
        Decode["Decode (engine_decode.py)"]
        Lookahead["Lookahead (src/inference/lookahead.py)"]
        Speculative["Speculative decoding (src/inference/speculative.py)"]
    end

    subgraph KV["KV Cache (src/inference/kv_cache/)"]
        Paged["PagedKVCache (paged_attention)"]
        Quantized["KVQuantizedCache (int8/int4/...)"]
        Prefix["PrefixCache (reuse prefixes)"]
        Streaming["Streaming (attention streaming)"]
    end

    subgraph ModelFwd["Model forward (src/model/)"]
        StepTokens["Step tokens"]
        PastKV["past_key_values"]
        Logits["Logits"]
    end

    subgraph Sample["Sampling"]
        Sample["sample_next_token_tensor\n(src/model/sampling.py)"]
        Stop["Stop sequence / reasoning marker\n(src/model/reasoning.py)"]
    end

    Request --> Engine
    Engine --> Scheduler
    Scheduler --> Prefill
    Prefill --> ModelFwd
    ModelFwd --> KV
    KV --> Decode
    Decode --> ModelFwd
    ModelFwd --> Logits
    Logits --> Sample
    Sample --> Stop
    Stop -->|token accepted| Engine
    Speculative -.-> Decode
    Lookahead -.-> Decode
    Prefix -.-> Prefill
```

The default decode path materializes a dense view for fused SDPA; the opt-in
`paged_attention` path reads KV pages directly without copying full history.
Prefill always materializes because chunked prefill already does work proportional
to context.

Single-token decode with the log-distance recency prior takes a dedicated path in
`src/model/attention/core_kernels.py`: it builds the bias as a vector over the key
axis (or one row per batch element when absolute positions differ) instead of a
tiled mask, which lowers the attention-step overhead in decode.

Prefill groups prompts by length (`inference.prefill_length_ratio`, default 2.0;
0 disables) so a mixed batch is not padded to the longest prompt. Grouped prefill
produces the same tokens; the decode batch still runs together.

## 6. HTTP server flow

```mermaid
flowchart TD
    Client["HTTP client"] -->|POST /v1/completions| Server[FastAPI app\n(src/inference/server.py)]
    Server --> Auth["API key auth\n(secrets.compare_digest)"]
    Auth --> Limit["Body / prompt / output limits"]
    Limit --> Queue["Request queue (asyncio.Queue)\nbackpressure HTTP 429"]
    Queue --> Worker["Queue worker\n(asyncio.to_thread engine.submit)"]
    Worker --> Engine["InferenceEngine.generate / generate_batch"]
    Engine --> Stream["SSE stream\n(text/event-stream)"]
    Stream --> Client
    Server -->|shutdown| Fail["_fail_pending: error for all still-pending futures"]
    subgraph Reservation["Request-id reservation"]
        Reserve["_reserve: store reserved_at (time.monotonic)"]
        Release["_release: clear when done"]
        Reaper["_reservation_reaper: release stuck ids > TTL"]
    end
    Queue --> Reserve
    Engine --> Release
    Reaper -.-> Reserve
```

## 7. Reasoning flow (chain-of-thought)

```mermaid
flowchart TD
    Prompt["Prompt + reasoning_max_tokens"] --> ReasoningPhase["Reasoning phase\n(max max_reasoning_tokens)"]
    ReasoningPhase -->|stop sequence or budget exhausted| AnswerPrefix["answer_prefix_ids (if any)"]
    AnswerPrefix --> AnswerPhase["Answer phase\n(max max_new_tokens)"]
    AnswerPhase --> StopReason["finish_reason: stop / length"]
    ReasoningPhase --> SharedKV["Share one KV cache between phases"]
    AnswerPhase --> SharedKV
    SharedKV --> ReasoningGeneration["ReasoningGeneration\n(reasoning_ids, answer_ids, finish_reason)"]
```

## 8. Large-class composition: mixins, state, deps

`nexusForCausalLM`, `InferenceEngine`, and `Trainer` are composed from small
responsibility mixins. Mixins never import their parent class; they work through the
attributes and methods the composed class provides. Each mixin inherits a
`*_state.py` type declaration listing the shared attributes, and the engine/trainer
receive collaborators through `*_deps.py` Protocols (with concrete default
implementations) to avoid circular imports and keep monkeypatching possible in tests.

```mermaid
graph TD
    subgraph ModelClass["nexusForCausalLM — src/model/model.py"]
        FM["_ModelForwardMixin\nmodel_forward.py"]
        LM["_ModelLossesMixin\nmodel_losses.py"]
        GM["_ModelGenerationHelpersMixin\nmodel_generation_helpers.py"]
    end

    subgraph EngineClass["InferenceEngine — src/inference/engine.py"]
        LM2["_EngineLifecycleMixin\nengine_lifecycle.py"]
        SM2["_EngineSchedulerMixin\nengine_scheduler.py"]
        PM2["_EnginePrefixMixin\nengine_prefix.py"]
        PF2["_EnginePrefillMixin\nengine_prefill.py"]
        DM2["_EngineDecodeMixin\nengine_decode.py"]
        MM2["_EngineMultimodalMixin\nengine_multimodal.py"]
    end

    subgraph TrainerClass["Trainer — src/training/trainer.py"]
        SM["_TrainerSetupMixin\ntrainer_setup.py"]
        WM["_TrainerWindowMixin\ntrainer_window.py"]
        OM["_TrainerOptimizerMixin\ntrainer_optimizer.py"]
        SCHM["_TrainerScheduleMixin\ntrainer_schedule.py"]
        CM["_TrainerCheckpointMixin\ntrainer_checkpoint.py"]
    end

    subgraph Contracts["Shared contracts"]
        State["*_state.py\nattribute declarations (no logic)"]
        Deps["*_deps.py\nProtocols + concrete defaults"]
    end

    FM --> State
    LM --> State
    GM --> State
    LM2 --> State
    SM2 --> State
    PM2 --> State
    PF2 --> State
    DM2 --> State
    MM2 --> State
    SM --> State
    WM --> State
    OM --> State
    SCHM --> State
    CM --> State

    Deps -.-> EngineClass
    Deps -.-> TrainerClass
```

Read this diagram with the MRO order in each composed class (mixins listed
left-to-right in the `class` statement). Add a new behavior by writing a mixin, then
adding it to the composed class and its `*_state.py`; do not grow the parent class.

## 9. How to read result labels

Every results table in `docs/` and `README.md` uses one of three labels:

| Label | Meaning |
| --- | --- |
| `BENCHMARKED` | Measured on named hardware with a reproduction script. |
| `ESTIMATED` | Derived from a formula (e.g. `num_parameters`, `decode_flops_per_token`). |
| `NOT MEASURED` | No measurement yet; do not draw conclusions about speed or quality. |

Currently **no quality results are `BENCHMARKED`** on named hardware; all performance
numbers in the documentation are `ESTIMATED` or `NOT MEASURED`.