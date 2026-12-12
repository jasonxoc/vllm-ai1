# 02 · How vLLM runs inference — the engine, end to end

[← index](README.md) · prev: [01 · Project overview](01-project-overview.md) · next: [03 · sm_80 / Ampere GA100](03-sm80-ampere-ga100.md)

This chapter is the backbone of the whole reference. Every other chapter hangs
off one of the stages described here. It explains, in order:

1. what an LLM inference step mathematically *is* (prefill vs decode),
2. why naive batching wastes the GPU (and the fix: continuous batching),
3. vLLM's process architecture and the life of one request,
4. where this build's patches intervene.

---

## 1. What "inference" actually computes

An autoregressive LLM is a function that maps a token sequence to a
probability distribution over the next token:

$$P(x_t \mid x_1, \dots, x_{t-1}) = \mathrm{softmax}(W_{\text{lm}}\, h_t^{(L)})$$

where $h_t^{(L)}$ is the final hidden state (dimension $d_{\text{model}}$) of
the $L$-layer transformer and $W_{\text{lm}}$ is the language-model head.
Generation samples (or argmaxes) a token, appends it, and repeats.

Every token therefore requires a full forward pass through all $L$ layers. A
layer looks like:

$$h' = h + \mathrm{Attn}(\mathrm{Norm}(h)), \qquad h'' = h' + \mathrm{MLP}(\mathrm{Norm}(h'))$$

Two regimes dominate cost:

| Regime | What happens | Bottleneck |
|---|---|---|
| **Prefill** | The whole prompt (say 2 000 tokens) is processed in one pass. Each layer computes attention over all prompt positions: a big GEMM of shape $[T{\cdot}d] \times [d{\cdot}d']$. | **Compute** (FLOPs) |
| **Decode** | One new token per step, per request. GEMMs are "thin": $[1{\cdot}d] \times [d{\cdot}d']$ per request. Weights must be re-read from VRAM every step. | **Memory bandwidth** |

This distinction explains a remarkable number of decisions in this repo:

- The [thin GEMM patch 0015](patches/0015-sm80-thin-m-bf16-gemm.md) exists
  purely because decode GEMMs have tiny $M$ (token count) and cuBLAS is bad at
  them ([20](20-sm80-thin-gemm.md)).
- [Speculative decoding](13-speculative-decoding.md) turns several decode
  steps into one wider GEMM — memory-bandwidth-bound work gets "free" extra
  tokens — via the MTP draft head.
- The [KV cache](11-kv-cache-and-caching.md) exists because attention over the
  whole history would otherwise be recomputed every token: caching $K,V$ turns
  an $O(t^2)$ total into $O(t)$ per step.

### Attention, concretely

For query/key/value projections $Q = XW_Q$, $K = XW_K$, $V = XW_V$:

$$\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)V$$

During **prefill**, $Q,K,V$ cover all $T$ prompt tokens and $M$ is causal
(lower-triangular mask). During **decode**, $Q$ has one row per request; $K,V$
come from the cache. Modern models use *grouped-query attention* (GQA): fewer
$K/V$ heads than $Q$ heads, so the cache is $2 \cdot T \cdot n_{kv} \cdot d_h$
bytes per layer, not $2 \cdot T \cdot n_q \cdot d_h$. On this build the KV
cache can even be stored in [INT8/FP8 with per-token-head scales](patches/0007-int8-fp8-kv-cache-qsa.md)
to halve (or better) that footprint across 262 k tokens of context.

> Deep dive: [Attention Is All You Need](https://arxiv.org/abs/1706.03762) ·
> [GQA, Ainslie et al.](https://arxiv.org/abs/2305.13245) ·
> [The Illusion of State (KV cache tutorial)](https://pytorch.org/blog/transformer-inference-arithmetic/)
> explains the compute/bandwidth table above with back-of-envelope math.

> 📐 **Full math walkthrough:** [math_attention_and_generation.md](math_attention_and_generation.md) — every symbol above derived from high-school algebra: dot products, softmax with a worked table, the causal mask, the $O(t^2)$ sum, and the KV-cache byte formula, with visual-learning links.

---

## 2. Continuous batching — the scheduler's core idea

A naive server runs each request to completion before starting the next, or
runs a fixed batch of $B$ requests through the same number of steps. Both
waste the GPU: requests finish at different times, so batch slots idle.

**Continuous batching** (a.k.a. in-flight batching, introduced by the Orca
paper) re-examines batch membership *after every single step*. When a request
finishes, its slot is immediately refilled with a waiting request's prefill.
vLLM's scheduler implements exactly this:

- **waiting** queue: requests not yet admitted (no KV blocks allocated),
- **running** queue: requests with allocated blocks, stepping every iteration,
- each iteration produces one `SchedulerOutput` listing exactly which requests
  run and which tokens they generate.

```mermaid
flowchart TB
    subgraph t0["step i"]
        A["req A: decode tok 57"] 
        B["req B: decode tok 12"]
        C["req C: decode tok 3"]
    end
    subgraph t1["step i+1 — B finished"]
        D["req A: decode tok 58"]
        E["req C: decode tok 4"]
        F["req D: PREFILL (admitted into B's freed slot)"]
    end
    t0 -- "B completes → slot freed" --> t1
```

Source: [`vllm/v1/core/sched/scheduler.py`](../src/vllm/v1/core/sched/scheduler.py)
— look at `schedule()`, the per-iteration loop that builds `new_running`,
handles preemption, and caps prefill work. This build patches it in
[p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md): a mixed-prefill
chunk cap (`VLLM_MIXED_PREFILL_CHUNK`) so a newly admitted 100 k-token prompt
cannot stall the decodes already running beside it, and Mamba-block-aligned
splits (the Qwen4-Exp model is *hybrid*: some layers are linear-attention/GDN
"state space" layers whose state must be split on block boundaries).

> Deep dive: [Orca: Distributed Serving for Generative LLMs (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu) — the continuous-batching paper ·
> [vLLM's own architecture overview](https://docs.vllm.ai/en/latest/design/v1_guide/) ·
> [Anatomy of a high-throughput LLM inference system](https://www.anyscale.com/blog/continuous-batching-llm-inference).

---

## 3. vLLM's process architecture

vLLM v1 splits a server into **processes** communicating over message queues
(shared memory + ZMQ). For a single-node, pipeline-parallel build like this
one:

```mermaid
flowchart LR
    subgraph proc0["Frontend process"]
        api["OpenAI API server<br/>(FastAPI/uvicorn)<br/>vllm/entrypoints/openai/api_server.py"]
        engine["LLMEngine / AsyncLLM<br/>vllm/v1/engine/"]
        outp["Output processor<br/>detokenizer<br/>vllm/v1/engine/output_processor.py"]
    end
    subgraph proc1["EngineCore process (+ worker threads)"]
        core["EngineCore busy loop<br/>vllm/v1/engine/core.py"]
        sched["Scheduler<br/>vllm/v1/core/sched/scheduler.py"]
        kvcm["KV cache manager / block pool<br/>vllm/v1/core/kv_cache_manager.py"]
        exe["Executor<br/>vllm/v1/executor/"]
        w0["GPUModelRunner — PP rank 0<br/>vllm/v1/worker/gpu/model_runner.py"]
        w1["GPUModelRunner — PP rank 1<br/>(second process group)"]
    end
    api --> engine -->|"EngineCoreRequest<br/>(msgpack over IPC)"| core
    core --> sched
    sched --> kvcm
    sched --> exe --> w0
    w0 -->|"hidden states /<br/>intermediate tensors<br/>(PCIe, PP boundary)"| w1
    w0 & w1 -->|"ModelRunnerOutput<br/>(sampled token ids)"| core
    core -->|"EngineCoreOutputs"| outp --> api
```

Key files:

| Piece | File |
|---|---|
| API server | [`vllm/entrypoints/openai/api_server.py`](../src/vllm/entrypoints/openai/api_server.py) |
| Sync engine facade | [`vllm/v1/engine/llm_engine.py`](../src/vllm/v1/engine/llm_engine.py) |
| Async engine facade | [`vllm/v1/engine/async_llm.py`](../src/vllm/v1/engine/async_llm.py) |
| Engine core loop | [`vllm/v1/engine/core.py`](../src/vllm/v1/engine/core.py) (patched by [p0019](patches/0019-ignore-repeated-signals-teardown.md)) |
| Scheduler | [`vllm/v1/core/sched/scheduler.py`](../src/vllm/v1/core/sched/scheduler.py) (patched by [p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md)) |
| KV cache management | [`vllm/v1/core/kv_cache_manager.py`](../src/vllm/v1/core/kv_cache_manager.py), [`block_pool.py`](../src/vllm/v1/core/block_pool.py) |
| GPU worker / model runner | [`vllm/v1/worker/gpu/model_runner.py`](../src/vllm/v1/worker/gpu/model_runner.py) (patched by [p0007](patches/0007-int8-fp8-kv-cache-qsa.md), [p0013](patches/0013-pp-align-skew-probe.md)) |
| Request object | [`vllm/v1/request.py`](../src/vllm/v1/request.py) |

Why the split? A Python GIL-bound frontend would jitter the scheduler if they
shared a process; tokenization/detokenization and HTTP are pure overhead the
GPU never waits for. The cost is IPC, mitigated by shared-memory message
passing ([`vllm/v1/serial_utils.py`](../src/vllm/v1/serial_utils.py)) and by
pipelining: while step $i$ runs on the GPUs, step $i{+}1$ is already being
prepared on the CPU (the v1 "async scheduling" design — see
[`vllm/v1/core/sched/async_scheduler.py`](../src/vllm/v1/core/sched/async_scheduler.py)).

---

## 4. Life of one request

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API server
    participant T as Chat template (Asgard)
    participant E as EngineCore
    participant S as Scheduler
    participant G as GPU workers (PP rank 0→1)
    participant D as Detokenizer

    C->>A: POST /v1/chat/completions (JSON)
    A->>T: messages + tools + params
    T->>T: render prompt string, extract<br/>tool grammar / reasoning params (p0014)
    T->>E: token ids + SamplingParams
    E->>S: add request to waiting queue
    loop every engine step
        S->>S: admit/preempt, allocate KV blocks<br/>(prefix-cache hits reuse blocks)
        S->>G: SchedulerOutput (batch)
        G->>G: prefill or decode forward<br/>(Marlin GEMM, attention, MoE)
        G->>G: sample next token(s)<br/>(+ MTP draft & verify, p0009-p0011)
        G-->>E: token ids
        E-->>D: ids
        D-->>A: incremental text delta
        A-->>C: SSE chunk (stream) 
    end
    A-->>C: final chunk: finish_reason,<br/>tool_calls, usage
```

Step by step, in more detail:

1. **HTTP → parsed request.** FastAPI handlers in
   [`vllm/entrypoints/openai/serving_chat.py` territory](../src/vllm/entrypoints/openai/chat_completion/)
   validate the JSON into a `ChatCompletionRequest` pydantic model. Auth
   (bearer token and — added by [p0014](patches/0014-thinking-tags-reasoning-fallback.md) —
   the Anthropic-style `x-api-key` header) is enforced by middleware.

2. **Chat templating.** The Jinja chat template (here: the
   [Asgard v1 template](../templates/qwen-asgard-v1.jinja)) renders
   `messages` + `tools` into the exact byte string the model was trained on.
   Patch [p0014](patches/0014-thinking-tags-reasoning-fallback.md) also
   resolves `enable_thinking` from inline `<think>` tags and accepts
   `reasoning_content`/`thinking` fields in history — see
   [15 · Serving](15-openai-serving.md) and [16 · Tool calls](16-tool-calls.md).

3. **Tokenization & admission.** The prompt is tokenized (fast tokenizer,
   [`vllm/entrypoints/openai/`](../src/vllm/entrypoints/openai/) input
   processing), wrapped in a `Request`, and shipped to the EngineCore process.
   The scheduler consults the **prefix cache**: if a previous request already
   computed the same prompt prefix, its KV blocks are *shared* (copy-on-write)
   instead of recomputed — this is why repeated agent system prompts are
   nearly free. Full mechanics in [11 · KV cache & caching](11-kv-cache-and-caching.md).

4. **Batching.** The scheduler builds the step's `SchedulerOutput`: for each
   running request either "prefill N tokens" or "decode 1 token" (plus draft
   tokens under speculative decoding). Prefill of a huge prompt is *chunked*
   so it interleaves with decodes.

5. **Model execution.** `GPUModelRunner` prepares input tensors (positions,
   slot mappings, block tables), then runs the model. Under torch.compile +
   CUDA graphs the forward is a captured graph replay
   ([18](18-compilation-and-cudagraphs.md)). In this build, rank 0 runs layers
   `lo…mid`, sends one activation tensor over PCIe, rank 1 runs `mid…hi`, and
   the LM head + sampling happen on the last rank
   ([07 · Pipeline parallelism](07-pipeline-parallelism.md)).

6. **Sampling.** [`vllm/v1/sample/`](../src/vllm/v1/sample/) applies
   temperature/top-p/top-k, penalties, and any structured-output mask
   ([17](17-structured-output.md)), producing token ids.

7. **Detokenization & streaming.** The EngineCore sends ids back; the
   detokenizer in the frontend process converts them to text incrementally and
   streams SSE chunks. When the model emits an end-of-sequence or a complete
   tool call, the response is finalized — tool-call parsing happens here
   ([16](16-tool-calls.md)).

---

## 5. Where this build's 20 patches intervene

| Engine stage | Patches |
|---|---|
| API / templating / auth | [p0014](patches/0014-thinking-tags-reasoning-fallback.md), [p0018](patches/0018-mistral-parser-pydantic-warnings.md) |
| Scheduler | [p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md) |
| KV cache | [p0007](patches/0007-int8-fp8-kv-cache-qsa.md) |
| Model load | [p0002](patches/0002-marlin-repack-staged.md), [p0003](patches/0003-skip-other-pp-stage-weights.md) |
| Model forward | [p0001](patches/0001-torch-fallback-marlin-repack.md), [p0004](patches/0004-allow-pp-with-ple.md), [p0005](patches/0005-ple-ssd-offload.md), [p0006](patches/0006-autoround-gptq-moe-routing.md), [p0007](patches/0007-int8-fp8-kv-cache-qsa.md), [p0008](patches/0008-abliteration.md), [p0010](patches/0010-aux-hidden-state-taps.md), [p0015](patches/0015-sm80-thin-m-bf16-gemm.md), [p0016](patches/0016-nemotronh-vl-pp.md), [p0020](patches/0020-fp8-moe-marlin-compiled-repack.md) |
| Speculative decoding | [p0009](patches/0009-w4a16-mtp-draft-head.md), [p0011](patches/0011-mtp-ngram-lookup-frontend.md), [p0017](patches/0017-mistral-eagle-under-pp.md) |
| Diagnostics / ops | [p0013](patches/0013-pp-align-skew-probe.md), [p0019](patches/0019-ignore-repeated-signals-teardown.md) |

### Web references

- [vLLM: How it works (design docs)](https://docs.vllm.ai/en/latest/design/) — upstream's own architecture write-ups.
- [The Transformer Inference Arithmetic](https://faroit.com/transformer-inference-arithmetic/) — the prefill/decode FLOP-vs-bandwidth math done carefully.
- [LLM inference: arithmetic beyond A100](https://kippredict.com/llm-inference-arithmetic/) (or the PyTorch blog series linked above) — why decode is memory-bound.
- [ZMQ documentation](https://zeromq.org/) — the IPC transport under the hood.
