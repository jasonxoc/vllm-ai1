# 07 · Pipeline parallelism — splitting the model across the two CMP 170HX cards

[← index](README.md) · prev: [06 · Marlin & weight repack](06-marlin-and-repack.md) · next: [08 · Qwen4-Exp model](08-qwen4-exp-model.md)

Pipeline parallelism (PP) is *the* reason this build works on hardware without
a GPU-to-GPU link. Four patches live here:
[p0003](patches/0003-skip-other-pp-stage-weights.md) (fast weight loading),
[p0004](patches/0004-allow-pp-with-ple.md) (PP>1 with the PLE table),
[p0013](patches/0013-pp-align-skew-probe.md) (diagnostics),
[p0016](patches/0016-nemotronh-vl-pp.md) and
[p0017](patches/0017-mistral-eagle-under-pp.md) (more models made PP-capable).

---

## 1. The idea, versus the alternative

Two ways to use two GPUs for one model:

**Tensor parallel (TP).** Every layer's weight matrix is split column/row-wise
across GPUs; each layer needs an all-reduce of partial sums. Traffic:
*2 all-reduces per layer, every token.* On NVLink that's fine; over this
build's host-mediated PCIe (no P2P!) it's a disaster — each all-reduce is a
round trip through host memory, and there are ~2×num_layers of them per token.

**Pipeline parallel (PP).** Contiguous *slabs* of layers live on each GPU.
A token's hidden state crosses the boundary **once**, as a single
`[num_tokens, hidden_dim]` tensor (a few hundred KB for a hidden dim of ~4k,
BF16). Everything else is local.

```mermaid
flowchart LR
    subgraph tp["Tensor parallel — NOT used here"]
        direction LR
        t0["GPU0: half of EVERY layer"] <--"all-reduce ×2 per layer"--> t1["GPU1: half of EVERY layer"]
    end
    subgraph pp["Pipeline parallel — used here"]
        direction LR
        p0["GPU0 (rank 0)<br/>layers 0…L₀−1"] -- "one hidden-state tensor<br/>per microbatch" --> p1["GPU1 (rank 1)<br/>layers L₀…L−1 + LM head + sampler"]
    end
```

The recipe's [README](../recipe/README.md) states the constraint plainly:
"these cards have no peer-to-peer link (Gen2 x4 through the host)… those two
facts rule out tensor parallel across the cards." PP also has a classic
weakness — with one request in flight, GPU0 idles while GPU1 computes (the
"pipeline bubble"). vLLM's answer is **microbatching**: the scheduler's batch
is split into ≥2 chunks so both ranks are busy (see §3).

## 2. How vLLM implements PP

### Layer assignment

[`get_pp_indices()`](../src/vllm/distributed/utils.py) maps
`(parallel_config.pp_size, rank)` → `(first_layer, last_layer)` for the model,
honoring the `VLLM_PP_LAYER_PARTITION` env var (e.g. `"30,22"` for uneven
splits — the PLE and MTP head make the Qwen4-Exp layer stack non-uniform).
Default split logic: [`get_default_pp_partition()`](../src/vllm/distributed/utils.py).
The assignment is consumed in three places, and patches had to touch **all
three**:

1. **Model execution** — each rank runs only its slab
   ([`vllm/v1/worker/gpu/pp_utils.py`](../src/vllm/v1/worker/gpu/pp_utils.py), `PPHandler`).
2. **Weight loading** — each rank must *read* only its own tensors
   → [p0003](patches/0003-skip-other-pp-stage-weights.md).
3. **State management** — Mamba/hybrid state, KV-cache groups and the PLE
   placement check → [p0004](patches/0004-allow-pp-with-ple.md).

### The hidden-state handoff

[`PPHandler`](../src/vllm/v1/worker/gpu/pp_utils.py) manages the send/recv of
`IntermediateTensors` (a dict of tensors, keyed `"hidden_states"` plus
anything a model adds — patch [p0010](patches/0010-aux-hidden-state-taps.md)
uses it to carry aux hidden-state taps for drafters). On first rank the model
ends with `IntermediateTensors`; on the last rank it ends with the LM head.
Transport is `pp_transport` (broadcast/point-to-point primitives).

A detail visible in `PendingRecv` above: the **last rank also samples and
broadcasts the sampled tokens back** to rank 0 (`sampled_tokens`,
`draft_tokens`, deferred postprocess events), so the EngineCore's view stays
consistent.

### Microbatching & the interleaved schedule

With `num_scheduler_steps`/UBatch machinery
([`ubatch_utils.py`](../src/vllm/v1/worker/gpu/ubatch_utils.py)), each step's
token batch is split into microbatches; rank 0 processes microbatch *i+1*
while rank 1 processes microbatch *i*. Bubble fraction ≈
$(P-1)/(M+P-1)$ for $P$ stages and $M$ microbatches — with 2 stages you want
≥4 microbatches to keep the bubble under ~17%. (Note: patch
≥4 microbatches to keep the bubble under ~17% — derived step by step in
[math_pipeline_bubble.md](math_pipeline_bubble.md), with the grid-counting
proof and a practice problem. (Note: patch
[p0010](patches/0010-aux-hidden-state-taps.md)'s config check disables
dual-batch overlap/microbatching for Qwen4-Exp PLE/QSA configs — the hybrid
state machinery doesn't support it there, so this build runs the simpler
schedule.)

> Deep dive: [NVIDIA Megatron-LM PP docs](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/pipeline_parallel.html) ·
> [PipeDream (arXiv:1811.06965)](https://arxiv.org/abs/1811.06965) — the original GPipe/PipeDream lineage of microbatched pipeline schedules ·
> [vLLM distributed serving guide](https://docs.vllm.ai/en/latest/serving/distributed_serving.html).

## 3. Patch 0003 — don't read what you don't own

Covered in depth in [04 · Model loading](04-model-loading.md#2-the-pp-weight-filter-patch-0003--the-big-one).
The essence: compute the local layer range from `get_pp_indices`, skip
foreign layers *and* `mtp.*` (last-stage-only) tensors in the safetensors
iterator, so each rank touches only its ~88 GB slice of the checkpoint.
Files: [`default_loader.py`](../src/vllm/model_executor/model_loader/default_loader.py),
[`ep_weight_filter.py`](../src/vllm/model_executor/model_loader/ep_weight_filter.py).

## 4. Patch 0004 — PP>1 with the PLE table

Upstream refused PP>1 whenever the model had a PLE (per-layer n-gram
embedding, [09](09-ple-ngram-embeddings.md)) — a blunt check because the PLE
layer's KV tensor has no KV-cache group under PP>1 (upstream issue
[vllm#54709](https://github.com/vllm-project/vllm/issues/54709)).
[p0004](patches/0004-allow-pp-with-ple.md) replaces "PP==1" with a
*placement* check — is every PLE layer on rank 0 (where the table is
reachable)? — in
[`model_state.py`](../src/vllm/models/qwen4_exp/nvidia/model_state.py), and
skips the PLE layer's KV tensor registration in
[`vllm/v1/worker/utils.py`](../src/vllm/v1/worker/utils.py).

```mermaid
flowchart TD
    boot["startup, PP=2, model has PLE"] --> old["upstream: refuse — 'PP>1 unsupported with PLE'"]
    boot --> new["patch 0004: check placement"]
    new --> ok{"all PLE layers on rank 0?"}
    ok -- yes --> run["start; PLE layer registers no KV group"]
    ok -- no --> err["refuse with a placement error"]
```

## 5. Patch 0013 — the skew probe

Pipeline ranks drift: rank 0 might run a step's first half before rank 1
finishes the previous step's second half, and when they're misaligned you get
either bubbles or (worse) mysterious latency spikes.
[p0013](patches/0013-pp-align-skew-probe.md) adds `VLLM_PP_SKEW_PROBE=1`:
diagnostic-only per-rank logging of step timing and row alignment in the
model runner ([`vllm/v1/worker/gpu/model_runner.py`](../src/vllm/v1/worker/gpu/model_runner.py)).
Zero behavior change; it exists to *measure* how much of the observed
throughput is pipeline skew — the kind of instrument the recipe's
[BENCHMARKS.md](../recipe/BENCHMARKS.md) methodology depends on.

## 6. Patches 0016 & 0017 — other models made PP-capable

- **NemotronH-VL** ([p0016](patches/0016-nemotronh-vl-pp.md)): declares
  `SupportsPP`, builds empty intermediate tensors from the language model,
  and loads multimodal weights on the **first stage only** (vision tower ≠
  language layers; the handoff is text-only). Also teaches `ep_weight_filter`
  that nested `mtp.*` tensors are MTP, not expert-parallel.
- **Mistral Large 3 / Small 4 EAGLE under PP**
  ([p0017](patches/0017-mistral-eagle-under-pp.md)): four fixes so the EAGLE
  *drafter* works when the target is pipelined — the drafter runs on the last
  stage, borrows the target's embedding (kept alive there via
  `has_own_embed_tokens = False`), numbers its layers after *all* target
  layers (not this stage's count), and the p0003 loader filter must read the
  target config from `speculative_config.target_model_config` because the
  drafter overwrites `model_config`. Full walkthrough in
  [13 · Speculative decoding](13-speculative-decoding.md).

The pattern across 0016/0017: PP is easy for the *target* model and hard for
everything *around* it — drafters, vision towers, embedding tables, state
caches. Each patch closes one of those gaps.

### Web references

- [vLLM: Pipeline parallel deployment (`--pipeline-parallel-size`)](https://docs.vllm.ai/en/latest/serving/distributed_serving.html#pipeline-parallel-deployment).
- [GPipe (arXiv:1811.06965)](https://arxiv.org/abs/1811.06965) — microbatching to fight pipeline bubbles.
- [Bubble-free PP / 1F1B schedules, Megatron-Core docs](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/pipeline_parallel.html).
- [vllm#54709](https://github.com/vllm-project/vllm/issues/54709) — the PLE/PP issue patch 0004 works around.
- [PCIe peer-to-peer DMA limitations](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#peer-to-peer-memory-access) — why P2P-less cards push you to PP.
