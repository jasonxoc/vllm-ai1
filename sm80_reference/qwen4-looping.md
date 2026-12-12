# qwen4-looping — adding recurrent-depth loops to Qwen4-Exp

[← index](README.md) · companion: [qwen4=reference.md](qwen4=reference.md)

**Question.** Can Qwen4-Exp — this repo's hybrid GDN/QSA MoE model — *loop*: re-apply a
stack of layers multiple times per token so it "thinks deeper" at inference without
generating more tokens? What does the state of the art say, what already exists that
works with this exact model family, and what would it take here on 2× sm_80?

**Short answer.** Yes — and more than "would take": a zero-fork vLLM plugin already
targets `LoopedQwen4ExpForCausalLM` (this model's looped variant) with trained
adapters, and upstream vLLM has a native looped model (`Ouro`) whose implementation
patterns transfer directly. The catch is cost structure: loops multiply *compute and
KV memory*, not weight memory — on sm_80 where prefill is already compute-taxed and
the KV pool is the scarce resource, T=2–3 is the realistic band, and loop-aware KV
sharing is the research frontier that decides whether T>3 is affordable at all.

---

## 1. What "looping" means here

Not an agent loop, not a tool-call loop — **recurrent depth / latent reasoning**: one
shared block of layers applied R times per token, so effective depth grows at inference
time without new parameters. The taxonomy (from the
[Looped Language Models survey](https://arminazizi98.github.io/looped-lm-survey/looped-lm-survey.pdf)):

- **Universal Transformer** (depth-wise recurrence with halting) — the 2019 original.
- **Looped / recurrent-depth LMs** — pre-training with a tied core block:
  [Huginn-3.5B](https://huggingface.co/tomg-group-umd/huginn-0125),
  [Ouro](https://ouro-llm.github.io/).
- **Latent-reasoning loops** — looping as internalized chain-of-thought:
  *[Reasoning with Latent Thoughts](https://arxiv.org/abs/2502.17416)* (Saunshi et al.,
  ICLR 2025): many reasoning tasks need **depth, not parameters** — a k-layer model
  looped p times matches a much deeper one on addition, p-hop induction, math.
- **Adaptive-depth variants** — per-token loop counts:
  *[Mixture-of-Recursions](https://arxiv.org/abs/2507.10524)* (learns routing across
  recursion depths), *[Investigating Recurrent Transformers with Dynamic Halt](https://arxiv.org/html/2402.00976v4)*.
- **Training-free looping** — reuse a pretrained model's own layers as the loop:
  *[Skip a Layer or Loop it?](https://arxiv.org/html/2507.07996v1)* (repeat/prune layers
  per test sample, no finetuning) and
  *[Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer](https://arxiv.org/abs/2507.02199)*
  (what the loops actually compute).

The gradient-descent analogy from the Huginn team is the cleanest mental model: the
core block is one "optimization step" on a latent state; more loops = more steps;
an entropy/halting objective learns *how deep to think* per token.

```mermaid
flowchart LR
    x[tokens] --> P["prelude layers"] --> s0["latent state s₀"]
    s0 --> C1["core block (weights W)"] --> s1["s₁"]
    s1 --> C2["core block (same W)"] --> s2["s₂"]
    s2 --> C3["core block (same W)"] --> s3["s₃ …"]
    s3 --> coda["coda layers"] --> head["LM head"]
    C1 -. "re-inject embedding e each pass (Huginn)" .-> C2
```

---

## 2. Why Qwen4-Exp is an unusually good loop host

From the architecture reference ([qwen4=reference.md](qwen4=reference.md)):

1. **It already carries a recurrent state.** GDN layers maintain a matrix state
   S per sequence
   ([derivation](math_gated_delta_net.md)); a "loop" is conceptually just more
   sequential applications of an update — the machinery (state pool,
   [`model_state.py`](../src/vllm/models/qwen4_exp/nvidia/model_state.py), Mamba-style
   cache management) exists.
2. **Hyperconnections are already a learned recurrence controller.** The
   `GatedResidual` mixing
   ([`hyperconnection.py`](../src/vllm/models/qwen4_exp/nvidia/hyperconnection.py))
   decides how much of each stream survives — the same gating a loop needs to keep
   pass *p*'s state from overwriting pass *p−1*'s.
3. **The MTP head is a built-in verifier.** A loop that refines a latent state wants a
   way to check "am I done thinking yet"; the drafted-token acceptance machinery of
   [ch13](13-speculative-decoding.md) is exactly the instrumentation for that.
4. **QSA already makes attention cheap-ish per pass.** Looping attention layers costs
   top-k reads per pass, not full-context reads
   ([math_sparse_attention.md](math_sparse_attention.md)) — the ×T KV penalty is
   smaller than for a dense-attention model.

And the honest counterweights: the backbone was **not trained with loops**. Untrained
weight-tying degrades quality fast (the depth-recurrent analysis paper
[2507.02199](https://arxiv.org/abs/2507.02199) measures what repeated passes actually
compute — largely redundant refinement after the first couple). So serious looping
needs either a trained adapter/checkpoint or a training-free method validated per
task. Both exist — next section.

---

## 3. What already exists (web research findings)

### 3.1 `vllm-looped-qwen38` — a plugin for *this model family*

The find: **[jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)** ships a
zero-fork `vllm.general_plugins` package supporting
**`LoopedQwen4ExpForCausalLM` / `LoopedQwen4ExpForConditionalGeneration`** — looped
Qwen3.8-Flash-Next, i.e. the in-tree `qwen4_exp` — alongside looped Qwen3.8-27B.
Key properties from its README:

- **Zero base-weight duplication:** extra recurrent passes share pass-0's projections
  *by reference* — 0 extra GB of trunk weights; works with BF16/FP8/quantized weights.
- **Fused 2-kernel Tensor-Core LoRA (`SlicedLoRALinear`):** loop conditioning rides on
  rank-concatenated LoRA buffers (`_fused_a_t`/`_fused_b_t`) so each wrapped linear
  (`qkv_proj`, `in_proj_qkvz`, `in_proj_ba`, `gate_up_proj`) runs in 2 BF16 GEMMs
  (7–13 → 2 kernels per wrapper) with `data_ptr()` stability across CUDA-graph swaps.
- **Trained adapter auto-downloads:** `sliderforthewin/Looped-Qwen3.8-27B` `v3.1`
  (240 MB) unless `VLLM_LOOPED_CKPT` points elsewhere; `"none"` = zero-init identity
  (T=1 no-op — the bit-exactness control).
- **LoopCD-Hidden:** an extrapolation corrector between passes
  (ω=0.15 default, reference = previous pass state, per-token RMS matching) — an
  inference-time stabilizer, optionally gated to `<think>…</think>` spans.
- Full continuous batching, prefix caching and CUDA graphs preserved; defaults T=3.

Runtime knobs (full table in the [repo README](https://github.com/jasontitus/loopedqwen/blob/main/vllm_looped_qwen38/README.md)):

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_LOOPED_CKPT` | `v3.1` (auto) | adapter: version, `org/repo:path`, local file, or `none` |
| `VLLM_LOOPED_NUM_PASSES` | 3 | recurrent core passes T (1..8) |
| `VLLM_LOOPED_CD_OMEGA` | 0.15 (T≥3) | LoopCD-Hidden extrapolation weight (0 disables) |
| `VLLM_LOOPED_CD_REF` | `prev` | extrapolate from `m_{T−2}` or `m_0` |
| `VLLM_LOOPED_CD_RMS_MATCH` | 1 | per-token RMS matching to `m_{T−1}` |
| `VLLM_LOOPED_THINKING` (+`_THINK_START_ID`/`_END_ID`) | 1 | gate loops to thinking spans / whole batch |
| `VLLM_LOOPED_CD_OUTLIER_THRESH` | 0 (off) | FP32 massive-outlier channel preservation |
| `VLLM_LOOPED_RICCATI_RHO_GUARD` | 0 (off) | contraction bound on interior passes |
| `VLLM_LOOPED_CLAMP_PASS_IDX` | unset | cap on pass-conditioning slot index |

Launch shape (their 80 GB example, adapted naming):

```bash
pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 --max-model-len 81920
```

**Open questions for *this* rig** (64 GiB cards, PP=2, AWQ-INT4 backbone): the README
documents single-GPU and multi-node-Ray usage and an env-copy var for Ray workers
(`VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY` must include `VLLM_LOOPED_`); it does
**not** document PP=2 with the INT4 checkpoint or the PLE/SSD path. Those are the two
integration tests to run first (§6).

### 3.2 Ouro — upstream vLLM's native looped model

vLLM merged native looped-model support:
[PR #27794 "[Model][Ouro] Support Ouro Model"](https://github.com/vllm-project/vllm)
(merged 2025-10-30, `vllm/model_executor/models/ouro.py`). Lessons that transfer to a
Qwen4 loop:

- **Per-pass KV slots:** each unrolled step gets its own attention module and KV slot
  (`unique_layer_idx = ut_step * total_layers + base_layer_idx`), so the engine sees
  R×layers distinct KV layers; prefix caching operates on the token dimension, not the
  loop dimension ([vLLM Ouro API docs](https://docs.vllm.ai/en/stable/api/vllm/model_executor/models/ouro/)).
- **Fixed unroll:** the merged implementation runs a fixed `for current_ut in
  range(total_ut_steps)` and never calls the model's `early_exit_gate` — i.e. upstream
  serves Ouro at constant depth today.
- **KV cost is the tax:** Ouro-1.4B stores 768 KiB KV/token in BF16 — 4× a dense
  model of similar size ([serving study](https://arxiv.org/abs/2611.05150)).

(An Ouro checkpoint is a *different model* — ByteDance's, trained looped — so this is
an implementation reference, not a drop-in for Qwen4.)

### 3.3 The serving-cost research (2025–2026)

The economics of loops at inference are now well measured:

| Finding | Source |
|---|---|
| At batch 1, fusing loop submissions keeps throughput at 0.99×; **the real cost is ~5,689 small kernel launches per token**, not FLOPs | [What Sets the Serving Speed of Looped LMs?](https://arxiv.org/abs/2611.05150) |
| Per-loop KV caches limit batch size; LoopKV compresses loop-aware KV | [LoopKV](https://doi.org/10.48550/arxiv.2611.04137) |
| First-loop KV-cache **sharing** + gated sliding window cuts HBM 66.2 % (63.82→21.60 GB) on a 1.3B looped model | [BeNice!](https://arxiv.org/html/2610.31633) |
| Depth-indexed vs shared KV planes: early loops deserve more depth than late ones | [Not All Loops Cost the Same](https://arxiv.org/html/2611.07211v1) |
| Parallel-loop variants trade an L-fold KV cost for cross-loop parallelism | [Parallel Loop Transformer](https://arxiv.org/pdf/2510.24824v1) |
| Looped pretraining (Ouro): 1.4B/2.6B match dense ≤12B models; R=4 shared stack; learned depth allocation | [ouro-llm.github.io](https://ouro-llm.github.io/) |
| Thinking Machines' Inkling 2 Mini runs middle layers ×3 with **a separate cache per pass**; vLLM launch-day support | [upstreambeat writeup](https://upstreambeat.dev/news/vllm-inkling-2-mini-looped-inference) · PP support in flight: [vllm#69808](https://github.com/vllm-project/vllm/pull/69808) |

---

## 4. Cost model for looping Qwen4-Exp on sm_80

Let T = passes over the looped core. Using this build's measured operating points
([`recipe/BENCHMARKS.md`](../recipe/BENCHMARKS.md): ~121 tok/s decode, 8,330 tok/s
prefill @32 k, 1.35 M-token int8 KV pool) and the roofline model
([math_roofline.md](math_roofline.md)):

**Prefill (compute-bound region).** Prefill intensity is far above the 231 FLOP/byte
crossover, so time scales ~linearly with FLOPs:

$$t_{\text{prefill}}(T) \approx t_{\text{prefill}}(1)\cdot\big(1 + (T-1)\cdot\tfrac{F_{\text{core}}}{F_{\text{total}}}\big)$$

Looping a 16-of-48-layer core at T=3 → prefill ≈ ×2.0–2.1. On this rig that's the
painful direction: prefill@32 k is already the slow phase.

**Decode (weight-read-bound region).** Shared weights are read **once** per step
regardless of T — the loop re-reads *activations and KV*, not weights:

$$t_{\text{decode}}(T) \approx \underbrace{t_{\text{weights}}}_{\text{unchanged}} + (T-1)\cdot\big(t_{\text{core-compute}} + t_{\text{KV}} + t_{\text{launch}}\big)$$

At batch 1, `t_core-compute` and `t_KV` are small; the measured enemy is
`t_launch` (the 5,689-small-kernels result). The plugin's 2-kernel fused LoRA and
CUDA-graph capture attack exactly this — which is why T=2–3 can be nearly free at
batch 1 and increasingly expensive at large batches (KV reads grow with the running
context while weight reads stay constant).

**KV memory.** QSA layers × T passes of KV unless shared; GDN states × T (fixed-size
per seq per pass — cheap here, the hybrid's saving grace). With the int8 per-token-head
pool at 1.35 M tokens, T=3 on *all* layers would mean ~450 k effective tokens — but
looping only the attention-bearing core (not the GDN majority, not MoE) keeps the
penalty to the QSA layers' share. LoopKV/BeNice-style sharing would recover most of
the rest; neither is in-tree today.

**Quality.** Untrained loops degrade; trained adapters (the 240 MB `v3.1` checkpoint)
or LoopCD-Hidden stabilization recover it. Expect small gains on deep-reasoning tasks
(math, multi-hop) per [2502.17416](https://arxiv.org/abs/2502.17416), and ~neutral on
retrieval-style traffic — where the right move is more batch, not more depth.

### Projection table (directional, this rig)

| T | prefill | decode (batch 1) | decode (batch 8+) | KV pool effect | quality (trained adapter) |
|---|---|---|---|---|---|
| 1 | 1× | 1× (~121 tok/s) | 1× | 1.35 M tokens | baseline |
| 2 | ~1.5× | ~0.9–1× (launch-bound; graphs help) | ~0.85× | ÷2 if all layers looped; ~÷1.2 core-only | + on reasoning tasks |
| 3 (plugin default) | ~2× | ~0.8–0.9× | ≤0.7× | ÷3 all / ÷1.5 core-only | best measured point in the plugin |
| 4–8 | ~3–5× | collapses at batch | poor | needs KV sharing research | diminishing; halting (MoR-style) is the fix |

---

## 5. Design options for this repo

| Option | What | Effort | Risk | Verdict |
|---|---|---|---|---|
| **A. Run the plugin** | Install `vllm-looped-qwen38`, point it at a looped checkpoint | hours | PP=2 + AWQ-INT4 + PLE-SSD untested; TP==1 documented only | **First experiment** |
| **B. Native port (ouro.py pattern)** | Add `LoopedQwen4Exp` to `models/qwen4_exp/` with per-pass KV slots, following upstream `ouro.py` | days–weeks | merges with patches 0003/0004/0007/0012 surface | The production path if A validates |
| **C. MTP-as-loop** | Use the existing MTP drafter as an iterative refiner (draft → verify → re-draft with acceptance feedback) | zero new weights | it's *width*, not depth; gains bounded by drafter quality | Free to try via [ch13](13-speculative-decoding.md) knobs; not true looping |
| **D. Request-level loop** | API-level self-refine (generate → critique → regenerate) | trivial | ×T full prefill+decode cost, visible tokens | Baseline to beat, not a target |

### Integration checklist for option A/B on this rig

```mermaid
flowchart TD
    A[start: T=1, ckpt=none] --> B{bit-identical to<br/>stock qwen4=reference output?}
    B -- no --> FIX1[fix wrapper; check data_ptr/CUDA-graph invariance]
    B -- yes --> C[T=3 with trained adapter,<br/>single GPU, BF16 dense checkpoint]
    C --> D{GSM8K/MMLU-Pro within band?}
    D -- no --> FIX2[LoopCD-Hidden ω, RMS match, thinking gate]
    D -- yes --> E[PP=2 + AWQ-INT4 + PLE-SSD profile]
    E --> F{loop core stays inside one stage<br/>or relays state cleanly?}
    F -- no --> G[partition the loop into one rank<br/>e.g. VLLM_PP_LAYER_PARTITION around the core]
    F -- yes --> H[KV budget audit: T × QSA layers vs<br/>1.35M-token pool; cap MAX_MODEL_LEN]
    H --> I[measure: prefill@32k, decode@1 and @8, Xid watch]
```

The PP constraint deserves emphasis: a loop that straddles the rank boundary pays a
PCIe hand-off **per pass** — the exact traffic PP exists to avoid
([math_pipeline_bubble.md](math_pipeline_bubble.md)). Prefer partitions that keep the
looped core entirely within one stage; the skew probe
([patch 0013](patches/0013-pp-align-skew-probe.md)) is the tool to see the damage.

Interaction table with existing knobs:

| Existing knob | Interaction with loops |
|---|---|
| `VLLM_SPEC_PAD_NEW_REQS`, MTP k | Both spend verify compute; at T≥3 prefer k≤2 or off until measured |
| `KV_DTYPE=int8_per_token_head` | The *only* reason T>2 fits at long context today; keep on |
| Prefix caching | Cache operates on token prefixes, never the loop dimension (Ouro behavior); hybrid+MTP cache bugs ([ch11](11-kv-cache-and-caching.md)) multiply with loop state — verify hit rates |
| `COMPILE_MODE`/CUDA graphs | Variable T must be bucketed or the graph cache thrashes; the plugin's pass-index clamp exists for this |
| `VLLM_BATCH_INVARIANT` | Enable during loop validation — batch-composition nondeterminism is indistinguishable from loop-state bugs |

---

## 6. Recommended sequence

1. **Control:** plugin installed, `VLLM_LOOPED_CKPT=none`, T=1 → outputs must be
   bit-identical to [qwen4=reference.md](qwen4=reference.md) behavior. (Their zero-init
   identity mode exists precisely for this.)
2. **Single-GPU validation** with a BF16/INT4 dense Qwen3.8-27B + the `v3.1` adapter,
   T∈{2,3,4}, on the plugin's documented path; score GSM8K/MMLU-Pro and watch decode.
3. **This rig:** PP=2 + AWQ-INT4 + PLE-SSD, loop core placed inside one stage; audit
   the KV pool at T=3 before raising `MAX_MODEL_LEN`.
4. **Only then** consider the native port (option B), borrowing Ouro's per-pass KV-slot
   indexing and the Inkling2 separate-cache-per-pass precedent.

---

## 7. Sources

**Looped-model research**
- Saunshi et al., *Reasoning with Latent Thoughts: On the Power of Looped Transformers* — https://arxiv.org/abs/2502.17416
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Huginn) — https://arxiv.org/abs/2502.05171 · model: https://huggingface.co/tomg-group-umd/huginn-0125 · slides: https://fridaytalks.github.io/assets/slides/20250321_Jonas.pdf
- *Ouro: Looped Language Models* — https://ouro-llm.github.io/ · HF: https://huggingface.co/ByteDance/Ouro-2.6B/blob/main/modeling_ouro.py
- Bae et al., *Mixture-of-Recursions* — https://arxiv.org/abs/2507.10524
- Lu et al., *Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer* — https://arxiv.org/abs/2507.02199
- *Skip a Layer or Loop it? Test-Time Depth Adaptation* — https://arxiv.org/html/2507.07996v1
- *Investigating Recurrent Transformers with Dynamic Halt* — https://arxiv.org/html/2402.00976v4
- *Looped Language Models: A Survey and Meta-Analysis* — https://arminazizi98.github.io/looped-lm-survey/looped-lm-survey.pdf
- Curated reports: https://github.com/asimfish/awesome_loop_transformer

**Serving looped models**
- *What Sets the Serving Speed of Looped Language Models?* — https://arxiv.org/abs/2611.05150
- *LoopKV: Loop-Aware KV Cache Compression* — https://doi.org/10.48550/arxiv.2611.04137
- *BeNice! Closing Looping's Inference-Memory Gap via KV-Sharing* — https://arxiv.org/html/2610.31633
- *Not All Loops Cost the Same: Phase-Dependent Depth* — https://arxiv.org/html/2611.07211v1
- *Parallel Loop Transformer* — https://arxiv.org/pdf/2510.24824v1
- Inkling 2 Mini looped-inference coverage — https://upstreambeat.dev/news/vllm-inkling-2-mini-looped-inference · PP PR: https://github.com/vllm-project/vllm/pull/69808

**Implementations**
- `vllm-looped-qwen38` plugin (LoopedQwen4Exp support) — https://github.com/jasontitus/loopedqwen
- Adapter checkpoint — https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B
- vLLM native Ouro — https://docs.vllm.ai/en/stable/api/vllm/model_executor/models/ouro/ (upstream PR #27794)
