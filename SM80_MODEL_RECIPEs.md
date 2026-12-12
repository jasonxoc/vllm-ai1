# SM80_MODEL_RECIPEs — A100 80 GB (sm_80) Patches, Forks & Serving Recipes for 1–4 Cards

> **Scope.** Everything needed to serve LLMs on **1×, 2×, 3× or 4× NVIDIA A100 80 GB** (also
> A800 80 GB — same GA100 silicon, same `sm_80` kernels) with vLLM and adjacent stacks:
> which quantizations are actually *fast* on Ampere, which upstream patches and forks exist,
> how to choose between data/tensor/pipeline parallelism per card count, concrete launch
> commands with measured numbers, and the known-bug checklist.
>
> **Companion docs.** This file sits next to [sm80_reference/](sm80_reference/README.md), the
> in-repo reference for the `vllm-ai0` patch stack. Where a concept is derived there, this
> document links to it instead of re-deriving:
> [roofline math](sm80_reference/math_roofline.md) ·
> [quantization math](sm80_reference/math_quantization_affine.md) ·
> [GPTQ/Hessian](sm80_reference/math_gptq_hessian.md) ·
> [pipeline bubbles](sm80_reference/math_pipeline_bubble.md) ·
> [KV-cache quantization](sm80_reference/math_kv_quantization.md) ·
> [speculative decoding](sm80_reference/math_speculative_decoding.md) ·
> [split-K GEMM](sm80_reference/math_split_k_gemm.md).
>
> **Research date.** Compiled from web sources current as of the research pass; every
> benchmark number below is attributed to its source and was measured on *someone else's*
> hardware — treat magnitudes as references, not guarantees. Sources are listed in
> [§12](#12-sources).

---

## 1. TL;DR decision table

| Cards | Interconnect | Best layout (most workloads) | Go-to model class | Why |
|---|---|---|---|---|
| 1× A100 80 GB | — | Single GPU, W4A16 (AWQ/GPTQ via Marlin) | ≤ 35 B dense INT4, 70 B INT4 (~40 GB), gpt-oss-120b MXFP4 (63 GB) | Decode is memory-bound ([roofline](sm80_reference/math_roofline.md)); INT4 quarters the bytes-per-token |
| 2× A100 80 GB, **SXM (NVLink)** | 600 GB/s | `--tensor-parallel-size 2` | 70 B BF16 (2×80), 70 B INT4 for latency | All-reduce is cheap on NVLink; custom all-reduce adds +7–10 %/step |
| 2× A100 80 GB, **PCIe, no NVLink** | 64 GB/s | **Many users:** 2 replicas (DP). **1 user:** `TP2` still wins ([measured](https://sotaaz.com/post/serve-ladder-qwen27b-en)) | 27–32 B INT4; 70 B INT4 split | Each card reads half the weights per step; PCIe all-reduce ≈ 10 % of a decode step at batch 1 |
| 3–4× A100 80 GB | NVLink (SXM) | `TP4` for short prompts / low latency; `DP×PP` hybrids for long-context, high concurrency | 235 B-class MoE (FP8 W8A16 / INT4), 70 B BF16 with huge KV | [Shadeform 8×A100 study](https://shadeform.com/resources/articles/pipeline-parallelism-for-memory-bound-inference-on-8x-a100-80gb): PP wins only when KV capacity is the binding constraint |
| 4× A100 80 GB, PCIe | 64 GB/s | Replicas when model fits one card; `PP4` for models that don't | 70 B BF16 (PP4), 235 B INT4 (PP4 or TP4) | TP prefill collapses on slow links ([CMP Wiki data](https://cmp.wiki/wiki/Parallelism_over_the_PCIe_link)); PP moves ~28× less data |

**Universal first moves on any A100 80 GB box:**

1. Use a **W4A16 (AWQ/GPTQ-INT4) checkpoint** instead of BF16 — the single biggest win
   (2.5× single-user, 1.8× 32-user on one A100 PCIe, measured
   [here](https://sotaaz.com/post/serve-ladder-qwen27b-en)).
2. Keep the **KV cache in BF16** unless you've validated a quantized cache on your exact
   build — FP8 KV on sm_80 has a [known CUDA-graphs corruption bug](https://github.com/vllm-project/vllm/issues/50881)
   and needs the [TRITON_ATTN fp8 path](https://github.com/vllm-project/vllm/pull/45829)
   ([background](sm80_reference/math_kv_quantization.md)).
3. Set `--gpu-memory-utilization 0.90–0.92` and size `--max-model-len` to what you actually
   need; every unused context slot is KV capacity you paid for.
4. **Pin the vLLM version.** sm_80 patch sets and tuned configs are version-specific;
   patch scripts fail silently on new nightlies
   ([CMP Wiki](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches)).
5. Docker: always `--ipc=host` (or `--shm-size=8g`). The default 64 MB `/dev/shm`
   **corrupts multi-GPU input broadcast** and TP2 output turns to garbage
   ([avesed/vllm-ampere-optimized README](https://github.com/avesed/vllm-ampere-optimized)).

---

## 2. Hardware baseline: what an A100 80 GB is, and how it differs from a CMP 170HX

The `vllm-ai0` rig runs 2× CMP 170HX. Both are **GA100, `sm_80`** — the same silicon that
vLLM's Ampere kernels target — so kernel support, quantization formats and most bugs are
shared. The differences that change *recipes* are interconnect, bandwidth and driver
support:

| Property | A100 80 GB SXM4 | A100 80 GB PCIe | A800 80 GB (CN) | CMP 170HX (this repo's cards) |
|---|---|---|---|---|
| Compute capability | `sm_80` | `sm_80` | `sm_80` | `sm_80` |
| BF16/FP16 tensor TFLOPS | 312 | 312 | 312 | ~312 (GA100) |
| INT8 tensor TOPS | 624 | 624 | 624 | 624 |
| Memory | 80 GB HBM2e, **2,039 GB/s** | 80 GB HBM2e, **1,935 GB/s** | 80 GB HBM2e, ~1,9xx GB/s | 64 GB HBM2e, ~1.3 TB/s |
| GPU↔GPU | **NVLink 600 GB/s** (bidirectional, all-to-all on HGX bases) | NVLink bridge possible (600 GB/s, pairs only); otherwise PCIe Gen4 ×16 = 64 GB/s | NVLink capped at 400 GB/s | **No P2P, no NVLink** — PCIe only, and stock links are far slower than Gen4 ([CMP Wiki: Parallelism over the PCIe link](https://cmp.wiki/wiki/Parallelism_over_the_PCIe_link)) |
| ECC | Yes | Yes | Yes | Disabled/unreliable in practice (Xid 31 folklore in this repo) |
| First-class vLLM support | Yes (official docker images, tuned configs) | Yes | Yes (treated like A100) | No — needs the [patch ecosystem](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches) |

Why this matters for every recipe below:

- **Decode is memory-bandwidth-bound.** A decode step reads every weight byte once per
  token; the roofline crossover on GA100 is ≈ **231 FLOP/byte**, and batch-1 decode
  intensity is ≈ the batch size M ([derivation](sm80_reference/math_roofline.md)). So:
  *fewer weight bytes per token = faster decode* → quantization first, parallelism second.
- **TP is the only layout that splits decode time**, because it splits the weight read
  across cards — but it pays two all-reduces per layer. On NVLink that tax is small; on
  slow PCIe it is not ([§9](#9-parallelism-playbook-the-interconnect-math)).
- **No FP8 tensor cores on any of these cards.** FP8 on sm_80 is a *storage format only* —
  weights are stored FP8 and widened to BF16 exactly inside Marlin kernels
  ([FP8 Marlin, upstream PR #5975](https://github.com/vllm-project/vllm/pull/5975);
  [quantization fundamentals](sm80_reference/05-quantization-fundamentals.md)).

NVIDIA's own spec sheet: [A100 datasheet](https://www.nvidia.com/en-us/data-center/a100/).
GA100 architecture whitepaper:
[Ampere GA100 whitepaper](https://images.nvidia.com/aem-dam/en-sz/Solutions/data-center/nvidia-ampere-ga-100-gpu-architecture-whitepaper-v2.1.pdf).

---

## 3. What "sm_80" means for the software stack

Upstream vLLM targets Hopper/Blackwell/Ada first. On `sm_80` you get:

| Feature | sm_80 status | Notes |
|---|---|---|
| FlashAttention-2 | ✅ supported (FA2 is the Ampere path) | [flash-attention Ampere docs](https://deepwiki.com/Dao-AILab/flash-attention/6-ampere-(sm80)-and-legacy-architectures); FA3 is Hopper-only ([FAQ #2139](https://github.com/Dao-AILab/flash-attention/issues/2139)) |
| FlashInfer | ✅ supported | JIT-build sensitive to the CUDA toolkit version (see the [CUDA 13 nvcc workaround](https://sotaaz.com/post/serve-ladder-qwen27b-en)) |
| Marlin W4A16 (GPTQ/AWQ INT4/INT8) | ✅ the default fast path, `SM ≥ 80` gate | [vLLM quantization docs](https://docs.vllm.ai/en/stable/features/quantization/) |
| FP8 weights (W8A16) | ✅ via FP8 Marlin (widen to BF16 in-kernel) | [PR #5975](https://github.com/vllm-project/vllm/pull/5975) — "Turing/Ampere GPUs are supported for W8A16 (weight-only FP8) utilizing Marlin kernels" |
| FP8 activations (W8A8) | ❌ no hardware | Only via dequant-to-BF16 paths |
| W4A8 (int8 activations) | ⚠️ via **Humming** or forks | Upstream tracking: [replace Marlin with Humming #65560](https://github.com/vllm-project/vllm/issues/65560); W4A8 started from [PR #38066](https://github.com/vllm-project/vllm/pull/38066); the [avesed fork](https://github.com/avesed/vllm-ampere-optimized) exposes it with `--quantization humming` |
| MXFP4 (gpt-oss) | ✅ via Marlin MXFP4 | [PR #22428](https://github.com/vllm-project/vllm/pull/22428); **5.2× faster than the emulation path** on a single A100 ([GiesDSRS repo](https://github.com/GiesDSRS/batch-invariant-vllm-a100)) |
| FP8/INT8 KV cache | ⚠️ storage-only, with sharp edges | FP8 KV: [PR #2279](https://github.com/vllm-project/vllm/pull/2279) (tested on A100), [TRITON_ATTN path for pre-sm89 #45829](https://github.com/vllm-project/vllm/pull/45829), but see the [CUDA-graphs garbage bug #50881](https://github.com/vllm-project/vllm/issues/50881) |
| Sparse MLA / DSA kernels | ❌ mostly Hopper+ | Pure-Triton sparse-MLA backport exists: [PR #38476](https://github.com/vllm-project/vllm/pull/38476) |

**Dedicated sm_80/Ampere community stacks** (the "patches" part of this document):

| Stack | What it is | Link |
|---|---|---|
| **avesed/vllm-ampere-optimized** | Ampere fork of vLLM (v0.34-based, Docker images) targeting sm_80/sm_86. Keeps: split-KV spec-decode verify on FA2 (16 k-context decode **61 → 95 tok/s**), capture-safe FA2 paged decode, NVFP4 KV cache emulated on sm_80 (2.3× KV tokens), Humming W4A8 flags, quant recipes + ready-made quants | [github.com/avesed/vllm-ampere-optimized](https://github.com/avesed/vllm-ampere-optimized) |
| **GiesDSRS/batch-invariant-vllm-a100** | Bitwise-reproducible, batch-invariant gpt-oss-120b on a single A100 80 GB via Marlin MXFP4 | [github.com/GiesDSRS/batch-invariant-vllm-a100](https://github.com/GiesDSRS/batch-invariant-vllm-a100) |
| **CMP Wiki ecosystem** (170HX) | Not A100 per se, but same GA100 kernels; the richest public catalogue of sm_80 vLLM bugs + patch sets (allover326, bayley, wtdcode, promisezackr, zebgop-ops, Morrowmake forks) | [VLLM on sm_80: known bugs and patches](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches) |
| **vllm-project/humming** | The successor kernel family to Marlin covering INT4/INT8/FP8/MXFP4/NVFP4 dense + MoE | [tracking issue #65560](https://github.com/vllm-project/vllm/issues/65560) |
| **In-repo patch stack** | This repo's own 20 patches for the Qwen4-Exp/170HX build | [sm80_reference/patches/README.md](sm80_reference/patches/README.md) |

---

## 4. The upstream sm_80 patch map

Bugs and fixes that apply to *any* `sm_80` card (A100, A800, A6000, 3090…). Grouped by
symptom. All links are upstream vLLM unless noted.

### 4.1 Wrong or garbled output

| Issue | Symptom | Fix / status |
|---|---|---|
| [#50881](https://github.com/vllm-project/vllm/issues/50881) | FP8 KV cache (`fp8_e5m2`) coherent with `--enforce-eager`, **garbage under CUDA graphs** on A100/A800 | Root-caused + working fix in the issue; until your build has it, keep BF16 KV or run eager |
| [#7714](https://github.com/vllm-project/vllm/issues/7714) | FP8 KV cache + chunked prefill broken on Ampere | Use e5m2 + TRITON_ATTN ([#45829](https://github.com/vllm-project/vllm/pull/45829) adds fp8e4m3↔fp16/bf16 casts via inline asm for pre-sm89) |
| [#35922](https://github.com/vllm-project/vllm/issues/35922) | Marlin MoE kernels **crash on A100** with compressed-tensors Qwen3-30B-A3B | Fixed in later builds; symptom to recognize: crash at first MoE forward |
| [#40124](https://github.com/vllm-project/vllm/issues/40124) | TurboQuant KV (`k8v4`) + hybrid MoE broken on Ampere (SM 80–86); 13 community patches | Code paths assume SM ≥ 89; hybrid geometry unhandled |
| Xid 31 past 2³¹-byte KV offsets | int32 sparse-MLA KV offsets overflow on huge pools | int64 offsets (promisezackr patch 0023, [repo](https://github.com/promisezackr/glm53-flash-170hx-pp8)); A100s with 80 GB can reach this on very long contexts |

**Diagnostic doctrine** (from the [CMP Wiki](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches),
applies to A100 too): make the fault an *M-of-N reproducible statistic*, then bisect —
MTP/spec-decode off first, then CUDA graphs off. Token corruption from software looks
different from hardware garbage; indexers/buffers not crossing PP boundaries and MTP
buffer reuse are the usual suspects.

### 4.2 Performance patches and tuned configs

| Item | What it does | Link |
|---|---|---|
| PR [#17885](https://github.com/vllm-project/vllm/pull/17885) | Uses a **smaller `max_num_batched_tokens` on A100** — fixes an A100-specific throughput regression from the chunked-prefill default | Merged 2025-05 |
| PR [#23340](https://github.com/vllm-project/vllm/pull/23340) | Ships a **tuned fused-MoE config for A100 80 GB** generated for Qwen3-235B-A22B | Merged; pattern: regenerate per model with `benchmarks/kernels` |
| PR [#22428](https://github.com/vllm-project/vllm/pull/22428) | MXFP4 + bias support in Marlin — makes gpt-oss fast on Ampere | Merged 2025-08 |
| PR [#38427](https://github.com/vllm-project/vllm/pull/38427) | Batch-invariant Triton matmul enabled for **all** Ampere GPUs (SM 80/86) | Merged 2026-04 |
| PR [#5975](https://github.com/vllm-project/vllm/pull/5975) | FP8 Marlin: FP8 weight-only for Ampere | Merged 2024-07 |
| [#15809](https://github.com/vllm-project/vllm/issues/15809) | "Why is AWQ slow on A100/H100" — perf thread worth reading before blaming your checkpoint | Closed |
| `VLLM_BUILD_AMPERE_MARLIN=1` | Native-build flag; missing it left a user at ~100 tok/s on TP4 until set ([CMP Wiki](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches)) | Build-time env |

### 4.3 Speculative-decoding correctness patches (matter on A100 too)

These originated on 170HX rigs but the failure modes are architectural, not CMP-specific:

| Bug | Symptom | Fix |
|---|---|---|
| Drafter embedding random under PP | MTP acceptance ~15 % (wtdcode/vllm-backport) — `load_eagle_model` refuses rank-0 embedding share when PP>1 | bayley's patches; same class as promisezackr 0023-era fixes ([CMP Wiki](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches)) |
| Zero drafter acceptance under PP | "Nasty bug in pipeline parallel causing the drafter to have zero acceptance" | Check logged acceptance first; backports exist |
| `topk_indices_buffer` not relayed across PP hops | 14/21 outputs corrupted on DSA models | bayley/vllm-170hx-glm5; "main patch" per that repo |
| Prefix caching broken with hybrid (Mamba/GDN) + MTP | Every agent turn re-prefills | [PR #48375](https://github.com/vllm-project/vllm/pull/48375), issue #54360 |
| "ductductduct" token loops (PP+MTP+prefix cache, ≥3 concurrent) | 14–27 % of requests degenerate to constant token | zebgop-ops patch 0010 (per-request block-table indexing) |
| xgrammar rejects draft tokens | HTTP 500 on `json_schema`/forced tool calls with MTP on | Upstream [PR #54442](https://github.com/vllm-project/vllm/pull/54442) (grammar bitmask for draft tokens) and [#63219](https://github.com/vllm-project/vllm/pull/63219) (per-request drafts under PP). **Until your build has these, serve schema-constrained traffic from a no-speculation config** |
| FA2 verify can't split KV for K+1-token drafts | Spec-decode verify crawls at long context (every draft step runs on a handful of SMs) | Split-KV verify route in [avesed fork](https://github.com/avesed/vllm-ampere-optimized) (61→95 tok/s @16 k); upstream fixing in-kernel: [flash-attention#176](https://github.com/vllm-project/flash-attention/pull/176), [vllm#51320](https://github.com/vllm-project/vllm/pull/51320) |

The general spec-decode tuning knowledge (acceptance rates, temperature-0 requirement,
speedup formula, context-dependent acceptance collapse) is in
[sm80_reference/13-speculative-decoding.md](sm80_reference/13-speculative-decoding.md) and
[math_speculative_decoding.md](sm80_reference/math_speculative_decoding.md).

---

## 5. Recipe: 1× A100 80 GB

### 5.1 What fits (weight bytes only; add ~15–25 % for KV + activations + CUDA context)

| Model class | BF16 | INT8 (W8A16) | INT4 (W4A16) | Fits on 1× 80 GB? |
|---|---|---|---|---|
| 7–9 B | 14–18 GB | 7–9 GB | 4–5 GB | ✅ trivially, huge context |
| 27–32 B | 54–64 GB | 27–32 GB | 14–17 GB | ✅ BF16 tight, INT4 comfortable |
| 30–35 B MoE (3 B active) | 60–70 GB | 30–35 GB | 15–18 GB | ✅ |
| 70–72 B | 140 GB ❌ | 70 GB ⚠️ | **~37–40 GB ✅** | INT4 yes (33–37 GB measured: [Inferless on A100](https://docs.inferless.com/how-to-guides/deploy-codellama-70b-using-inferless)); INT8 leaves ~nothing for KV |
| 120 B MXFP4 (gpt-oss-120b) | — | — | **63 GB ✅** | Yes — [vLLM recipe](https://recipes.vllm.ai/openai/gpt-oss-120b); Marlin MXFP4 required for speed ([GiesDSRS](https://github.com/GiesDSRS/batch-invariant-vllm-a100)) |
| 235 B MoE (22 B active) | 470 GB ❌ | 235 GB ❌ | ~118–130 GB ❌ | No → 2–4 cards ([§7](#7-recipe-4×-a100-80-gb)) |

The bytes-per-parameter arithmetic and why INT4 ≈ 4.25 bpw with group-128 scales:
[math_quantization_affine.md](sm80_reference/math_quantization_affine.md).

### 5.2 The measured tuning ladder (Qwen3.8-27B, A100 80 GB PCIe, vLLM 0.31.0)

From the [SOTAAZ serve-ladder study](https://sotaaz.com/post/serve-ladder-qwen27b-en) —
96 prompts, temp 0, fresh server per run, run-to-run variance ±0.75 %:

| Rung | 1 user tok/s | 32 users tok/s | Change vs previous |
|---|---|---|---|
| R1: BF16, vLLM defaults | 28.4 | 587 | — |
| R2: INT4 checkpoint, defaults | 71.9 | 1,086 | **2.5× / 1.8× from one model-name change** |
| R3-1: INT4 + single-user recipe (DFlash2 draft, k=7) | **211.0** | 877 | 2.9× over R2 for one user |
| R3-32: INT4 + many-user recipe (MTP k=1, TRITON_ATTN, `VLLM_MARLIN_INPUT_DTYPE=int8`, no prefix cache) | 102.2 | **~1,568** | 1.44× over R2 for 32 users |

Shared flags for the R3 recipes:

```bash
--max-model-len 8192 --kv-cache-dtype bfloat16 --gpu-memory-utilization 0.90 \
--language-model-only --mamba-ssm-cache-dtype bfloat16
```

Key takeaways that generalize to any A100 80 GB box:

- **The INT4 swap is step one, always.** Everything else is tuning.
- **One user vs many users want opposite recipes.** Speculation helps latency at batch 1
  and *hurts* throughput at batch 32 (877 < 1,086) because a wasted draft still burns a
  verify pass. Choose per workload ([spec-decode math](sm80_reference/math_speculative_decoding.md)).
- Acceptance rates: 2.53 draft tokens accepted/step (DFlash2 k=7) vs 0.81 (MTP k=1);
  at temperature 0.7 acceptance fell ~15 % (2.53→2.14). **Send `temperature: 0`** when
  using spec decode — the CMP community independently found acceptance "collapses"
  otherwise ([CMP Wiki](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches)).
- Accuracy was indistinguishable across all four rungs on GSM8K/MMLU-Pro/KMMLU
  (overlapping 95 % intervals).

### 5.3 Generic single-card command templates

**70 B INT4 (AWQ), chat/agent serving:**

```bash
vllm serve casperhansen/llama-3.3-70b-instruct-awq \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.92 \
  --max-model-len 16384 \
  --max-num-seqs 8
```

Measured references: ~35–40 tok/s single-stream at Q4
([Clore.ai guide](https://docs.clore.ai/guides/language-models/llama33)); 33.2 tok/s,
30 ms/token, 37 GB VRAM on A100 80 GB
([Inferless CodeLlama-70B report](https://docs.inferless.com/how-to-guides/deploy-codellama-70b-using-inferless)).

**gpt-oss-120b (MXFP4), single card:**

```bash
vllm serve openai/gpt-oss-120b \
  --tensor-parallel-size 1 \
  --tool-call-parser openai --reasoning-parser openai_gptoss --enable-auto-tool-choice
```

([official recipe](https://recipes.vllm.ai/openai/gpt-oss-120b); MXFP4 MoE = 63 GB;
the Marlin MXFP4 kernel is mandatory for usable speed on sm_80 — the fallback emulation
path is 5.2× slower.)

**Ampere-optimized image (best spec-decode + W4A8 on Ampere):**

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  ghcr.io/avesed/vllm-ampere-optimized:latest \
  --model Avesed/Qwen3.6-27B-INT4-W4A16 --tensor-parallel-size 1 --max-model-len 32768 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

([README](https://github.com/avesed/vllm-ampere-optimized). MTP K=2 is their default
recommendation; DFlash/DSpark heads load as published; check DSpark acceptance on your
traffic.)

### 5.4 Single-card flag checklist

| Flag / env | Guidance | Source |
|---|---|---|
| `--gpu-memory-utilization` | 0.90–0.92 (0.95 if nothing else lives on the card) | [vLLM engine args](https://docs.vllm.ai/en/stable/configuration/engine_args/), SOTAAZ |
| `--max-num-batched-tokens` | Smaller than upstream default on A100 — there is a merged A100-specific regression fix; 8192–16384 is the commonly cited band | [PR #17885](https://github.com/vllm-project/vllm/pull/17885), [EaseCloud guide](https://blog.easecloud.io/ai-cloud/increase-throughput-with-vllm-serving/) |
| `--kv-cache-dtype` | `bfloat16` unless you verified quantized KV on your build | [§4.1](#41-wrong-or-garbled-output) |
| `VLLM_MARLIN_INPUT_DTYPE=int8` | Feeds int8 activations to INT4 Marlin GEMMs; part of the many-user recipe; note newer builds moved W4A8 to Humming flags | SOTAAZ; [avesed README](https://github.com/avesed/vllm-ampere-optimized) |
| `--enforce-eager` | Correctness escape hatch (kills CUDA graphs); costs a lot of speed — the DSV4 recipe warns eager runs at 8–10 tok/s | [CMP Wiki](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches) |
| `--quantization humming` + `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8","group_size":0}'` | W4A8 on any W4A16 compressed-tensors checkpoint; biggest prefill gains on GeForce-class cards (fp16-acc at half rate), modest on A100 | [avesed README](https://github.com/avesed/vllm-ampere-optimized) |
| Block size 16 (default), 32 for long context | PagedAttention tuning | [EaseCloud](https://blog.easecloud.io/ai-cloud/increase-throughput-with-vllm-serving/) |

---

## 6. Recipe: 2× A100 80 GB

Two cards force a strategy choice that depends entirely on **interconnect** and
**concurrency**. The three options:

```mermaid
flowchart TD
    A[Model fits on 1× 80 GB?] -- no --> SPLIT[Must split: TP2 over NVLink,<br/>TP2 over PCIe, or PP2]
    A -- yes --> Q{Who is using it?}
    Q -- "many users<br/>(team, API)" --> DP["D1: two independent<br/>vLLM replicas + round-robin"]
    Q -- "one heavy user<br/>(agent, IDE)" --> TP["D2: one server, --tensor-parallel-size 2"]
    Q -- both --> D3["D3: replica per card,<br/>different recipes per workload"]
    style DP fill:#e8f5e9
    style TP fill:#e3f2fd
    style D3 fill:#fff3e0
```

### 6.1 The measured answer (Qwen3.8-27B INT4, 2× A100 80 GB **PCIe, no NVLink**)

From the [SOTAAZ two-card study](https://sotaaz.com/post/serve-ladder-qwen27b-en):

| Users | D1: copy (2 replicas) | D2: split (TP2) | Winner |
|---|---|---|---|
| 1 | 102.9 tok/s | **138.4 tok/s** | Split, 1.35× |
| 32 | **1,981–2,002 tok/s** (TTFT p95 0.50–0.54 s) | 1,900–1,901 (p95 0.63 s) | Copy |
| 64 | **2,702–2,717 tok/s** (p95 0.87–0.88 s) | 2,297–2,320 (p95 1.19 s) | Copy |

And the surprise, quoted from the post:

> *With one user, splitting won: 138.4 against 102.9 tokens per second… one decoding step
> dropped from 17.8 ms to 13.2 ms, and the exchange between the cards took about 10% of
> that step.*

The profiler breakdown of one decode step, 1 card vs TP2 over PCIe (same study):

| Component | 1 card | TP2 split |
|---|---|---|
| Weight-reading matmuls | 14.1 ms | 8.4 ms (half the weights per card) |
| PCIe cross-card exchange | — | 1.4 ms (~133 short all-reduces, ~8 µs each) |
| Small kernels | 3.2 ms | 3.0 ms |
| Attention | 0.4 ms | 0.4 ms |
| **Total** | **17.7 ms** | **13.2 ms** |

So even on PCIe **without P2P**, TP2 helps a single stream, because at batch 1 the
all-reduce payload is a couple of tokens' worth of hidden states — latency-bound, not
bandwidth-bound. What TP2 costs: it changes numerics (split runs matched the single-card
server on 0/96 prompts at temp 0; three split runs agreed with each other 79/96 at worst)
and it shrinks per-card KV headroom.

Split + single-user recipe together gave **276.7 tok/s** for one user (vs 211.0 on one
card). Splitting plain INT4 without speculation: 71.9 → 100.5 tok/s.

### 6.2 SXM (NVLink) differences

On SXM4 with the NVLink bridge/HGX fabric:

- **Keep vLLM's custom all-reduce enabled** (default): +7–10 % per decode step over NCCL
  on NVLink ([avesed fork measurement on 2× 3090 NVLink](https://github.com/avesed/vllm-ampere-optimized),
  same mechanism applies).
- **On PCIe without NVLink, add `--disable-custom-all-reduce` or switch to PP2** — the
  fork's explicit guidance; custom all-reduce assumes P2P.
- TP scales "well" on NVLink (600 GB/s) and "milliseconds not microseconds" on PCIe
  ([Akash Talole's multi-GPU writeup](https://akashtalole.github.io/posts/vllm-multi-gpu-tensor-parallelism/));
  an SqueezeBits comparison of TP vs PP on 8×A100 SXM found TP the latency winner for
  interactive sizes ([blog #9](https://blog.squeezebits.com/vllm-vs-tensorrtllm-9-parallelism-strategies-36310)).

### 6.3 What 2× 80 GB unlocks that 1× cannot

| Model | Config on 2× A100 80 GB | Reference |
|---|---|---|
| Llama-3.3-70B **BF16** | TP2, full 131 k context possible | [Clore.ai](https://docs.clore.ai/guides/language-models/llama33) lists "2× A100 80GB" for FP16 70B |
| 235 B MoE INT4 (~118–130 GB) | PP2 or TP2 (tight; prefer 4 cards) | [§7](#7-recipe-4×-a100-80-gb) |
| Any 27–32 B with 4× KV capacity | TP2 or 2 replicas | SOTAAZ |

### 6.4 Two-card commands

**Replicas (many users):**

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve MODEL --port 8000 <R3-32 flags> &
CUDA_VISIBLE_DEVICES=1 vllm serve MODEL --port 8001 <R3-32 flags> &
# front with nginx round-robin, or a cache-aware router
```

**Split (one heavy user):**

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve MODEL \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
# add --disable-custom-all-reduce on PCIe-without-NVLink
```

**D3 (both workloads at once):** card 0 runs the single-user recipe, card 1 the
many-user recipe on another port. On the SOTAAZ machine neither job slowed the other
(211.0 and 1,570 tok/s simultaneously).

---

## 7. Recipe: 4× A100 80 GB

4× 80 GB = 320 GB. The interesting tenants:

| Model | Weights | Layout | Notes |
|---|---|---|---|
| Llama-3.3-70B BF16 (~141 GB) | 2 cards' worth | TP4 (SXM) or PP4/DP2×TP2 | TP4 halves per-card decode time; 4 KV heads ÷ 4 GPUs = 1 head/card — clean fit |
| Qwen3-235B-A22B INT4/AWQ (~118–130 GB) | fits 2 cards | TP4 or PP4 | Upstream ships a [tuned A100 fused-MoE config](https://github.com/vllm-project/vllm/pull/23340) for exactly this model |
| Qwen3-235B-A22B FP8 (~235 GB) | needs all 4 | **TP4**, W8A16 via Marlin (no FP8 TC on sm_80 — Marlin widens to BF16 in-kernel; [PR #5975](https://github.com/vllm-project/vllm/pull/5975)) | The official recipe page verifies H200/MI300X nodes; on A100 expect lower prefill but it loads ([recipes.vllm.ai](https://recipes.vllm.ai/Qwen/Qwen3-235B-A22B-Instruct-2507); [k8s deployment guide uses 4×A100 80GB TP4](https://kubernetes.recipes/recipes/ai/deploy-qwen3-235b-moe-kubernetes/)) |
| gpt-oss-120b MXFP4 (63 GB) | fits 1 card | TP2×2 or TP4 for latency; 4 replicas for throughput | [GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/stable/OpenAI/GPT-OSS.html) |
| 671 B-class MoE (DeepSeek V3/R1 family) | ❌ even INT4 (~350–400 GB) | distills instead | Use R1-Distill-Qwen-32B etc. on 1 card |

### 7.1 TP vs PP vs DP at 4 cards — the evidence

The interconnect decides, more than anything else:

- **SXM/NVLink:** TP is the default for latency. vLLM's own guidance: single-node
  multi-GPU → tensor parallelism; PP is for models that don't fit one *node*
  ([parallelism docs](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)).
  A CROZ tuning study on one node also concluded TP, calling single-node PP far worse
  at default settings (13.09 vs 51.63 tok/s in their test)
  ([CROZ Vol. 1](https://croz.net/run-your-own-ai-at-scale-vol-1-tuning-vllm/)).
- **But PP wins when KV capacity is the constraint.** The Shadeform 8×A100 study
  (Qwen3.8-27B BF16, vLLM 0.34, 32 k prompts, 512 concurrent) measured PP8 at **518 tok/s
  vs 297 for DP8 and 120 for TP8** — because PP stores the weights and the 4 KV heads
  once, while TP8 *duplicates* each KV head across two GPUs (4 heads can't divide by 8)
  and DP8 stores weights 8 times
  ([article](https://shadeform.com/resources/articles/pipeline-parallelism-for-memory-bound-inference-on-8x-a100-80gb)).
  The same mechanism gives PP4/PP2 their edge at 4 cards on long-context workloads.
  **Rule of thumb from that study: TP degree above the model's KV-head count wastes KV
  memory on duplicated heads.** Most open models have ≤ 8 KV heads, so TP4 is the last
  "clean" degree for 4-KV-head models like Qwen3.8-27B.
- **PCIe without NVLink:** the CMP Wiki's TP-vs-PP catalogue (same GA100 silicon, slower
  links than A100 PCIe) found PP 3–5× faster than TP on prefill at Gen2 x4
  (PP4 5,321 vs TP4 801 tok/s at 77 k prompt), while some builds/labs measured TP
  decode 1.6–1.9× faster than PP for one user
  ([Parallelism over the PCIe link](https://cmp.wiki/wiki/Parallelism_over_the_PCIe_link)).
  On A100 PCIe (Gen4, P2P-capable) the gap narrows, but the ordering of lessons holds:
  *TP is a decode-latency play; PP is a prefill/throughput play; replicas are the
  throughput play when the model fits.*

The bubble-cost math for PP (why M+P−1 matters, and why PP does nothing for a single
request) is derived in [math_pipeline_bubble.md](sm80_reference/math_pipeline_bubble.md);
the chapter context is [sm80_reference/07-pipeline-parallelism.md](sm80_reference/07-pipeline-parallelism.md).

### 7.2 Decision flow for 4 cards

```mermaid
flowchart TD
    A[4× A100 80GB] --> B{Weights ≤ 80 GB?}
    B -- yes --> C{Workload}
    C -- "many users" --> D[4 replicas, round-robin]
    C -- "1 user latency" --> E[TP4 if KV heads ≥ 4<br/>else TP2 × PP2]
    C -- "long ctx, high concurrency" --> F[DP2×PP2 or PP4<br/>biggest effective KV pool]
    B -- "80–160 GB" --> G{Interconnect}
    G -- NVLink --> H[TP2 or TP4<br/>custom all-reduce ON]
    G -- PCIe --> I[TP2 for 1 user;<br/>2 replicas or PP2 for many]
    B -- "160–320 GB" --> J{Quant}
    J -- INT4 --> K[TP4 or PP4<br/>tuned fused-MoE config if available]
    J -- FP8 W8A16 --> L[TP4 via FP8 Marlin<br/>--max-model-len ≤ 32k to start]
    style D fill:#e8f5e9
    style E fill:#e3f2fd
    style F fill:#fff3e0
```

### 7.3 Four-card commands

**235 B MoE, TP4 (SXM), the k8s-recipe shape adapted to A100:**

```bash
vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --trust-remote-code \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --swap-space 16
```

([kubernetes.recipes](https://kubernetes.recipes/recipes/ai/deploy-qwen3-235b-moe-kubernetes/),
[recipes.vllm.ai](https://recipes.vllm.ai/Qwen/Qwen3-235B-A22B-Instruct-2507) — both
suggest `max-num-batched-tokens` 8192–32768; on A100 start at the low end per
[PR #17885](https://github.com/vllm-project/vllm/pull/17885).)

**70 B BF16, PP4 (PCIe-friendly, long context):**

```bash
vllm serve meta-llama/Llama-3.3-70B-Instruct \
  --pipeline-parallel-size 4 \
  --max-model-len 65536 --gpu-memory-utilization 0.92
```

PP4 turns one request into a bubble-bound stream
([math](sm80_reference/math_pipeline_bubble.md)) — it exists to *fit* the model and to
keep prefill fast, not to speed up single-token latency. For single-user latency on
4 PCIe cards, TP4 usually beats PP4; for agent fleets with 32 k prompts, PP4/DP2×PP2
wins (Shadeform data, scaled down).

---

## 8. Quantization decision table for A100 80 GB

What to actually use, in order of preference, with the sm_80 caveat for each:

| Format | Kernel on sm_80 | Verdict | References |
|---|---|---|---|
| **W4A16 AWQ / GPTQ (group 128, ~4.25 bpw)** | Marlin (SM ≥ 80 gate) | **Default choice.** Best speed/quality/VRAM trade-off; huge checkpoint ecosystem | [vLLM quantization docs](https://docs.vllm.ai/en/stable/features/quantization/); [quantization chapter](sm80_reference/05-quantization-fundamentals.md); [AWQ paper](https://arxiv.org/abs/2306.00978), [GPTQ](https://arxiv.org/abs/2210.17323) |
| **W8A8 INT8 (compressed-tensors)** | Marlin / Humming | Near-lossless; half the VRAM of BF16; watch [Marlin MoE crash #35922](https://github.com/vllm-project/vllm/issues/35922) on older builds | [vLLM docs](https://docs.vllm.ai/en/stable/features/quantization/) |
| **W4A8 (int8 activations)** | Humming (new) / fork flags | Prefill boost; on GeForce fp16-acc runs half-rate, modest on A100 | [avesed README](https://github.com/avesed/vllm-ampere-optimized), [PR #38066](https://github.com/vllm-project/vllm/pull/38066) |
| **FP8 weights (W8A16)** | FP8 Marlin (widen in-kernel) | Fine for 235 B-class fit; *not faster than INT8* on sm_80 — no FP8 tensor cores | [PR #5975](https://github.com/vllm-project/vllm/pull/5975), [FP8 doc](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8/) |
| **MXFP4 (gpt-oss)** | Marlin MXFP4 | Required format for gpt-oss; emulation path is 5.2× slower | [PR #22428](https://github.com/vllm-project/vllm/pull/22428) |
| **NVFP4** | Not on sm_80 hardware;avesed fork emulates the *KV cache* writer in software (bit-exact) | KV-cache only, 2.3× KV tokens vs bf16 | [avesed README](https://github.com/avesed/vllm-ampere-optimized) |
| **INT8 / FP8 KV cache** | TRITON_ATTN fp8 path for pre-sm89 | 2× KV capacity; **validate on your build** — CUDA-graphs bug [#50881](https://github.com/vllm-project/vllm/issues/50881), chunked-prefill bug [#7714](https://github.com/vllm-project/vllm/issues/7714) | [math_kv_quantization.md](sm80_reference/math_kv_quantization.md), [PR #45829](https://github.com/vllm-project/vllm/pull/45829) |
| BitsAndBytes | Marlin-under-the-hood or slow paths | Fine interactively; not a serving choice | [vLLM docs](https://docs.vllm.ai/en/stable/features/quantization/) |

The forward-looking note: Marlin is "an SM80-era kernel" and upstream is replacing it
with **Humming** across all architectures
([tracking issue #65560](https://github.com/vllm-project/vllm/issues/65560)) — W4A8,
INT8/FP8 activations and MXFP4/NVFP4 all land there. Recipes written today against
`VLLM_MARLIN_INPUT_DTYPE` will need the Humming flags on new builds (the avesed fork
documents the exact migration: `--marlin-input-dtype` and `VLLM_MARLIN_INPUT_DTYPE`
**are removed** — vLLM refuses to start with the variable set).

---

## 9. Parallelism playbook (the interconnect math)

### 9.1 What each layout moves on the wire

Per decode step, per layer:

- **TP:** two all-reduces of the hidden-state vector (≈ `batch × hidden × 2 bytes` each
  direction). At batch 1, hidden 5120, BF16: ~20 KB per all-reduce — **latency-bound**,
  ~8 µs each over PCIe ([SOTAAZ profiler data](https://sotaaz.com/post/serve-ladder-qwen27b-en)).
  At batch 256 it's ~5 MB per all-reduce — **bandwidth-bound**, and a 64 GB/s PCIe link
  starts to hurt.
- **PP:** one hidden-state hand-off per stage boundary per microbatch (~20 KB at batch 1),
  ~28× less data than TP's per-forward total on a 43-layer model
  ([club-170hx arithmetic](https://cmp.wiki/wiki/Parallelism_over_the_PCIe_link)).
- **DP:** zero inter-GPU traffic; pays for a full weight copy per replica.

The compute-communication trade-off is formalized in
*[Characterizing Parallelism Strategies in LLM Inference](https://arxiv.org/html/2610.05305)*
(measured on 8×A100 SXM NVLink, Qwen2.5-14B/32B, TP vs PP across degrees 1–8), and the
vLLM team's own distributed-inference blog post
([2025-02-17](https://vllm.ai/blog/2025-02-17-distributed-inference)) gives the official
decision rules.

### 9.2 The KV-head divisibility rule

From the [Shadeform study](https://shadeform.com/resources/articles/pipeline-parallelism-for-memory-bound-inference-on-8x-a100-80gb):
when `TP degree > KV heads`, vLLM **duplicates KV heads** across GPUs and the KV pool
shrinks proportionally (TP8 on a 4-KV-head model held 56 % of PP8's tokens at equal free
memory). Check `num_key_value_heads` in `config.json` before choosing TP degree:

| KV heads | Clean TP degrees |
|---|---|
| 4 (Qwen3.8-27B, many 27–32 B models) | 1, 2, 4 |
| 8 (Llama-3.x 70B) | 1, 2, 4, 8 |

### 9.3 A100 generation guidance

| Cards | Many users | One user, low latency | Long context, deep queue |
|---|---|---|---|
| 1 | 1 server | 1 server + spec decode | 1 server, INT4 weights, BF16 KV |
| 2 SXM | TP2 | TP2 + custom all-reduce + MTP K=2 | TP2, or PP2 if KV-bound |
| 2 PCIe | 2 replicas | TP2 (still wins: +35 % measured) | 2 replicas if it fits; PP2 if not |
| 4 SXM | DP4 or TP4 | TP4 | DP2×PP2 / PP4 (Shadeform pattern) |
| 4 PCIe | 4 replicas if fits | TP4 (latency-bound all-reduce) | PP4 |

---

## 10. Operational pitfalls checklist (A100/sm_80 specific)

Collected from upstream issues, the [CMP Wiki bug catalogue](https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches),
and fork READMEs. Every item bit someone on sm_80 silicon; most are one-line fixes.

1. **`/dev/shm` too small** → multi-GPU input broadcast corrupted, TP2 output is garbage.
   Docker default is 64 MB. Use `--ipc=host` or `--shm-size=8g`
   ([avesed README](https://github.com/avesed/vllm-ampere-optimized)).
2. **CUDA 12 system `nvcc` breaks FlashInfer JIT** on CUDA-13-built vLLM wheels. Put the
   pip-installed CUDA 13 nvcc first on `PATH`; symlink `libcudart.so` → `libcudart.so.13`
   in the venv ([SOTAAZ setup notes](https://sotaaz.com/post/serve-ladder-qwen27b-en)).
   The cu130 image needs **NVIDIA driver ≥ 580.65**.
3. **`PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"`** — some Ampere recipes crash
   at load with a memory error unless set (CMP Wiki, Morrowmake GLM recipe; recipes
   disagree, so follow the recipe you're using).
4. **Pin the vLLM build.** Patch scripts and tuned configs are version-locked; newer
   nightlies print "pattern not found" warnings and silently skip patches (CMP Wiki).
5. **Clear compile/kernel caches first** when a previously-working setup breaks — a
   corrupt cache took down a 6-card rig (CMP Wiki).
6. **Host RAM ≥ checkpoint size.** vLLM struggles to load files bigger than system RAM
   (mmap behavior); a 128 GB-RAM 10-card rig OOM'd on model loads while a 768 GB rig was
   fine (CMP Wiki). For 4×A100 boxes: 256 GB+ RAM recommended for 235 B-class checkpoints.
7. **Load-time budget:** ~40–50 s per 60 GB over PCIe Gen2; a 45-minute load means slow
   storage, swap, or non-persistent HF/vLLM caches (CMP Wiki).
8. **NUMA pinning** on multi-socket EPYC/Xeon: TP4 users on 4-NUMA-node EPYC saw ~100
   tok/s until they set `VLLM_BUILD_AMPERE_MARLIN=1` and pinned cores/memory
   (CMP Wiki).
9. **One CPU core pinned at 100 % is normal** — vLLM's scheduler hot-spins one core per
   GPU by design; an old CPU only matters if it's Atom-class (CMP Wiki thread).
10. **Benchmark with vLLM's own tools or wall-clock**, not llama-bench or vLLM's logged
    rates (they mislead; see
    [discussion #17472](https://github.com/vllm-project/vllm/discussions/17472) and the
    CMP Wiki measurement doctrine).
11. **Xid 31**: on real A100s with ECC this usually means a genuine OOB access — treat it
    as a software bug in your kernel path (see [§4](#4-the-upstream-sm_80-patch-map)),
    not as "bad VRAM" folklore from non-ECC CMP cards.
12. **Spec decode + structured output**: on builds without
    [PR #54442](https://github.com/vllm-project/vllm/pull/54442)/[#63219](https://github.com/vllm-project/vllm/pull/63219),
    schema-constrained requests 500 under MTP. Route them to a no-speculation config
    (CMP Wiki lab data: 4/24 failed with MTP, 0/24 without).
13. **Temperature**: spec-decoding acceptance collapses at default sampling temperature;
    send `temperature: 0` (or 0.1) for agent traffic (CMP Wiki; consistent with the
    [acceptance math](sm80_reference/math_speculative_decoding.md)).
14. **TP degree vs KV heads** — see [§9.2](#92-the-kv-head-divisibility-rule).

---

## 11. Benchmark reference table

All numbers measured by third parties on sm_80-class hardware; use for order-of-magnitude
planning only.

### 11.1 Single A100 80 GB (PCIe), Qwen3.8-27B, vLLM 0.31.0 — [SOTAAZ](https://sotaaz.com/post/serve-ladder-qwen27b-en)

| Config | 1 user | 32 users | 64 users |
|---|---|---|---|
| BF16 defaults | 28.4 | 587 | — |
| INT4 defaults | 71.9 | 1,086 | — |
| INT4 + single-user spec recipe | **211.0** | 877 | — |
| INT4 + many-user recipe | 102.2 | **1,568** | 1,856 |

### 11.2 Two A100 80 GB PCIe, same model — [SOTAAZ](https://sotaaz.com/post/serve-ladder-qwen27b-en)

| Users | 2 replicas | TP2 split |
|---|---|---|
| 1 | 102.9 | **138.4** (276.7 with single-user recipe) |
| 32 | **~1,990** | ~1,900 |
| 64 | **~2,710** | ~2,310 |

### 11.3 8× A100 SXM NVLink, Qwen3.8-27B BF16, vLLM 0.34, 32 k prompts — [Shadeform](https://shadeform.com/resources/articles/pipeline-parallelism-for-memory-bound-inference-on-8x-a100-80gb)

| Layout | 32 conc. | 128 conc. | 512 conc. |
|---|---|---|---|
| DP8 | 218 | **341** | 297 |
| PP8 | 239 | 314 | **518** |
| TP8 | 124 | 165 | 120 |
| DP4×TP2 (2 k prompts) | 943 | **2,507** | **3,551** |

(Scale-down rule for 4 cards: keep the *shape* of the winner, halve the degrees.)

### 11.4 2× RTX 3090 (sm_86, same kernels, NVLink), Qwen3.6-27B W4A16 TP2 — [avesed fork](https://github.com/avesed/vllm-ampere-optimized)

| Config | decode ~200 ctx | decode ~16 k ctx | prefill 8k |
|---|---|---|---|
| stock vLLM 0.34, MTP K=2 | 120.2 | 61.3 | 2,131 |
| fork v0.5.0, MTP K=2 | 124.0 | **95.4** | 2,127 |
| + NVFP4 draft lm_head + custom AR + W4A8 | 149.3 | 118.1 | **3,612** |

(The split-KV verify fix is the 61→95 row; A100 wasn't re-measured by the fork author,
but the FA2 varlen-kernel limitation is architectural, so it applies.)

### 11.5 70 B class on 1× A100 80 GB

| Source | Config | Result |
|---|---|---|
| [Clore.ai guide](https://docs.clore.ai/guides/language-models/llama33) | Llama-3.3-70B Q4 | 35–40 tok/s single stream |
| [Inferless](https://docs.inferless.com/how-to-guides/deploy-codellama-70b-using-inferless) | CodeLlama-70B INT4 | 33.2 tok/s, 30.1 ms/token, 37.05 GB |
| [misar.blog 2026 comparison](https://www.misar.blog/%40synor/articles/tensorrt-llm-vs-vllm-throughput-benchmarks) | Llama-3.3-70B AWQ batched | 85 tok/s @ bs1 → 670 @ bs32 (vLLM), TRT-LLM +8–19 % |

---

## 12. Sources

**Hardware & architecture**
- NVIDIA A100 datasheet — https://www.nvidia.com/en-us/data-center/a100/
- GA100 whitepaper — https://images.nvidia.com/aem-dam/en-sz/Solutions/data-center/nvidia-ampere-ga-100-gpu-architecture-whitepaper-v2.1.pdf
- FlashAttention Ampere support — https://deepwiki.com/Dao-AILab/flash-attention/6-ampere-(sm80)-and-legacy-architectures · FA3-is-Hopper-only: https://github.com/Dao-AILab/flash-attention/issues/2139

**vLLM official**
- Parallelism & scaling guidance — https://docs.vllm.ai/en/stable/serving/parallelism_scaling/
- Distributed inference blog — https://vllm.ai/blog/2025-02-17-distributed-inference
- Quantization support matrix — https://docs.vllm.ai/en/stable/features/quantization/
- Engine args — https://docs.vllm.ai/en/stable/configuration/engine_args/
- FP8 Marlin for Ampere — https://github.com/vllm-project/vllm/pull/5975
- FP8-E5M2 KV cache — https://github.com/vllm-project/vllm/pull/2279
- TRITON_ATTN fp8 KV for pre-sm89 — https://github.com/vllm-project/vllm/pull/45829
- A100 max_num_batched_tokens fix — https://github.com/vllm-project/vllm/pull/17885
- A100 tuned MoE config (Qwen3-235B) — https://github.com/vllm-project/vllm/pull/23340
- Marlin MXFP4 — https://github.com/vllm-project/vllm/pull/22428
- Batch-invariant Triton matmul on Ampere — https://github.com/vllm-project/vllm/pull/38427
- Marlin → Humming tracking — https://github.com/vllm-project/vllm/issues/65560
- gpt-oss recipes — https://recipes.vllm.ai/openai/gpt-oss-120b · https://docs.vllm.ai/projects/recipes/en/stable/OpenAI/GPT-OSS.html · launch blog: https://vllm-project.github.io/2025/08/05/gpt-oss.html
- Qwen3-235B recipe — https://recipes.vllm.ai/Qwen/Qwen3-235B-A22B-Instruct-2507 · https://kubernetes.recipes/recipes/ai/deploy-qwen3-235b-moe-kubernetes/

**sm_80 bug reports & fixes**
- FP8 KV + CUDA graphs garbage on A100/A800 — https://github.com/vllm-project/vllm/issues/50881
- FP8 KV + chunked prefill on Ampere — https://github.com/vllm-project/vllm/issues/7714
- Marlin MoE crash on A100 (Qwen3-30B-A3B) — https://github.com/vllm-project/vllm/issues/35922
- TurboQuant + hybrid MoE on Ampere (13 patches) — https://github.com/vllm-project/vllm/issues/40124
- AWQ perf thread A100/H100 — https://github.com/vllm-project/vllm/issues/15809
- MTP + prefix caching (hybrid models) — https://github.com/vllm-project/vllm/pull/48375, issue #54360
- Grammar bitmask for draft tokens — https://github.com/vllm-project/vllm/pull/54442, https://github.com/vllm-project/vllm/pull/63219
- Split-KV verify gap — https://github.com/vllm-project/flash-attention/pull/176, https://github.com/vllm-project/vllm/pull/51320
- Sparse-MLA Triton backend for SM8x — https://github.com/vllm-project/vllm/pull/38476
- Logged-rate measurement discussion — https://github.com/vllm-project/vllm/discussions/17472

**Forks & community stacks**
- avesed/vllm-ampere-optimized — https://github.com/avesed/vllm-ampere-optimized
- GiesDSRS/batch-invariant-vllm-a100 — https://github.com/GiesDSRS/batch-invariant-vllm-a100
- CMP Wiki (sm_80 knowledge base): bugs & patches — https://cmp.wiki/wiki/VLLM_on_sm_80:_known_bugs_and_patches · parallelism over PCIe — https://cmp.wiki/wiki/Parallelism_over_the_PCIe_link · quantization on GA100 — https://cmp.wiki/wiki/Quantization_on_the_170HX
- Patch sets referenced there: allover326/deepseek-v4-cmp170hx, bayley/vllm-170hx-glm5, promisezackr/glm53-flash-170hx-pp8, zebgop-ops/qwen38-flashnext-pp, wtdcode/vllm-backport

**Benchmarks & studies**
- SOTAAZ serve-ladder (2× A100 PCIe, Qwen3.8-27B) — https://sotaaz.com/post/serve-ladder-qwen27b-en
- Shadeform PP study (8× A100 SXM) — https://shadeform.com/resources/articles/pipeline-parallelism-for-memory-bound-inference-on-8x-a100-80gb
- SqueezeBits TP vs PP (8× A100 SXM) — https://blog.squeezebits.com/vllm-vs-tensorrtllm-9-parallelism-strategies-36310
- CROZ vLLM tuning Vol. 1 — https://croz.net/run-your-own-ai-at-scale-vol-1-tuning-vllm/
- Parallelism compute-comm trade-offs — https://arxiv.org/abs/2610.05305
- Clore.ai Llama-3.3 guide — https://docs.clore.ai/guides/language-models/llama33
- Inferless 70B on A100 — https://docs.inferless.com/how-to-guides/deploy-codellama-70b-using-inferless
- Markaicode A100 70B benchmark — https://markaicode.com/benchmarks/vllm-llama-33-a100-80gb-latency-benchmark/
- Akash Talole multi-GPU writeup — https://akashtalole.github.io/posts/vllm-multi-gpu-tensor-parallelism/
- Organokov, "Sizing LLM Serving on vLLM from First Principles" — https://www.organokov.com/blog/vllm-throughput

**Papers behind the quantization methods used in these recipes**
- GPTQ — https://arxiv.org/abs/2210.17323 · AWQ — https://arxiv.org/abs/2306.00978
- Marlin — https://arxiv.org/abs/2408.11743 · KVQuant — https://arxiv.org/abs/2401.18079
- Leviathan et al. (speculative sampling) — https://arxiv.org/abs/2211.17192
- Chen et al. (deepseek-style spec verification) — https://arxiv.org/abs/2401.09674 (Sarathi-Serve) / https://arxiv.org/abs/2404.19737

---

## 13. Where this connects in the repo

| Concept | Doc |
|---|---|
| Why sm_80 decodes at the speed it does | [math_roofline.md](sm80_reference/math_roofline.md) |
| INT4/AWQ/GPTQ mechanics | [math_quantization_affine.md](sm80_reference/math_quantization_affine.md) · [05-quantization-fundamentals.md](sm80_reference/05-quantization-fundamentals.md) |
| Pipeline-parallel bubble cost | [math_pipeline_bubble.md](sm80_reference/math_pipeline_bubble.md) · [07-pipeline-parallelism.md](sm80_reference/07-pipeline-parallelism.md) |
| KV-cache quantization (and its sm_80 sharp edges) | [math_kv_quantization.md](sm80_reference/math_kv_quantization.md) · [11-kv-cache-and-caching.md](sm80_reference/11-kv-cache-and-caching.md) |
| Speculative decoding tuning | [math_speculative_decoding.md](sm80_reference/math_speculative_decoding.md) · [13-speculative-decoding.md](sm80_reference/13-speculative-decoding.md) |
| Split-K GEMM for thin decode shapes | [math_split_k_gemm.md](sm80_reference/math_split_k_gemm.md) · [20-sm80-thin-gemm.md](sm80_reference/20-sm80-thin-gemm.md) |
| This repo's own 20 patches | [patches/README.md](sm80_reference/patches/README.md) |
| Master index | [sm80_reference/README.md](sm80_reference/README.md) |

*Maintenance note: benchmark magnitudes move with vLLM versions. When you upgrade,
re-run `vllm bench serve` (or wall-clock a fixed prompt set — see §10 item 10) before
trusting any number in this file, including your own.*
