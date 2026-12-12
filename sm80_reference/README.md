# sm80_reference — a complete guide to the vllm-ai0 build

This is a **from-scratch reference** for everything in this repository: the vLLM
inference engine, the 20 local patches on top of it, the Qwen3.8-Flash-Next /
Qwen4-Exp model implementation, and every subsystem those patches touch —
with a standing focus on the **sm_80 (NVIDIA Ampere / GA100)** target: the two
**CMP 170HX** cards this build runs on.

It is written to be read like a Wikipedia article: plain-language explanation
first, then the math, then the exact source code, then external references for
go deeper. Every workflow is drawn in [Mermaid](https://mermaid.js.org/).
Every claim links to the file that implements it.

## The one-paragraph summary

This repo pins upstream vLLM at commit
[`70d00f8b31`](https://github.com/vllm-project/vllm/commit/70d00f8b312e253093c9dfde9c6d8d389e97b462)
(around `v0.34.0rc0`), applies [20 patches](../patches/), and serves
**Qwen3.8-Flash-Next-AWQ-INT4** (a ~176 GB GPTQ/AutoRound checkpoint with a
95.37 GiB PLE n-gram-embedding table) on **2× CMP 170HX** GPUs — GA100 silicon,
`sm_80`, 64 GiB each, **no FP8 hardware, no tensor parallel possible** (no
peer-to-peer link). The patches exist because two facts collide: the model is
far bigger than the VRAM, and Ampere refuses to do the fast things Ada/Hopper
do natively. The result is pipeline parallelism across the two cards, Marlin
INT4 GEMM kernels, an NVMe-streamed embedding table with Linux-native
asynchronous I/O, MTP speculative decoding, quantized KV cache on the sparse
attention path, and a batch of serving-layer fixes.

## How to read this

| If you want to know… | Start here |
|---|---|
| What the whole repo *is* and how it rebuilds | [01 · Project overview](01-project-overview.md) |
| How vLLM turns a prompt into tokens (the engine) | [02 · How vLLM runs inference](02-how-vllm-runs-inference.md) |
| What "sm_80" means and why it shapes every patch | [03 · sm_80 / Ampere GA100](03-sm80-ampere-ga100.md) |
| How model weights get from disk into VRAM | [04 · Model loading](04-model-loading.md) |
| What INT4/GPTQ/AWQ quantization actually is (math) | [05 · Quantization fundamentals](05-quantization-fundamentals.md) |
| The Marlin kernel and its repack pipeline | [06 · Marlin & weight repack](06-marlin-and-repack.md) |
| How the model is split across the two GPUs | [07 · Pipeline parallelism](07-pipeline-parallelism.md) |
| The Qwen4-Exp model itself (hybrid attention/MoE/MTP) | [08 · Qwen4-Exp architecture](08-qwen4-exp-model.md) |
| Qwen4-Exp deep reference: knobs, projections, lifecycle | [qwen4=reference.md](qwen4=reference.md) |
| Adding recurrent-depth looping to Qwen4-Exp | [qwen4-looping.md](qwen4-looping.md) |
| The 95 GiB PLE table and what it does | [09 · PLE n-gram embeddings](09-ple-ngram-embeddings.md) |
| How the PLE table is streamed from NVMe | [10 · SSD offload & Linux AIO](10-ssd-offload.md) |
| KV cache, paged attention, prefix caching, KV quant | [11 · KV cache & caching](11-kv-cache-and-caching.md) |
| The QSA sparse-attention path | [12 · Attention & QSA](12-attention-and-qsa.md) |
| MTP / EAGLE / DFlash / n-gram speculative decoding | [13 · Speculative decoding](13-speculative-decoding.md) |
| Scheduling, continuous batching, prefill/decode mix | [14 · Scheduling](14-scheduling.md) |
| The OpenAI-compatible HTTP API and auth | [15 · OpenAI serving API](15-openai-serving.md) |
| How tool calls work end to end | [16 · Tool calls](16-tool-calls.md) |
| Grammar-constrained / structured output | [17 · Structured output](17-structured-output.md) |
| torch.compile, CUDA graphs, graph breaks | [18 · Compilation & CUDA graphs](18-compilation-and-cudagraphs.md) |
| Engine processes, IPC, and clean shutdown | [19 · Engine processes & shutdown](19-engine-processes.md) |
| The custom Triton BF16 GEMM for thin decode batches | [20 · sm_80 thin GEMM](20-sm80-thin-gemm.md) |
| Refusal-direction abliteration | [21 · Abliteration](21-abliteration.md) |
| The Asgard chat template | [22 · Chat templates](22-chat-templates.md) |
| Benchmarks and how performance was measured | [23 · Benchmarks](23-benchmarks.md) |
| Any single patch, in isolation | [patches/](patches/README.md) — one doc per patch |
| Any term, defined | [GLOSSARY.md](GLOSSARY.md) |
| Any equation, derived from scratch | the `math_*.md` files below |

## Patch → doc map

Every one of the 20 patches has its own doc under [`patches/`](patches/README.md);
the thematic chapters below explain the *system* the patch lives in.

| Patch | Subject | Patch doc | Thematic chapter |
|---|---|---|---|
| [0001](../patches/0001-Torch-fallback-for-GPTQ-FP-Marlin-weight-repack.patch) | Torch fallback for Marlin repack | [p0001](patches/0001-torch-fallback-marlin-repack.md) | [06 Marlin](06-marlin-and-repack.md) |
| [0002](../patches/0002-VLLM_MARLIN_REPACK_STAGED-free-host-RAM-between-modu.patch) | Free host RAM between modules | [p0002](patches/0002-marlin-repack-staged.md) | [04 Loading](04-model-loading.md) |
| [0003](../patches/0003-Skip-weights-of-other-pipeline-stages-before-reading.patch) | Skip weights of other PP stages | [p0003](patches/0003-skip-other-pp-stage-weights.md) | [07 PP](07-pipeline-parallelism.md) |
| [0004](../patches/0004-Allow-PP-1-with-PLE-when-placement-is-valid.patch) | PP>1 with PLE | [p0004](patches/0004-allow-pp-with-ple.md) | [09 PLE](09-ple-ngram-embeddings.md) |
| [0005](../patches/0005-PLE-SSD-offload.patch) | PLE SSD offload (AIO) | [p0005](patches/0005-ple-ssd-offload.md) | [10 SSD offload](10-ssd-offload.md) |
| [0006](../patches/0006-AutoRound-GPTQ-MoE-routing-fixes.patch) | AutoRound/GPTQ MoE routing | [p0006](patches/0006-autoround-gptq-moe-routing.md) | [05 Quantization](05-quantization-fundamentals.md) |
| [0007](../patches/0007-INT8-FP8-per-token-head-KV-cache-on-the-QSA-path.patch) | INT8/FP8 per-token-head KV cache | [p0007](patches/0007-int8-fp8-kv-cache-qsa.md) | [11 KV cache](11-kv-cache-and-caching.md) |
| [0008](../patches/0008-Runtime-refusal-abliteration-QWEN38_ABLITERATION.patch) | Runtime refusal abliteration | [p0008](patches/0008-abliteration.md) | [21 Abliteration](21-abliteration.md) |
| [0009](../patches/0009-Optional-W4A16-MTP-draft-head-VLLM_MTP_DRAFT_HEAD_PA.patch) | W4A16 MTP draft head | [p0009](patches/0009-w4a16-mtp-draft-head.md) | [13 Spec decode](13-speculative-decoding.md) |
| [0010](../patches/0010-Aux-hidden-state-taps-for-DFlash-EAGLE3-drafters.patch) | Aux hidden-state taps | [p0010](patches/0010-aux-hidden-state-taps.md) | [13 Spec decode](13-speculative-decoding.md) |
| [0011](../patches/0011-MTP-n-gram-lookup-front-end-backport-of-60615.patch) | MTP n-gram lookup front-end | [p0011](patches/0011-mtp-ngram-lookup-frontend.md) | [13 Spec decode](13-speculative-decoding.md) |
| [0012](../patches/0012-Spec-decode-padding-Mamba-aligned-splits-mixed-prefi.patch) | Spec padding, splits, prefill cap | [p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md) | [14 Scheduling](14-scheduling.md) |
| [0013](../patches/0013-PP-align-skew-probe-VLLM_PP_SKEW_PROBE.patch) | PP skew probe | [p0013](patches/0013-pp-align-skew-probe.md) | [07 PP](07-pipeline-parallelism.md) |
| [0014](../patches/0014-Thinking-tags-reasoning-field-fallback-x-api-key-aut.patch) | Thinking tags, x-api-key auth | [p0014](patches/0014-thinking-tags-reasoning-fallback.md) | [15 Serving](15-openai-serving.md) |
| [0015](../patches/0015-sm80-Thin-M-BF16-GEMM-for-unquantized-linears-VLLM_T.patch) | Thin-M BF16 GEMM | [p0015](patches/0015-sm80-thin-m-bf16-gemm.md) | [20 Thin GEMM](20-sm80-thin-gemm.md) |
| [0016](../patches/0016-Model-NemotronH-VL-pipeline-parallel-SupportsPP.patch) | NemotronH-VL pipeline parallel | [p0016](patches/0016-nemotronh-vl-pp.md) | [07 PP](07-pipeline-parallelism.md) |
| [0017](../patches/0017-Mistral-Large-3-Small-4-EAGLE-under-pipeline-paralle.patch) | Mistral EAGLE under PP | [p0017](patches/0017-mistral-eagle-under-pp.md) | [13 Spec decode](13-speculative-decoding.md) |
| [0018](../patches/0018-Mistral-parser-silence-Pydantic-serializer-warnings-.patch) | Parser pydantic warnings | [p0018](patches/0018-mistral-parser-pydantic-warnings.md) | [17 Structured output](17-structured-output.md) |
| [0019](../patches/0019-Engine-Ignore-repeated-SIGTERM-SIGINT-during-engine-.patch) | Signal handling in teardown | [p0019](patches/0019-ignore-repeated-signals-teardown.md) | [19 Engine processes](19-engine-processes.md) |
| [0020](../patches/0020-sm80-FP8-MoE-Marlin-use-compiled-repack-opt-in-torch.patch) | FP8 MoE Marlin compiled repack | [p0020](patches/0020-fp8-moe-marlin-compiled-repack.md) | [06 Marlin](06-marlin-and-repack.md) |

## The math files

For A100 80 GB (and other sm_80) deployment recipes — quantization choices, 1–4 card
parallelism strategies, upstream patch maps and pitfall checklists — see
[**../SM80_MODEL_RECIPEs.md**](../SM80_MODEL_RECIPEs.md) at the repository root.

Every equation in the reference has a companion walkthrough written for
someone with high-school algebra (and a willingness to meet calculus
halfway). They use KaTeX `$…$`/`$$…$$` formatting, explain every symbol in
plain English, and link visual-learning resources (3Blue1Brown, Khan Academy,
Desmos, Seeing Theory) per section:

| File | The math it derives |
|---|---|
| [math_attention_and_generation.md](math_attention_and_generation.md) | attention/softmax/GEMM shapes, prefill vs decode, the $O(t^2)$ argument, KV-cache bytes |
| [math_roofline.md](math_roofline.md) | arithmetic intensity, the 231 FLOP/byte crossover, why decode intensity ≈ M |
| [math_quantization_affine.md](math_quantization_affine.md) | scales/zero-points, rounding-error bound, groups & bpw arithmetic, AWQ scaling |
| [math_gptq_hessian.md](math_gptq_hessian.md) | derivatives from zero, $H = 2X^\top X$, the OBQ compensation term, GPTQ's objective |
| [math_pipeline_bubble.md](math_pipeline_bubble.md) | the $(P{-}1)/(M{+}P{-}1)$ bubble fraction, counted on a grid |
| [math_gated_delta_net.md](math_gated_delta_net.md) | outer products, the erase/decay/write state update, a worked 2×2 example |
| [math_ple_ngram_embedding.md](math_ple_ngram_embedding.md) | n-gram keys, lookup-as-one-hot-multiplication, the injection formula |
| [math_kv_quantization.md](math_kv_quantization.md) | per-token-head scales, overhead arithmetic, exact scale-after-dot algebra |
| [math_sparse_attention.md](math_sparse_attention.md) | subset softmax normalization, two-level budget, savings arithmetic |
| [math_speculative_decoding.md](math_speculative_decoding.md) | rejection sampling, the distribution-preservation proof, speedup series |
| [math_split_k_gemm.md](math_split_k_gemm.md) | the associative-sum split, SM-counting for $S$, FP non-associativity |
| [math_abliteration_projection.md](math_abliteration_projection.md) | projection derivation, orthogonality check, weight-edit equivalence |

## Conventions used in these docs

- **Source links are relative.** e.g. `[scheduler.py](../src/vllm/v1/core/sched/scheduler.py)`
  assumes you are reading this folder from a checkout where the build has been
  [rebuilt](../README.md#rebuild) (the `src/` tree is regenerated from
  `BASE` + `patches/`, not committed). If `src/` is absent, replace `../src/`
  with the [upstream vLLM on GitHub](https://github.com/vllm-project/vllm) at
  the `BASE` commit and look for the patched files there (the patch diffs in
  [`../patches/`](../patches/) show exactly what changed).
- **Patch files** are linked as `../patches/NNNN-*.patch`; the applied result
  lives in `src/`.
- **Mermaid diagrams** render natively on GitHub. If your viewer shows a code
  block instead of a diagram, paste it into the [Mermaid live editor](https://mermaid.live/).
- **Web references** are given for anything whose full theory (GEMM tiling,
  GPTQ's Hessian, CUDA memory hierarchy, Linux AIO semantics…) deserves more
  than a paragraph.

## Environment snapshot (what this describes)

| Thing | Value |
|---|---|
| Upstream base | vLLM `70d00f8b312e` ≈ `v0.34.0rc0` ([BASE](../BASE)) |
| Patches | 20, in order, [../patches/](../patches/) |
| GPUs | 2× CMP 170HX (GA100, `sm_80`, 64 GiB HBM2e, PCIe Gen4 x4, **no P2P**) |
| Model | Qwen3.8-Flash-Next-AWQ-INT4 (Qwen4-Exp, hybrid GDN + QSA attention, MoE, MTP head, 95.37 GiB PLE table) |
| Parallelism | pipeline parallel ×2 (`VLLM_PP_LAYER_PARTITION`), no TP |
| Context | 262,144 tokens |
| PLE table | NVMe-resident, streamed via Linux AIO ([p0005](patches/0005-ple-ssd-offload.md)) |
| Serving | OpenAI-compatible API, Asgard chat template ([22](22-chat-templates.md)) |
