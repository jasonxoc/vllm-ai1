# Qwen4-Exp × vLLM — the complete in-tree reference

[← index](README.md)

This is the deep reference for **how the Qwen4-Exp model works inside this vLLM build** —
the architecture as implemented, the request lifecycle on this hardware, every sm_80
optimization applied to it, and **every variable you can turn**, with projections for
what changing each one does to generation speed, memory, and quality.

- Model chapter (conceptual overview): [08-qwen4-exp-model.md](08-qwen4-exp-model.md)
- Looping / recurrent-depth extension research: [qwen4-looping.md](qwen4-looping.md)
- Checkpoint facts: [`recipe/MODEL.md`](../recipe/MODEL.md) · production profile:
  [`recipe/serve/awq-pp2.env`](../recipe/serve/awq-pp2.env) · measured numbers:
  [`recipe/BENCHMARKS.md`](../recipe/BENCHMARKS.md)

---

## 1. The checkpoint and its lineage

| | |
|---|---|
| checkpoint | `cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4` (~176 GB, 38 safetensors shards) |
| lineage | `Qwen/Qwen3.8-Flash-Next` → abliterated `orcarouter/...-Uncensored` → AutoRound → AWQ-INT4 |
| backbone | AWQ INT4 (compressed-tensors), experts included |
| PLE table | **BF16, 95.37 GiB**, own shard files — streamed from NVMe, never resident in VRAM ([ch09](09-ple-ngram-embeddings.md), [ch10](10-ssd-offload.md)) |
| in-tree name | `qwen4_exp` — [`src/vllm/models/qwen4_exp/nvidia/`](../src/vllm/models/qwen4_exp/nvidia/) |
| architectures | `Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration`, `Qwen4ExpMTP` ([registry](../src/vllm/model_executor/models/registry.py)) |

The backbone is **not** a plain transformer. It is a hybrid whose layers are one of two
attention types (`config.layer_types`), plus per-layer extras:

```mermaid
flowchart TD
    tok["token ids"] --> emb["token embedding"]
    emb --> ple["PLE n-gram injection<br/>(layers in config.ple_layer_ids)"]
    ple --> loop["decoder layers — split across 2 PP ranks"]
    subgraph dl["one Qwen4ExpDecoderLayer (model.py)"]
        direction TB
        hc["hyperconnection mix (GatedResidual)"] --> which{"layer_type?"}
        which -- linear_attention --> gdn["QwenGatedDeltaNetAttention<br/>recurrent state S, O(1)/token"]
        which -- indexed_attention --> qsa{"indexer_n_heads set?"}
        qsa -- yes --> qsaa["Qwen4ExpQSAAttention<br/>sparse top-k over KV cache"]
        qsa -- no --> dense["Qwen3NextAttention (dense fallback)"]
        hc2["hyperconnection mix"] --> moe["MoE block<br/>Qwen4ExpSparseMoeBlock or MegaMoeBlock"]
    end
    loop --> norm["final norm"] --> head["LM head BF16 (or W4A16 draft head)"]
    head --> sample["sampler"]
    head -.-> mtp["MTP drafter (mtp.py)"]
```

Code: [`Qwen4ExpDecoderLayer`](../src/vllm/models/qwen4_exp/nvidia/model.py) chooses the
attention type per `config.layer_types[layer_idx]`, attaches a
[`Qwen4ExpPLELayer`](../src/vllm/models/qwen4_exp/nvidia/ple_layer.py) when
`(layer_idx + 1) in config.ple_layer_ids`, and picks the MoE backend from
`vllm_config.kernel_config.moe_backend`.

---

## 2. The request lifecycle in this build

What actually happens, per request, on 2× CMP 170HX with the production profile:

```mermaid
sequenceDiagram
    participant U as client
    participant S as scheduler (rank-independent)
    participant R0 as rank 0 (GPU 0, layers 0–25 + PLE + MTP)
    participant D as rank 1 (GPU 1, layers 26–47)
    participant N as NVMe (PLE table)
    U->>S: chat completion
    S->>R0: schedule batch (chunks ≤ MAX_BATCH_TOKENS)
    R0->>N: PLE lookup: n-gram ids → row reads (io_uring, prefetch)
    N-->>R0: embedding rows (ring buffer)
    R0->>R0: GDN state update / QSA top-k → int8 KV pages
    R0->>D: hidden state hand-off (PCIe, one per microbatch)
    D->>D: remaining layers + MoE (INT4 Marlin GEMMs)
    D-->>R0: logits (last rank computes head) 
    R0->>R0: sample token; MTP drafts k tokens
    Note over S: next step verifies drafts (patch 0012 pads new reqs)
```

Step by step:

1. **Scheduling.** The V1 scheduler admits requests into a batch under
   `MAX_NUM_SEQS` (8) and `MAX_BATCH_TOKENS` (4096) budgets. Patch
   [0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md) adds three behaviours:
   new requests are *padded into* spec-decode batches (`VLLM_SPEC_PAD_NEW_REQS`),
   Mamba/GDN state batches split at `VLLM_MAMBA_SPLIT_USE_MAMBA_BS`, and mixed
   prefill+decode chunks are capped by `VLLM_MIXED_PREFILL_CHUNK`.
2. **PLE lookup (rank 0 only).** For every layer in `ple_layer_ids`, the recent token
   window is hashed into n-gram ids; `PLESSDTable` reads those rows straight from the
   safetensors shards on NVMe via the native io_uring reader
   ([`ple_ssd.py`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd.py),
   [`ple_ssd_io.c`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c)), with a
   small LRU (`ple_ssd_cache_mb`) and a per-step prefetch
   ([`PLEPromptPrefetcher`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd.py)). The rows
   are grouped-normed and injected by
   [`Qwen4ExpPLELayer`](../src/vllm/models/qwen4_exp/nvidia/ple_layer.py). The math and
   the placement rules are in [ch09](09-ple-ngram-embeddings.md).
3. **GDN layers.** Most layers run Gated DeltaNet: a fixed-size matrix state per
   sequence, updated per token — O(1) memory, which is what makes 262 k context fit on
   64 GiB cards at all
   ([derivation](math_gated_delta_net.md), [ch08 §2](08-qwen4-exp-model.md)). The state
   lives in the Mamba-style state pool
   ([`model_state.py`](../src/vllm/models/qwen4_exp/nvidia/model_state.py)).
4. **QSA layers.** The sparse-attention layers run a lightweight indexer that scores
   candidate keys and keeps the top-k per query; the attention then reads only those
   KV entries. Implementation: [`qsa.py`](../src/vllm/models/qwen4_exp/nvidia/qsa.py),
   [`qsa_indexer.py`](../src/vllm/models/qwen4_exp/nvidia/qsa_indexer.py), with a
   HiSparse variant ([`qsa_hisparse.py`](../src/vllm/models/qwen4_exp/nvidia/qsa_hisparse.py)).
   KV pages for these layers are stored **int8 with an FP32 scale per (token, head)** —
   patch [0007](patches/0007-int8-fp8-kv-cache-qsa.md), math in
   [math_kv_quantization.md](math_kv_quantization.md), system view in
   [ch11](11-kv-cache-and-caching.md) / [ch12](12-attention-and-qsa.md).
5. **MoE.** Each layer routes tokens to top-k experts through INT4 Marlin GEMMs; the
   router path had to be fixed for AutoRound-style checkpoints by patch
   [0006](patches/0006-autoround-gptq-moe-routing.md). A MegaMoE fused path exists for
   native backends ([`mega_moe.py`](../src/vllm/models/qwen4_exp/nvidia/mega_moe.py)).
6. **Pipeline hand-off.** Rank 0 holds layers 0–25 (+ PLE + drafter), rank 1 holds
   26–47 — the 26/22 split, not 24/24, because the last stage also carries the MTP
   drafter ([`VLLM_PP_LAYER_PARTITION`](#31-parallelism--placement)). Patch
   [0003](patches/0003-skip-other-pp-stage-weights.md) makes each rank *skip loading*
   the other stage's weights (that is where the 124→96 GiB disk-read saving comes from);
   patch [0004](patches/0004-allow-pp-with-ple.md) validates that PLE lands on rank 0.
7. **Sampling + drafting.** The last rank computes the LM head, samples, and the MTP
   head ([`mtp.py`](../src/vllm/models/qwen4_exp/nvidia/mtp.py)) drafts the next k
   tokens; verification happens in the following step under the patch-0012 padding
   rules. Full spec-decode story: [ch13](13-speculative-decoding.md).

---

## 3. The knob catalogue — every variable, with projections

Conventions: **default** = what the code uses when unset; **↑/↓** = direction of effect;
projections marked *(measured)* come from
[`recipe/BENCHMARKS.md`](../recipe/BENCHMARKS.md) or
[`recipe/serve/awq-pp2.env`](../recipe/serve/awq-pp2.env) comments on this exact
hardware; others are directional predictions from the roofline model
([math_roofline.md](math_roofline.md)) and the scheduler behaviour.

### 3.1 Parallelism & placement

| Variable | Default | What it does |
|---|---|---|
| `PP_SIZE` (profile) / `--pipeline-parallel-size` | 2 | Stage count. PP only, because these cards have no P2P link — TP would push one all-reduce per layer through the host ([ch07](07-pipeline-parallelism.md)). |
| `VLLM_PP_LAYER_PARTITION` | unset → even split | Comma list of per-rank layer counts. `26,22` puts the extra layers on rank 0 because rank 1's stage also hosts the MTP drafter; equalizes start time and **adds ~15 % KV cache** vs `24,24` *(measured, profile comment)*. Patch [0013](patches/0013-pp-align-skew-probe.md) probes stage skew. |
| `VLLM_PP_SKEW_PROBE` | off | Emits per-stage timing probes; diagnostic only, tiny overhead. |
| `CUDA_VISIBLE_DEVICES` | — | Card selection; must list both cards for PP2. |

**Projections.** Changing the split moves *where* the bottleneck sits: start time ≈
slowest stage's weight load, and the stage with fewer KV pages throttles long-context
concurrency. A bad split (e.g. `30,18`) makes rank 0 the long pole for both prefill and
KV; the even `24,24` split wastes ~15 % of aggregate KV capacity. `PP_SIZE=1` cannot
serve this checkpoint on 64 GiB cards at all (backbone + activations > 64 GiB even
before the drafter).

### 3.2 Memory, context & batching

| Variable | Default | What it does |
|---|---|---|
| `GPU_MEMORY` → `--gpu-memory-utilization` | 0.90 | Fraction of VRAM the engine may claim. 0.90 not 0.95: the free-VRAM plateau of a long-running engine drops; starting at 0.95 risks OOM later *(profile comment)*. |
| `MAX_MODEL_LEN` → `--max-model-len` | 262144 | Context ceiling. Determines per-seq KV/state reservation headroom and the QSA indexer's worst-case sizes. |
| `MAX_NUM_SEQS` → `--max-num-seqs` | 8 | Max concurrent sequences. Higher = more decode batch amortizing weight reads, but each GDN seq also pins a recurrent state slot. |
| `MAX_BATCH_TOKENS` → `--max-num-batched-tokens` | 4096 | Token budget per scheduler step (prefill chunks + decodes). |
| `KV_DTYPE` → `--kv-cache-dtype` | `int8_per_token_head` | QSA-path KV storage. int8 widens natively on sm_80: pool grows **744 431 → 1 352 663 tokens** at zero measurable decode cost (125→123 tok/s) *(measured)*. `fp8_e4m3` is a bit-hack here costing ~⅓ of decode; `auto`/bf16 halves the pool back. Patch [0007](patches/0007-int8-fp8-kv-cache-qsa.md). |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | 512 | Memory ceiling for the QSA indexer's logits computation ([`envs.py`](../src/vllm/envs.py)); beyond it the indexer chunks. Lower = less peak VRAM, slightly slower long prefill; higher = faster extreme-context prefill, more OOM headroom consumed. |

**Projections with numbers.** The measured `MAX_BATCH_TOKENS` ladder (4 repeats/point,
[`recipe/BENCHMARKS.md`](../recipe/BENCHMARKS.md)):

| `MAX_BATCH_TOKENS` | prefill @32 k prompt | decode | KV cost |
|---|---|---|---|
| 2048 | 7 522 tok/s | 97 tok/s | baseline |
| **4096 (profile)** | **8 330 tok/s** | **121 tok/s** | +0.7 % |
| 8192 | better on *very* long prompts | worse on medium ones | +6.3 % KV |

So the knob is nearly free at 4096 and starts costing KV above it — the classic
compute-vs-memory trade of chunked prefill ([ch14](14-scheduling.md)).

`GPU_MEMORY` 0.90→0.95: roughly +3.2 GiB per 64 GiB card of KV pool (≈ +5 % KV tokens
with int8 KV), in exchange for the documented late-running OOM risk.
`KV_DTYPE=int8→auto`: pool halves (1.35 M → 744 k tokens) — only do it to A/B the
quantization's quality effect.

### 3.3 Kernels & GEMMs (the sm_80 section)

| Variable | Default | What it does |
|---|---|---|
| `VLLM_THIN_GEMM` | off | Routes unquantized thin-M BF16 GEMMs (decode shapes, M=1..few) to the in-tree split-K kernel ([`sm80/thin_gemm/`](../src/vllm/sm80/thin_gemm/), patch [0015](patches/0015-sm80-thin-m-bf16-gemm.md)). Output tiling leaves SMs idle at M=1; split-K recovers parallelism ([ch20](20-sm80-thin-gemm.md), [math](math_split_k_gemm.md)). ↑ prefill/decode of unquantized linears; costs a tiny extra reduction pass. Changes FP accumulation order (see contract in ch20). |
| `VLLM_SM80_TUNING_FILE` | unset | JSON of hand-tuned split-K configs (S values per shape). Present = faster thin GEMMs on *your* card; stale file after a shape change = possible slowdown or fallback. |
| `VLLM_MARLIN_REPACK_STAGED` | off | Stages Marlin weight repacks through host RAM in bounded chunks during load (patch [0002](patches/0002-marlin-repack-staged.md)). ↓ peak host RAM (the fix for 30 GiB-RAM hosts), start time roughly unchanged. |
| `VLLM_FP4_MARLIN_TORCH_REPACK` / `VLLM_FP8_MOE_MARLIN_TORCH_REPACK` | off | CPU torch fallback for FP4/FP8-Marlin repack when the GPU path faults (patches [0001](patches/0001-torch-fallback-marlin-repack.md), [0020](patches/0020-fp8-moe-marlin-compiled-repack.md)). Off = normal; on = slower start, survives Xid-31-prone repack kernels. |
| `SYV_DEBUG_REPACK` | off | Verbose repack logging; diagnostics only. |
| `VLLM_MOE_SKIP_PADDING` | **on** (1) | With MoE sequence-parallel, marks padding rows so expert GEMMs skip them ([`model.py`](../src/vllm/models/qwen4_exp/nvidia/model.py)). Off = wasted compute on pad rows at small batches. |
| `VLLM_DISABLE_SHARED_EXPERTS_STREAM` | off | Runs the shared expert on the main stream instead of an aux CUDA stream ([`model.py`](../src/vllm/models/qwen4_exp/nvidia/model.py)). |
| `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` | 256 | Below this many tokens/step the shared expert uses the aux-stream overlap; above it, main stream. Raising it extends overlap to bigger batches (matters at `MAX_NUM_SEQS`>8 with long prompts). |
| `VLLM_HUMMING_INPUT_QUANT_CONFIG` / `VLLM_HUMMING_ONLINE_QUANT_CONFIG` / `VLLM_HUMMING_USE_F16_ACCUM` | off | Upstream Humming-kernel knobs (W4A8 int8 activations; fp16 accumulation doubles peak MMA throughput on GA10x at a precision cost). Newer-build replacements for the removed `VLLM_MARLIN_INPUT_DTYPE`; see [SM80_MODEL_RECIPEs.md](../SM80_MODEL_RECIPEs.md) §8. |

**Projection guidance.** On this build the quantized MoE/dense GEMMs are already Marlin
INT4 — near the memory-bandwidth floor — so kernel knobs mostly move the *unquantized*
tails (router, norms, drafter, embeddings). `VLLM_THIN_GEMM=1` is the one with a real
decode-speed story; expect single-digit percent at best because decode is dominated by
weight reads, not by those GEMMs ([roofline](math_roofline.md): decode intensity ≈ M,
far below the 231 FLOP/byte crossover).

### 3.4 Speculative decoding

| Variable | Default | What it does |
|---|---|---|
| `MTP` → `--speculative-config` | 2 | Draft tokens per step from the built-in MTP head. k=2 is the shipped point; k↑ raises acceptance length but also verify cost and KV/scratch. Acceptance-vs-cost curve and the exactness proof: [math_speculative_decoding.md](math_speculative_decoding.md), [ch13](13-speculative-decoding.md). |
| `VLLM_MTP_DRAFT_HEAD_PATH` | unset | Loads an external (e.g. W4A16-quantized) draft head instead of the checkpoint's (patch [0009](patches/0009-w4a16-mtp-draft-head.md)). ↓ drafter VRAM and draft-step cost; quality of drafts depends on the head. |
| `VLLM_SPEC_PAD_NEW_REQS` | on | Pads newly-admitted requests into spec-decode batches so a stream of new conversations doesn't stall the drafter (patch [0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md)). Off = agent workloads see decode dips at every admission. |
| `VLLM_MAMBA_SPLIT_USE_MAMBA_BS` | tuned | Batch-size threshold at which GDN state handling splits (patch 0012). |
| `VLLM_MIXED_PREFILL_CHUNK` | tuned | Cap on mixing prefill chunks into decode steps (patch 0012); interacts with `MAX_BATCH_TOKENS`. |
| `VLLM_D3_TAP` | `completed` | Asgard D3: which aux hidden-state layers the DFlash/EAGLE-style drafter taps (`completed` or `pending`; patch [0010](patches/0010-aux-hidden-state-taps.md)). Wrong tap = acceptance collapse. |
| `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` | unset | Profiles-driven adaptive verify length at long context (upstream V1 spec-decode). |

**Projections.** Decode tokens/step ≈ 1 + accepted drafts. With k=2 and this model's
measured acceptance, going k=2→3 buys at most +1 draft/step while adding one more
drafted token's worth of verify compute and scratch KV; above ~50 k context the
acceptance of deep drafts *decays* (community-measured on sm_80 rigs, see
[SM80_MODEL_RECIPEs.md](../SM80_MODEL_RECIPEs.md) §4.3) — so k=3 mostly helps
short-context coding traffic. **Send `temperature: 0`** for agent traffic: acceptance
collapses at default sampling temperature. And on builds without the upstream
grammar-under-speculation fixes, schema-constrained requests should bypass speculation
entirely.

### 3.5 PLE & NVMe streaming

Passed as `--additional-config '{"ple_ssd_…": …}'` by
[`recipe/serve/serve.sh`](../recipe/serve/serve.sh); defaults from the profile:

| Key | Profile value | What it does |
|---|---|---|
| `ple_ssd_offload` | true | Keep the 95.37 GiB table on disk; rows read per lookup. |
| `ple_ssd_workers` | 16 | Thread-pool size for row reads. ↑ = more NVMe queue depth used, ↑ host CPU. Beyond the drive's queue sweet spot: no gain. |
| `ple_ssd_cache_mb` | 512 | LRU of hot rows in host RAM. ↑ cache = fewer NVMe reads on repetitive n-grams (agent prefixes hit hard); costs RAM. |
| `ple_ssd_io_depth` | 256 | io_uring submission depth ([`ple_ssd_io.c`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c)). Lower on drives with shallow queues. |
| `ple_ssd_prefetch_tokens` | 16384 | How far ahead `PLEPromptPrefetcher` reads during prompt processing. ↑ = prefill hides table latency better; ↑ host memory in flight. |
| `ple_ssd_native_library` | built `.so` | Path to the io_uring reader; unset = pure-Python fallback (slower). |
| `VLLM_PLE_NONPLE_LOADER` | `instanttensor` | Loader for the *non-PLE* weights: `safetensors` (mmap) / `instanttensor` / `fastsafetensors`. mmap kept ~23 GiB of page cache on a 30 GiB host → swap → **680 s start; instanttensor → 150–166 s** *(measured)*. |

**Projections.** These knobs trade host RAM/CPU against engine-start and prefill time,
never VRAM. On a RAM-poor host, `VLLM_PLE_NONPLE_LOADER=instanttensor` +
`VLLM_MARLIN_REPACK_STAGED` are the two that matter most. On a RAM-rich host,
raising `ple_ssd_cache_mb` to a few GiB converts repeated agent prompts into RAM hits —
the PLE lookup path is otherwise a pure NVMe read per new n-gram
([ch09 §5](09-ple-ngram-embeddings.md)).

### 3.6 Compilation & execution

| Variable | Profile value | What it does |
|---|---|---|
| `COMPILE_MODE` → `--compiler-compile-mode`-family | 1 | 1 = CUDA graphs without Inductor (**measured best for prefill here**); 0 = none; 3 = full `VLLM_COMPILE`. |
| `GRAPH_MODE` | `FULL_AND_PIECEWISE` | Which graphs get captured. |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | 1 | Allows breaking graph capture around dynamic ops (hybrid GDN/MoE shapes). |
| `--async-scheduling` | on (profile) | Schedules step N+1 while step N runs; helps when the CPU (scheduler+PLE hashing) is the limiter. |
| `--enable-expert-parallel` | on (profile) | EP for MoE across PP ranks' experts. |
| `--enforce-eager` | off | Escape hatch for numerics bugs; costs a large fraction of throughput — treat as diagnostic, never production. |

### 3.7 Correctness, determinism & safety

| Variable | Default | What it does |
|---|---|---|
| `QWEN38_ABLITERATION` | unset (off) | Runtime refusal-direction removal (patch [0008](patches/0008-abliteration.md)); value = JSON/safetensors/builtin name. Off = zero work; on = per-writer projection subtracted at load ([ch21](21-abliteration.md), [math](math_abliteration_projection.md)). |
| `VLLM_BATCH_INVARIANT` | off | Batch-invariant kernels (deterministic outputs regardless of batch composition; upstream enables the Triton matmul overrides for all Ampere). On = reproducibility, small perf cost. |
| `VLLM_K1_DISABLE` / `VLLM_K1_DEBUG` / `VLLM_K1_LOG_EVERY` | off / off / 50 | Patch-0007 KV side-tensor (scale) copy verifier: when a KV row is reallocated the FP32 scale must follow it; `VLLM_K1_DISABLE=1` **reproduces the stale-scale bug** (testing only), `VLLM_K1_DEBUG=1` logs every copy ([`src/vllm/v1/worker/utils.py`](../src/vllm/v1/worker/utils.py)). |
| `VLLM_MODEL_REDIRECT_PATH` | unset | Redirects model files at load (debugging alternate checkpoints without re-downloading). |

### 3.8 What *not* to tune casually

- **`PP_SIZE`/partition vs patch expectations** — patch 0004 refuses a partition that
  strands the PLE layer off rank 0; patch 0003 assumes each rank can identify the other
  stage's tensors. Change the split, re-check both.
- **KV dtype on old builds** — without patch 0007 the engine *refuses*
  `int8_per_token_head`; on builds without the upstream KV-scale fixes, int8 KV can
  serve stale scales after block reallocation (that's what K1 watches).
- **Spec decode + prefix caching on hybrid models** — the MTP/prefix-cache
  interaction has upstream bug history; if agent turns re-prefill everything, check
  the acceptance log and prefix-cache hit rate before blaming the model
  ([ch13](13-speculative-decoding.md), [ch11](11-kv-cache-and-caching.md)).
- **`VLLM_K1_DISABLE=1`** outside a controlled A/B — it re-introduces a real bug.

---

## 4. Workload playbooks (knob → expected outcome)

### 4.1 One user, lowest latency (agent/IDE)

```
MTP=2 (or 3 for short prompts), temperature 0,
MAX_NUM_SEQS=4, MAX_BATCH_TOKENS=2048–4096,
VLLM_SPEC_PAD_NEW_REQS=on, KV_DTYPE=int8_per_token_head
```
Prediction: decode is weight-read-bound; MTP k=2 with ~1.8 accepted tokens/step is the
measured operating point (~121 tok/s class at batch-1 with 4096 batch tokens);
k=3 adds ≤ +1 draft and only pays off below ~50 k context.

### 4.2 A team (throughput)

```
MAX_NUM_SEQS=8–16, MAX_BATCH_TOKENS=8192,
GPU_MEMORY=0.90 (do not raise on long uptimes)
```
Prediction: bigger decode batches amortize the weight read (roofline intensity rises
toward the crossover), prefill chunks interleave better; cost is TTFT under load and
+6.3 % KV at 8192. Speculation should be **off or k=1** here — wasted drafts burn
verify passes that throughput wants for real tokens ([ch13](13-speculative-decoding.md)).

### 4.3 Very long context (100 k+)

```
MAX_MODEL_LEN as required, VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512 (raise only with VRAM to spare),
KV_DTYPE=int8_per_token_head (mandatory in practice: 1.35 M-token pool),
PREFETCH=ple_ssd_prefetch_tokens↑, MTP=1–2 (deep drafts decay with context)
```
Prediction: QSA + int8 KV are what make this affordable at all
([ch12](12-attention-and-qsa.md), [math_sparse_attention.md](math_sparse_attention.md));
prefill becomes indexer- and PLE-read-bound more than GEMM-bound.

### 4.4 RAM-poor host (≤ 32 GiB)

```
VLLM_PLE_NONPLE_LOADER=instanttensor, VLLM_MARLIN_REPACK_STAGED=1,
ple_ssd_cache_mb=256–512, ple_ssd_workers=8–16
```
Prediction: this is the configuration that turns a 680 s swapping start into the
150–166 s start, at zero VRAM cost.

---

## 5. Where to go next

| Topic | Doc |
|---|---|
| Conceptual model tour | [08-qwen4-exp-model.md](08-qwen4-exp-model.md) |
| PLE system | [09-ple-ngram-embeddings.md](09-ple-ngram-embeddings.md) · [10-ssd-offload.md](10-ssd-offload.md) |
| QSA & sparse attention | [12-attention-and-qsa.md](12-attention-and-qsa.md) |
| KV cache & quantization | [11-kv-cache-and-caching.md](11-kv-cache-and-caching.md) · [math_kv_quantization.md](math_kv_quantization.md) |
| Speculative decoding | [13-speculative-decoding.md](13-speculative-decoding.md) |
| Scheduling | [14-scheduling.md](14-scheduling.md) |
| Every patch | [patches/README.md](patches/README.md) |
| A100-class deployment recipes | [../SM80_MODEL_RECIPEs.md](../SM80_MODEL_RECIPEs.md) |
| **Looping / recurrent depth** | [qwen4-looping.md](qwen4-looping.md) |
