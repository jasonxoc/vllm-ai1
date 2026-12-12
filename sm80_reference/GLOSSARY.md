# Glossary — every term this reference uses

[← index](README.md)

Plain-language definitions, alphabetical. Chapters are cross-linked.

**Abliteration** — removing a learned "refusal direction" from activations to
suppress a model's refusals without retraining. [21](21-abliteration.md) ·
[p0008](patches/0008-abliteration.md)

**AF (activation function)** / **activation** — the intermediate values a
layer computes; "activation memory" is what a forward pass holds besides
weights. [02](02-how-vllm-runs-inference.md)

**AIO (Linux asynchronous I/O)** — kernel interface (`io_setup`/`io_submit`/
`io_getevents`) for queuing many reads/writes at once and reaping completions
later. The PLE table's NVMe reads use raw AIO syscalls.
[10](10-ssd-offload.md)

**Ampere / GA100 / sm_80** — NVIDIA's 2020 GPU generation and its CUDA compute
capability number; the CMP 170HX is GA100 silicon. No FP8 tensor cores, no
P2P on these cards. [03](03-sm80-ampere-ga100.md)

**AWQ** — activation-aware weight quantization: rescale outlier channels so
INT4 weights fit, then quantize; W4A16 (INT4 weights, 16-bit activations).
[05](05-quantization-fundamentals.md)

**Baseline (in serving)** — the configuration new numbers are compared
against; all claims here are paired comparisons on the same day/drive state.
[23](23-benchmarks.md)

**BF16 (bfloat16)** — 16-bit float with FP32's exponent range and reduced
mantissa; the compute dtype of this build. [03](03-sm80-ampere-ga100.md)

**Block (KV)** — fixed-size page of KV-cache slots; requests map logical token
positions to physical blocks via block tables (PagedAttention).
[11](11-kv-cache-and-caching.md)

**Chunked prefill** — cutting a long prompt's prefill into per-step chunks so
decodes keep running between chunks. [14](14-scheduling.md)

**CMP 170HX** — NVIDIA's mining-accelerator card: GA100, 64 GiB HBM2e, no
display, no NVLink/P2P. The GPUs of this build.
[01](01-project-overview.md), [03](03-sm80-ampere-ga100.md)

**Continuous batching** — re-deciding batch membership every step so finished
requests' slots are instantly reused. [02](02-how-vllm-runs-inference.md)

**CUDA graph** — a recorded DAG of kernel launches replayed with one CPU call;
bakes in shapes/addresses, hence size buckets.
[18](18-compilation-and-cudagraphs.md)

**DFlash** — a drafter family that consumes multi-layer hidden-state taps;
enabled on this model by [p0010](patches/0010-aux-hidden-state-taps.md).
[13](13-speculative-decoding.md)

**EAGLE** — speculative-decoding family where the drafter works on the target's
*features* (hidden states), not tokens; EAGLE-3 concatenates multi-layer
features. [13](13-speculative-decoding.md)

**EngineCore** — the process running the scheduler busy-loop over GPU steps,
separated from the API frontend by IPC.
[02](02-how-vllm-runs-inference.md), [19](19-engine-processes.md)

**FP8 (e4m3/e5m2)** — 8-bit float formats; *storage* on sm_80 (no FP8 math),
*native* on Ada+. [03](03-sm80-ampere-ga100.md),
[11](11-kv-cache-and-caching.md)

**GDN (Gated DeltaNet)** — linear attention with a fixed-size decaying matrix
state; most layers of this model. [08](08-qwen4-exp-model.md)

**GPTQ** — layer-wise quantization using the calibration Hessian to spread
rounding error onto unquantized weights; a checkpoint *format*
(`qweight`/`qzeros`/`scales`) many tools emit.
[05](05-quantization-fundamentals.md)

**Grammar (constrained decoding)** — finite automaton over allowed token
strings, compiled from JSON Schema/regex/EBNF, applied as a logit mask.
[17](17-structured-output.md)

**Graph break (breakable CUDA graph)** — a marked region excluded from graph
capture, run eager; used for host I/O (PLE SSD reads).
[18](18-compilation-and-cudagraphs.md)

**HBM2e** — the stacked DRAM on these cards (~1.35 TB/s class); the resource
decode is bound by. [03](03-sm80-ampere-ga100.md)

**Hyperconnection** — replacing the single residual stream with several
gated-mixed streams; one reason abliteration must cover many writers.
[08](08-qwen4-exp-model.md), [21](21-abliteration.md)

**IPC** — inter-process communication; vLLM v1 moves requests/outputs between
frontend and engine core via message queues + shared memory.
[19](19-engine-processes.md)

**ITL / TPOT / TTFT** — inter-token latency, time-per-output-token, time to
first token: the three serving-latency metrics.
[23](23-benchmarks.md)

**KV cache** — stored attention keys/values so decode doesn't recompute them;
paged, shareable (prefix cache), and quantizable.
[11](11-kv-cache-and-caching.md)

**Marlin** — the mixed-precision GEMM kernel (INT4/INT8/FP8 weights, 16-bit
compute) that makes quantized inference fast on Ampere; requires an offline
weight *repack*. [06](06-marlin-and-repack.md)

**Mamba state / mamba_block_size** — vLLM's umbrella for fixed-size recurrent
state (GDN etc.) and its checkpoint grid; prefix caching of state must align
to it. [08](08-qwen4-exp-model.md), [14](14-scheduling.md)

**Mixture-of-Experts (MoE)** — many FFN "experts", a router picking top-k per
token; "A3B" ≈ 3B active parameters. [05](05-quantization-fundamentals.md),
[08](08-qwen4-exp-model.md)

**MTP (Multi-Token Prediction)** — a trained draft head predicting several
tokens ahead; this model's built-in speculator.
[13](13-speculative-decoding.md)

**NVMe** — the flash storage holding the checkpoint *and* the PLE table at
runtime. [10](10-ssd-offload.md)

**P2P (peer-to-peer)** — direct GPU-to-GPU DMA; absent on this build's cards,
which is why tensor parallel is out and pipeline parallel is in.
[03](03-sm80-ampere-ga100.md), [07](07-pipeline-parallelism.md)

**PagedAttention** — OS-style paging for the KV cache: one big pool, block
tables per request, zero fragmentation, block-level sharing.
[11](11-kv-cache-and-caching.md)

**Pipeline parallel (PP)** — contiguous layer slabs per GPU; one activation
handoff per boundary per microbatch. [07](07-pipeline-parallelism.md)

**PLE** — the model's huge n-gram embedding table (95.37 GiB), looked up by
recent-token keys and injected into the hidden state; NVMe-resident here.
[09](09-ple-ngram-embeddings.md), [10](10-ssd-offload.md)

**Prefill** — processing the whole prompt in one pass (compute-bound);
**decode** — one token per step per request (bandwidth-bound).
[02](02-how-vllm-runs-inference.md)

**Prefix caching** — reusing computed KV blocks across requests sharing a
prompt prefix (hash-chained blocks, copy-on-write).
[11](11-kv-cache-and-caching.md)

**QSA** — the model's sparse full-attention scheme: an indexer scores past
tokens, a budget selects a subset, a split-K kernel attends only to those.
[12](12-attention-and-qsa.md)

**Repack** — rearranging quantized weights into the exact layout a kernel's
shared-memory staging wants; done once at load (patches 0001/0002/0020).
[06](06-marlin-and-repack.md)

**Roofline / arithmetic intensity** — the model of a kernel as
min(peak-FLOPs, bandwidth × intensity); decode sits far left (memory-bound).
[03](03-sm80-ampere-ga100.md)

**Safetensors** — the flat, mmap-able, header-indexed checkpoint format that
makes selective loading possible. [04](04-model-loading.md)

**Speculative decoding** — cheap drafts + one wide verify pass, with
rejection sampling that preserves the target distribution.
[13](13-speculative-decoding.md)

**Split-K** — partitioning a GEMM's reduction dimension across CTAs so small-M
(matrix-vector) products still use all SMs.
[20](20-sm80-thin-gemm.md)

**Tensor core** — the matrix-multiply unit in NVIDIA SMs; sm_80 has BF16/INT8
but not FP8. [03](03-sm80-ampere-ga100.md)

**Tensor parallel (TP)** — splitting every layer across GPUs with per-layer
all-reduces; ruled out here by the lack of P2P.
[07](07-pipeline-parallelism.md)

**Tool call** — structured function invocation emitted by the model, parsed
into the API's `tool_calls` field; template + parser are a matched pair.
[16](16-tool-calls.md)

**UVA (Unified Virtual Addressing)** — letting kernels dereference pinned host
memory directly; one PLE storage backend's trick.
[09](09-ple-ngram-embeddings.md)

**W4A16 / W8A16** — 4-/8-bit weights, 16-bit activations; the quantization
family this build runs. [05](05-quantization-fundamentals.md)

**Xid 31** — the NVIDIA driver's GPU-memory-fault report; the failure class
patch 0001 works around on sm_80. [06](06-marlin-and-repack.md)
