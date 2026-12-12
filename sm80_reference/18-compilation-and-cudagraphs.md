# 18 · Compilation & CUDA graphs — why decode is a graph replay

[← index](README.md) · prev: [17 · Structured output](17-structured-output.md) · next: [19 · Engine processes & shutdown](19-engine-processes.md)

Decode steps are short (single-digit milliseconds) and full of tiny kernel
launches. Two mechanisms eliminate that overhead: **torch.compile** (fuse and
optimize the model's Python-defined forward into one program) and **CUDA
graphs** (record the kernel sequence once, *replay* it with zero CPU
launch cost). This build leans on both, and patch
[p0005](patches/0005-ple-ssd-offload.md) needed a new capability in the graph
machinery: regions that must run **eager** because they do host I/O.

---

## 1. The overhead problem, concretely

A CUDA kernel launch from Python costs ~5–30 µs of CPU time. A decode step on
this build might run ~100 layers × a few kernels each — at small batch the
GPU finishes each kernel faster than Python can queue the next. The GPU goes
idle between kernels. Fixes, in order of appearance in vLLM:

1. **torch.compile** — trace the forward (Dynamo) into a graph, optimize
   (Inductor generates fused Triton kernels), so one "layer" is a handful of
   big kernels instead of dozens of small ops.
2. **CUDA graphs** — `cudaGraphLaunch` submits a *pre-recorded* DAG of
   kernels; per-step CPU cost becomes one launch regardless of kernel count.
   The catch: graphs bake in tensor *addresses* and *shapes*, so vLLM captures
   one graph per batch-size bucket and pads batches to buckets
   ([`vllm/config/compilation.py` / CUDA-graph config](../src/vllm/config/)).

```mermaid
flowchart TD
    step["engine step"] --> bucket["pad batch to a captured size bucket"]
    bucket --> replay["cudaGraphLaunch(pre-recorded graph)<br/>— one CPU call, whole forward —"]
    replay --> sample["sampling (outside the graph)"]
    nb["new/unbucketed shape"] --> cap["capture new graph at warmup<br/>vllm/v1/worker/gpu/warmup.py"]
```

Code map (under [`../src/vllm/compilation/`](../src/vllm/compilation/)):

| File | Role |
|---|---|
| [`cuda_graph.py`](../src/vllm/compilation/cuda_graph.py) | the CUDA-graph wrapper: capture/replay, bucket stats (`CUDAGraphStat` — read by [p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md)) |
| [`breakable_cudagraph.py`](../src/vllm/compilation/breakable_cudagraph.py) | `BreakableCUDAGraphCapture`, `eager_break_during_capture` — graph *segments* with eager islands (p0005's tool) |
| [`wrapper.py`](../src/vllm/compilation/wrapper.py) | the compile wrapper around model forward |
| [`backends.py`](../src/vllm/compilation/backends.py) | Inductor/Triton backend selection |
| [`caching.py`](../src/vllm/compilation/caching.py) | compiled-artifact cache (boot-time savings) |
| Worker side | [`vllm/v1/worker/gpu/cudagraph_utils.py`](../src/vllm/v1/worker/gpu/cudagraph_utils.py), [`warmup.py`](../src/vllm/v1/worker/gpu/warmup.py) |

> Deep dive: [CUDA Graphs blog/concept](https://developer.nvidia.com/blog/cuda-graph-tools/) ·
> [PyTorch: CUDA graphs docs](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) ·
> [torch.compile (PyTorch 2x) overview](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) ·
> [vLLM torch.compile design doc](https://docs.vllm.ai/en/latest/design/torch_compile/) (upstream).

## 2. What forces eager regions — patch 0005's contribution

A CUDA graph cannot contain: host I/O (the [PLE SSD reads](10-ssd-offload.md)
wait on `io_getevents`), CPU-side control flow depending on GPU results, or
memory allocation. The PLE layer needs all three (well: the first two).
`eager_break_during_capture(fn, always=True)` marks a function so that
*whenever a CUDA graph is being captured, this region is excluded and runs in
eager mode* — the graph becomes a sequence of segments with an eager island
between them:

```mermaid
flowchart LR
    subgraph graph["captured CUDA graph"]
        seg1["segment: layers…PLE"] --> seg2["segment: PLE…layers"]
    end
    seg1 -. "eager break:<br/>PLE forward (waits on AIO events,<br/>H2D copies)" .-> seg2
```

The patch touched
[`breakable_cudagraph.py`](../src/vllm/compilation/breakable_cudagraph.py),
[`cudagraph_utils.py`](../src/vllm/v1/worker/gpu/cudagraph_utils.py) and the
breakable-graph tests
([`tests/v1/cudagraph/test_breakable_cudagraph.py`](../src/tests/v1/cudagraph/test_breakable_cudagraph.py)).
The QSA path uses the same mechanism for its host-side metadata work
(`eager_break_during_capture` appears in [`qsa.py`](../src/vllm/models/qwen4_exp/nvidia/qsa.py)).

## 3. Shape stability — why the scheduler cares

Graphs are per-(bucket, capture-size). Anything that changes batch shapes
surprisingly costs a capture or falls off the graph path:

- **Speculative decoding** changes rows per step with acceptance →
  [p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md)'s
  `VLLM_SPEC_PAD_NEW_REQS` pads new requests to the spec-decode shape so
  buckets stay hit (and, on hybrid models, *doesn't* pad fresh prompts that
  lack recurrent state).
- **Mixed prefill+decode batches** have unusual shapes → chunk caps
  (`VLLM_MIXED_PREFILL_CHUNK`) keep shapes in the well-trodden range.
- **The thin GEMM** ([p0015](patches/0015-sm80-thin-m-bf16-gemm.md)) puts its
  M-check *inside* the custom op so "torch.compile never specialises on the
  token count" — one graph serves all M ≤ 32.

## 4. Boot sequence, as it happens on this build

1. Compile: Dynamo/Inductor trace the model (cache hit ⇒ seconds, miss ⇒
   minutes).
2. Warmup/capture: for each bucket (incl. spec-decode shapes), run + capture;
   the [thin-GEMM warmup](../src/vllm/sm80/thin_gemm/warmup.py) JIT-compiles
   the Triton kernel and allocates its split-K workspace for every live
   (N,K) × capture size *before* capture starts (a kernel that allocates
   during capture would corrupt the graph).
3. PLE/QSA regions marked eager run outside graphs from the start.
4. Steady state: every decode step = graph replay + sampling + (on rank 0)
   PLE SSD prefetch bookkeeping.

### Web references

- [NVIDIA CUDA Graphs — blog overview](https://developer.nvidia.com/blog/cuda-graph-tools/).
- [PyTorch CUDA graphs semantics (capture/replay constraints)](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graph-semantics) — why host I/O can't be captured.
- [torch.compile tutorial](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html).
- [Triton JIT and autotuning](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) — the compiler behind thin GEMM and Inductor kernels.
- [vLLM blog index](https://blog.vllm.ai/) — the V1 performance posts (zero-overhead scheduler, compilation) explain these tradeoffs from the source authors' perspective.
