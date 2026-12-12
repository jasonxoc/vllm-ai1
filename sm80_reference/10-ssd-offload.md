# 10 · SSD offload — streaming the PLE table from NVMe with Linux AIO

[← index](README.md) · prev: [09 · PLE n-gram embeddings](09-ple-ngram-embeddings.md) · next: [11 · KV cache & caching](11-kv-cache-and-caching.md)

Patch [p0005](patches/0005-ple-ssd-offload.md) is the largest single change
in the build (~1 250 lines, including a 113-line C file and 310 lines of
tests). It makes the 95.37 GiB [PLE table](09-ple-ngram-embeddings.md) live on
NVMe and be served by **asynchronous row reads issued ahead of the compute
that needs them**. This chapter explains the whole mechanism: the I/O system
calls, the prefetch pipeline, the CUDA-graph interaction, and the loader
trick that keeps 95 GiB out of the boot path.

---

## 1. Why SSD, and why async

Numbers first. The table is BF16 rows; a row is a few KB. A decode step needs
the rows for the current batch's n-gram keys — typically tens to hundreds of
distinct rows per step, drawn from a *zipfian hot set* (repeated names/code/
quotes dominate agent traffic). A modern NVMe drive does ~1–3 GB/s sequential,
with **random 4 KB reads in the hundreds of µs** and huge queue depths
([NVMe fundamentals](https://docs.microsoft.com/en-us/windows-hardware/test/hlk/testref/8E3E00B6-A77B-4AB7-9C0B-d10Ccelebrity)).

The design constraint is that vLLM's forward pass runs inside **CUDA graphs**
with zero CPU work mid-graph ([18](18-compilation-and-cudagraphs.md)). A
synchronous `pread` in the middle of a graph is catastrophic: the GPU goes
idle, the graph can't even contain it. So the reads must be:

1. **issued before** the graph runs (from the previous layer's compute window),
2. **completed by kernel-launch boundaries** at the latest,
3. **queued in bulk** so the device sees a deep queue (AIO queue depth up to
   4096 rows in flight).

That's exactly what Linux native AIO provides: `io_submit` a batch of
read(`fd, buf, len, offset`) operations, do other work, `io_getevents` for
completions — the [Linux AIO interface](https://man7.org/linux/man-pages/man7/aio.7.html).

## 2. The native helper — `ple_ssd_io.c`

[`vllm/models/qwen4_exp/nvidia/ple_ssd_io.c`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c)
(113 lines, links only against libc; shipped prebuilt as
[`optimization/ple_ssd_io.so`](../optimization/ple_ssd_io.so), rebuildable with
`gcc -O2 -shared -fPIC`). It wraps raw syscalls — deliberately, to avoid
libaio's thread pool:

```c
struct reader* rows_open(unsigned depth);      // io_setup(depth) + aligned buffers
int rows_read(struct reader* r,
              const int* fds,                  // one fd per row (shard file)
              const uint64_t* offsets,         // byte offset of each row
              unsigned count,                  // rows in this batch
              unsigned row_bytes,              // ≤ 4096
              unsigned char* out);             // scatter destination
```

`rows_read` chunks the batch into waves of `depth`, submits with
`io_submit`, and reaps with `io_getevents`, scattering each completed row into
`out` (the `iocb` per-row `obj` field carries the destination index). Rows are
at most 4 KB and 4096-byte aligned — matching the safetensors row layout.

Python binds it via `ctypes` in
[`ple_ssd.py`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd.py)
(the `reader` wrapper around `rows_open/rows_read/rows_close`), with a
thread-pool fallback when the native `.so` isn't present.

> Deep dive: [io_submit(2)](https://man7.org/linux/man-pages/man2/io_submit.2.html) ·
> [io_getevents(2)](https://man7.org/linux/man-pages/man2/io_getevents.2.html) ·
> [libaio vs raw syscalls rationale](https://man7.org/linux/man-pages/man3/libaio.3.html) ·
> [O_DIRECT and alignment requirements](https://www.man7.org/linux/man-pages/man3/open.2.html)
> (buffer alignment above exists because AIO on many filesystems requires it).

## 3. The read path — `ple_ssd.py`

[`vllm/models/qwen4_exp/nvidia/ple_ssd.py`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd.py)
contains, top to bottom:

| Component | Role |
|---|---|
| `ple_ssd_weights_iterator` | load-time: reads only safetensors *headers* for table shards (never the 95 GiB of rows), yields placeholders so the model graph builds without the table in RAM — dodging mmap commit-charge on small-RAM hosts |
| `PLESSDTable` (`read`) | runtime: given row ids → (fd, offset) via the shard's index (bisect over row boundaries), batched `rows_read`, BF16→tensor assembly |
| `PLESSDPrefetcher` (`submit`, `_prefetch`, `cancel`) | per-request prefetch state: watches the request's tokens, issues reads for the n-gram rows the *next* step will need |
| `start_prefetch` / `finalize_prefetch` / `forward` | the layer-facing API: kick reads during the previous layer's compute; block on completions + H2D copy right before the PLE layer runs |

The critical scheduling hook is in the PLE layer itself
([`ple_layer.py`](../src/vllm/models/qwen4_exp/nvidia/ple_layer.py):
*"Start the pinned PLE lookup while the preceding decoder layer runs"*) —
the `start_prefetch` call happens one decoder layer early, so NVMe latency
(~100 µs) and the H2D copy hide behind GEMM time.

```mermaid
sequenceDiagram
    participant W as worker step
    participant Lm as decoder layer i−1 (GPU)
    participant PF as prefetcher (CPU thread)
    participant AIO as Linux AIO (kernel)
    participant NVMe
    participant L as PLE layer i (GPU)

    W->>PF: submit(request, tokens, start)
    PF->>PF: compute upcoming n-gram keys
    PF->>AIO: io_submit(batch of row reads)
    AIO->>NVMe: queued (depth ≤ 4096)
    W->>Lm: layer i−1 forward (overlaps!)
    NVMe-->>AIO: rows complete
    PF->>PF: io_getevents → pinned buffer
    W->>L: layer i: finalize_prefetch()
    L->>L: H2D rows → norm+project → inject
    L-->>W: hidden states
```

Prompt handling gets an extra trick: **prompt prefetch** — when a request is
admitted, the scheduler-side hook walks the whole prompt and prefetches rows
for the PLE lookups it will need in the first steps, so even prefill doesn't
stall on cold rows.

## 4. CUDA graphs vs. host I/O — the breakable graph

`forward` cannot run inside a captured CUDA graph: it waits on I/O events and
does host work. Patch 0005 extends vLLM's **breakable CUDA graph** machinery
([`vllm/compilation/breakable_cudagraph.py`](../src/vllm/compilation/breakable_cudagraph.py),
[`eager_break_during_capture`](../src/vllm/v1/worker/gpu/cudagraph_utils.py))
so the PLE layer's region is *captured as an eager break*: the graph is split
around the PLE region, which runs in eager mode with `always=True` for SSD
tables. See [18 · Compilation & CUDA graphs](18-compilation-and-cudagraphs.md)
for the general machinery.

## 5. Loader + parallelism integration

- **Mixed shards**: checkpoints interleave PLE shards with normal weights;
  `ple_ssd_weights_iterator` handles files where *every* tensor is a table
  shard (headers only) and passes everything else to the normal iterator —
  with the PP layer filter from [p0003](patches/0003-skip-other-pp-stage-weights.md)
  applied so rank 1 never opens the table files at all.
- **Sequence-parallel exclusion**: the PLE output is excluded from the
  sequence-parallel reduce-scatter (it's rank-0-local), per the patch.
- **PP>1**: allowed iff all PLE layers are on rank 0 — [p0004](patches/0004-allow-pp-with-ple.md).

## 6. Configuration

Enable via `additional_config` in the serve env
([`recipe/serve/awq-pp2.env`](../recipe/serve/awq-pp2.env),
[`iiusi0n`](../iiusi0n/docs/GUIDE.md)):

```json
"additional_config": { "ple_ssd_offload": { "path": "/nvme/model", "queue_depth": 1024 } }
```

(Exact key names per [`ple_ssd.py`](../src/vllm/models/qwen4_exp/nvidia/ple_ssd.py)
and the recipe docs.) The `.so` must be present or importable
([`optimization/ple_ssd_io.so`](../optimization/ple_ssd_io.so); rebuild:
`gcc -O2 -shared -fPIC -o optimization/ple_ssd_io.so src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c`).

## 7. What it costs, and what it bought

The measured story lives in
[recipe/BENCHMARKS.md](../recipe/BENCHMARKS.md) and
[iiusi0n/docs/RESULTS.md](../iiusi0n/docs/RESULTS.md): without SSD offload the
model simply *cannot run* on 1×64 GiB (table alone > VRAM); with it, single-GPU
decode is bound by prefetch hit-rate rather than PCIe, and PP=2 doubles
capacity for weights+KV while the table stays shared on NVMe.

### Web references

- [Linux AIO programming interface (man aio(7))](https://man7.org/linux/man-pages/man7/aio.7.html) — the whole interface in one page.
- [io_submit(2) / io_getevents(2) man pages](https://man7.org/linux/man-pages/man2/io_submit.2.html).
- [Axboe's "异步 I/O" series / libaio internals](https://xenbits.xen.org/people/axboe/linux/Documentation/aio.txt) — why raw syscalls over libaio for fixed-depth queues.
- [Linux io_uring (the modern successor)](https://kernel.dk/io_uring.pdf) — context for why this design chose plain AIO (simplest thing that hits 90% of the win, no kernel ≥5.1 requirement).
- [NVIDIA cudaEvent / stream synchronization](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#synchronization) — the event-based completion handshake used before `finalize_prefetch`.
