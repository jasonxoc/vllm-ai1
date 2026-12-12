# Patch 0005 — PLE SSD offload

[← patch registry](README.md) · [10 · SSD offload](../10-ssd-offload.md)
Patch: [`0005-PLE-SSD-offload.patch`](../../patches/0005-PLE-SSD-offload.patch) (~1 250 lines)
Files: new [`ple_ssd.py`](../../src/vllm/models/qwen4_exp/nvidia/ple_ssd.py) (712), new [`ple_ssd_io.c`](../../src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c) (113), new [`tests/models/qwen4_exp/test_ple.py`](../../src/tests/models/qwen4_exp/test_ple.py) (310), plus `breakable_cudagraph.py`, `cudagraph_utils.py`, `default_loader.py`, `ngram_embedding.py` (×2), `model_state.py`.

## What

Serves the 95.37 GiB [PLE table](../09-ple-ngram-embeddings.md) from NVMe
(`additional_config: ple_ssd_offload`):

- **`PLESSDTable`** — row reads from the original safetensors files via
  header-indexed offsets; optional **native Linux AIO** helper
  (`ple_ssd_io.c`: `io_setup`/`io_submit`/`io_getevents`, depth ≤ 4096, ≤ 4 KB
  rows, 4096-aligned buffers; libc-only `.so`).
- **Prefetch pipeline** — `submit`/`start_prefetch`/`finalize_prefetch`: rows
  for the next step are read *while the preceding decoder layer computes*;
  prompt-wide prefetch at admission.
- **Loader** — `ple_ssd_weights_iterator` reads only headers for PLE-only
  shards (no 95 GiB mmap commit charge), with the PP filter from
  [0003](0003-skip-other-pp-stage-weights.md) applied.
- **CUDA graphs** — `eager_break_during_capture(always=True)` breaks FULL
  graphs around the PLE region so host I/O runs eager
  ([18 §2](../18-compilation-and-cudagraphs.md)).
- Excluded from sequence-parallel reduce-scatter (rank-0-local).

## Why

The table cannot fit in 64 GiB VRAM alongside weights + KV + graphs, and host
RAM is small. But the access pattern is sparse + hot-set-skewed, so NVMe
latency hides behind compute if reads are issued early and batched. The
recipe's start-time numbers (680 s → 150 s) and the single-GPU results
([iiusi0n](../../iiusi0n/docs/RESULTS.md): 103 tok/s single-user decode) are
the payoff.

## How (reading order)

1. [`ple_ssd_io.c`](../../src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c) — the syscall wrapper.
2. `ple_ssd.py` top-down: iterator → `PLESSDTable.read` → prefetcher →
   `start_prefetch`/`finalize_prefetch`/`forward`.
3. [`ple_layer.py`](../../src/vllm/models/qwen4_exp/nvidia/ple_layer.py) — where
   prefetch is kicked off ("while the preceding decoder layer runs").
4. `breakable_cudagraph.py` + `cudagraph_utils.py` — the eager-break wiring.

Rebuild the helper if lost:
`gcc -O2 -shared -fPIC -o optimization/ple_ssd_io.so src/vllm/models/qwen4_exp/nvidia/ple_ssd_io.c`.

## sm_80 relevance

Defines the deployment: without it the model doesn't fit on sm_80-class cards
at any parallelism. The AIO design also sidesteps GPU-side stalls that would
bubble the (already PCIe-bound) pipeline.

## Verification

`tests/models/qwen4_exp/test_ple.py` (id computation, backend selection, SSD
reads); boot with `ple_ssd_offload` and watch the prefetch hit-rate logs;
compare decode tok/s with/without the row cache warm.

## References

- Chapter: [10 · SSD offload](../10-ssd-offload.md) (full mechanism + diagrams).
- [io_submit(2)](https://man7.org/linux/man-pages/man2/io_submit.2.html) · [aio(7)](https://man7.org/linux/man-pages/man7/aio.7.html).
