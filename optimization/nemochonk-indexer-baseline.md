# NemoChonk-95B sm_80 indexer: baseline (2026-12-23, GPU2, 1410 MHz)

## Microbench (`benchmarks/kernels/bench_sm80_indexer.py`, 150k context, next_n 4, batch 1)

| impl | block_size | median ms/call |
|---|---|---|
| torch (patch 0024 fallback) | 704 | 1.14 |
| torch (patch 0024 fallback) | 64  | 9.27 |

The engine calls the indexer with 64-token kernel blocks (704 is the hybrid KV manager's
page; the profile shows 38 gather/clamp/einsum rounds per call = ceil(2344 blocks / 64) + 1),
so 9.3 ms/call is the representative number, not 1.1.

## Engine profile (torch profiler, 150k prompt, decode, PIECEWISE graphs, MTP k=3)

Per decode step (median of the captured window; profiler on):
- step wall ≈ 166 ms; GPU kernel busy only ≈ 27 ms (the step is CPU/launch bound)
- indexer `paged_mqa_logits` calls: 8 per target step (+3 MTP draft calls per 30-iteration
  profiler window ratio: 330 top-k / 30 = 11), each ≈ 19 ms wall (~780 tiny aten ops:
  einsum, index/gather, clamp, relu, to, copy) → ≈ 150 ms/step
- top-k selector (`_C::persistent_topk`, 2048): 43.8 µs × 8 ≈ 0.35 ms/step
- sparse-MQA attention (`_sparse_mqa_bf16_split_kernel`): 15.8 µs × 8 ≈ 0.13 ms/step
- engine without profiler: 8.2 t/s at accept 1.85 → ≈ 225 ms/step

## Gate (plan Task 1 step 5)

logits + top-k ≈ 150 ms of (166 − 36) = 130 ms → > 100 % (≥ 50 % required): PASS.
top-k alone 0.35 ms ≪ 17 ms: no top-k task needed. Proceed with the Triton logits kernel.

## Triton paged kernel (Task 2, `vllm/utils/sm80_indexer_triton.py`)

Tuned over TILE {32, 64, 128} × warps {4, 8} × stages {1, 2, 3} (kernel time, 20 launches in a CUDA graph):
TILE 128 / 4 warps best, stages irrelevant.

| case | block_size | torch ms | triton kernel ms (graph) | triton ms/call (bench, eager) |
|---|---|---|---|---|
| 150k, next_n 4, B 1 | 64  | 9.27 | 0.035 | 0.091 |
| 150k, next_n 4, B 1 | 704 | 1.14 | 0.034 | 0.090 |
| 150k + 300 + 2000 + 17, next_n 4, B 4 | 64 | — | 0.036 | — |

Target ≤ 0.25 ms/call: met (bandwidth floor ≈ 0.03 ms for 150k × 264 B).

## Triton ragged prefill kernel (Task 4)

M 2048 query rows at the end of a 150k prompt (causal), GPU2:
torch reference 34.8 ms; Triton 4.0 ms (block_m 16 rows × 4 heads = 64-row dot, TILE 128;
bm 8/tile 64 4.6, bm 4 7.7–8.1). Peak growth = the [M, max_seqlen_k] output only (test ≤ out + 64 MiB);
the reference's 256 MiB score chunks and gather index are gone.
