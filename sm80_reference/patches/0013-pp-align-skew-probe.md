# Patch 0013 — PP align-skew probe (VLLM_PP_SKEW_PROBE)

[← patch registry](README.md) · [07 · Pipeline parallelism](../07-pipeline-parallelism.md)
Patch: [`0013-PP-align-skew-probe-VLLM_PP_SKEW_PROBE.patch`](../../patches/0013-PP-align-skew-probe-VLLM_PP_SKEW_PROBE.patch)
File: [`vllm/v1/worker/gpu/model_runner.py`](../../src/vllm/v1/worker/gpu/model_runner.py) (+84 lines; Asgard patch C4).

## What

`VLLM_PP_SKEW_PROBE=1`: **diagnostic-only** per-rank logging in the MRV2 model
runner — step timing and row-alignment markers per PP rank, so you can see
how far rank 0 and rank 1 drift apart per step (pipeline skew) and where the
bubbles are.

## Why

PP performance questions ("why is rank 1 idle 30% of the time?") are
unanswerable without per-rank instrumentation. Skew shows up as
throughput loss that looks like model slowness; the probe separates
"stage imbalance" from "pipeline bubbles" from "everything is just slow".

## How

Guarded by the env flag; logs step/row markers around the runner's step
boundaries. No behavior change, no tensors touched.

## sm_80 relevance

The PP boundary here is host-mediated PCIe (no P2P), so skew measurement
matters more than on NVLink systems — this probe is how the
[recipe's](../../recipe/BENCHMARKS.md) stage-split decisions were validated.

## Verification

Boot with the flag; compare per-rank log timestamps across steps.

## References

- Chapter: [07 · PP §5](../07-pipeline-parallelism.md).
