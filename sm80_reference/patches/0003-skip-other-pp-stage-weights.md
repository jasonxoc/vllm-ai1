# Patch 0003 — Skip weights of other pipeline stages before reading them

[← patch registry](README.md) · [07 · Pipeline parallelism](../07-pipeline-parallelism.md)
Patch: [`0003-Skip-weights-of-other-pipeline-stages-before-reading.patch`](../../patches/0003-Skip-weights-of-other-pipeline-stages-before-reading.patch)
Files: [`default_loader.py`](../../src/vllm/model_executor/model_loader/default_loader.py), [`ep_weight_filter.py`](../../src/vllm/model_executor/model_loader/ep_weight_filter.py), [`weight_utils.py`](../../src/vllm/model_executor/model_loader/weight_utils.py)

## What

The safetensors weight iterator now knows each PP rank's **local layer range**
(computed from `get_pp_indices`, honoring `VLLM_PP_LAYER_PARTITION`) and skips:

- layers owned by another stage,
- `mtp.*` tensors on every rank but the last (the MTP head runs on the last
  stage only),

alongside the existing expert-parallel filter.

## Why

Without it, *both* ranks read the entire 176 GB checkpoint and discard half.
On the NVMe drive that also serves the [PLE table](../10-ssd-offload.md), that
is 80+ GiB of pointless reads per rank at boot. Measured effect (recipe):
bytes read during start 124 GiB → 96 GiB.

## How

- `default_loader.py`: build the skip predicate once, consult it in the
  iteration loop before touching a tensor (safetensors' header index makes
  "skip without reading" free).
- `ep_weight_filter.py`: extend `should_skip_weight` with the PP layer-range
  rule + mtp rule.
- `weight_utils.py`: thread local-layer info through.

Later refined by [0017](0017-mistral-eagle-under-pp.md): when a drafter
overwrites `model_config`, the filter must take the *target* config from
`speculative_config.target_model_config`.

## sm_80 relevance

The cards' storage path is shared with runtime PLE reads; halving boot I/O
removes contention with the drive that serves 95 GiB of table rows, and makes
cold starts on small-RAM hosts (page-cache pressure) tractable — the recipe's
start-time table (680 s → 150 s class of wins) is built on this filter.

## Verification

Boot log `Checkpoint size` vs `/proc/diskstats` deltas per rank; each rank's
bytes ≈ its slab only.

## References

- [07 · Pipeline parallelism](../07-pipeline-parallelism.md) · [04 · Model loading](../04-model-loading.md)
- [`get_pp_indices`](../../src/vllm/distributed/utils.py), `VLLM_PP_LAYER_PARTITION` in [`vllm/envs.py`](../../src/vllm/envs.py).
