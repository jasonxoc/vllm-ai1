# Patch 0004 — Allow PP>1 with PLE when placement is valid

[← patch registry](README.md) · [09 · PLE](../09-ple-ngram-embeddings.md)
Patch: [`0004-Allow-PP-1-with-PLE-when-placement-is-valid.patch`](../../patches/0004-Allow-PP-1-with-PLE-when-placement-is-valid.patch)
Files: [`vllm/models/qwen4_exp/nvidia/model_state.py`](../../src/vllm/models/qwen4_exp/nvidia/model_state.py), [`vllm/v1/worker/utils.py`](../../src/vllm/v1/worker/utils.py)

## What

Replaces upstream's blanket "PP>1 + PLE ⇒ refuse" with a **placement check**:
PP>1 is allowed iff every PLE layer lives on rank 0 (where the table and its
prefetcher are reachable). Also skips registering the PLE layer's KV tensor,
which has no KV-cache group under PP>1.

## Why

Upstream issue [vllm#54709](https://github.com/vllm-project/vllm/issues/54709):
the PLE layer's KV tensor breaks cache-group planning under PP, so upstream
refused the combination entirely — but the *actual* constraint is placement,
and this build's `VLLM_PP_LAYER_PARTITION` puts all PLE layers on rank 0 by
construction. Refusing made the production PP=2 layout impossible.

## How

- `model_state.py`: at init (pp_group already up, rank known) validate every
  PLE layer index is within rank 0's layer range; otherwise raise a placement
  error.
- `vllm/v1/worker/utils.py`: skip the PLE layer's KV tensor registration when
  PP>1.

## sm_80 relevance

Enabling patch: without it, the 2× CMP 170HX (no P2P ⇒ PP is the only
parallelism, [03](../03-sm80-ampere-ga100.md)) could not serve this model at
all.

## Verification

`tests/models/qwen4_exp/` config tests; boot PP=2 with the standard partition
and confirm startup + a generation smoke test; mis-partition (PLE on rank 1)
must fail with the placement error.

## References

- [vllm#54709](https://github.com/vllm-project/vllm/issues/54709).
- Chapters: [09 · PLE](../09-ple-ngram-embeddings.md), [07 · PP](../07-pipeline-parallelism.md).
