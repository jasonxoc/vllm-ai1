# Patch 0012 — Spec-decode padding, Mamba-aligned splits, mixed prefill cap

[← patch registry](README.md) · [14 · Scheduling](../14-scheduling.md)
Patch: [`0012-Spec-decode-padding-Mamba-aligned-splits-mixed-prefi.patch`](../../patches/0012-Spec-decode-padding-Mamba-aligned-splits-mixed-prefi.patch)
File: [`vllm/v1/core/sched/scheduler.py`](../../src/vllm/v1/core/sched/scheduler.py) (+87 lines; three independent sub-patches: Asgard C2, C5, D2).

## What

Three scheduler additions in one file:

- **C2 `VLLM_SPEC_PAD_NEW_REQS`** (auto/1/0, default auto): pad fresh
  one-token requests to the spec-decode batch shape — *except* on hybrid
  models for prompts with no computed tokens (no recurrent state initialized
  ⇒ spec kernels would read garbage). `=1` restores stock padding.
- **C5 Mamba-aligned splits**: when `mamba_block_size != block_size`, prefill
  chunk ends land off the Mamba state-checkpoint grid, so cached-prefix state
  misses. Warns, and `VLLM_MAMBA_SPLIT_USE_MAMBA_BS=1` switches the split grid
  (xris99's c407051 fix); also backs off one block when EAGLE prunes the last
  matching block.
- **D2 `VLLM_MIXED_PREFILL_CHUNK`**: while any decoder is running, cap
  prefill tokens per step (`min(chunk × awaiting, max(block_size, chunk))`),
  decremented as tokens are handed out — new prefills trickle in beside
  decodes instead of freezing them (from AlexBrandes/vllm `31208d203`).

## Why

- C2: correctness — hybrid state must exist before spec kernels run on it.
- C5: performance — off-grid splits silently defeat Mamba-state prefix
  caching on this hybrid model.
- D2: latency — under PP a decoder *skips* steps; a big prefill chunk in the
  step in between still delays it, so inter-token latency spikes with every
  new admission.

## How

All logic is inside `Scheduler.schedule()` / the chunk-alignment helper; grep
the file for `Asgard patch C2 / C5 / D2`. The D2 budget keys on
*decoders existing* (`any(not r.is_prefill_chunk for r in self.running)`),
covering running prefillers + waiting + skipped-waiting in `awaiting`.

## sm_80 relevance

Tuning-for-this-hardware: the caps exist because 64 GiB cards + PP mean fewer
running requests and longer relative prefill stalls; the recipe benchmark
(`MAX_BATCH_TOKENS=4096` dominating) is the measurement context.

## Verification

- C2: hybrid boot log line ("not padding fresh one-token prompts…"); spec
  acceptance unaffected.
- C5: warning absent when grids match; mamba-cache hit rate on chunked
  long prompts with `VLLM_MAMBA_SPLIT_USE_MAMBA_BS=1`.
- D2: p50/p99 ITL of running decodes while a 32 k prefill is admitted, with
  and without the cap.

## References

- Chapter: [14 · Scheduling §2](../14-scheduling.md) (with diagrams).
- [Mamba (arXiv:2312.00752)](https://arxiv.org/abs/2312.00752) — why recurrent state checkpoints on blocks.
