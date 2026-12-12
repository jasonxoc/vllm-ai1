# 14 · Scheduling — continuous batching, chunked prefill, and patch 0012

[← index](README.md) · prev: [13 · Speculative decoding](13-speculative-decoding.md) · next: [15 · OpenAI serving API](15-openai-serving.md)

The scheduler is where vLLM's throughput comes from: it decides, every
millisecond, which requests run, how many tokens each processes, and which KV
blocks they hold. The engine context is [02](02-how-vllm-runs-inference.md);
KV blocks are [11](11-kv-cache-and-caching.md). This chapter focuses on the
one heavily-patched file,
[`vllm/v1/core/sched/scheduler.py`](../src/vllm/v1/core/sched/scheduler.py),
and the three additions patch
[p0012](patches/0012-spec-pad-mamba-splits-mixed-prefill.md) makes.

---

## 1. The scheduling loop

Per engine step, `Scheduler.schedule()` roughly does:

```mermaid
flowchart TD
    start["step begins"] --> budget["token_budget = max_num_batched_tokens<br/>input_budget = max_num_seqs-shaped budget"]
    budget --> run["for each RUNNING request:<br/>decode → 1 token (+ draft slots)<br/>prefill-chunk → as many tokens as budget allows"]
    run --> preempt{"KV blocks short?"}
    preempt -- yes --> evict["preempt: free blocks,<br/>move request back to waiting"]
    preempt -- no --> admit["for each WAITING request:<br/>prefix-cache lookup → allocate new blocks<br/>→ admit if blocks available"]
    admit --> out["SchedulerOutput:<br/>num_scheduled_tokens[req], block tables,<br/>spec-decode pad flag"]
    evict --> out
```

Concepts to have straight:

- **Token budget** (`max_num_batched_tokens`): the step's total token count —
  a prefill of 8 k tokens consumes the whole budget and *no decodes run that
  step* unless chunked.
- **Chunked prefill**: long prompts are cut into chunks
  (`long_prefill_token_threshold`) that interleave with decodes; each chunk's
  end is aligned down to the block grid so partial blocks aren't written.
- **Continuous batching**: membership changes every step (see [02 §2](02-how-vllm-runs-inference.md#2-continuous-batching--the-schedulers-core-idea)).
- **Preemption**: when the free list can't serve a running request, it's
  kicked back to waiting (blocks freed; recompute or reuse later).
- **Hybrid state**: this model's GDN/PLE layers mean some requests carry
  recurrent state that must be *checkpointed at block boundaries*
  (`need_mamba_block_aligned_split`), or prefix caching can't reuse it.

> Deep dive: [Orca (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu) ·
> [Sarathi-Serve: chunked prefill piggyback (arXiv:2401.09674)](https://arxiv.org/abs/2401.09674) ·
> [vLLM scheduler docs](https://docs.vllm.ai/en/latest/api/vllm/v1/core/sched/).

## 2. Patch 0012 — three scheduler additions

### C2 · `VLLM_SPEC_PAD_NEW_REQS` — padding new requests to spec-decode shape

When spec decode is on, the *runner* prefers batch shapes it has CUDA-graphed
(1 target token + $k$ draft slots per request). Upstream pads *every* new
request to that shape. Problem on this **hybrid** model: a fresh prompt has
no recurrent (GDN/PLE) state yet — running the spec kernels from an
uninitialized state slot is garbage. The patch makes padding conditional:

```python
def _c2_spec_pad_allowed(num_computed_tokens, has_mamba_layers):
    if _C2_PAD_MODE == "1": return True    # stock behavior
    if _C2_PAD_MODE == "0": return False   # never pad
    if has_mamba_layers and num_computed_tokens == 0:
        return False                        # auto: don't pad fresh prompts on hybrid
    return True
```

(default `auto`). Trade: a fresh request's first step runs un-padded (no graph
hit) instead of corrupting state.

### C5 · Mamba-aligned prefill splits

Prefill chunking aligns chunk ends to `block_size` (the *attention* block
grid). But the mamba/GDN state can only be checkpointed on the **mamba block
grid** (`mamba_block_size`), which differs. Off-grid chunk ends → the state
checkpoint for the cached prefix misses → the next chunk (or the next request
sharing the prefix) recomputes. The patch warns when the grids disagree and
adds `VLLM_MAMBA_SPLIT_USE_MAMBA_BS=1` to split on the mamba grid instead
(xris99's fix, per the comment). It also backs off one block when EAGLE prunes
the last matching block, to avoid a mamba-cache miss.

### D2 · `VLLM_MIXED_PREFILL_CHUNK` — bounded prefill beside decodes

The latency problem: a 50 k-token prompt admitted between decode steps stalls
*every* running decode for the duration of its chunk(s). D2 budgets prefill
**per step while any decoder is running**:

```python
if self.mixed_prefill_chunk and any(not r.is_prefill_chunk for r in self.running):
    awaiting = (# running prefill-chunk requests + waiting + skipped_waiting)
    self.step_prefill_left = min(self.mixed_prefill_chunk * max(1, awaiting),
                                 max(block_size, self.mixed_prefill_chunk))
```

— i.e. each waiting prefill gets a slice of `VLLM_MIXED_PREFILL_CHUNK` tokens
per step (scaled by how many are awaiting, floored at one block). The cap is
enforced in the admission path (`num_new_tokens = min(num_new_tokens,
self.step_prefill_left)`) and decremented as tokens are handed out. Under PP,
"decoders exist" is the right key because a pipelined decoder *skips* steps;
the step in between still delays it.

```mermaid
flowchart LR
    subgraph before["without D2"]
        b1["step: prefill 8192 tok of new req<br/>— decodes freeze —"]
    end
    subgraph after["with VLLM_MIXED_PREFILL_CHUNK=1024"]
        a1["step: prefill 1024 + decode all running"]
        a2["step: prefill 1024 + decode all running"]
        a3["… prompt finishes in 8 steps,<br/>decodes never pause"]
    end
```

Tuning: small values (512–2048) trade time-to-first-token-on-new-requests for
inter-token-latency stability of existing ones. The recipe's
[BENCHMARKS.md](../recipe/BENCHMARKS.md) methodology (p50/p99 ITL under mixed
load) is where this kind of knob gets its number.

## 3. What the scheduler does *not* decide here

- **Which GPU runs what** — fixed by PP partition ([07](07-pipeline-parallelism.md)).
- **Draft tokens** — the speculators propose; the scheduler only allocates
  "draft slots" in the budget (`input_budget - draft_slots`).
- **Async scheduling overlap** — the engine can schedule step $i{+}1$ while
  $i$ runs ([`async_scheduler.py`](../src/vllm/v1/core/sched/async_scheduler.py));
  the logic above is identical, the timing differs.

### Web references

- [Sarathi-Serve (arXiv:2401.09674)](https://arxiv.org/abs/2401.09674) — the chunked-prefill + decode-capacity-reservation design this kind of knob implements.
- [Orca: continuous batching (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu).
- [Mamba: Linear-Time Sequence Modeling (arXiv:2312.00752)](https://arxiv.org/abs/2312.00752) — why recurrent state has block-structured checkpoint semantics.
- [vLLM scheduler source (upstream)](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) — compare against the patched local copy to see exactly what C2/C5/D2 add.
