# 19 · Engine processes, IPC & shutdown — and patch 0019

[← index](README.md) · prev: [18 · Compilation & CUDA graphs](18-compilation-and-cudagraphs.md) · next: [20 · sm_80 thin GEMM](20-sm80-thin-gemm.md)

The engine is not one process. This chapter maps the process tree, the IPC
that glues it, and the shutdown race that patch
[p0019](patches/0019-ignore-repeated-signals-teardown.md) fixes.

---

## 1. The process tree

```mermaid
flowchart TB
    subgraph p0["process 0 — frontend (vllm serve)"]
        api["API server (uvicorn/FastAPI)"]
        le["AsyncLLM / LLMEngine<br/>input processor, output processor, detokenizer"]
        pm["EngineCore process manager<br/>(spawn + supervise EngineCoreProc)"]
    end
    subgraph p1["process 1 — EngineCoreProc (rank view)"]
        ec["EngineCore busy loop<br/>scheduler + KV manager"]
        ex["Executor"]
    end
    subgraph p2["process 2… — PP rank workers"]
        w1["GPUModelRunner rank 1<br/>(model slab, KV cache)"]
    end
    subgraph p0b["process 0 also hosts"]
        w0["GPUModelRunner rank 0"]
    end
    api --> le <-->|"msgpack: EngineCoreRequest /<br/>EngineCoreOutputs over ZMQ+shm"| pm --> ec
    ec --> ex --> w0
    ec -.-> w1
```

Files: [`vllm/v1/engine/core.py`](../src/vllm/v1/engine/core.py)
(`EngineCoreProc` — the busy loop, signal handling, shutdown),
[`vllm/v1/engine/core_client.py`](../src/vllm/v1/engine/core_client.py)
(the frontend side: sync/async/mp clients),
[`vllm/v1/serial_utils.py`](../src/vllm/v1/serial_utils.py) (msgpack),
[`vllm/v1/engine/detokenizer.py`](../src/vllm/v1/engine/detokenizer.py),
[`vllm/v1/engine/output_processor.py`](../src/vllm/v1/engine/output_processor.py).

Why processes: the GIL. A busy Python scheduler, HTTP server, and detokenizer
in one process would steal milliseconds from each other; a dedicated busy
loop process gives the scheduler a deterministic cadence, and the GPU work is
asynchronous anyway.

The busy loop, simplified:

```text
while not shutdown:
    outputs = engine_core.step()          # schedule → execute → sample
    send outputs to frontend              # non-blocking
    if no new requests: block on IPC recv # otherwise free-run
```

## 2. Shutdown — the normal path

1. Frontend gets SIGTERM/SIGINT (or `/shutdown`), the process manager asks
   `EngineCoreProc` to stop.
2. The core loop exits; `finally:` block stops signal callbacks, calls
   `engine_core.shutdown()` — which drains workers, frees KV, **unlinks the
   shared-memory segments** used for IPC, and
   [`_send_engine_dead()`](../src/vllm/v1/engine/core.py) notifies the frontend.
3. Platform cleanup (e.g. CUDA IPC handle release) runs; process exits.

## 3. The race patch 0019 fixes

This deployment stops engines by signalling **the whole process group**
(`kill -- -PGID`, as `ai-mode` does). Consequences:

- The process manager gets SIGTERM → begins teardown, spawns worker cleanup.
- The EngineCore process *also* gets SIGTERM — **again**, this time from
  inside its own teardown, while it's still unwinding.
- Upstream code at that point had already done `signal.signal(SIGTERM,
  SIG_DFL)` — so the second signal killed the core **immediately**, before
  workers exited and before shared memory was unlinked. Result: stale `/dev/shm`
  segments, orphaned GPU contexts, next boot fighting debris.

The patch inverts the default-restore order — *ignore during teardown,
restore after*:

```python
finally:
    # Ignore repeated signals during teardown. When the whole process
    # group is signalled, the process manager's own SIGTERM arrives here
    # second; with SIG_DFL it would kill us before the workers exit and
    # shared memory is unlinked. Managers still SIGKILL on timeout.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        if signal_callback is not None:
            signal_callback.stop()
        if engine_core is not None:
            engine_core.shutdown()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
```

Note the liveness guarantee preserved: supervisors still **SIGKILL** on
timeout, so a wedged engine can't dodge death forever — this only hardens the
*graceful* window.

```mermaid
sequenceDiagram
    participant M as process manager
    participant C as EngineCoreProc
    participant W as GPU workers
    M->>C: SIGTERM (group signal #1)
    C->>C: enter teardown; SIGTERM → SIG_IGN (p0019)
    M->>C: SIGTERM (group signal #2, during teardown)
    Note over C: ignored — teardown continues
    C->>W: drain + exit
    C->>C: unlink shm, _send_engine_dead
    C-->>M: clean exit
    Note over M: if this took too long:<br/>SIGKILL anyway (timeout)
```

> Background: [POSIX signal dispositions](https://man7.org/linux/man-pages/man7/signal.7.html)
> (`SIG_DFL` / `SIG_IGN` / handlers), [process groups](https://man7.org/linux/man-pages/man2/setpgid.2.html),
> and why `/dev/shm` cleanup matters (see [Python multiprocessing shared memory](https://docs.python.org/3/library/multiprocessing.shared_memory.html)).

## 4. Failure visibility

- If the core dies unexpectedly, `_send_engine_dead` surfaces an
  `EngineDeadError` to clients — requests fail fast instead of hanging
  ([`vllm/v1/engine/exceptions.py`](../src/vllm/v1/engine/exceptions.py)).
- vLLM also has engine-pause/recovery plumbing upstream
  ("[FT] Pause healthy engines for recovery", in BASE's history) — related
  machinery, not patched here.
- Operational hygiene on this box: check `/dev/shm` for stale segments after
  crashes; the recipe's
  [TROUBLESHOOTING.md](../recipe/TROUBLESHOOTING.md) catalogs the failure
  signatures actually seen.

### Web references

- [signal(7) man page](https://man7.org/linux/man-pages/man7/signal.7.html) — dispositions, pending signals, group signals.
- [kill(2) — process groups](https://man7.org/linux/man-pages/man2/kill.2.html).
- [ZMQ guide](https://zeromq.org/guide/) — the transport under `core_client`.
- [vLLM v1 process architecture (upstream design)](https://docs.vllm.ai/en/latest/design/v1_guide/).
