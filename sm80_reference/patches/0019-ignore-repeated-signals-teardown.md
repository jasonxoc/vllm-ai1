# Patch 0019 — [Engine] Ignore repeated SIGTERM/SIGINT during engine-core teardown

[← patch registry](README.md) · [19 · Engine processes](../19-engine-processes.md)
Patch: [`0019-Engine-Ignore-repeated-SIGTERM-SIGINT-during-engine-.patch`](../../patches/0019-Engine-Ignore-repeated-SIGTERM-SIGINT-during-engine-.patch)
File: [`vllm/v1/engine/core.py`](../../src/vllm/v1/engine/core.py) (+14/−6).

## What

In `EngineCoreProc`'s teardown `finally:` block: set SIGTERM/SIGINT to
`SIG_IGN` *during* shutdown, run the shutdown (signal-callback stop,
`engine_core.shutdown()`), then restore `SIG_DFL`. Managers still SIGKILL on
timeout.

## Why

The deployment stops engines by signalling the **whole process group**. The
process manager's own SIGTERM reaches the engine core a *second* time during
shutdown; with upstream's `SIG_DFL`-first ordering, that second signal killed
the core before workers exited and **shared memory was unlinked** — stale
`/dev/shm` segments and orphaned GPU contexts after every stop.

## How

```python
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.signal(signal.SIGINT, signal.SIG_IGN)
try:
    ...shutdown...
finally:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
```

## sm_80 relevance

None — but on this box GPUs are the scarce resource; an orphaned CUDA context
holds VRAM until the driver reaps it, so clean teardown is real capacity.

## Verification

Stop a running engine via group SIGTERM; check `/dev/shm` clean,
`nvidia-smi` shows no leftover process, engine exits 0.

## References

- Chapter: [19 · Engine processes §3](../19-engine-processes.md) (sequence diagram).
- [signal(7)](https://man7.org/linux/man-pages/man7/signal.7.html).
