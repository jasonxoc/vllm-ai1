#!/usr/bin/env python3
"""Bounded GPU gate: device props, memory pattern test over most free VRAM,
HBM copy bandwidth, and GEMM throughput (fp16/bf16/fp32) with correctness check.
Not a substitute for a long soak. Prints JSON lines."""
import json, sys, time
import torch

def out(**k):
    print(json.dumps(k), flush=True)

dev = torch.device("cuda:0")
p = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info(0)
out(kind="device", name=p.name, sm_count=p.multi_processor_count, cc=f"{p.major}.{p.minor}",
    total_gib=total / 2**30, free_gib=free / 2**30, torch=torch.__version__, cuda=torch.version.cuda)

# ---- memory pattern test: 512 MiB int64 chunks, address-dependent patterns ----
CHUNK = 512 * 2**20 // 8
reserve = int(sys.argv[1]) if len(sys.argv) > 1 else 1536  # MiB left for driver/workspace
budget = free - reserve * 2**20
chunks = []
t0 = time.time()
while (len(chunks) + 1) * CHUNK * 8 <= budget:
    try:
        chunks.append(torch.empty(CHUNK, dtype=torch.int64, device=dev))
    except torch.OutOfMemoryError:
        break
idx = torch.arange(CHUNK, dtype=torch.int64, device=dev)
errors = 0
patterns = [0x5DEECE66D, 0x2545F4914F6CDD1D, -1]
for pi, seed in enumerate(patterns):
    for ci, c in enumerate(chunks):
        base = ci * CHUNK
        if seed == -1:
            c.copy_(~((idx + base) * 0x9E3779B97F4A7C15))      # inverted address hash
        else:
            c.copy_(((idx + base) * seed) ^ (seed >> 7))
    torch.cuda.synchronize()
    for ci, c in enumerate(chunks):
        base = ci * CHUNK
        exp = ~((idx + base) * 0x9E3779B97F4A7C15) if seed == -1 else ((idx + base) * seed) ^ (seed >> 7)
        errors += int((c != exp).sum().item())
    out(kind="mempattern", pattern=pi, tested_gib=len(chunks) * CHUNK * 8 / 2**30,
        cumulative_errors=errors, elapsed_s=round(time.time() - t0, 1))
del chunks, idx
torch.cuda.empty_cache()

# ---- HBM copy bandwidth (2 GiB buffers, >> L2) ----
n = 2 * 2**30 // 2
a = torch.empty(n, dtype=torch.float16, device=dev).fill_(1.0)
b = torch.empty_like(a)
for _ in range(3):
    b.copy_(a)
torch.cuda.synchronize()
it = 20
t = time.time()
for _ in range(it):
    b.copy_(a)
torch.cuda.synchronize()
dt = time.time() - t
out(kind="hbm_copy", buffer_gib=2, gbps_read_plus_write=2 * a.numel() * 2 * it / dt / 1e9)
del a, b
torch.cuda.empty_cache()

# ---- GEMM throughput + correctness vs fp64 on a slice ----
for dt_name, dt_ in [("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)]:
    for (M, N, K) in [(8192, 8192, 8192), (4096, 2048, 2048), (16, 2048, 2048)]:
        A = torch.randn(M, K, device=dev, dtype=dt_)
        B = torch.randn(K, N, device=dev, dtype=dt_)
        for _ in range(3):
            C = A @ B
        torch.cuda.synchronize()
        reps = 20 if M > 16 else 200
        t = time.time()
        for _ in range(reps):
            C = A @ B
        torch.cuda.synchronize()
        sec = (time.time() - t) / reps
        ref = (A[:16].double() @ B.double())
        rel = float(((C[:16].double() - ref).abs().max() / ref.abs().max()).item())
        out(kind="gemm", dtype=dt_name, M=M, N=N, K=K, tflops=2 * M * N * K / sec / 1e12,
            max_rel_err=rel, ok=rel < (0.02 if dt_ != torch.float32 else 1e-3))
        del A, B, C, ref
torch.cuda.empty_cache()
out(kind="done", memory_errors=errors)
