# 03 · sm_80 — NVIDIA Ampere (GA100) and why it shapes this build

[← index](README.md) · prev: [02 · How vLLM runs inference](02-how-vllm-runs-inference.md) · next: [04 · Model loading](04-model-loading.md)

"sm_80" is the CUDA compute capability of NVIDIA's Ampere-generation GPUs.
The CMP 170HX used in this build is **GA100 silicon** — the same chip as the
A100, with a few features removed — compiled for `sm_80`. Nearly every patch
in this repo exists because of a specific sm_80 property. This chapter
catalogs those properties.

---

## 1. What a compute capability is

CUDA organizes NVIDIA hardware into *compute capabilities*, written
`sm_XY` (or `compute_XY`): major version $X$ = architectural generation,
minor $Y$ = feature revision within the generation.

| Arch | Cards | `sm_` | FP16/BF16 TC | INT8 TC | **FP8 TC** | Async copy | TMA |
|---|---|---|---|---|---|---|---|
| Volta | V100 | 70 | ✗ | ✗ | ✗ | ✗ | ✗ |
| Turing | T4 | 75 | ✗ | ✓ | ✗ | ✗ | ✗ |
| **Ampere** | **A100 / CMP 170HX** | **80** | ✓ | ✓ | **✗** | ✓ | ✗ |
| Ada | L40S, 4090 | 89 | ✓ | ✓ | ✓ | ✓ | ✗ |
| Hopper | H100 | 90 | ✓ | ✓ | ✓ | ✓ | ✓ |
| Blackwell | B200 | 100 | ✓ | ✓ | ✓ (FP4 ✓) | ✓ | ✓ |

"TC" = tensor core. The table's decisive row for this build: **Ampere has no
FP8 tensor cores.** FP8 arrived with Ada/Hopper. Everything the ecosystem
does with FP8 on sm_80 must be *emulation* — store FP8, compute in FP16/BF16,
or repack into other formats. Sources:
[CUDA C Programming Guide — Compute Capability](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#compute-capability) ·
[NVIDIA A100 whitepaper (PDF)](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/nvidia-a100-architecture-whitepaper.pdf) ·
[NVIDIA H100 whitepaper (PDF)](https://resources.nvidia.com/en-us-hopper-architecture).

## 2. GA100 / CMP 170HX specifics

The CMP 170HX ([NVIDIA product page](https://www.nvidia.com/en-us/data-center/products/cmp-170hx/))
is a GA100 mining accelerator: 64 GiB HBM2e, ~1.35 TB/s bandwidth, PCIe
Gen4 x16 (negotiated here at **Gen4/Gen2 x4 lanes through the host** per the
recipe's findings — see [recipe/README.md](../recipe/README.md)), and:

- **No NVLink, no P2P.** Two GPUs cannot DMA into each other's memory. CUDA
  P2P over PCIe is disabled/terrible on this platform, which kills
  tensor-parallel inference (all-reduce per layer) and makes even pipeline
  parallelism's per-microbatch handoff expensive. → [07 · Pipeline parallelism](07-pipeline-parallelism.md)
- **No FP8.** See §1. FP8 checkpoints must run through BF16-upcast or
  FP8-emulating Marlin paths. → [06 · Marlin](06-marlin-and-repack.md)
- **Display/encode outputs stripped**, drivers tuned for headless compute —
  fine for inference, one reason these cards are cheap.
- **64 GiB of very fast HBM2e** — plenty for weights+KV, *not* for a 95 GiB
  table. → [09/10 · PLE + SSD offload](09-ple-ngram-embeddings.md)

A quick roofline check explains the whole build. A dense BF16 GEMM on GA100
peak tensor-core throughput is ~312 TFLOPS, memory bandwidth ~1.35 TB/s (A100
figures; CMP is clock-limited similarly). The *arithmetic intensity* threshold
is

$$I^* = \frac{312\times10^{12}\ \mathrm{FLOP/s}}{1.35\times10^{12}\ \mathrm{B/s}} \approx 231\ \mathrm{FLOP/byte}$$

A GEMM of shape $M{\times}K{\times}N$ does $2MNK$ FLOPs moving ≈ $2(MK + KN + MN)$
bytes, so it is memory-bound when $M$ is small: for a decode step ($M$ =
tokens in flight, often 1–32) reading a $K{\times}N$ BF16 weight tile costs
$2KN$ bytes for $2MNK$ FLOPs → intensity $= M$ FLOP/byte ≪ 231 for any
realistic decode $M$. **Decode is always bandwidth-bound on Ampere.** Two
consequences, both patched here:

1. Make weights smaller (INT4/AWQ → 4–8× less traffic):
   [05 · Quantization](05-quantization-fundamentals.md),
   [06 · Marlin](06-marlin-and-repack.md).
2. Give the tensor cores more rows per weight read (speculative decoding:
   draft $k$ tokens, verify in one wide GEMM): [13 · Speculative decoding](13-speculative-decoding.md).
   And for the remaining thin GEMMs, a hand-tuned split-K Triton kernel beats
   cuBLAS: [20 · Thin GEMM](20-sm80-thin-gemm.md) ([p0015](patches/0015-sm80-thin-m-bf16-gemm.md)).

> Deep dive: [What makes deep learning fast (GPU efficiency notes)](https://github.com/salykova/what-makes-deep-learning-fast-gpu-efficient) ·
> [Roofline model (Wikipedia)](https://en.wikipedia.org/wiki/Roofline_model) ·
> 📐 **Full math walkthrough:** [math_roofline.md](math_roofline.md) — the intensity algebra done slowly with units, the $I \approx M$ decode derivation, a worked layer comparison, and commands to measure both ceilings on your own card.
>> [GA100 tuning guide, NVIDIA docs](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#arithmetic-intensity).

## 3. What sm_80 *does* have — the toolchest this build uses

| Feature | sm_80 support | Used for here |
|---|---|---|
| BF16 tensor cores | ✓ (full rate) | All unquantized compute; [thin GEMM p0015](patches/0015-sm80-thin-m-bf16-gemm.md) |
| INT8 tensor cores | ✓ | [INT8 KV cache / QSA path, p0007](patches/0007-int8-fp8-kv-cache-qsa.md) |
| `mma.sync` PTX w/ int4 | ✓ (`m8n8k16` s4/u4 on sm_80+) | Marlin W4A16 GPTQ kernels |
| `cp.async` (async global→shared copy) | ✓ | Every fast GEMM/attention kernel; Marlin's software pipeline |
| 192 KB shared mem + 40 MB L2 (A100) | ✓ | Split-K thin GEMM tuning ([20](20-sm80-thin-gemm.md)) |
| TF32 | ✓ | FP32 matmuls where allowed |
| FP8 (`e4m3`/`e5m2`) hardware | **✗** | FP8 KV cache stored as FP8 but *consumed* by dequantizing; FP8 weights run via Marlin's FP8→compute-in-higher-precision tricks |

> Deep dive: [PTX ISA — `mma` instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mma) ·
> [CUDA C Programming Guide — async copy](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) ·
> [Marlin: Mixed-Precision Auto-Regressive Parallel Inference (arXiv:2404.02044)](https://arxiv.org/abs/2404.02044) — the kernel this build leans on hardest.

## 4. sm_80 consequences, patch by patch

```mermaid
flowchart TD
    sm80["sm_80 / GA100 properties"]
    sm80 --> p1["No FP8 tensor cores"]
    sm80 --> p2["No P2P between the 2 cards"]
    sm80 --> p3["64 GiB VRAM < 176 GB checkpoint<br/>+ 95 GiB PLE table"]
    sm80 --> p4["Decode = memory-bound:<br/>thin GEMMs, small M"]
    p1 --> q1["Marlin repack must work around<br/>broken/unavailable CUDA repack on sm80<br/>(p0001, p0020)"]
    p1 --> q2["FP8 KV cache = storage format only;<br/>compute via quant kernels (p0007)"]
    p2 --> q3["Pipeline parallel ×2,<br/>layer-slab split (p0003, p0004,<br/>p0013, p0016, p0017)"]
    p3 --> q4["PLE table streamed from NVMe<br/>with Linux AIO (p0005)"]
    p4 --> q5["Custom Triton split-K thin GEMM (p0015)"]
    p4 --> q6["Spec decode: turn thin GEMMs<br/>into fat ones (p0009–p0012)"]
```

## 5. How to check what your GPU is

```bash
# compute capability of each visible card:
python -c "import torch; [print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]"
# → (8, 0) means sm_80

# P2P check (this build: fails / absent):
python -c "import torch; print(torch.cuda.can_device_access_peer(0,1))"
```

vLLM prints the detected platform and capability at boot; the thin-GEMM
chapter's self-check ([`python -m vllm.sm80.thin_gemm.check`](../src/vllm/sm80/thin_gemm/check.py))
refuses to run on anything but an idle sm_80 card.

### Web references

- [NVIDIA CUDA GPUs — compute capability table](https://developer.nvidia.com/cuda-gpus) — authoritative sm_XX ↔ product mapping.
- [CMP 170HX datasheet/product page](https://www.nvidia.com/en-us/data-center/products/cmp-170hx/).
- [A100 GA100 architecture whitepaper (PDF)](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) — tensor core throughputs, L2/shared-memory sizes quoted above.
- [Triton language docs](https://triton-lang.org/) — the kernel language of [p0015](patches/0015-sm80-thin-m-bf16-gemm.md).
- [PyTorch: `torch.cuda.can_device_access_peer`](https://pytorch.org/docs/stable/cuda.html) — P2P probing.
