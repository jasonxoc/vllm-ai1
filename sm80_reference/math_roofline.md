# 📐 The roofline model — why decode is memory-bound (and why that runs this whole build)

Source chapters: [03 · sm_80 / Ampere GA100](03-sm80-ampere-ga100.md) · [02 · How vLLM runs inference](02-how-vllm-runs-inference.md)
Companions: [math_attention_and_generation](math_attention_and_generation.md) · [math_split_k_gemm](math_split_k_gemm.md)

The roofline model predicts, with two numbers and one division, whether a
piece of GPU work will be limited by *how fast the chip computes* or *how
fast it can fetch data*. Almost every patch in this repository is a
consequence of one roofline calculation. This file does the arithmetic slowly,
with units, until it's boring — which is the point.

---

## 1. Two ceilings

A GPU offers you two resources:

1. **Compute**: peak *tensor-core* throughput. For GA100-class Ampere (the
   A100 die inside the CMP 170HX): about
   $312 \times 10^{12}$ BF16 FLOP per second. ("FLOP" = floating-point
   operation, usually one multiply-add counted as 2. "Tensor core" is the
   hardware unit that does $16\times16$ matrix tiles in one instruction.)
2. **Memory bandwidth**: how fast bytes move between HBM (the VRAM) and the
   chip: about $1.35 \times 10^{12}$ bytes per second (~1.35 TB/s).

No kernel can beat *both*. Its speed is capped by:

$$\text{attainable FLOP/s} \;=\; \min\big(\text{peak compute},\;\; \text{bandwidth} \times \text{intensity}\big)$$

**Arithmetic intensity** $I$ is simply:

$$I = \frac{\text{FLOPs performed}}{\text{bytes moved from memory}} \qquad [\mathrm{FLOP/byte}]$$

It answers: *"per byte I haul in, how much math do I get?"* High intensity =
compute-bound; low intensity = memory-bound. The name "roofline" comes from
plotting attainable performance against intensity: a slanted line (bandwidth ×
intensity) under a flat roof (peak compute); the kernel's performance is
where its intensity column hits the lower of the two.

> 🎥 **Visual:** the [Roofline model (Wikipedia)](https://en.wikipedia.org/wiki/Roofline_model) has the canonical plot;
> [Nvidia's roofline explainer](https://developer.nvidia.com/blog/roofline-model-opens-new-path-high-performance-computing-analysis/) and
> and [salykova/what-makes-deep-learning-fast](https://github.com/salykova/what-makes-deep-learning-fast-gpu-efficient) walk through real kernels on the plot with benchmarks.
> 📚 Unit algebra refresher (worth 2 minutes — every step below is unit bookkeeping): [NIST Guide to the SI — units of measure](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-3-units-measure).

---

## 2. The crossover point

When does memory bandwidth stop being the limit? Set the two ceilings equal
and solve for intensity:

$$I^* = \frac{\text{peak compute}}{\text{bandwidth}} = \frac{312\times10^{12}\ \mathrm{FLOP/s}}{1.35\times10^{12}\ \mathrm{B/s}} \approx 231\ \frac{\mathrm{FLOP}}{\mathrm{byte}}$$

Units check: $\frac{\mathrm{FLOP/s}}{\mathrm{B/s}} = \mathrm{FLOP/B}$ — the seconds cancel.
**Rule for this GPU: if a kernel does fewer than ~231 FLOPs per byte it
touches, it is memory-bound, full stop.** No amount of clever scheduling
helps; only moving fewer bytes (quantization!) or doing more math per byte
(speculative decoding!) helps.

---

## 3. Intensity of a matrix product

A linear layer computes $Y = XW^{\mathsf T}$ where $X$ is $[M{\times}K]$
($M$ tokens), $W$ is $[N{\times}K]$ (the weights), output $[M{\times}N]$.

**FLOPs**: each of the $M \times N$ output numbers is a dot product of length
$K$: $K$ multiplies and $K-1$ additions, ≈ $2K$ operations. Total:

$$\text{FLOPs} = 2MNK$$

**Bytes** (counting each matrix read once, 2 bytes per BF16 entry):

$$\text{bytes} \approx 2\,(MK + KN + MN)$$

So intensity is:

$$I = \frac{2MNK}{2(MK + KN + MN)} = \frac{MNK}{MK + KN + MN}$$

### The decode special case: $M = 1$

Set $M = 1$ and look what happens:

$$I = \frac{NK}{K + KN + N} \;\xrightarrow[\ K,N \gg 1\ ]{}\; \frac{NK}{KN} = 1 \cdot \frac{K}{K}\;\text{-ish} \;\Rightarrow\; I \approx M$$

The clean way to see it: with $M \ll N, K$, the $MN$ term is negligible, so

$$I \approx \frac{MNK}{KN} = M$$

**For thin (decode) batches, arithmetic intensity ≈ the number of tokens.**
One token → intensity 1 FLOP/byte. Thirty-two tokens (batch or spec-decode
draft width) → intensity 32. Both are *far* below 231. This is the single
most important sentence in the whole reference:

> **Decode intensity ≈ M. Ampere needs 231. Therefore decode is memory-bound
> by a factor of ~7× even at M=32 — and the weights, not the math, set the
> speed limit.**

### What that means in seconds

If a kernel must read $B$ bytes and moves them at bandwidth $\mathrm{BW}$,
it takes at least $B / \mathrm{BW}$ seconds *no matter how fast the chip is*.
Reading this build's ~88 GB per-rank weight slab at 1.35 TB/s:

$$\frac{88\times10^9\ \mathrm{B}}{1.35\times10^{12}\ \mathrm{B/s}} \approx 0.065\ \mathrm{s}$$

≈ 65 ms just to *look at* the weights once — per generated token, per rank,
if every weight is touched. That's the floor the whole system is engineered
against, and it's why:

- **INT4 weights** ([05](05-quantization-fundamentals.md)) divide $B$ by 4 →
  up to 4× faster decode.
- **Speculative decoding** ([13](13-speculative-decoding.md)) raises $M$: the
  same byte-haul now serves 3–5 tokens instead of 1 → intensity up, tokens/s
  up, *for free*.
- **The thin GEMM** ([20](20-sm80-thin-gemm.md)) can't change the physics but
  makes sure the memory system is actually *saturated* (all SMs streaming at
  once) instead of idling — see [math_split_k_gemm](math_split_k_gemm.md).
- **KV quantization** ([11](11-kv-cache-and-caching.md)) shrinks the *other*
  thing decode reads: the cache.

---

## 4. A worked comparison, end to end

Take one linear layer of this model: $K = 2560$, $N = 2560$, BF16.

| scenario | bytes read | math done | intensity | verdict vs 231 |
|---|---|---|---|---|
| prefill, $M = 2048$ tokens | $2(2048\cdot2560 + 2560^2 + 2048\cdot2560) \approx 21.6$ MB | $2\cdot2048\cdot2560\cdot2560 \approx 26.8$ GFLOP | ≈ 1243 | compute-bound ✅ |
| decode, $M = 1$ | $2(2560 + 2560^2 + 2560) \approx 13.1$ MB | $13.1$ MFLOP | ≈ 1 | memory-bound ❌ |
| same, INT4 weights | ≈ 3.3 MB + scales | 13.1 MFLOP | ≈ 4 | still memory-bound, but **4× fewer bytes** |
| decode with 3 draft tokens verified, $M = 4$ | 13.1 MB | 52 MFLOP | ≈ 4 | same bytes, **4× the tokens** |

Notice rows 2→4: identical bytes moved, four times the useful output. That is
speculative decoding expressed in roofline language.

> 📚 [CUTLASS: efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) — the same analysis from the kernel-writer's side.
> [Roofline-aware computing (McCalpin's original talk, PDF)](https://www.cs.virginia.edu/~mejl/papers/2008HPCed.pdf) — where the model comes from.

---

## 5. Sanity-checking your own GPU

You can measure both ceilings on the actual card in ~10 minutes:

```bash
# bandwidth ceiling: time a big copy
python - <<'EOF'
import torch, time
a = torch.empty(2**30, dtype=torch.uint8, device='cuda')  # 1 GiB
b = torch.empty_like(a)
torch.cuda.synchronize(); t = time.time()
for _ in range(10): b.copy_(a)
torch.cuda.synchronize()
dt = (time.time() - t)/10
print(f"{2*10*a.numel()/dt/1e12:.2f} TB/s effective (read+write)")
EOF
# compute ceiling: time a big BF16 matmul
python - <<'EOF'
import torch, time
n = 8192
a = torch.randn(n, n, dtype=torch.bfloat16, device='cuda')
b = torch.randn(n, n, dtype=torch.bfloat16, device='cuda')
for _ in range(3): a @ b
torch.cuda.synchronize(); t = time.time()
for _ in range(10): a @ b
torch.cuda.synchronize()
dt = (time.time() - t)/10
print(f"{2*n**3*10/dt/1e12:.1f} TFLOP/s")
EOF
```

Plug your measured numbers into $I^*$ and the rest of this file still holds —
only the crossover moves. (This build's own instrument for *kernel-level*
roofline questions is
[`vllm.sm80.thin_gemm.check`](../src/vllm/sm80/thin_gemm/check.py), which
times real shapes against cuBLAS with weights larger than L2 cache so nothing
is hidden by caching.)
