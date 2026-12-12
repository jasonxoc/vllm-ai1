# 📐 Split-K GEMM — turning a matrix–vector product into a crowd effort

Source chapter: [20 · sm_80 thin GEMM](20-sm80-thin-gemm.md)
Prerequisite: [math_roofline](math_roofline.md) (why thin batches are memory-bound)

Patch [0015](patches/0015-sm80-thin-m-bf16-gemm.md)'s kernel splits the
*reduction* dimension of a matrix product across many parallel workers so a
decode-step GEMM ($M \le 32$ tokens) still saturates the GPU's memory system.
The math is one distributive-law move plus a counting argument about SMs.

---

## 1. The object: $Y = XW^{\mathsf T}$

- $X$: the activations — $M$ rows (tokens), $K$ columns (feature width).
  Decode means $M \in \{1, \dots, 32\}$.
- $W$: the weights — $N$ rows, $K$ columns.
- Output entry $Y_{ij} = \mathbf{x}_i \cdot \mathbf{w}_j$ — a dot product of
  length $K$. There are $M \times N$ of them, each costing $2K$ operations:
  $\text{FLOPs} = 2MNK$ ([math_attention §5](math_attention_and_generation.md#5-prefill-vs-decode--the-same-math-two-regimes)).

At $M = 1$ this is a **matrix–vector product**: the FLOPs are tiny but the
bytes (the whole of $W$) are not. From
[math_roofline §3](math_roofline.md#the-decode-special-case-m--1): intensity
≈ $M$, so the kernel's *only* job is to move $W$ through the chip as fast as
physically possible.

---

## 2. Why the obvious parallelization fails

GPUs execute work as many independent threads grouped into blocks, spread
over ~100 single-instruction-many-thread processors (**SMs** — streaming
multiprocessors; GA100 has 108+). The natural plan for a GEMM: give each
block one tile of the *output* — e.g. block $(i,j)$ computes $Y$ rows
$i$-th-group, columns $j$-th-group. Count the blocks for $M=1$, $N=K=4096$
with $64$-wide column tiles:

$$\text{blocks} = M \times \frac{N}{64} = 1 \times 64 = 64$$

The chip has ~108 SMs. **A third of the machine has nothing to do**, and the
memory system — the actual bottleneck — is left unsaturated. Shrink the tiles
to make more blocks and each block's dot products get too small to pipeline
efficiently. The output is simply too *thin* to slice.

---

## 3. The move: split the dot product itself

A dot product is a **sum**, and sums are associative — you can compute part
of a sum separately and add the parts afterward (grade-school fact:
$(a+b+c+d) = (a+b) + (c+d)$). So split each output's reduction dimension $K$
into $S$ slices:

$$Y_{ij} \;=\; \sum_{s=0}^{S-1} \underbrace{\mathbf{x}_{i,\,K_s} \cdot \mathbf{w}_{j,\,K_s}}_{\text{partial dot over slice } s}
\qquad\text{i.e.}\qquad
Y = \sum_{s=0}^{S-1} X_{:,K_s}\, W_{:,K_s}^{\mathsf T}$$

Now blocks = (output tiles) × $S$. With $S = 8$: the 64 tiles become 512
blocks — every SM busy, every SM's memory requests in flight at once, and the
HBM streams at full rate. Each block computes a **partial** $Y$, written to a
small workspace; a second pass (or atomics) sums the $S$ partials.

### Choosing $S$ — the counting argument

You want enough blocks to cover the chip with a little slack (so finishing
blocks don't leave SMs idle):

$$S \;\approx\; \frac{(\text{number of SMs}) \times (\text{desired blocks per SM})}{\text{output tiles}}$$

For the example above: $108 \times 2 / 64 \approx 3.4$ → round to a power of
two, $S = 4$ or 8. This is exactly the kind of per-shape constant the patch's
[tuning table](../src/vllm/sm80/tuning.py) records per $(N, K)$ — there is no
single right answer, which is why
[`check.py`](../src/vllm/sm80/thin_gemm/check.py) benchmarks instead of
assuming.

### The cost of the split

The reduction pass touches $S \times M \times N$ numbers — for $M \le 32$,
$N = 4096$, $S = 8$ that's ~1 M entries vs the $K \times N = 16$ M weight
entries: **~6% extra traffic** to unlock the other 94%'s full bandwidth. A
good trade when the alternative is idle SMs.

---

## 4. The price: floating point is not associative

$(a+b)+c \ne a+(b+c)$ *in floating point* — rounding depends on the order of
addition. Split-K changes the addition order, so results differ in the last
few bits from cuBLAS's order. The patch therefore doesn't promise
bit-identity with cuBLAS; it promises (per
[`check.py`](../src/vllm/sm80/thin_gemm/check.py)'s spec):

1. error vs an FP32 reference within **2× of cuBLAS's own error** (i.e. no
   worse than the incumbent), and
2. **bitwise determinism across runs of the same kernel** (same order every
   time — which matters for reproducible agent behavior and cache-equality
   checks).

Both are the right contract: you can't have "same order as cuBLAS" and
"more parallel than cuBLAS" simultaneously.

> 🎥 **Visual:** for associativity breaking in FP: [Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic"](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) — the canonical article, §2 on non-associativity;
> for the SM/block model: [NVIDIA CUDA Programming Guide — programming model](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#programming-model);
> [CUTLASS efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) covers split-K scheduling from the kernel-author side.

---

## 5. Tying it back

Split-K doesn't change *what* the kernel computes or the roofline's verdict —
decode stays memory-bound. It changes *how close to the bandwidth ceiling*
you get: cuBLAS's general-purpose tiling leaves parallelism on the table at
thin $M$; the vendored Triton kernel
([`thin_gemm_v74.py`](../src/vllm/sm80/thin_gemm/thin_gemm_v74.py)) claims
the remaining percent by filling the chip. Every downstream feature —
speculative decoding widening $M$, MoE's thin expert GEMMs, the LM head's
GEMV — benefits from a memory system that's actually saturated.
