# 20 · The sm_80 thin-M BF16 GEMM (patch 0015)

[← index](README.md) · prev: [19 · Engine processes & shutdown](19-engine-processes.md) · next: [21 · Abliteration](21-abliteration.md)

Patch [p0015](patches/0015-sm80-thin-m-bf16-gemm.md) adds a whole new
package, [`vllm/sm80/`](../src/vllm/sm80/) (~1 800 lines), containing a
hand-tuned **Triton split-K GEMM for small-batch BF16 matrix products on
Ampere** — the exact shape of every unquantized linear layer during decode.
It is vendored (Apache-2.0, with [NOTICE](../src/vllm/sm80/NOTICE)) from
Morrowmake/vllm-cmp170hx ("vllm-sm80"), off by default
(`VLLM_THIN_GEMM=1` enables).

---

## 1. The problem: cuBLAS is bad at M ≤ 32

A linear layer computes $Y = XW^\top$ with $X \in \mathbb{R}^{M \times K}$
($M$ = tokens this step) and $W \in \mathbb{R}^{N \times K}$. In **prefill**,
$M$ is thousands — classic compute-bound GEMM, cuBLAS is excellent. In
**decode**, $M$ is 1–32 (batch × spec-draft width). Now:

- FLOPs: $2MNK$ — tiny for small $M$.
- Bytes: $\approx 2NK$ (the weight) — *unchanged* with $M$.

So the kernel is a **matrix–vector product** in disguise: it must stream the
entire weight from HBM while doing almost no math per byte. cuBLAS's
general-purpose tiling assumes 2-D parallelism over $(M,N)$; with $M$ small
that leaves most SMs with nothing to do *unless the $K$ dimension is split
too*. The fix is **split-K**: partition the reduction dimension across many
CTAs, each computing a partial $Y$, then reduce:

$$Y = \sum_{s=0}^{S-1} X_{:,K_s} \, W_{:,K_s}^\top$$

With $S$ chosen so that (number of CTAs) ≈ (number of SMs) × occupancy, the
whole chip streams weights at full bandwidth. The reduction costs a second
pass over a small $M{\times}N$ buffer — negligible when $M$ is small.

> 📐 **Full math walkthrough:** [math_split_k_gemm.md](math_split_k_gemm.md) (with [math_roofline.md](math_roofline.md) for the why) — why output tiling leaves SMs idle at $M{=}1$, the associative-sum split, the SM-counting argument for choosing $S$, and the floating-point non-associativity contract.

> Deep dive: [CUTLASS split-K parallel GEMM docs](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) ·
> [Triton matmul tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) ·
> [salykova/what-makes-deep-learning-fast](https://github.com/salykova/what-makes-deep-learning-fast-gpu-efficient) — GEMM anatomy with the roofline math.

## 2. The implementation

| File | What's in it |
|---|---|
| [`vllm/sm80/thin_gemm/thin_gemm_v74.py`](../src/vllm/sm80/thin_gemm/thin_gemm_v74.py) | the kernel — vendored **unchanged** from vllm-sm80 ("v74" = its 74th tuning iteration; the version number is the tuning history) |
| [`vllm/sm80/thin_gemm/__init__.py`](../src/vllm/sm80/thin_gemm/__init__.py) | the custom-op wrapper: `vllm.sm80_thin_gemm`, dispatch rules, `use_ampere_thin_gemm()` |
| [`vllm/sm80/thin_gemm/warmup.py`](../src/vllm/sm80/thin_gemm/warmup.py) | pre-capture warmup: JIT-compile + allocate split-K workspaces for every live (N,K) at every CUDA-graph capture size |
| [`vllm/sm80/thin_gemm/check.py`](../src/vllm/sm80/thin_gemm/check.py) | standalone correctness/bench harness vs cuBLAS (needs an idle sm_80 card) |
| [`vllm/sm80/tuning.py`](../src/vllm/sm80/tuning.py) + [`tuning/nvidia-cmp-170hx.toml`](../src/vllm/sm80/tuning/nvidia-cmp-170hx.toml) | per-card tuning tables (this card's is an *empty* starting point — tune before trusting) |

Dispatch, wired into the generic unquantized-linear path
([`vllm/model_executor/layers/utils.py::dispatch_unquantized_gemm`](../src/vllm/model_executor/layers/utils.py)):

```python
if envs.VLLM_THIN_GEMM:
    from vllm.sm80.thin_gemm import ampere_thin_gemm, use_ampere_thin_gemm
    if use_ampere_thin_gemm():
        return ampere_thin_gemm
```

`ampere_thin_gemm` routes to the custom op only when **all** of: dtype BF16,
2-D input, no bias, $K \ge 128$, and $M \le$ `thin_max_rows` (default 32,
per-tunable); otherwise `F.linear` (cuBLAS). Two subtle guards, both
load-bearing:

1. **The M-check lives inside the custom op**, so under torch.compile the
   graph never specializes on token count — one graph serves all M
   ([18 §3](18-compilation-and-cudagraphs.md#3-shape-stability--why-the-scheduler-cares)).
2. **Calls on the MoE aux stream fall back to cuBLAS** — the kernel's split-K
   workspace is shared per device, and two streams writing one workspace would
   corrupt each other.

## 3. Correctness & benchmarking discipline

[`check.py`](../src/vllm/sm80/thin_gemm/check.py) encodes the acceptance
criteria (read its docstring — it's the spec):

- **error**: $\max|y - y_{ref}| / \max|y_{ref}|$ against an FP32 reference
  must stay within **2× of cuBLAS's own error** (split-K reduction order
  changes rounding; this bounds it).
- **determinism**: 5 repeats bitwise identical (matters for reproducible
  agent behavior and for KV/prefix-cache equality checks).
- **speed**: CUDA-graph replay of 20 launches over weights **larger than L2**
  (rotating weight sets — so neither side cheats via cache), ratio > 1 means
  the kernel wins. Shapes losing below M=32 want a tuning-table row.

Run it on an *idle* card (stop the engine first):

```bash
CUDA_VISIBLE_DEVICES=0 python -m vllm.sm80.thin_gemm.check \
    --shapes "4096,4096 11008,4096" --ms 1,2,4,8,16,24,32
```

The engine's boot log prints the live shape list
("Warmed up the sm_80 thin-M BF16 GEMM: … Shapes (N, K): […]") — paste it
into `--shapes` to benchmark exactly what the model uses.

## 4. Why this matters on sm_80 specifically

- The unquantized linears that remain (norms-adjacent projections, router
  gates, the MTP head, lm_head) are BF16 — Marlin doesn't cover them.
- Ampere's `cp.async` + big L2 (A100: 40 MB) make a well-tiled split-K
  kernel genuinely competitive where older GPUs couldn't.
- With spec decode ([13](13-speculative-decoding.md)) raising effective M,
  the crossover (`thin_max_rows`) shifts up — the tuning table is the knob.

## 5. Enabling

```bash
VLLM_THIN_GEMM=1            # off by default
VLLM_SM80_TUNING_FILE=/path/custom.toml   # optional override
```

Boot log should show `Using the sm_80 thin-M BF16 GEMM (VLLM_THIN_GEMM).`
and the warmup line listing shapes. If a shape regresses, add a row to
[`tuning/nvidia-cmp-170hx.toml`](../src/vllm/sm80/tuning/nvidia-cmp-170hx.toml)
(block sizes, split-K factor, stages — see [`vllm/sm80/tuning.py`](../src/vllm/sm80/tuning.py)
for the schema).

### Web references

- [Triton documentation](https://triton-lang.org/main/index.html) — the language the kernel is written in.
- [NVIDIA Ampere tuning guide — async copy & L2](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#device-memory-l2).
- [Split-K / Stream-K explanation](https://research.colfax-intl.com/math-of-stream-k-scheduling-for-gemms-on-gpus/) — the scheduling theory behind partitioning K.
- [vllm-sm80 origin repo (Morrowmake/vllm-cmp170hx)](https://github.com/Morrowmake/vllm-cmp170hx) — where the kernel was developed (Apache-2.0; NOTICE preserved in-tree).
