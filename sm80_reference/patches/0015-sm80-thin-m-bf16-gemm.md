# Patch 0015 — [sm80] Thin-M BF16 GEMM for unquantized linears (VLLM_THIN_GEMM)

[← patch registry](README.md) · [20 · Thin GEMM](../20-sm80-thin-gemm.md)
Patch: [`0015-sm80-Thin-M-BF16-GEMM-for-unquantized-linears-VLLM_T.patch`](../../patches/0015-sm80-Thin-M-BF16-GEMM-for-unquantized-linears-VLLM_T.patch) (~1 800 lines, new `vllm/sm80/` package)
Files: new [`vllm/sm80/`](../../src/vllm/sm80/) (`thin_gemm/thin_gemm_v74.py` 1041, `check.py`, `warmup.py`, `tuning.py`, `tuning/nvidia-cmp-170hx.toml`, `NOTICE`), plus `setup.py`, `envs.py`, `layers/utils.py`, `warmup/kernel_warmup.py`.

## What

`VLLM_THIN_GEMM=1`: unquantized BF16 linears with M ≤ 32 (tokens), K ≥ 128,
no bias, 2-D go through a vendored **Triton split-K kernel**
(`vllm.sm80_thin_gemm` custom op) instead of cuBLAS/`F.linear`. M-check lives
*inside* the op so torch.compile never specializes on token count. MoE aux
stream falls back to cuBLAS (shared split-K workspace). Warmup JIT-compiles
and preallocates workspaces for every live (N,K) × CUDA-graph capture size
before capture. Off by default.

## Why

Decode GEMMs are matrix-vector products: cuBLAS leaves most of the 100+ SMs
idle at tiny M. Split-K parallelizes the reduction so all SMs stream weights
at full bandwidth — on a card where decode *is* bandwidth. Vendored unchanged
from Morrowmake/vllm-cmp170hx ("vllm-sm80", Apache-2.0, NOTICE preserved);
"v74" is its 74th tuning iteration.

## How

Dispatch hook in
[`layers/utils.py::dispatch_unquantized_gemm`](../../src/vllm/model_executor/layers/utils.py);
warmup hook in
[`warmup/kernel_warmup.py`](../../src/vllm/model_executor/warmup/kernel_warmup.py);
per-card tuning tables in [`vllm/sm80/tuning/`](../../src/vllm/sm80/tuning/)
(the CMP 170HX table starts empty — tune before trusting).

## sm_80 relevance

**This is the sm_80 patch.** Ampere `cp.async` + large L2 make the split-K
design viable; the check harness targets exactly this card.

## Verification

`python -m vllm.sm80.thin_gemm.check` on an idle card: error within 2× of
cuBLAS vs FP32 reference, 5-run bitwise determinism, CUDA-graph speed ratio >
1 over rotating >L2 weights. Shapes from the boot log's warmup line.

## References

- Chapter: [20 · Thin GEMM](../20-sm80-thin-gemm.md) (full math + workflow).
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) · [Stream-K explainer](https://research.colfax-intl.com/math-of-stream-k-scheduling-for-gemms-on-gpus/).
