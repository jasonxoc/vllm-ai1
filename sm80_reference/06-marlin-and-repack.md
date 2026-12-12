# 06 · Marlin — the sm_80 workhorse kernel, and its repack pipeline

[← index](README.md) · prev: [05 · Quantization fundamentals](05-quantization-fundamentals.md) · next: [07 · Pipeline parallelism](07-pipeline-parallelism.md)

**Marlin** is the mixed-precision GPU kernel that makes INT4/INT8/FP8 weights
fast on Ampere-class hardware. Three patches in this build center on it:
[p0001](patches/0001-torch-fallback-marlin-repack.md) (torch fallback when the
compiled repack kernel crashes on sm_80), [p0002](patches/0002-marlin-repack-staged.md)
(host-RAM hygiene during repack), and [p0020](patches/0020-fp8-moe-marlin-compiled-repack.md)
(FP8 MoE: keep the compiled repack, drop the slow CPU fallback). To understand
them you need to know what Marlin is and what "repack" means.

---

## 1. What Marlin is and why it exists

A quantized GEMM wants to: read 4-bit weights from HBM, dequantize them in
registers/shared memory, and feed 16-bit operands to the tensor cores. The
challenge is *pipelining*: tensor-core math is so fast on Ampere that the
kernel must perfectly overlap weight loads, dequantization, and MMA
instructions or it won't hit the bandwidth roofline.

Marlin (Frantar et al., 2024 — [paper arXiv:2404.02044](https://arxiv.org/abs/2404.02044),
[blog: "Marlin — Mixed Precision Auto-Regressive Parallel Inference on
GPUs"](https://dash.cs.washington.edu/...), [repo: IST-DASLab/marlin](https://github.com/IST-DASLab/marlin))
achieves near-roofline W4A16/W8A16 (and via emulation, FP8-A16) GEMM on
`sm_80`–`sm_90` by:

1. **Offline weight permutation** — weights are stored in exactly the layout
   the kernel's shared-memory staging wants (this is the *repack*).
2. A 4-stage software pipeline (`cp.async` loads → register double-buffer →
   dequant → `mma.sync`) sized so dequant latency hides behind loads.
3. Exploiting sm_80's `cp.async` and 16×16-tile MMA shapes; no sm_90-only
   features required — which is why it's *the* kernel for CMP 170HX.

The variants vLLM uses: `gptq_marlin` (W4/W8 A16 GPTQ,
[`csrc/quantization/gptq_marlin`](../src/csrc/quantization/marlin/)),
`marlin_fp8` (FP8 weights, BF16 compute — the only sane FP8 path on Ampere,
[`csrc/quantization/fp8/nvidia/marlin/`](../src/csrc/quantization/w8a8/fp8/)),
and FP4 variants for MXFP4 checkpoints.

```mermaid
flowchart LR
    subgraph offline["Load time (once)"]
        g["GPTQ qweight<br/>(4-bit packed, row-major groups)"] -->|"repack:<br/>unpack → 16×16 tile permute<br/>→ wperm gather → repack"| m["Marlin layout<br/>int32 [K/16, N·16/8]"]
    end
    subgraph runtime["Every decode step"]
        x["activations BF16"] --> k["marlin GEMM kernel<br/>cp.async → dequant → mma.sync"]
        m --> k
        k --> y["output BF16"]
    end
```

## 2. The repack, in code

Patch [p0001](patches/0001-torch-fallback-marlin-repack.md) adds
`_gptq_marlin_repack_torch` to
[`vllm/_custom_ops.py`](../src/vllm/_custom_ops.py) — a bit-exact PyTorch
reimplementation of the CUDA repack op. It is the clearest possible
description of the layout transform; the four steps, verbatim from the code:

```python
# 1. UNPACK: int32 row j holds 8 (w4) 4-bit values, LSB first
q_w[i::pack_factor, :] = (q >> (num_bits * i)) & mask        # [k, n]

# 2. MARLIN 16x16 TILE PERMUTE — the kernel reads a 16(row)×16(col) tile
#    as 16 consecutive rows of the staged shared-memory buffer
q_w = (q_w.reshape(k // tile, tile, n // tile, tile)
         .permute(0, 2, 1, 3)
         .reshape(k // tile, n * tile))

# 3. FIXED WEIGHT INTERLEAVE — table shared with the compiled kernel
#    (marlin_utils_test.get_weight_perm) so the MMA fragments line up
wperm = get_weight_perm(num_bits)
q_w = q_w.reshape(-1, wperm.numel())[:, wperm].reshape(k // tile, n * tile)

# 4. REPACK to int32, LSB first, pack_factor columns per word
out |= q_w[:, i::pack_factor] << (num_bits * i)
```

**Why does this exist as a patch?** The compiled `_C.gptq_marlin_repack`
kernel *illegal-memory-accesses on sm_80 in this build* (documented in the
patch docstring, referencing `syv-ai/qwen38-27b-rtx3090#27`: an 8-bit W8A16
repack faulted at target load; the 4-bit one faulted in the DFlash2 drafter
load after a W8 target — `Xid 31 GRAPHICS VIRT_WRITE`, surfacing at the next
API call). Xid 31 is the driver's "GPU memory fault" report — see
[NVIDIA Xid errors doc](https://docs.nvidia.com/deploy/xid-errors/index.html).
The fallback dodges a second sm_80-specific problem too: it computes the
permute on the **CPU** in int64, because ~GB-scale int64 intermediates on the
GPU "churn VMM mappings under high device occupancy and trip Xid 31
REGION_VIOLATION". One H2D copy at the end.

Cost/benefit: the torch fallback costs minutes of CPU time at load; the FP4
MoE path keeps the compiled kernel (`allow_torch_fallback=False`, since CPU
repack of gpt-oss-120b-scale expert stacks took ~8.5 min), with
`VLLM_FP4_MARLIN_TORCH_REPACK=1` to force it back. Debug hooks:
`SYV_DEBUG_REPACK=1` prints stage markers; `VLLM_FP4_MARLIN_TORCH_REPACK=1` /
`VLLM_FP8_MOE_MARLIN_TORCH_REPACK=1` override the defaults.

## 3. Patch 0020 — FP8 MoE: the inverse decision

By the time of [p0020](patches/0020-fp8-moe-marlin-compiled-repack.md),
patch 0001's blanket default had the **FP8 MoE** path (`num_bits=8` experts,
[`marlin_utils_fp8.py`](../src/vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py))
taking the CPU fallback: ~3.5 minutes per load on Qwen4-35B-A3B FP8 (40
layers × experts). The 8-bit repack turned out *not* to trigger the sm_80
crash in this configuration, so p0020 flips the default back to the compiled
kernel and makes the CPU path opt-in:

```python
marlin_qweight = ops.gptq_marlin_repack(
    b_q_weight=qweight, size_k=size_k, size_n=size_n, num_bits=8,
    allow_torch_fallback=os.environ.get("VLLM_FP8_MOE_MARLIN_TORCH_REPACK") == "1",
)
```

The two paths are verified **bit-identical** by
[`local/check_fp8_moe_repack.py`](../local/check_fp8_moe_repack.py) — run it
after any change to either path; equivalence is what makes the choice purely
a speed decision.

## 4. Patch 0002 — repack on a 32 GiB host

The torch fallback repacks on CPU, and even the compiled path leaves the
caching allocator holding large blocks. Loading a 176 GB checkpoint on a host
with 32 GiB RAM thrashes the page cache/OOM-kills otherwise.
[p0002](patches/0002-marlin-repack-staged.md) adds `VLLM_MARLIN_REPACK_STAGED=1`
in [`process_weights_after_loading`](../src/vllm/model_executor/model_loader/utils.py):
between quantized modules, `gc.collect()` + `torch.cuda.empty_cache()` so peak
host RSS stays bounded. Cheap, one-line-ish, load-time-only.

```mermaid
flowchart TD
    m1["module i: repack (CPU int64 scratch)"] --> gc1["gc.collect()<br/>empty_cache()  ← p0002"]
    gc1 --> m2["module i+1: repack"] --> gc2["gc.collect() …"]
    gc2 --> done["load complete —<br/>host RSS never peaked above one module"]
```

## 5. Where Marlin lives in this tree

| Thing | Path |
|---|---|
| Torch fallback repack (p0001) | [`vllm/_custom_ops.py`](../src/vllm/_custom_ops.py) — `_gptq_marlin_repack_torch` |
| Repack reference layout | [`vllm/model_executor/layers/quantization/utils/marlin_utils.py`](../src/vllm/model_executor/layers/quantization/utils/marlin_utils.py) (+ `marlin_utils_test.py` for `get_weight_perm`) |
| FP8 MoE repack (p0020) | [`vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py`](../src/vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py) |
| FP4 MoE repack | [`vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py`](../src/vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py) |
| CUDA kernels | [`csrc/quantization/gptq_marlin/`](../src/csrc/quantization/marlin/), [`csrc/quantization/fp8/`](../src/csrc/quantization/w8a8/fp8/) |
| W4A16 MTP draft head (p0009) | [`vllm/models/qwen4_exp/nvidia/mtp.py`](../src/vllm/models/qwen4_exp/nvidia/mtp.py) — the drafter loads its own Marlin `lm_head` |
| Equivalence checker | [`local/check_fp8_moe_repack.py`](../local/check_fp8_moe_repack.py) |

### Web references

- [Marlin paper (arXiv:2404.02044)](https://arxiv.org/abs/2404.02044) — the pipelining design, roofline results on A100.
- [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) — reference kernels + the `marlin_permute_weights`/`get_weight_perm` functions the torch fallback mirrors.
- [NVIDIA Xid errors](https://docs.nvidia.com/deploy/xid-errors/index.html) — what Xid 31 (memory page fault) means; read alongside the p0001 docstring.
- [CUDA `cp.async` / async copy](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#async-copy) — the load-pipelining primitive sm_80 introduced.
- [vLLM quantized-kernel support](https://docs.vllm.ai/en/latest/features/quantization/index.html) — which Marlin variants exist upstream.
