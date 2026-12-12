# Patch registry — one doc per patch

[← back to index](../README.md)

The 20 patches in [`../../patches/`](../../patches/) applied in numeric order
onto upstream vLLM at [`BASE`](../../BASE) (`70d00f8b31…` ≈ v0.34.0rc0). Each
doc below follows the same shape: **what / why / how / sm_80 relevance /
verification / links**.

| # | Patch file | One-liner | Chapter |
|---|---|---|---|
| [0001](0001-torch-fallback-marlin-repack.md) | `0001-Torch-fallback-for-GPTQ-FP-Marlin-weight-repack.patch` | Bit-exact CPU torch repack of Marlin W4/W8 weights when the CUDA kernel faults on sm_80 | [06](../06-marlin-and-repack.md) |
| [0002](0002-marlin-repack-staged.md) | `0002-VLLM_MARLIN_REPACK_STAGED-free-host-RAM-between-modu.patch` | `VLLM_MARLIN_REPACK_STAGED=1`: GC + allocator-cache release between modules so 32 GiB hosts load 176 GB checkpoints | [04](../04-model-loading.md) |
| [0003](0003-skip-other-pp-stage-weights.md) | `0003-Skip-weights-of-other-pipeline-stages-before-reading.patch` | PP ranks read only their own layer slab (and skip `mtp.*` off the last stage) | [07](../07-pipeline-parallelism.md) |
| [0004](0004-allow-pp-with-ple.md) | `0004-Allow-PP-1-with-PLE-when-placement-is-valid.patch` | Allow PP>1 with PLE when every PLE layer is on rank 0 (vllm#54709) | [09](../09-ple-ngram-embeddings.md) |
| [0005](0005-ple-ssd-offload.md) | `0005-PLE-SSD-offload.patch` | Serve the 95 GiB PLE table from NVMe: `PLESSDTable`, Linux AIO helper, prompt prefetch, eager graph breaks | [10](../10-ssd-offload.md) |
| [0006](0006-autoround-gptq-moe-routing.md) | `0006-AutoRound-GPTQ-MoE-routing-fixes.patch` | MoE routing under AutoRound/GPTQ: honor `modules_to_not_convert`, per-expert INC config, MTP layer-id remap | [05](../05-quantization-fundamentals.md) |
| [0007](0007-int8-fp8-kv-cache-qsa.md) | `0007-INT8-FP8-per-token-head-KV-cache-on-the-QSA-path.patch` | INT8/FP8 per-token-head KV cache on the QSA path; fp32 scale caches with CoW tracking | [11](../11-kv-cache-and-caching.md) |
| [0008](0008-abliteration.md) | `0008-Runtime-refusal-abliteration-QWEN38_ABLITERATION.patch` | `QWEN38_ABLITERATION`: project the refusal direction out of every residual writer at runtime | [21](../21-abliteration.md) |
| [0009](0009-w4a16-mtp-draft-head.md) | `0009-Optional-W4A16-MTP-draft-head-VLLM_MTP_DRAFT_HEAD_PA.patch` | `VLLM_MTP_DRAFT_HEAD_PATH`: drafter keeps its own Marlin W4A16 lm_head (skips a 1.27 GiB BF16 GEMV per draft step) | [13](../13-speculative-decoding.md) |
| [0010](0010-aux-hidden-state-taps.md) | `0010-Aux-hidden-state-taps-for-DFlash-EAGLE3-drafters.patch` | Expose intermediate hidden states (PP-carried) for DFlash/EAGLE3 drafters; `method=dflash` | [13](../13-speculative-decoding.md) |
| [0011](0011-mtp-ngram-lookup-frontend.md) | `0011-MTP-n-gram-lookup-front-end-backport-of-60615.patch` | `ngram_lookup`: single-request drafting by copying earlier n-gram matches; skip MTP on hit | [13](../13-speculative-decoding.md) |
| [0012](0012-spec-pad-mamba-splits-mixed-prefill.md) | `0012-Spec-decode-padding-Mamba-aligned-splits-mixed-prefi.patch` | Scheduler: C2 spec-pad guard for hybrid state, C5 Mamba-grid splits, D2 mixed-prefill cap | [14](../14-scheduling.md) |
| [0013](0013-pp-align-skew-probe.md) | `0013-PP-align-skew-probe-VLLM_PP_SKEW_PROBE.patch` | `VLLM_PP_SKEW_PROBE=1`: diagnostic per-rank step/row logging | [07](../07-pipeline-parallelism.md) |
| [0014](0014-thinking-tags-reasoning-fallback.md) | `0014-Thinking-tags-reasoning-field-fallback-x-api-key-aut.patch` | A1 think-tag → `enable_thinking`; A2 reasoning-field fallback; `x-api-key` auth | [15](../15-openai-serving.md) |
| [0015](0015-sm80-thin-m-bf16-gemm.md) | `0015-sm80-Thin-M-BF16-GEMM-for-unquantized-linears-VLLM_T.patch` | `VLLM_THIN_GEMM=1`: vendored Triton split-K BF16 GEMM for M ≤ 32 unquantized linears | [20](../20-sm80-thin-gemm.md) |
| [0016](0016-nemotronh-vl-pp.md) | `0016-Model-NemotronH-VL-pipeline-parallel-SupportsPP.patch` | NemotronH-Nano-VL: `SupportsPP`, MM weights on first stage, nested `mtp.*` recognized | [07](../07-pipeline-parallelism.md) |
| [0017](0017-mistral-eagle-under-pp.md) | `0017-Mistral-Large-3-Small-4-EAGLE-under-pipeline-paralle.patch` | Mistral L3/Small-4 EAGLE drafter fixed for PP>1 (four sub-fixes) | [13](../13-speculative-decoding.md) |
| [0018](0018-mistral-parser-pydantic-warnings.md) | `0018-Mistral-parser-silence-Pydantic-serializer-warnings-.patch` | `warnings=False` on the tool-grammar dump (rendered history ≠ request schema) | [17](../17-structured-output.md) |
| [0019](0019-ignore-repeated-signals-teardown.md) | `0019-Engine-Ignore-repeated-SIGTERM-SIGINT-during-engine-.patch` | Ignore repeated SIGTERM/SIGINT during engine-core teardown; restore defaults after | [19](../19-engine-processes.md) |
| [0020](0020-fp8-moe-marlin-compiled-repack.md) | `0020-sm80-FP8-MoE-Marlin-use-compiled-repack-opt-in-torch.patch` | FP8 MoE Marlin: compiled repack by default (CPU fallback was 3.5 min), opt-in via env | [06](../06-marlin-and-repack.md) |

## How patches are applied

```sh
git clone https://github.com/vllm-project/vllm src
git -C src checkout -b local-patches "$(cat BASE)"
for p in patches/*.patch; do git -C src apply --index "$PWD/$p"; done
git -C src commit -qm "ai0 patches 0001-0020"
```

(from [../README.md](../../README.md#rebuild)). Patches are plain `git format-patch`
output — `git -C src show <sha>` shows any applied patch in context, since
each was committed individually on the `local-patches` branch.

## Conventions you'll see inside patches

- **Marker comments** tie code to its patch: `Asgard patch D1`, `Asgard patch
  C2/D2`, `PATCH (vllm#54709)`, `PATCH #16 (kv_int8_qsa)`, `[sm80]`. Grep the
  tree for these.
- **Env-var opt-ins** dominate: `VLLM_*` for engine behavior,
  `QWEN38_ABLITERATION`, `SYV_DEBUG_REPACK`. Defaults preserve upstream
  behavior unless noted (p0001's torch fallback was the exception — later
  narrowed by p0020).
- **Provenance**: several patches are backports/ports of upstream PRs
  (#60615 in p0011) or third-party repos (AlexBrandes/vllm, Morrowmake/
  vllm-cmp170hx, xris99's c407051, syv-ai issue #27), always credited in the
  patch body.
