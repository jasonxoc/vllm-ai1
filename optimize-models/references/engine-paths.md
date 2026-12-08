**Required:** review `model-documentation.md`, then run each applicable setting through the Rust quickbench workflow (`quickbench.md`). Native commands below are examples; do not run multi-value Cartesian sweeps inside one quick run. Separate each setting and use bounded command mode for engine-native PP/compute probes. Draft acceptance and PP/decode are required for each executed compatible setting; show output.

# Engine-specific optimization (verify every flag against installed help)

Examples below are starting points, not validated production commands. Linux single GPU, `CUDA_VISIBLE_DEVICES=0` maps the intended physical GPU; verify UUID first. Set context and concurrency to fit. Keep environment and kernel build pinned. Use supported local model paths and do not download massive checkpoints without permission.

## vLLM

Use upstream when the model has an SM80-compatible implementation. For sparse MLA/DSA, unusual MoE/PLE or unsupported native MTP, inspect the architecture-matched `PixelML/sm80vllm` or `Morrowmake/vllm-cmp170hx` recipe (E01,E07,E08,E13); review patchset, pin exact base/queue/plugin/container and confirm model class, actual loaded quant kernel and attention backend. A stock A100-supported build is not proof of CMP correctness. No native FP8/NVFP4 execution. Never blindly force Hopper-only FlashMLA/DeepGEMM/FP8 paths.

Baseline (quant detected from model metadata; only add a compatible explicit `--quantization` when needed):
```bash
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
  --dtype bfloat16 --tensor-parallel-size 1 --pipeline-parallel-size 1 \
  --gpu-memory-utilization 0.85 --max-model-len 32768 \
  --max-num-seqs 1 --max-num-batched-tokens 2048 \
  --host 127.0.0.1 --port 8080
```
Check if checkpoint requires `half` instead of BF16. Explicitly disable prefix caching for cold tests (`--no-enable-prefix-caching` if exposed); confirm no CPU weight offload, swap/preemption or disk cache activity. Verify PLE/embeddings and draft placement. Disable multimodal input only for text-only benchmark if supported; record it.

### Dense
- Compare BF16 vs W4A16 AWQ/GPTQ Marlin vs W8A16 compatible checkpoint (same model revision and quality gate). `--quantization awq_marlin` or `gptq_marlin` only if checkpoint and installed engine support it. Verify `marlin` actually selected; generic AWQ may unpack slowly. Test W8A8 only after real library INT8 GEMM pass; compare prefill and decode separately.
- `--max-num-batched-tokens` 512/1024/2048/4096/8192/16384, `--max-num-seqs` 1/2/4/8/16/32; tune chunked prefill, compare enabled vs disabled if allowed. Larger chunks usually favor PP and can hurt TTFT/ITL under mixed traffic. Use graph vs `--enforce-eager` diagnostic, optimize supported compilation/capture sizes for observed decode batch, not default maximum. Test FP16/BF16 attention backends exposed by this model (e.g. FlashAttention/FlashInfer/Triton where SM80 support exists); validate numerical behavior. `--gpu-memory-utilization` 0.80/0.85/0.90/0.93 if measured headroom permits; no memory overcommit. Test prefix caching separately with actual repeated prefixes.

### MoE / hybrid
- Verify fused MoE actually used; compare available Marlin/MoE grouped-GEMM, Humming weight-unpack or SM80 custom low-M kernels with the same checkpoint, not assumed generic names. Profile expert dispatch, routing, permutations, scatter/gather, shared expert, GDN/SSM kernels and logits. Evaluate specialized graph captures for decode/MTP and high-batch grouped GEMM. Profile token distribution over experts, shapes and routing counts; validate routing/output exactness or quality. Prepack weights once, record extra memory, exclude startup from steady-state but report it. Sparse attention fallback must be explicit and validated; use correct patched backend if required.
- For PLE/n-gram model, ensure table is GPU allocated and row lookup GPU executed; check no lazy loading or repeated transfer. If stored FP8, verify conversion/gather implementation (not native FP8 MMA).
- Tune scheduling budgets as above; compare with 8192 scheduled tokens as a hypothesis from Qwen4 CMP recipe, not universal. Large prefill can activate more experts and strain memory/workspace; measure peak.
- Native MTP: verify model support and syntax (`--speculative-config` JSON often accepts method `mtp` and `num_speculative_tokens` but exact schema is version/model dependent). Try 1/2/3/4/5/6/8 plus off. For EAGLE/DFlash/DSpark use matching draft and patch only; measure accepted tokens per verification and TTFT. No speculation if acceptance or concurrency makes it slower. Quantize draft separately, avoid extra host transfers.

## SGLang

Use the official `sglang` project (not a slang language tool). Select model implementation and kernel compatible with SM80. Use an isolated environment, pinned torch/CUDA/sgl-kernel versions; verify that model-specific attention and MoE kernels support sm80. Inspect `python -m sglang.launch_server --help` and startup logs.

```bash
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server \
  --model-path "$MODEL" --dtype bfloat16 --tp-size 1 \
  --context-length 32768 --mem-fraction-static 0.80 \
  --chunked-prefill-size 2048 --max-running-requests 1 \
  --host 127.0.0.1 --port 8080
```
For cold runs disable radix/prefix cache if supported (`--disable-radix-cache`); verify no reuse. Test static fraction 0.75/0.80/0.85/0.90 after checking free memory, graph buffer and activations. `--chunked-prefill-size` 512/1024/2048/4096/8192/16384, `--max-running-requests` 1/2/4/8/16/32. Tune `--max-prefill-tokens`, `--max-total-tokens`, `--cuda-graph-max-bs` or explicit capture sizes if provided. A larger static fraction can increase KV capacity but starve activation buffers. Compare graph disable only for diagnosis; separately test supported overlap scheduler, prefill scheduling and radix cache reuse. Attention backend choices (`--attention-backend`, prefill/decode overrides if exposed) must be version/architecture compatible. Record token usage and cache hits, not just memory reported by nvidia-smi.

### Dense
- Test BF16, W4A16 supported Marlin/GPTQ/AWQ (metadata plus actual backend), W8A16, opt-in W8A8. E02/E03 show actual W8A8 SGLang on CMP, but do not establish that it beats W4A16 on Jamie's card. Baseline FP16/BF16 KV; compressed KV requires verified conversion path and quality.
- For MTP-enabled models, use documented model-specific speculative algorithm; common implementations use `--speculative-algorithm EAGLE`, `--speculative-num-steps`, `--speculative-eagle-topk`, `--speculative-num-draft-tokens`, but verify exact combination and draft requirements. Begin topk=1, vary steps/depth respecting method constraints. Compare no spec, native MTP, external compatible drafter and n-gram where supported. Measure TTFT as well as output speed; published SGLang MTP increases TTFT. Avoid mixing algorithm settings or assuming a particular EAGLE checkpoint works for every model.

### MoE / hybrid
- Discover `--moe-runner-backend` / dispatch or expert-parallel choices in installed help; compare Triton vs fused Marlin or other supported SM80 implementations. Do not select `deep_gemm`/Hopper-only kernels or enable all-to-all for one GPU. Log fallback kernels, expert histogram, active experts, shared-expert fusion, prefill vs decode shapes. Profile recurrent cache allocation for hybrid models; model-specific cache settings are not universal.
- Tune graph capture sizes and overlap separately, especially speculative verification. Test chunk size x concurrency (expert grouping changes); if MTP unavailable on model/backend, log unsupported rather than force. Radix cache only helps real prefix reuse; verify state correctness under eviction. For high concurrency check preemption, starvation and p95 ITL.

## llama.cpp

Baseline native build, then compare separate build directories for the three matrix multiplication dispatch options. Capture exact git SHA, CMakeCache and `llama-server --help`. No CPU expert offload or unified memory.
```bash
cmake -S . -B build-sm80 -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_CUDA_FORCE_CUBLAS=OFF
cmake --build build-sm80 -j "$(nproc)"
```
Repeat with only `GGML_CUDA_FORCE_CUBLAS=ON` or only `GGML_CUDA_FORCE_MMQ=ON`. If available test `GGML_CUDA_GRAPHS` on/off, `GGML_CUDA_GRAPH_OPT` and supported `GGML_CUDA_CUBLAS_COMPUTE_TYPE` runtime override independently. Check source and cmake cache; no unrecognized variables. `GGML_CUDA_FA_QUANTS` (all or specific pairs) is needed for unsupported mixed K/V combos; watch fallback warnings. CUDA build tuned for SM80, not 128. Avoid old locked-card patches unless microbenchmark demonstrates persistent compute restriction.

```bash
unset GGML_CUDA_ENABLE_UNIFIED_MEMORY
CUDA_VISIBLE_DEVICES=0 ./build-sm80/bin/llama-server \
  -m "$MODEL" -ngl all --split-mode none --fit off \
  --flash-attn on -c 32768 -b 2048 -ub 128 \
  --cache-type-k f16 --cache-type-v f16 --parallel 1 \
  --host 127.0.0.1 --port 8080
```
If `all` is unsupported use numeric layer count exceeding actual model layers, check logs. Fit and other flags vary by version. Verify embeddings, output head, experts, KV/recurrent state and draft fully resident. Some small CPU inputs are expected, but no large tensor fallback. If model has lazy PLE, inspect loader precedence and supported `--lazy-mode off`, `--ple` and tensor override syntax; for Qwen4-like models `--override-tensor '^(token_embd|per_layer_token_embd)\.=CUDA0'` is a candidate, not universal. Verify exact tensor names and placement, including separate shards and any lazy table. Learned n-gram embedding ≠ speculative ngram lookup. Avoid host offload even when loading fails; instead adjust context or quant explicitly with approval.

### Dense
- Compare Q4_0/Q4_K_M/other quality-matched Q4, Q5/Q6, BF16/F16 where fit; Q8_0 experimental. Measure PP and TG for auto/cuBLAS/MMQ; FP16 may win PP despite slow TG (E04). Repacking may improve storage/layout; benchmark `--repack`/`--no-repack` only if supported. Flash Attention on/off, FP16/BF16 vs Q8/Q4 KV, batch 512–8192, physical ubatch grid around 128 SM (see SKILL.md), graph on/off, CPU threads 1/2/4/8 with affinity/NUMA if useful. Check `-c` is total or per sequence in installed version, and maintain same actual per-sequence context when comparing concurrency.
- Synthetic baseline use `llama-bench` for PP and TG (verify help), e.g. `-p 512,2048,8192 -n 0 -b 4096 -ub 96,112,120,127,128,129,136,144,160,256,512,1024,2048,4096 -r 5 -o json`. Run separately with `-p 0 -n 256` for synthetic TG. These are not real speculative benchmarks. Real server SPEED-Bench / matched corpus for MTP or n-gram; never infer draft speed from llama-bench alone.

### MoE / hybrid
- Same grid, plus profile `MUL_MAT_ID` / MoE dispatch, per-expert matmul shapes, routing/top-k, gather, permute, shared expert fusion, attention/recurrent graph and output logits. If forcing cuBLAS/MMQ doesn't alter expert kernels, say so. Test architecture-specific upstream improvements, then reviewed CMP fork patches if relevant (E09). Use a reduced synthetic layer harness for kernel validation; full model is mandatory for final numbers. Avoid CPU experts, `--cpu-moe`, `--n-cpu-moe` and lazy table. Test cache precision by context, and inspect recurrent state rollback with speculation.
- For native MTP use installed `--spec-type draft-mtp`, external `--spec-draft-model`, `--spec-draft-ngl all`, `--spec-draft-n-max` only if supported; embedded or separate matching head. Try depth 1–8 and off; adaptive MTP / ngram-mod if installed, and measure code vs prose. Test `--backend-sampling` if exposed, and verify sampler equivalence. Test concurrency after single-slot MTP passes. Never use flags merely because a different commit supported them.

## Multi-card optional path

Not the default; use only if requested or model cannot fit. CMP normally lacks NVLink; measure PCIe generation/width, P2P access and NCCL bandwidth. With slow PCIe start pipeline/layer split (vLLM PP, SGLang supported PP, llama.cpp layer split), balance memory/attention/expert layer time, compare replicas for independent requests. TP/EP can win on verified faster links and supported whole-expert communication, but all-reduce/all-to-all can swamp compute. Do not assume `nvidia-smi topo` alone proves P2P. Record worst rank link width and inter-GPU traffic under load. Validate output and stability at real context and concurrency; reject misleading partial scaling.
