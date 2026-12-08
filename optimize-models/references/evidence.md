# Evidence ledger — 2026-12-08

The following are measured reports, not new benchmarks on Jamie's card. Most CMP experiments were on 64 GiB/70–74-SM or 40 GiB configurations, and some on multiple cards. The sources are distinct documents and projects, not necessarily independent researchers or replications. Match context, output length, sampling, quantization, driver, power, SM count, and link before drawing causal conclusions. Do not combine speedup ratios. Numbers are summarized from the linked sources.

## Experiments (16 case rows, including one related CMP and one transferable kernel case)

| ID | Experiment and result | Optimization lesson | Evidence limits / source |
|---|---|---|---|
| E01 | Qwen4-35B-A3B, 1×64 GiB CMP, optimized SM80 vLLM: median decode 107.36 → 182.70 t/s; c16 827.04 → 1050.74 t/s; reported 4K PP 9231 t/s | GPU PLE row gather, prepack MoE weights, specialize low-M GEMM and graphs, test 8192-token scheduler budget and MTP depth 2 | Multi-change optimization; llama.cpp comparison different quant; 140 W cap; S01 |
| E02 | Qwen3.6-27B dense W8A8, SGLang, original 8 GB unlocked 64 GiB: end-to-end output 42.15 → 116.29 t/s at 1024 in/8192 out with MTP | MTP can dramatically improve long outputs, even on a working W8A8 path | Three requests per cell; MTP raises TTFT; not pure decode; S02 |
| E03 | Same SGLang study, 10 GB SKU unlocked 40 GiB: 41.62 → 90.26 t/s | Tune speculative acceptance and kernel implementation on actual card | Not a controlled cross-card hardware comparison; S02 |
| E04 | Qwen3.6-27B single card llama-bench: BF16 pp512 1801 vs Q4_K_M 918; tg128 24.59 vs 36.80 | Quantization can slow PP while improving decode; separate objective functions | Community report, not all runtime details available; S03 |
| E05 | Qwen3.6-27B ik_llama UD-Q8_K_XL, same 40 GB card Gen1→Gen2 x4: pp2048 328.8→449.4; tg512 37.7→40.1 | Measure real PCIe link and host traffic; Q8 loads and runs on some kernels | Different SKU; community report; S03 |
| E06 | Qwen3.8-27B W4A16 + DFlash2 k7, vLLM, single 64 GiB CMP, across 3 cards: mean 136.38 t/s at 256 output, 122 at 900; PP 1946 | Compare native MTP with supported block drafting; fix output length | 180 W, no matched quant comparison to other engines; S04/S05 |
| E07 | GLM-5.3-Flash AWQ PP4 vLLM, one PCIe link retrained x8→x1: TP4 70.5→14.4 t/s; PP4 60.8 t/s on degraded box | Prefer pipeline on slow links; inspect worst rank | Four cards, sparse MLA patch and topology-specific; S05 |
| E08 | GLM-5.3-Flash PP4, MTP depth 2/3/5/7: sampled medians 56.54/67.91/51.26/38.13 t/s | Optimize verification cost, not max accepted length alone; k3 won this median | Same study, model-specific; S05 |
| E09 | Qwen3.8-Flash-Next 125B/6B active, four 40 GB cards, llama.cpp fork: 70K decode 27–45→58–70; prefill 159–186→102 sec | Profile CUDA graph, model-specific kernels and scheduling; reduced-layer harness then production validation | Several patches, not single-variable; 4× Gen2 without P2P; S06 |
| E10 | Related CMP 100-210, 68 SM: pp512 FA on 380.96→1159.39 using physical ubatch 56 | Sweep near SM count, plus broad controls; possible cliff | Not 170HX; not established for 128 SM; S07 |
| E11 | Qwen3.8 Flash Next on 2 CMP, vLLM TP2 whole-expert parallel: 349.7 single, 1937 aggregate at c128, PP 4696 | When link is genuinely faster, benchmark whole-expert parallelism; don't universally forbid TP | Different checkpoint, two cards Gen2 x16, MTP; no causal A/B; S03 |
| E12 | Qwen3.6 27B vLLM/SGLang user sweep: 16K c4 total 300 vs 261 t/s, c1 93 vs 81 | Real context/concurrency ladders, verify limits and sampling | User report with engine-specific configs; S08 |
| E13 | DeepSeek V4 Flash, 3×64 GB PP3 vLLM DSpark: ~80.95 avg vs 55.8 without draft | Test pipeline layer balance and draft depth for large MoE | Community recipe, not single-card; S03 |
| E14 | MARLIN A10 large GEMM, INT4 weights × FP16: near 3.9x vs FP16 up to batch 16–32 | Use packed W4A16 kernel rather than naive unpack | Kernel-level on different SM80 GPU, not end-to-end LLM; S09 |
| E15 | Qwen2.5-72B AWQ multi-card Gen1 x4, TP2 vs pipeline: PP 2.3–2.8x worse despite ~23% decode improvement | Select topology based on actual workload; PP and decode objectives may conflict | Slow link and community report; S10 |
| E16 | Qwen3.8-27B, single-card comparison: vLLM + DFlash2 138.6 t/s vs Ninfer MTP 38.16 t/s (no spec 29.95) | A specialized engine or higher clock alone is not proof of speed; negative results matter | Different drafting methods and runtime; S01/S05 |

Additional negative evidence: Qwen4 optimized vLLM reported FP8 KV storage on SM80 in S01 (software path, not native FP8 MMA); older docs say no FP8 KV support. Treat it as engine-specific, not universal. S12 reports raw INT8 MMA ~335 TOPS but library ~44.1 TOPS on older unlock; S11 also records successful W8A8 serving. S23 reports certain large llama.cpp microbatch/context combinations causing Xid faults; do not repeat known failing configs on a production device. S24 documents 128 SM exposed with driver override on 8 GB glitch variant; it does not prove Jamie's card stable. S25 records nine of ten 8 GB specimens with working 80 GiB in one research report; displayed SM example is 124, not 128. The user's card is reported 128 SM and must be locally verified. The older GitHub wiki and updated cmp.wiki differ because of different snapshot dates and unlock methods.

## Source register (25 documents)

- S01 — [PixelML club-170hx, December 4 Qwen4 and other experiments](https://github.com/PixelML/club-170hx), direct community benchmark repository; source for E01/E16.
- S02 — [Ciender CMP SGLang Qwen3.6 benchmark](https://github.com/Ciender/CMP-170HX-SGLang-Qwen3.6-Benchmarks/blob/main/README.md), direct benchmark, E02/E03.
- S03 — [CMP Wiki benchmark matrix](https://cmp.wiki/wiki/Benchmarks), community aggregation, E04/E05/E11/E13; trace linked original recipes when reproducing.
- S04 — [PixelML reproducible notebooks](https://github.com/PixelML/club-170hx/blob/main/recipes/README.md), exact recipe layout and DFlash2 result.
- S05 — [PixelML detailed benchmark ledger](https://github.com/PixelML/club-170hx/blob/main/docs/BENCHMARKS.md), E06–E08/E16, includes negative and revised results.
- S06 — [segmond 170hx-qwen-flash-llama.cpp](https://github.com/segmond/170hx-qwen-flash-llama.cpp/blob/main/README.md), direct patch project, E09.
- S07 — [Consensus-Protocol tuning](https://github.com/Consensus-Protocol/cmp170hx/blob/main/docs/operations/tuning.md), E10, power and tuning context.
- S08 — [club-3090 issue 1537](https://github.com/noonghunna/club-3090/issues/1537), direct user sweep, E12.
- S09 — [IST-DASLab MARLIN](https://github.com/IST-DASLab/marlin), mixed precision kernel measurements, E14.
- S10 — [Consensus-Protocol LLM inference](https://github.com/Consensus-Protocol/cmp170hx/blob/main/docs/operations/llm-inference.md), E15 and older performance data.
- S11 — [CMP Wiki quantization](https://cmp.wiki/wiki/Quantization_on_the_170HX), divergent INT8 evidence and engine-specific support.
- S12 — [Consensus-Protocol hardware overview](https://github.com/Consensus-Protocol/cmp170hx/blob/main/docs/hardware/overview.md), direct MMA/library distinction.
- S13 — [CMP Wiki engine implementations](https://cmp.wiki/wiki/Engines), patch/plugin provenance and model support.
- S14 — [PixelML SM80 lessons](https://github.com/PixelML/club-170hx/blob/main/docs/LESSONS.md), kernel compatibility and failure modes.
- S15 — [vLLM quantization hardware matrix](https://docs.vllm.ai/en/latest/features/quantization/index.html), upstream hardware support, not CMP-specific proof.
- S16 — [vLLM optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization/), scheduler/cache/graph tuning.
- S17 — [vLLM serve CLI](https://docs.vllm.ai/en/stable/cli/serve/), upstream version-dependent flags.
- S18 — [SGLang hyperparameter tuning](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx), static pool and scheduler guidance.
- S19 — [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), MMQ/cuBLAS and FA compile settings.
- S20 — [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), flags and API.
- S21 — [llama.cpp llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md), synthetic bench syntax.
- S22 — [llama.cpp SPEED-Bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/bench/speed-bench/README.md), real speculative benchmarks.
- S23 — [CMP Wiki known bad combinations](https://cmp.wiki/wiki/Known_bad_combinations), fault avoidance.
- S24 — [CMPGlitch fuse research archive](https://cmp.wiki/wiki/CMPGlitch_fuse_research_archive), 128-SM report with driver override.
- S25 — [CMP Wiki 80 GiB unlock news](https://cmp.wiki/news/cmp-170hx-news-november-11-2026-kate-80gb-unlock/), hardware-specific limits and reported validation.

Further useful verified documentation: [NVIDIA Ampere tuning](https://docs.nvidia.com/cuda/ampere-tuning-guide/); [CMP current variant table](https://cmp.wiki/wiki/CMP_170HX); [CMP speculation](https://cmp.wiki/wiki/Speculative_decoding_on_the_170HX); [llama.cpp speculative modes](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md); [CMP llama.cpp notes](https://cmp.wiki/wiki/Llama.cpp_on_CMP_cards); [PixelML hardware and QC](https://github.com/PixelML/club-170hx/blob/main/docs/HARDWARE.md). Recheck current source against local version rather than using stale master flags.
