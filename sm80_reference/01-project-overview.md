# 01 · Project overview — what this repo is

[← index](README.md) · next: [02 · How vLLM runs inference](02-how-vllm-runs-inference.md)

## The question this repo answers

Two datacenter-cursed facts:

1. The checkpoint — **Qwen3.8-Flash-Next-AWQ-INT4** — is a ~176 GB GPTQ model
   whose *embedding side table* (the [PLE](09-ple-ngram-embeddings.md),
   95.37 GiB in BF16) alone exceeds the VRAM of any single GPU this project owns.
2. The GPUs are two **CMP 170HX** cards: GA100 silicon (the A100's chip) sold
   as *cryptomining* hardware, with the display and NVLink outputs disabled and
   — critically — **no peer-to-peer (P2P) DMA between the cards**. GPUs that
   cannot talk to each other directly cannot do [tensor
   parallelism](https://docs.vllm.ai/en/latest/serving/distributed_serving.html)
   efficiently, because tensor parallelism synchronizes activations across
   cards on *every layer*.

This repo is the answer: a pinned vLLM plus 20 patches that make a
bigger-than-VRAM model run over **pipeline parallelism** (each GPU owns a
contiguous slab of layers, so the only cross-GPU traffic is one activation
handoff per layer boundary), streams the giant table from **NVMe** while the
GPU computes, and recovers throughput with **speculative decoding** on a card
that has spare compute but no fast interconnect.

```mermaid
flowchart LR
    subgraph host["Host"]
        ckpt[("176 GB checkpoint<br/>on NVMe")]
        ple[("95.37 GiB PLE table<br/>NVMe-resident")]
    end
    subgraph gpu0["GPU 0 — CMP 170HX (sm_80, 64 GiB)"]
        layers0["Layers 0…N/2<br/>Marlin INT4 GEMM<br/>KV cache (INT8)"]
    end
    subgraph gpu1["GPU 1 — CMP 170HX (sm_80, 64 GiB)"]
        layers1["Layers N/2…N<br/>Marlin INT4 GEMM<br/>KV cache (INT8)"]
    end
    ckpt -- "load once, filtered<br/>(patch 0003)" --> layers0
    ckpt -- "load once, filtered<br/>(patch 0003)" --> layers1
    ple -. "row prefetch, Linux AIO<br/>(patch 0005)" .-> layers0
    layers0 == "one hidden-state tensor<br/>per microbatch (PCIe)" ==> layers1
```

## Repository layout

```text
vllm-ai0/
├── BASE                     # upstream vLLM commit the patches apply to
├── patches/                 # 0001…0020 — every local source change, in order
├── requirements.lock        # exact python env (uv pip freeze)
├── SOURCES                  # third-party clones + pinned commits
├── src/                     # ← NOT committed: the built tree (BASE + patches)
├── .venv/                   # ← NOT committed: rebuilt from requirements.lock
├── recipe/                  # third-party reproducible-build recipe (Apache-2.0)
│   ├── patches/             #   its own install/check/remove scripts
│   ├── overlay/             #   final files, paths 1:1 with the vllm tree
│   ├── serve/               #   serve.sh — the production launcher
│   ├── BENCHMARKS.md        #   measurements behind the layout choices
│   └── PATCHES.md           #   registry of its changes
├── asgard/                  # the Asgard v1 chat template + its test suite
├── templates/               # deployed copy of the chat template
├── iiusi0n/                 # single-GPU variant: benchmarks, docs, results
├── optimize-models/         # model-optimization skill: quickbench, runs, refs
├── local/                   # local-only edits + the FP8 repack equivalence check
├── optimization/            # ple_ssd_io.so — native AIO helper (source in patches)
└── sm80_reference/          # ← you are here
```

Notes on the non-obvious entries:

- **`src/` and `.venv/` are build products.** [README rebuild
  instructions](../README.md#rebuild) clone upstream vLLM at [`BASE`](../BASE),
  apply every patch with `git apply --index`, commit once, then
  `VLLM_USE_PRECOMPILED=1 uv pip install -e src` so the CUDA extensions come
  from a prebuilt wheel instead of a multi-hour local compile targeting
  `sm_80`.
- **`recipe/`** is a third-party, reproducible build of essentially the same
  idea (PLE-SSD offload + PP) against a *different* upstream commit
  (`a5a30471ff…`). This repo's `patches/` supersede it, but `recipe/serve/`
  still provides the launcher scripts, and `local/recipe-local.patch` adjusts
  the recipe for local use. See [recipe/README.md](../recipe/README.md).
- **`asgard/`** is the chat template that shapes how prompts, reasoning tags
  and tool definitions are rendered for this model; its benchmark claims
  (+1.4 BFCL points) are documented in [asgard/README.md](../asgard/README.md)
  and summarized in [22 · Chat templates](22-chat-templates.md).
- **`iiusi0n/`** is the single-GPU line of attack: one 64 GiB card, the whole
  PLE table on SSD, with
  [docs/GUIDE.md](../iiusi0n/docs/GUIDE.md),
  [IMPLEMENTATION.md](../iiusi0n/docs/IMPLEMENTATION.md) and measured
  [RESULTS.md](../iiusi0n/docs/RESULTS.md). It is the cleanest place to see
  the SSD-offload idea in isolation ([10 · SSD offload](10-ssd-offload.md)).
- **`optimize-models/`** is a reusable skill (see
  [SKILL.md](../optimize-models/SKILL.md)) with quickbench scripts and saved
  benchmark runs; [23 · Benchmarks](23-benchmarks.md) covers it.

## The three-layer patch model

The build is best understood as three stacked layers:

```mermaid
flowchart TB
    A["Layer 0 — upstream vLLM @ BASE<br/>engine, scheduler, paged attention,<br/>quantization framework, CUDA kernels"]
    B["Layer 1 — recipe/ (third-party)<br/>PLE-SSD offload core + native AIO helper<br/>+ PP weight filtering"]
    C["Layer 2 — patches/0001…0020 (this repo)<br/>sm_80 fixes, MoE routing, spec decode,<br/>serving polish, robustness"]
    A --> B --> C
```

When reading a patch, the patch header usually says which layer it touches:
patches referencing *"Asgard patch D1/D3/C4…"* come from the
`asgard/vllm-patches` line of development
([asgard/vllm-patches](../asgard/vllm-patches)), patches marked
*`[sm80]`* are kernel/hardware adaptations, and the rest are engine/serving
fixes.

## The mental model in one diagram

Every later chapter zooms into one box of this picture. A request arrives over
HTTP, is rendered by the chat template, enters the engine, is scheduled into a
batch, runs through the pipeline of layer slabs (reading quantized weights and
KV cache), gets sampled, detokenized, streamed back.

```mermaid
flowchart LR
    client["Client<br/>(OpenAI SDK, agent)"] --> api["OpenAI API server<br/>[15](15-openai-serving.md)"]
    api --> tmpl["Chat template (Asgard)<br/>[22](22-chat-templates.md)"]
    tmpl --> engine["EngineCore process<br/>[19](19-engine-processes.md)"]
    engine --> sched["Scheduler<br/>continuous batching<br/>[14](14-scheduling.md)"]
    sched --> worker["GPU worker ×2 (PP ranks)<br/>[07](07-pipeline-parallelism.md)"]
    worker --> model["Qwen4-Exp model<br/>[08](08-qwen4-exp-model.md)"]
    model --> qt["Marlin INT4 GEMM<br/>[06](06-marlin-and-repack.md)"]
    model --> kv["Paged KV cache<br/>[11](11-kv-cache-and-caching.md)"]
    model --> ple["PLE table ← NVMe<br/>[09](09-ple-ngram-embeddings.md) [10](10-ssd-offload.md)"]
    model --> spec["MTP / n-gram draft<br/>[13](13-speculative-decoding.md)"]
    spec --> sched
```

## Where to go next

- Don't know vLLM at all? Read [02 · How vLLM runs inference](02-how-vllm-runs-inference.md) first.
- Only care about the hardware constraints? [03 · sm_80 / Ampere GA100](03-sm80-ampere-ga100.md).
- Want a specific patch? [patches/README.md](patches/README.md).

### Web references

- [vLLM documentation](https://docs.vllm.ai/) — the upstream project's own docs.
- [vLLM GitHub](https://github.com/vllm-project/vllm) — issues/PRs referenced by the patches (e.g. vllm#54709 in [p0004](patches/0004-allow-pp-with-ple.md)).
- [NVIDIA CMP 170HX product page](https://www.nvidia.com/en-us/data-center/products/cmp-170hx/) — the mining-accelerator card this build uses.
- [NVIDIA A100 whitepaper (PDF)](https://nvidia.com/a100) — the GA100 architecture the CMP 170HX inherits; background for [03](03-sm80-ampere-ga100.md).
