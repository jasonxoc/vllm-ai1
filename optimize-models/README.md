# CMP 170HX Optimizer skill

Prepared 2026-12-08 for the reported 80 GB, 128-SM hardware-glitched original 8 GB CMP 170HX. Model-agnostic, dense/MoE/hybrid, vLLM/SGLang/llama.cpp. 16 evidence case rows and 25 indexed sources, plus further references. These are reported third-party benchmarks, not local results.

## Install

Extract the `cmp170hx-model-optimizer/` directory into your agent's skills directory (e.g. `~/.agents/skills/` for a Codex installation supporting Agent Skills, `~/.claude/skills/` for Claude Code, or the repo-local equivalent). Verify your installed agent's skill discovery path and restart/reload if necessary. No drivers, packages or services are changed by installation. The directory is a standard SKILL.md bundle, not an executable plugin.

Invoke: “Use cmp170hx-model-optimizer to optimize [model] on [host] with [engine], fully GPU resident, benchmark prefill and decode at [context and concurrency].” If engine omitted, compare supported engines.

## Rust quickbench (new)

Linux host with Rust/Cargo and access to required crates. Build once from the skill directory:

```bash
cargo test --manifest-path quickbench/Cargo.toml
cargo build --release --manifest-path quickbench/Cargo.toml
QB=quickbench/target/release/cmp-quickbench
$QB plan > candidate-grid.json
$QB run quickbench/examples/hardware.probe.json ./hardware-E000
$QB report ./hardware-E000
```

Before inference, read `references/model-documentation.md` and complete `quickbench/examples/model-docs.template.json`; customize a matching engine job with actual frozen prompt counts, pinned revisions and verified server flags. `QB run job.json ./new-output-dir` executes one 290-second-max job; `QB report ./new-output-dir` shows observed results. Outputs stream live and are saved, including failed and partial runs. `references/quickbench.md` defines native metric semantics, missing data behavior, command probes, candidate coverage and stop rules. No Python is necessary to run the new Rust benchmark orchestration; legacy hardware probe scripts remain optional. Actual serving engines and native CUDA probes remain external prerequisites.

No physical GPU tests were run in the authoring environment. Rust/Cargo was unavailable and dependency download could not be performed; Rust source and unit tests are included but compilation and integration tests must be performed on the target before use. No claim of successful inference, GPU integrity, or complete compilation verification. Model job templates deliberately require filling in official documentation and real model details; they are not ready-to-run model commands. Hardware probe uses local nvidia-smi. For longer final qualification separate it from quick benchmark runs.
