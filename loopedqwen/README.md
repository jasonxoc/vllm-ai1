# loopedqwen (vendored)

Vendored copy of [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)
(checked out 2026-12-09, no git history). **This copy is maintained inside the
vllm-ai0 repo going forward** — upstream links below are for reference only.

Upstream's own README is kept as [`UPSTREAM_README.md`](UPSTREAM_README.md).

## What lives where

| Path | Origin | Notes |
|---|---|---|
| `~/src/vllm/vllm_looped_qwen38/` | `vllm_looped_qwen38/` | The vLLM plugin (moved to the vllm repo root, installed editable into `.venv`). See its `README.md`. |
| `/models/qwen4-looped-lora/` | `ckpt-qwen4/` | Downloaded Looped Qwen4-35B-A3B loop adapter (`ckpt_best_alesha_v3.safetensors` + `.json`) from [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) |
| `docs/` | `docs/` | incl. `QWEN4_35B_LOOP_PLAN.md`, `QWEN4_ENGINE_OPTIMIZATIONS.md`, scorecards |
| `tests/` | `tests/` | Run with `~/src/vllm/.venv/bin/python -m pytest tests/ -q` from this dir |
| `scripts/` | `scripts/` | Training / distillation / eval harnesses |
| everything else | repo root | Training code (`train_loop.py`, ...), `patches/`, `runs/` scorecards, MLX code |

## Serving (Qwen4-35B-A3B)

Use `~/src/vllm/looped-qwen4-serve.sh`:

```bash
~/src/vllm/looped-qwen4-serve.sh native    # stock qwen4-35b (MTP spec decode)
~/src/vllm/looped-qwen4-serve.sh looped    # LoopedQwen4MoeForCausalLM, T=3
```

The looped mode points `VLLM_LOOPED_CKPT` at
`/models/qwen4-looped-lora/ckpt_best_alesha_v3.safetensors` by default.

## Reinstalling the plugin after moving things

```bash
cd ~/src/vllm
uv pip install --python .venv -e vllm_looped_qwen38
```

License: MIT (see `LICENSE`, inherited from upstream).