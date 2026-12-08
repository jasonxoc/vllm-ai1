#!/usr/bin/env bash
# Isolated test server: production qwen4-35b flags on loopback :8181, prefix caching OFF,
# per-request spec metrics ON. usage: serve.sh RUN_NAME [extra vllm args...]
# Env knobs: MODEL, SEQS, BATCH, MEM, CTX, SPEC (JSON or "off")
set -euo pipefail
name=$1; shift
logdir=/home/jason/tmp/jamie/cmp170hx-model-optimizer/runs/servers
mkdir -p "$logdir"
V=/home/jason/src/vllm/.venv
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30
export LD_LIBRARY_PATH="$V/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_FLASHINFER_SAMPLER=0 TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor
export VLLM_LOG_STATS_INTERVAL=1
SPEC=${SPEC:-'{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'}
args=("${MODEL:-/models/qwen4-35b-a3b-fp8}" --served-model-name qwen4-35b
  --host 127.0.0.1 --port 8181 --dtype bfloat16
  --max-model-len "${CTX:-250000}" --max-num-seqs "${SEQS:-2}"
  --max-num-batched-tokens "${BATCH:-4096}" --gpu-memory-utilization "${MEM:-0.95}"
  --no-enable-prefix-caching --enable-chunked-prefill
  --enable-per-request-metrics
  --performance-mode interactivity --reasoning-parser qwen4
  --enable-auto-tool-choice --tool-call-parser qwen4
  --trust-remote-code --language-model-only)
[[ $SPEC == off ]] || args+=(--speculative-config "$SPEC" --per-request-spec-decode-metrics summary)
args+=("$@")
echo "CMD: vllm serve ${args[*]}" > "$logdir/$name.log"
exec "$V/bin/vllm" serve "${args[@]}" >> "$logdir/$name.log" 2>&1
