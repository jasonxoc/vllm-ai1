#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-FP8 either native (stock) or looped (loopedqwen recurrent-depth adapter).
#
# Usage:
#   ./looped-qwen4-serve.sh native    # stock Qwen4MoeForConditionalGeneration + MTP spec decode
#   ./looped-qwen4-serve.sh looped    # LoopedQwen4MoeForCausalLM + loop adapter (T=3 default)
#
# Env overrides:
#   GPU=0                 CUDA_VISIBLE_DEVICES (default 0)
#   PORT=8181             serve port
#   MAX_MODEL_LEN         default: 250000 native / 65536 looped
#   GPU_MEM_UTIL=0.95
#   PASSES=3              looped only: recurrent core passes T (1..8)
#   LOOPED_CKPT           looped only: adapter path / "none" (zero-init identity, T=1)
#                         default /models/qwen4-looped-lora/ckpt_best_alesha_v3.safetensors
#   CD_OMEGA=0.0          looped only: LoopCD-Hidden extrapolation weight
#   EXTRA_ARGS            extra flags appended to vllm serve
set -euo pipefail

MODE="${1:-native}"
cd "$(dirname "$0")"

MODEL=/models/qwen4-35b-a3b-fp8
GPU="${GPU:-0}"
PORT="${PORT:-8181}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
LOOPED_CKPT="${LOOPED_CKPT:-/models/qwen4-looped-lora/ckpt_best_alesha_v3.safetensors}"
PASSES="${PASSES:-3}"
CD_OMEGA="${CD_OMEGA:-0.0}"

if [ ! -d "$MODEL" ]; then
  echo "error: base model not found at $MODEL" >&2
  exit 1
fi

COMMON=(
  "$MODEL"
  --host 0.0.0.0 --port "$PORT"
  --dtype bfloat16
  --trust-remote-code
  --language-model-only
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-num-seqs 2 --max-num-batched-tokens 4096
  --no-enable-prefix-caching --enable-chunked-prefill
  --reasoning-parser qwen4
  --enable-auto-tool-choice --tool-call-parser qwen4
)

case "$MODE" in
  native)
    SERVED_NAME=qwen4-35b
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-250000}"
    set -- "${COMMON[@]}" \
      --served-model-name "$SERVED_NAME" \
      --max-model-len "$MAX_MODEL_LEN" \
      --speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
    export CUDA_VISIBLE_DEVICES="$GPU"
    echo "serving NATIVE $SERVED_NAME on GPU $GPU port $PORT (mlen $MAX_MODEL_LEN, mtp2)"
    exec .venv/bin/vllm serve "$@" ${EXTRA_ARGS:-}
    ;;
  looped)
    SERVED_NAME=qwen4-35b-looped
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
    if [ "$LOOPED_CKPT" != "none" ] && [ ! -f "$LOOPED_CKPT" ]; then
      echo "error: loop adapter not found at $LOOPED_CKPT (or set LOOPED_CKPT=none)" >&2
      exit 1
    fi
    set -- "${COMMON[@]}" \
      --served-model-name "$SERVED_NAME" \
      --max-model-len "$MAX_MODEL_LEN" \
      --hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}'
    export CUDA_VISIBLE_DEVICES="$GPU"
    export VLLM_LOOPED_CKPT="$LOOPED_CKPT"
    export VLLM_LOOPED_NUM_PASSES="$PASSES"
    export VLLM_LOOPED_CD_OMEGA="$CD_OMEGA"
    export VLLM_LOOPED_CD_REF="${CD_REF:-first}"
    echo "serving LOOPED $SERVED_NAME on GPU $GPU port $PORT (mlen $MAX_MODEL_LEN, T=$PASSES, ckpt $LOOPED_CKPT)"
    exec .venv/bin/vllm serve "$@" ${EXTRA_ARGS:-}
    ;;
  *)
    echo "usage: $0 [native|looped]" >&2
    exit 2
    ;;
esac