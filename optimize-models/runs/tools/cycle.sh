#!/usr/bin/env bash
# Stop OUR :8181 test server (only processes whose cmdline has --port 8181 and our venv), start a
# new one detached, wait <=280 s for /health, warm up twice. usage: [ENV=..] cycle.sh NAME [args]
set -uo pipefail
R=/home/jason/tmp/jamie/cmp170hx-model-optimizer/runs
pids=$(pgrep -f "/home/jason/src/vllm/.venv/bin/vllm serve .*--port 8181" || true)
if [[ -n $pids ]]; then kill $pids; timeout 60 bash -c "while pgrep -f 'vllm serve .*--port 8181' >/dev/null; do sleep 1; done"; fi
timeout 60 bash -c 'while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 1000 ]; do sleep 1; done' || { echo "GPU memory not released"; exit 1; }
t0=$(date +%s)
setsid nohup "$R/tools/serve.sh" "$@" >/dev/null 2>&1 < /dev/null &
if ! timeout 280 bash -c 'until curl -sf 127.0.0.1:8181/health >/dev/null; do pgrep -f "port 8181" >/dev/null || exit 1; sleep 2; done'; then
  echo "SERVER FAILED/TIMEOUT"; tail -25 "$R/servers/$1.log"; exit 1; fi
echo "READY after $(( $(date +%s) - t0 )) s"
for i in 1 2; do curl -s 127.0.0.1:8181/v1/completions -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b","prompt":"Warmup: count from one to fifty in words.","max_tokens":64,"temperature":0}' >/dev/null; done
grep -hE "Model loading took|Available KV|GPU KV cache size|weight_device|Engram configuration" "$R/servers/$1.log" | sed -E 's/.*\] //' | cut -c1-200
nvidia-smi --query-gpu=memory.used,temperature.gpu,power.draw --format=csv,noheader
