#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 VLLM_HY_ENGRAM_INT8=1
export CUDA_HOME=/usr/local/cuda VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1
export LD_LIBRARY_PATH=/home/jason/src/vllm/.venv/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec /home/jason/src/vllm/.venv/bin/vllm serve /models/hy4.1-flash-int4 --served-model-name smoke --port 18091 \
  --load-format dummy --skip-tokenizer-init --hf-overrides "$(cat "$1")" \
  --tensor-parallel-size 2 --language-model-only --max-model-len 32768 --max-num-seqs 4 \
  --gpu-memory-utilization 0.35 --kv-cache-dtype bfloat16 --max-num-batched-tokens 4096 "${@:2}"
