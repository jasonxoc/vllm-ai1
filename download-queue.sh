#!/bin/bash
# Waits for the Swift 1.5 download, then fetches the vLLM test models one by one (pinned revisions).
HF=$HOME/.local/bin/hf
MODELS=$HOME/srv/models
get() { # repo revision dir [extra args]
  r=$1; rev=$2; d=$MODELS/$3; shift 3
  echo "=== $(date -Is) $r"; $HF download "$r" --revision "$rev" --local-dir "$d" "$@" || echo "FAILED $r"
}
# Swift 1.5: wait for a running download, then ensure completion (resumes .incomplete files)
while pgrep -f 'hf download ukisai/Swift-1.5' >/dev/null 2>&1; do sleep 30; done
$HF download ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AWQ \
  --revision 598afc96128f76a67117caf878f538d34f6f1e02 \
  --local-dir $MODELS/swift15-awq --max-workers 1 --format quiet || echo "FAILED swift15"
get cyankiwi/Qwen3-Coder-Next-AWQ-4bit   c92cabfad08cadb011dc169cabb3e6da621b0719 qwen3-coder-next-awq
get cyankiwi/Qwen3.5-35B-A3B-AWQ-4bit    96bde6d5fb87e572cd5e9843fda6af22811ee23f qwen35-35b-a3b-awq
get cyankiwi/Qwen3.8-27B-AWQ-INT4        e3a700906e6a73ba4290b1873dc2ba8198527ab5 qwen38-27b-awq
get cyankiwi/Qwen3.5-122B-A10B-AWQ-4bit  fb0c97deacfc9a140fdbe116702839810508d50f qwen35-122b-a10b-awq
get openai/gpt-oss-120b                  b5c939de8f754692c1647ca79fbf85e8c1e70f8a gpt-oss-120b --exclude "original/*" --exclude "metal/*"
get cyankiwi/Laguna-S-2.1-AWQ-INT4       17e50ee1f691beb33d4d698d09f331c5c1734447 laguna-s-2.1-awq
echo "=== $(date -Is) QUEUE-DONE"
