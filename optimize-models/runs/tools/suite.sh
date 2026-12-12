#!/usr/bin/env bash
# usage: suite.sh SERVER_NAME DRAFT_MODE FIRST_ID_NUM [buckets...]  (buckets: 2k 2k512 c2 32k 200k 240k)
R=/home/jason/tmp/jamie/cmp170hx-model-optimizer/runs; cd "$R"
QB=../quickbench/target/release/cmp-quickbench; PY=/home/jason/src/vllm/.venv/bin/python
srv=$1; draft=$2; n=$3; shift 3
for b in "${@:-2k 2k512 c2 32k}"; do
  case $b in 2k) wl=wl/c1-2k.json c=1;; 2k512) wl=wl/c1-2k-512.json c=1;; c2) wl=wl/c2-2k.json c=2;; 32k) wl=wl/c1-32k.json c=1;; 200k) wl=wl/c1-200k.json c=1;; 240k) wl=wl/c1-240k.json c=1;; esac
  id=$(printf "E%03d" "$n"); n=$((n+1))
  $PY tools/job.py "$id" "$wl" "$c" "$draft" "servers/$srv.log" > "$id.job.json"
  $QB run "$id.job.json" "./$id" > /dev/null 2>&1
  echo "== $id $srv $wl c=$c"
  $QB report "./$id" | grep -E "^request|\"wave\"|summary|counter_delta|\"end\"" | sed -E 's/"note":"[^"]*",?//' | cut -c1-430
done
