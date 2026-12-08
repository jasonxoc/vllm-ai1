#!/usr/bin/env bash
# Read-only inventory. Run on the target host; no sudo or service changes.
set -u
out=${1:-./cmp170hx-probe}
mkdir -p "$out"
run() { local f=$1; shift; { printf 'COMMAND:'; printf ' %q' "$@"; printf '\n'; "$@"; } >"$out/$f" 2>&1 || true; }
run timestamp.txt date -u
run gpu.txt nvidia-smi -q
run topology.txt nvidia-smi topo -m
run gpu-summary.csv nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,memory.total,memory.free,compute_cap,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,temperature.gpu,clocks.sm,clocks.mem --format=csv
run pcie.txt lspci -nnvv
run cpu.txt lscpu
run memory.txt free -h
run os.txt uname -a
run cuda.txt nvcc --version
run kernel.txt journalctl -k -n 300 --no-pager
run vllm-version.txt vllm --version
run vllm-help.txt vllm serve --help
run sglang-help.txt python -m sglang.launch_server --help
run llama-version.txt llama-server --version
run llama-help.txt llama-server --help
run llama-bench-help.txt llama-bench --help
if command -v python3 >/dev/null; then run torch-probe.json python3 "$(dirname "$0")/torch_probe.py"; fi
printf 'Inventory saved to %s. Inspect failed commands and redact host identifiers before sharing. No integrity or throughput tests were run.\n' "$out"
