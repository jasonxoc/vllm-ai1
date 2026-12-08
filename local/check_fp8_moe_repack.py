"""Compare the compiled Marlin 8-bit repack with the torch fallback on real FP8 experts.

Run on an idle card (the mode stopped):
    ~/src/vllm/.venv/bin/python ~/src/vllm/local/check_fp8_moe_repack.py [model_dir] [n_experts]

Prints one line per tensor and PASS only if every output is bit-identical. Also times both paths.
"""

import json
import os
import sys
import time

import torch
from safetensors import safe_open

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import pack_fp8_to_int32

model = sys.argv[1] if len(sys.argv) > 1 else "/models/qwen4-35b-a3b-fp8"
n_exp = int(sys.argv[2]) if len(sys.argv) > 2 else 8
wm = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
names = sorted(
    k for k in wm
    if ".mlp.experts." in k and k.endswith(("gate_proj.weight", "down_proj.weight"))
)
layers = sorted({int(k.split(".layers.")[1].split(".")[0]) for k in names})
pick = {layers[0], layers[len(layers) // 2], layers[-1]}
names = [
    k for k in names
    if int(k.split(".layers.")[1].split(".")[0]) in pick
    and int(k.split(".experts.")[1].split(".")[0]) < n_exp
]

dev = torch.device("cuda")
ok, t_c, t_t = True, 0.0, 0.0
for k in names:
    with safe_open(os.path.join(model, wm[k]), "pt") as f:
        w = f.get_tensor(k).to(dev)  # (N, K) fp8
    size_n, size_k = w.shape
    q = pack_fp8_to_int32(w, size_k_first=False).T.contiguous()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    a = ops.gptq_marlin_repack(q, size_k, size_n, 8, allow_torch_fallback=False)
    torch.cuda.synchronize(); t1 = time.perf_counter()
    b = ops.gptq_marlin_repack(q, size_k, size_n, 8, allow_torch_fallback=True)
    torch.cuda.synchronize(); t2 = time.perf_counter()
    t_c += t1 - t0; t_t += t2 - t1
    same = a.shape == b.shape and torch.equal(a, b)
    ok &= same
    print(f"{'ok  ' if same else 'DIFF'} {k} {tuple(w.shape)}")

print(f"compiled {t_c:.3f} s, torch fallback {t_t:.3f} s over {len(names)} tensors")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
