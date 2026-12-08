# qwen4-35b-a3b-fp8 on CMP 170HX: optimization block 1 (2026-12-08)

Engine: vLLM 2dcc6d11d2 + ai1 patches 0001-0020. Model rev 4d35041f. GPU-878171bb, isolated server on 127.0.0.1:8181,
prefix caching off, greedy, forced length, prompts rendered with the official encoder (`wl/`). Raw output is in `E0xx/`.
Server logs are in `servers/`. Failed runs (server never started) are in `failed/`.

## Hardware gate (HW-GATE-2)
SM count **124** (expected 128, not patched). 79.3 GiB usable, ECC on. Pattern test: 75.5 GiB x 3, 0 errors. No Xids.
HBM copy 1.58 TB/s. GEMM: FP16 209-219 TFLOPS, BF16 229 TFLOPS, FP32 19.5 TFLOPS. All correct.
This is a quick gate, not a soak.

## Results (median decode t/s per request; PP = vLLM prefill histogram, request-time weighted)
| server | 2K/128 decode | 2K/512 decode | c=2 decode / aggregate | 32K decode | PP 2K | accept | verdict |
|---|---|---|---|---|---|---|---|
| S01 baseline = prod (MTP2, PLE on CPU) | 208 | 219 | 186 / 301-311 | 200 | 14.2K | 64-71% | baseline |
| S02 PLE table on GPU (`--engram-config '{"cpu_offload": false}'`) | 211 | 219 | 187 / 292-314 | 212 | 14.2K | 68-71% | neutral; KV 1.51M to 679K tok, start 63 s vs 88 s, frees 20.5 GB RAM |
| S03 MTP3 (recipe) | 193 | 205 | 177 / 286-293 | - | 14.6K | 52-54% | rejected (-4 to -7%) |
| S04 MTP1 | 186 | 197 | 171 / 281-290 | - | 14.5K | 85-88% | rejected (-10%) |
| S05 no spec | 125 | 125 | 111 / 200 | - | 14.7K | N/A | control |

## Deferred / not yet tested
- Updated MTP weights (HF rev 96ea0a85, 2026-12-07 "improves generation speed"): 3 shards, ~8.1 GB. Needs a download.
  Then re-test MTP2 and MTP3 with them.
- `--max-num-batched-tokens` 2048/8192 (and the grid). PP is already ~14K t/s at 2K and 32K.
- c=4 (max-num-seqs 4), 128K context bucket, power-limit sweep (needs approval), soak and quality gates.
