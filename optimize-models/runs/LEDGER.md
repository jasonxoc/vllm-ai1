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


# Block 2 (2026-12-08): vLLM rebase to 70d00f8b31 + updated MTP weights + 200K/240K context

Engine: vLLM 70d00f8b31 + ai1 patches 0001-0020 (src HEAD 92734a5bff), precompiled extensions for 70d00f8b31.
New MTP weights: HF rev 96ea0a85 at /models/qwen4-35b-a3b-fp8-96ea0a85 (shards 31-33 replaced; all 2741 non-MTP tensors
in them byte-identical to 4d35041f, all 1565 mtp.* tensors differ; docs record model-docs-96ea0a85.json).
New workloads: wl/c1-200k.json (195K-token prompts) and wl/c1-240k.json (234K), built with DISTINCT_FILL=1 (padded
with distinct files, not repeats, so draft acceptance is not inflated). 3 prompts each (code/prose/reasoning), 128 out.
Failed attempts (no measurement): failed/S07-attempt1 (wrong model path), failed/S07-attempt2 (docs revision gate).

Median decode t/s per request (mean in brackets), draft acceptance:
| server | 2K/128 | 2K/512 | c=2 per req | 32K | 200K | 240K | accept | verdict |
|---|---|---|---|---|---|---|---|---|
| S06 new build, old MTP, MTP2 (E022-E027) | 217 (213) | 223 (225) | 190 (192) | 207 (209) | 200 (201) | 220 (218) | 65-74% | no regression vs S01 (208/219/186/200) |
| S07 new MTP, MTP2 (E040-E045) | 228 (235) | 233 (239) | 204 (204) | 225 (218) | 223 (226) | 215 (221) | 71-79% | accepted: +5-10% vs S06 |
| S08 new MTP, MTP3 (E046-E051) | 226 (236) | 239 (236) | 217 (217) | 259 (243) | 214 (229) | 232 (235) | 62-68% | candidate: mean +0 to +11% vs S07, higher variance |

Long context (all servers): PP 13.2-13.3K t/s at 195K and 13.0K t/s at 234K; TTFT 15.2 s and 18.5 s. Decode does not
drop with context: 200-260 t/s at 195K-234K, same as 2K (hybrid model: only 10 of 40 layers are attention, sparse).
c=2 aggregate: S06 303-314, S07 ~400 (2x ~204), S08 ~430 t/s.
MTP3 per-prompt spread is wide (prose 190-209 t/s, code/reasoning up to 276), so 3 prompts per bucket cannot separate
S07 from S08 reliably. Not yet a production change.

## Next
- Confirm S08 vs S07 with a repeat (different prompts: new wl offsets) before switching production to MTP3.
- Production can move to the new MTP weights at MTP2 (S07) now: same main weights, +5-10% decode.

## Deferred / not yet tested
- (done in block 2) Updated MTP weights 96ea0a85.
- `--max-num-batched-tokens` 2048/8192 (and the grid). PP is already ~14K t/s at 2K and 32K.
- c=4 (max-num-seqs 4), 128K context bucket, power-limit sweep (needs approval), soak and quality gates.
