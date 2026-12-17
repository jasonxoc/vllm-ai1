"""Pack a BF16 lm_head as W4A16 GPTQ (sym, group 128) for VLLM_MTP_DRAFT_HEAD_PATH (RTN, no calibration)."""
import sys, torch
from safetensors import safe_open
from safetensors.torch import save_file
src, key, out = sys.argv[1], sys.argv[2], sys.argv[3]
with safe_open(src, "pt", "cpu") as f:
    w = f.get_tensor(key).float()                      # [N, K]
N, K = w.shape
G = 128
wt = w.t().contiguous().view(K // G, G, N)              # [K/G, G, N]
scale = (wt.abs().amax(dim=1) / 7.0).clamp(min=1e-8)    # [K/G, N]
q = torch.clamp(torch.round(wt / scale[:, None, :]), -8, 7).to(torch.int32) + 8   # 0..15
deq = ((q - 8).float() * scale[:, None, :]).view(K, N)
q = q.view(K, N)
qweight = torch.zeros(K // 8, N, dtype=torch.int32)
for j in range(8):
    qweight |= (q[j::8] & 0xF) << (4 * j)
qzeros = torch.zeros(K // G, N // 8, dtype=torch.int32)
z = 8 - 1   # AutoGPTQ stores zero-1; the symmetric kernel ignores qzeros anyway
for j in range(8):
    qzeros |= z << (4 * j)
save_file({"lm_head.qweight": qweight, "lm_head.scales": scale.half().contiguous(),
           "lm_head.qzeros": qzeros}, out)
# sanity: top-1 agreement on random-direction and embedding-like inputs
torch.manual_seed(0)
x = torch.randn(256, K)
ref, got = x @ w.t(), x @ deq
print(f"N={N} K={K} rel err {((ref-got).norm()/ref.norm()).item():.4f} "
      f"top1 agree {(ref.argmax(1)==got.argmax(1)).float().mean().item():.3f}")
