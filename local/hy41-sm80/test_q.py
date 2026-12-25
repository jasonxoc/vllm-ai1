import torch
from vllm.models.hy_v4_flash.nvidia.indexpool_ops import quantize_query
torch.manual_seed(0)
q=torch.randn(5,16,128,device='cuda',dtype=torch.bfloat16)
w=torch.randn(5,16,device='cuda',dtype=torch.bfloat16)
pos=torch.arange(5,device='cuda')
quant,weights=quantize_query(q,w,pos,{"rope_theta":10000000.0,"rope_type":"default"},32)
deq=quant.float()
# Hadamard preserves norm: compare per-head norms (after rope, norms unchanged too)
scale=weights[:, :16]/(w.float()*16**-0.5*128**-0.5)
n1=(deq[:, :16]*scale[...,None]).norm(dim=-1); n0=q.float().norm(dim=-1)
print('norm ratio', (n1/n0).min().item(), (n1/n0).max().item(), 'pad zero', deq[:,16:].abs().max().item())
