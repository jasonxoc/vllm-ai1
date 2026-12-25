import torch
from vllm.models.hy_v4_flash.nvidia.sm80_indexpool import sm80_indexpool_logits
dev='cuda'
blocks,page=2000,64
cache=torch.randint(0,120,(blocks,page,132),device=dev,dtype=torch.uint8)
cache.view(blocks,-1)[:, page*128:].view(torch.float32).fill_(0.01)
for H in [16,32]:
  for T in [1,4,8]:
    q=torch.randint(0,120,(T,1,H,128),device=dev,dtype=torch.uint8)
    w=torch.randn(T,H,device=dev)
    table=torch.randint(0,blocks,(T,600),device=dev,dtype=torch.int32)
    lens=torch.full((T,),37500,device=dev,dtype=torch.int32)
    for _ in range(3): sm80_indexpool_logits(q,cache,w,lens,table,600*64)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20): sm80_indexpool_logits(q,cache,w,lens,table,600*64)
    g.replay(); torch.cuda.synchronize()
    e0=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10): g.replay()
    e1.record(); torch.cuda.synchronize()
    print(H,T, f'{e0.elapsed_time(e1)/200*1000:.1f} us')
