import torch, time
from vllm.models.hy_v4_flash.nvidia.sm80_sparse_mla import sm80_sparse_mla, reference_sparse_mla
torch.manual_seed(0)
dev='cuda'
for tokens, heads, topk, rows in [(1,32,2048,200000),(4,64,512,50000),(37,32,2048,10000),(300,64,512,8000),(2,32,2048,3000)]:
    q=torch.randn(tokens,heads,576,device=dev,dtype=torch.bfloat16)
    kv=torch.randn(rows,576,device=dev,dtype=torch.bfloat16)
    idx=torch.randint(0,rows,(tokens,topk),device=dev,dtype=torch.int32)
    idx[:, -7:] = -1
    lens=torch.randint(1,topk+1,(tokens,),device=dev,dtype=torch.int32)
    lens[0]=topk
    sinks=torch.randn(heads,device=dev)*3
    scale=576**-0.5
    for L,S in [(lens,sinks),(None,None)]:
        o,l=sm80_sparse_mla(q,kv,idx,L,scale,S)
        ro,rl=reference_sparse_mla(q,kv,idx,L,scale,S)
        err=(o.float()-ro).abs().max().item()
        lerr=(l-rl).abs().max().item()
        print(tokens,heads,topk,'len' if L is not None else '-', f'out err {err:.4f} lse err {lerr:.4f}')
# timing decode
for heads,topk in [(32,2048),(64,512)]:
    q=torch.randn(1,heads,576,device=dev,dtype=torch.bfloat16)
    kv=torch.randn(300000,576,device=dev,dtype=torch.bfloat16)
    idx=torch.randint(0,300000,(1,topk),device=dev,dtype=torch.int32)
    s=torch.randn(heads,device=dev)
    for _ in range(3): sm80_sparse_mla(q,kv,idx,None,0.04,s)
    torch.cuda.synchronize(); t=time.time()
    for _ in range(200): sm80_sparse_mla(q,kv,idx,None,0.04,s)
    torch.cuda.synchronize(); print('decode', heads, topk, f'{(time.time()-t)/200*1e6:.1f} us')
