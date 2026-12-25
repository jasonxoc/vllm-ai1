import torch
import vllm.models.hy_v4_flash.nvidia.sm80_sparse_mla as m
dev='cuda'
def bench(heads, topk, tokens, cap_fn):
    m._num_splits = cap_fn
    q=torch.randn(tokens,heads,576,device=dev,dtype=torch.bfloat16)
    kv=torch.randn(400000,576,device=dev,dtype=torch.bfloat16)
    idx=torch.randint(0,400000,(tokens,topk),device=dev,dtype=torch.int32)
    s=torch.randn(heads,device=dev)
    for _ in range(3): m.sm80_sparse_mla(q,kv,idx,None,0.04,s)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20): m.sm80_sparse_mla(q,kv,idx,None,0.04,s)
    g.replay(); torch.cuda.synchronize()
    e0=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10): g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1)/200*1000
orig=m._num_splits
def fixed(n):
    return lambda tokens, hb, topk, sms: n
for heads,topk in [(32,2048),(64,512)]:
    for tokens in [1,4,8]:
        res={ 'auto': bench(heads,topk,tokens,orig)}
        for n in [1,4,8,16,32,64]:
            if topk//n>=32: res[n]=bench(heads,topk,tokens,fixed(n))
        print(heads,topk,tokens,' '.join(f'{k}:{v:.1f}' for k,v in res.items()))
