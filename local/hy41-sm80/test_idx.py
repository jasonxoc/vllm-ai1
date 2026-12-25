import torch, time
from vllm.models.hy_v4_flash.nvidia.sm80_indexpool import sm80_indexpool_logits, reference_indexpool_logits
torch.manual_seed(0)
dev='cuda'
blocks, page = 400, 64
vals = (torch.randn(blocks, page*128, device=dev)*20).clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8)
scales = (2.0**torch.randint(-8,0,(blocks,page),device=dev).float()).view(torch.uint8).reshape(blocks, page*4)
cache = torch.cat([vals, scales], 1).reshape(blocks, page, 132).contiguous()
for tokens, H in [(1,32),(5,32),(70,32)]:
    q = (torch.randn(tokens,1,H,128,device=dev)*30).clamp(-448,448).to(torch.float8_e4m3fn)
    w = torch.randn(tokens,H,device=dev)
    w[:, 16:] = 0
    lengths = torch.randint(1, 150*64, (tokens,), device=dev, dtype=torch.int32)
    table = torch.stack([torch.randperm(blocks, device=dev)[:160] for _ in range(tokens)]).int()
    width = 160*64
    o = sm80_indexpool_logits(q, cache, w, lengths, table, width)
    r = reference_indexpool_logits(q, cache, w, lengths, table, width)
    fin = torch.isfinite(r)
    assert torch.equal(fin, torch.isfinite(o))
    rel = ((o[fin]-r[fin]).abs()/(r[fin].abs()+1)).max().item()
    print(tokens, H, 'rel err', rel)
q = torch.randn(1,1,32,128,device=dev).to(torch.float8_e4m3fn)
w = torch.randn(1,32,device=dev)
table = torch.randint(0,blocks,(1,600),device=dev,dtype=torch.int32)
lengths = torch.tensor([37500],device=dev,dtype=torch.int32)
for _ in range(3): sm80_indexpool_logits(q, cache, w, lengths, table, 600*64)
torch.cuda.synchronize(); t=time.time()
for _ in range(100): sm80_indexpool_logits(q, cache, w, lengths, table, 600*64)
torch.cuda.synchronize(); print('150k decode logits', (time.time()-t)/100*1e6, 'us')
