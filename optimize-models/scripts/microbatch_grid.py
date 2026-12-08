#!/usr/bin/env python3
"""Emit an exploratory physical ubatch grid, not a predicted optimum."""
import argparse,json
p=argparse.ArgumentParser();p.add_argument('--sms',type=int,default=128);p.add_argument('--max-batch',type=int,default=4096);p.add_argument('--fine',action='store_true');a=p.parse_args()
if a.sms<1 or a.max_batch<1: p.error('positive counts required')
s=a.sms
v={16,32,48,56,64,70,74,80,96,128,192,256,384,512,768,1024,1536,2048,4096}
v.update(s+d for d in [-32,-16,-8,-4,-1,0,1,4,8,16,32])
if a.fine: v.update(range(s-16,s+17))
v=sorted(x for x in v if 0<x<=a.max_batch)
print(json.dumps({'sm_count':s,'microbatch_candidates':v,'llama_bench_ub_arg':','.join(map(str,v)),'note':'Test physical ubatch independently of scheduler chunk sizes; not a hardware-validated optimum.'},indent=2))
