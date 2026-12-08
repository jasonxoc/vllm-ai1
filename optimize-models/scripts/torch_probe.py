#!/usr/bin/env python3
"""Read-only CUDA device properties. Does not allocate test arrays or certify stability."""
import json
try:
    import torch
    report = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "available": torch.cuda.is_available(), "devices": []}
    if report["available"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            report["devices"].append({"index":i,"name":p.name,"sm_count":p.multi_processor_count,"compute_capability":[p.major,p.minor],"total_bytes":p.total_memory,"total_gib":p.total_memory/2**30,"cuda_free_bytes":free,"cuda_total_bytes":total,"expected_sm_count":128,"reported_profile_match":p.multi_processor_count==128 and p.major==8 and p.minor==0 and p.total_memory/2**30>=79,"bf16_reported":torch.cuda.is_bf16_supported() if i==torch.cuda.current_device() else None})
    print(json.dumps(report, indent=2))
except Exception as exc:
    print(json.dumps({"error":str(exc),"note":"Run in engine's Python environment; not a hardware verdict."},indent=2))
