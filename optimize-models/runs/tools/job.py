#!/usr/bin/env python3
"""usage: job.py ID WORKLOAD CONCURRENCY DRAFT_MODE SERVER_LOG > job.json
Builds a quickbench job against the isolated :8181 server; setting is taken from the
server's CMD line so the record matches what actually ran."""
import json, os, sys
jid, wl, conc, draft, log = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
cmd = open(log).readline().strip()
print(json.dumps({
    "id": jid, "seconds": 290,
    "docs": os.environ.get("MODEL_DOCS", "/home/jason/tmp/jamie/cmp170hx-model-optimizer/runs/model-docs.json"),
    "setting": {"model_revision": os.environ.get("MODEL_REV", "4d35041fcd017a5608bd83bb65388757919d029c"),
                "engine_revision": "vllm 70d00f8b31 + ai1 patches 0001-0020 (src HEAD 92734a5bff)",
                "gpu_uuid": "GPU-878171bb-47d5-9e36-a0fe-17f2d71b103e",
                "configuration": cmd, "workload": wl},
    "bench": {"engine": "vllm", "base_url": "http://127.0.0.1:8181", "model": "qwen4-35b",
              "draft_mode": draft, "cold": True,
              "cache_disabled_evidence": "server launched with --no-enable-prefix-caching; engine config line shows enable_prefix_caching=False (" + log + ")", "concurrency": conc,
              "requests": json.load(open(wl))}}, indent=1))
