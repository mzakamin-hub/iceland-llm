#!/usr/bin/env python3
"""th0rgal Hexagon-HMX quants (Full40-HMX-Compact / -IQ2XXS): headers only, planner estimate."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf, model, plan  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "extra")
GIB = 1 << 30
repo = "th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF"
info = hf.model_info(repo)
for e in hf.gguf_files(repo, info["sha"]):
    print("file", e["name"], "%.2f GiB" % (e.get("size", 0) / GIB), "shards", len(e.get("shards", [])) if isinstance(e, dict) else "")
    dest = os.path.join(D, "hmx-" + e["name"].split("/")[-1].lower() + ".hdr.gz")
    if not os.path.exists(dest):
        hf.record(repo, e, info["sha"], dest)
    _, hs = hf.load_recorded(dest)
    s = model.ModelShape(hs, "x")
    ex = {}
    for t in s.tensors:
        if model.EXPERT_RE.search(t.name):
            ex[t.type_name] = ex.get(t.type_name, 0) + t.nbytes
    print("  %.2f GiB dense %.2f experts %.2f tables %.2f mtp %.2f | experts %s" % (
        s.file_bytes / GIB, s.bytes["dense"] / GIB, s.bytes["expert"] / GIB, s.bytes["tables"] / GIB,
        s.bytes["mtp"] / GIB, ", ".join("%s %.2f" % (k, v / GIB) for k, v in sorted(ex.items(), key=lambda kv: -kv[1]))))
    for prof in ("iceland",):
        r = plan.plan(s, prof)
        c = r["chosen"] or {}
        print("  plan %s: %s hit %.1f%% %.2f tok/s %s" % (prof, r["verdict"], 100 * (c.get("hit") or 0),
                                                         c.get("decode_tps") or 0, {k: c.get(k) for k in ("cache_gib", "mode") if k in c}))
