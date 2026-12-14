#!/usr/bin/env python3
"""Swift GSQ-RCO quants + TableFree metadata (ple keys, tensor names near layer 1)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf, model, plan  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "extra")
GIB = 1 << 30
repo = "ukisai/Swift-Qwen4-35B-A3B-GGUF"
info = hf.model_info(repo)
for e in hf.gguf_files(repo, info["sha"]):
    if "GSQ-RCO" not in e["name"]:
        continue
    dest = os.path.join(D, "swift-" + e["name"].split("/")[-1].lower() + ".hdr.gz")
    if not os.path.exists(dest):
        hf.record(repo, e, info["sha"], dest)
    _, hs = hf.load_recorded(dest)
    s = model.ModelShape(hs, "x")
    r = plan.plan(s, "iceland")
    c = r["chosen"] or {}
    ex = {}
    for t in s.tensors:
        if model.EXPERT_RE.search(t.name):
            ex[t.type_name] = ex.get(t.type_name, 0) + t.nbytes
    tb = [t for t in s.tensors if "per_layer" in t.name]
    print("%s %.2f GiB dense %.2f experts %.2f tables %.2f (%s) mtp %.2f | %s hit %.1f%% %.2f tok/s | experts %s" % (
        e["name"], s.file_bytes / GIB, s.bytes["dense"] / GIB, s.bytes["expert"] / GIB, s.bytes["tables"] / GIB,
        tb[0].type_name if tb else "-", s.bytes["mtp"] / GIB, r["verdict"], 100 * (c.get("hit") or 0), c.get("decode_tps") or 0,
        ", ".join("%s %.1f" % (k, v / GIB) for k, v in sorted(ex.items(), key=lambda kv: -kv[1])[:3])))

print("#### TableFree metadata")
for f in os.listdir(D):
    if "tablefree" in f and "q3_k_m" in f or "wolle" in f and "q3" in f:
        _, hs = hf.load_recorded(os.path.join(D, f))
        h = hs[0]
        print(f, {k: v for k, v in h.kv.items() if "ple" in k or "ngram" in k or k.startswith("general.name") or "basename" in k})
        print("  blk.1 tensors:", sorted(t.name for t in h.tensors if t.name.startswith("blk.1."))[:30])
