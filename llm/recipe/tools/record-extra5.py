#!/usr/bin/env python3
"""mradermacher DeepSeek-V4-Pro-Qwen3.5-4B heretic quants: headers only, planner estimate per quant."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf, model, plan  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "extra")
GIB = 1 << 30
repo = sys.argv[1] if len(sys.argv) > 1 else "mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF"
info = hf.model_info(repo)
print("repo", repo, "sha", info["sha"][:12], "license", info.get("license"), "gated", info.get("gated"))
for e in hf.gguf_files(repo, info["sha"]):
    name = e["name"].split("/")[-1]
    dest = os.path.join(D, "ds4p-" + name.lower() + ".hdr.gz")
    if not os.path.exists(dest):
        hf.record(repo, e, info["sha"], dest)
    _, hs = hf.load_recorded(dest)
    s = model.ModelShape(hs, "x")
    r = plan.plan(s, "iceland")
    c = r["chosen"] or {}
    kv = hs[0].kv
    if name.lower().endswith(("q4_k_m.gguf", "q8_0.gguf")) or "Q4_K_M" in name:
        print("  meta:", {k: v for k, v in kv.items() if k.split(".")[-1] in (
            "architecture", "name", "basename", "block_count", "embedding_length", "context_length",
            "vocab_size", "nextn_predict_layers", "expert_count", "full_attention_interval", "license", "finetune",
            "base_model.0.name", "base_model.0.repo_url")})
    print("%-60s %6.2f GiB  %s %s  %.1f tok/s  spec %s" % (
        name, s.file_bytes / GIB, r["verdict"], c.get("mode"), c.get("decode_tps") or 0,
        (r.get("speculation") or {}).get("kind")))
