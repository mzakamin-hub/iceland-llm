#!/usr/bin/env python3
"""List + record TableFree and Swift Qwen4 GGUFs (header bytes only), plan them on iceland."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf, model, plan  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "extra")
GIB = 1 << 30
REPOS = ["gr0010/Qwen4-35B-A3B-TableFree-GGUF", "mradermacher/Qwen4-35B-A3B-TableFree-GGUF",
         "ukisai/Swift-Qwen4-35B-A3B-GGUF"]
PICK = ("Q3", "IQ3", "Q4_K_M", "IQ4_XS", "Q2")


def main():
    os.makedirs(D, exist_ok=True)
    for repo in REPOS:
        try:
            info = hf.model_info(repo)
        except Exception as ex:
            print("##", repo, "FAIL", ex)
            continue
        files = hf.gguf_files(repo, info["sha"])
        print("##", repo, info["sha"][:7], "license=%s" % info.get("license"))
        for e in files:
            print("   %-60s %6.2f GiB %s" % (e["name"], e["size"] / GIB, "(%d shards)" % len(e.get("shards", [])) if len(e.get("shards", [])) > 1 else ""))
        chosen = [e for e in files if any(p in e["name"].split("/")[-1].upper() for p in PICK)
                  and "mmproj" not in e["name"].lower() and "mtp" not in e["name"].lower()][:4]
        for e in chosen:
            tag = (repo.split("/")[0] + "-" + e["name"].split("/")[-1]).lower().replace(".", "_")[:80]
            dest = os.path.join(D, tag + ".hdr.gz")
            try:
                if not os.path.exists(dest):
                    hf.record(repo, e, info["sha"], dest)
                _, hs = hf.load_recorded(dest)
                s = model.ModelShape(hs, tag)
                r = plan.plan(s, "iceland")
                c = r["chosen"] or {}
                ex = {}
                for t in s.tensors:
                    if model.EXPERT_RE.search(t.name):
                        ex[t.type_name] = ex.get(t.type_name, 0) + t.nbytes
                print("   -> %s: arch=%s %.2f GiB dense %.2f experts %.2f tables %.2f mtp %.2f | %s | hit %.1f%% %.2f tok/s | experts %s" % (
                    e["name"].split("/")[-1], s.arch, s.file_bytes / GIB, s.bytes["dense"] / GIB, s.bytes["expert"] / GIB,
                    s.bytes["tables"] / GIB, s.bytes["mtp"] / GIB, r["verdict"], 100 * (c.get("hit") or 0), c.get("decode_tps") or 0,
                    ", ".join("%s %.1f" % (k, v / GIB) for k, v in sorted(ex.items(), key=lambda kv: -kv[1])[:3])))
            except Exception as ex:
                print("   -> FAIL", e["name"], ex)


if __name__ == "__main__":
    main()
