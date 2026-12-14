#!/usr/bin/env python3
"""Coding-model scan: HF search -> candidate GGUF repos -> header-only reads of a few quants -> iceland planner.
Headers only (HTTP Range); nothing is downloaded. Output: one line per quant + expert tensor types."""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf, model, plan  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "extra", "code")
os.makedirs(D, exist_ok=True)
GIB = 1 << 30
QUERIES = ["coder gguf", "Qwen3-Coder-Next", "Qwen4-35B-A3B", "Qwen3-Coder-30B-A3B", "GLM-4.7-Flash",
           "Devstral", "Nemotron-3-Nano", "gpt-oss-20b", "DeepSeek-V4-Flash", "Ling-Coder", "Seed-Coder",
           "GLM-5.3-Flash", "Qwen3.8", "MiniMax-M3", "Kimi-Linear", "coder moe gguf"]
FIXED = ["unsloth/Qwen3-Coder-Next-GGUF", "unsloth/Qwen4-35B-A3B-GGUF", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
         "unsloth/GLM-4.7-Flash-GGUF", "unsloth/gpt-oss-20b-GGUF", "unsloth/gpt-oss-120b-GGUF",
         "unsloth/Nemotron-3-Nano-30B-A3B-GGUF", "unsloth/DeepSeek-V4-Flash-GGUF"]
WANT = re.compile(r"(UD-)?(Q4_K_M|Q4_K_XL|IQ4_XS|MXFP4|Q3_K_XL|Q3_K_M|IQ3_XXS|Q2_K_XL|IQ2_XXS|IQ2_M|F16|Q8_0)", re.I)


def pick(entries):
    out = []
    for e in entries:
        if e["kind"] != "model":
            continue
        m = WANT.search(e["name"].split("/")[-1])
        if m and e["size"] and e["size"] < 200 * GIB:
            out.append((m.group(2).upper(), e))
    pref = ["MXFP4", "Q4_K_XL", "Q4_K_M", "IQ4_XS", "Q3_K_XL", "IQ3_XXS", "Q2_K_XL", "IQ2_XXS"]
    seen, res = set(), []
    for p in pref:
        for q, e in out:
            if q == p and q not in seen:
                seen.add(q)
                res.append(e)
    return res[:4] or [e for _, e in out][:2]


def main():
    repos = list(FIXED)
    for q in QUERIES:
        try:
            for r in hf.search(q, limit=8):
                if re.search(r"cod|qwen|glm|devstral|nemotron|gpt-oss|deepseek|ling|seed|minimax|kimi", r["id"], re.I):
                    repos.append(r["id"])
        except Exception as e:  # noqa: BLE001
            print("search %s: %s" % (q, e))
    seen = []
    for r in repos:
        if r not in seen:
            seen.append(r)
    print("candidate repos:", len(seen))
    rows = []
    for repo in seen[:45]:
        try:
            info = hf.model_info(repo)
            ents = hf.gguf_files(repo, info["sha"])
        except Exception as e:  # noqa: BLE001
            print("skip %s: %s" % (repo, str(e)[:80]))
            continue
        for e in pick(ents):
            dest = os.path.join(D, re.sub(r"[^a-z0-9.+-]+", "-", (repo + "-" + e["name"]).lower())[:150] + ".hdr.gz")
            try:
                if not os.path.exists(dest):
                    hf.record(repo, e, info["sha"], dest)
                _, hs = hf.load_recorded(dest)
                s = model.ModelShape(hs, e["name"])
                r = plan.plan(s, "iceland")
            except Exception as ex:  # noqa: BLE001
                print("fail %s %s: %s" % (repo, e["name"], str(ex)[:100]))
                continue
            c = r["chosen"] or {}
            types = collections.Counter()
            for h in hs:
                for t in h.tensors:
                    if "_exps" in t.name:
                        types[t.type_name] += t.nbytes
            et = ",".join("%s %d%%" % (k, 100 * v // max(1, sum(types.values()))) for k, v in types.most_common(3))
            spec = r.get("speculation") or {}
            row = {"repo": repo, "quant": e["name"].split("/")[-1], "gib": round(s.file_bytes / GIB, 1),
                   "arch": s.arch, "experts": s.n_expert, "used": s.n_expert_used, "mtp": s.has_mtp,
                   "verdict": r["verdict"], "mode": c.get("mode"), "tps": round(c.get("decode_tps") or 0, 1),
                   "spec": spec.get("kind") if spec.get("worth_it") else None,
                   "spec_tps": round(spec.get("decode_tps") or 0, 1), "exp_types": et,
                   "license": info.get("license"), "gated": bool(info.get("gated"))}
            rows.append(row)
            print(json.dumps(row))
    json.dump(rows, open(os.path.join(D, "scan.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
