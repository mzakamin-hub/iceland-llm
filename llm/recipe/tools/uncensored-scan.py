#!/usr/bin/env python3
"""Find modified (abliterated / heretic / uncensored / decensored) fine-tunes of modern model families on Hugging
Face, record GGUF headers only (HTTP range reads, no model download), Qwen4 first.
    uncensored-scan.py OUT_DIR [--max-repos 70] [--per-repo 3] [--max-gib 60]
Writes OUT_DIR/*.hdr.gz (skips ones already there) and OUT_DIR/repos.tsv."""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf  # noqa: E402

GIB = 1024 ** 3
MOD_RE = re.compile(r"(?i)abliterat|heretic|uncensor|decensor|refusal|derestrict")
# modern families, in priority order (first match decides the family)
FAMILIES = [
    ("qwen4", r"qwen-?4"),
    ("qwen3.6", r"qwen-?3\.6"),
    ("qwen3.5", r"qwen-?3\.5"),
    ("qwen3-coder", r"qwen-?3-?coder"),
    ("qwen3-moe", r"qwen-?3-?(30b|235b|next|80b)"),
    ("glm", r"glm-?(4\.[5-9]|5)"),
    ("gpt-oss", r"gpt-?oss"),
    ("gemma4", r"gemma-?(4|3n)"),
    ("deepseek-v4-distill", r"deepseek-?v4"),
    ("qwen3-dense", r"qwen-?3-"),
]
QUERIES = (["Qwen4 abliterated", "Qwen4 heretic", "Qwen4 uncensored", "Qwen4-35B-A3B abliterated",
            "Qwen4-35B-A3B heretic", "Qwen4-35B-A3B uncensored", "Qwen4 decensored", "Qwen4 refusal",
            "Qwen4 derestricted"] +
           ["%s %s" % (f, m) for f in ("Qwen3.6", "Qwen3.5", "Qwen3-Coder-30B-A3B", "Qwen3-30B-A3B", "Qwen3-Next",
                                       "GLM-4.5-Air", "GLM-4.6", "gpt-oss", "gemma-4", "gemma-3n")
            for m in ("abliterated", "heretic", "uncensored")])
# quant preference for the streaming engines (near-lossless floor first, then the smaller ones the floor may still take)
PREF = ["UD-Q4_K_XL", "IQ4_XS", "Q4_K_M", "UD-IQ4_XS", "Q4_K_S", "IQ4_NL", "UD-Q3_K_XL", "Q5_K_M", "Q8_0", "Q3_K_M"]


def family(name):
    for fam, rx in FAMILIES:
        if re.search(rx, name, re.I):
            return fam
    return None


def quant_of(name):
    n = name.upper().replace("-", "_")
    for q in sorted(PREF, key=len, reverse=True):
        if q.replace("-", "_") in n:
            return q
    return None


def slug(s):
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-")[:150]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--max-repos", type=int, default=70)
    p.add_argument("--per-repo", type=int, default=3)
    p.add_argument("--max-gib", type=float, default=60.0)
    p.add_argument("--skip-family", action="append", default=[], help="families already scanned")
    p.add_argument("--per-family", type=int, default=0, help="at most N repos per family (0 = no cap)")
    p.add_argument("--queries", choices=["all", "others"], default="all")
    a = p.parse_args(argv)
    queries = QUERIES if a.queries == "all" else [q for q in QUERIES if not q.lower().startswith("qwen4")]
    os.makedirs(a.out, exist_ok=True)
    repos = {}
    for q in queries:
        try:
            hits = hf.search(q, limit=40)
        except Exception as ex:  # noqa: BLE001
            print("search %r failed: %s" % (q, ex), flush=True)
            continue
        for h in hits:
            rid = h["id"]
            fam = family(rid)
            if not MOD_RE.search(rid) or not fam or fam in a.skip_family:
                continue
            repos.setdefault(rid, dict(h, family=fam))
        time.sleep(0.3)
    order = [f for f, _ in FAMILIES]
    ranked = sorted(repos.values(), key=lambda r: (order.index(r["family"]), -(r.get("downloads") or 0)))
    print("repos found: %d (qwen4 %d)" % (len(ranked), sum(r["family"] == "qwen4" for r in ranked)), flush=True)
    if a.per_family:
        n, kept = {}, []
        for r in ranked:
            n[r["family"]] = n.get(r["family"], 0) + 1
            if n[r["family"]] <= a.per_family:
                kept.append(r)
        ranked = kept
    tsv_path = os.path.join(a.out, "repos.tsv")
    new = not os.path.exists(tsv_path)
    tsv = open(tsv_path, "a", encoding="utf-8")
    if new:
        tsv.write("family\trepo\tdownloads\tlikes\tupdated\tbase_model\tlicense\trecorded\tnote\n")
    fetched = 0
    for r in ranked[:a.max_repos]:
        rid, note, rec = r["id"], "", []
        base = lic = ""
        try:
            info = hf.model_info(rid)
            base = info.get("base_model") or ""
            base = ",".join(base) if isinstance(base, list) else str(base)
            lic = str(info.get("license") or "")
            if info.get("gated"):
                note = "gated: skipped"
                raise StopIteration
            files = [f for f in hf.gguf_files(rid) if f["kind"] == "model" and f["size"] <= a.max_gib * GIB]
            pick, seen = [], set()
            for q in PREF:
                for f in files:
                    if quant_of(f["name"]) == q and q not in seen:
                        pick.append(f)
                        seen.add(q)
                        break
                if len(pick) >= a.per_repo:
                    break
            if not pick:
                note = "no GGUF in the preferred quants under %.0f GiB (%d model files)" % (a.max_gib, len(files))
            for f in pick:
                out = os.path.join(a.out, slug(rid + "-" + f["name"].rsplit("/", 1)[-1]) + ".hdr.gz")
                if not os.path.exists(out):
                    meta = hf.record(rid, f, "main", out)
                    fetched += sum(s["header_len"] for s in meta["shards"])
                rec.append(quant_of(f["name"]))
                time.sleep(0.2)
        except StopIteration:
            pass
        except Exception as ex:  # noqa: BLE001
            note = "error: %s" % str(ex)[:120]
        tsv.write("\t".join(str(x) for x in (r["family"], rid, r.get("downloads"), r.get("likes"),
                                              (r.get("updated") or "")[:10], base, lic, ",".join(rec), note)) + "\n")
        tsv.flush()
        print("%-12s %-70s %s %s" % (r["family"], rid, ",".join(rec), note), flush=True)
    tsv.close()
    print("header bytes fetched: %.1f MiB" % (fetched / 2 ** 20))


if __name__ == "__main__":
    main()
