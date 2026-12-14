#!/usr/bin/env python3
"""Assess every recorded header in DIR and write a markdown report grouped by model family (priority order),
best file per repo first. Uses the same assess / optimizer as the studio.
    family-report.py DIR OUT.md [--use coding] [--profile plain] [--priority qwen4,qwen3.6,...]"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import choose, compat, hf, model, profile, registry  # noqa: E402

FAMS = [("Qwen4", r"qwen-?4"), ("Qwen3.6 / 3.8", r"qwen-?3\.[68]"), ("Qwen3.5", r"qwen-?3\.5"),
        ("Qwen3-Coder", r"qwen-?3-?coder"), ("Qwen3 MoE / Next / VL / Omni", r"qwen-?3"), ("Gemma 4", r"gemma"),
        ("GLM", r"glm"), ("gpt-oss", r"gpt-?oss"), ("other", r".")]


def fam(c):
    s = (c["repo"] + " " + c["file"]).lower()
    for f, rx in FAMS:
        if re.search(rx, s):
            return f
    return "other"


def row(c, engine):
    return next((r for r in c["rows"] if r["engine"] == engine), None) or {}


def rng(t):
    return "-" if not t else ("%.1f-%.1f" % (t[0], t[1]))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--use", default="coding")
    p.add_argument("--floor", default="near")
    p.add_argument("--profile", default="plain")
    a = p.parse_args(argv)
    E = registry.load()
    prof = profile.fake(a.profile)
    cards = []
    for n in sorted(os.listdir(a.src)):
        if not n.endswith(".hdr.gz"):
            continue
        try:
            f, meta = compat.facts_from_recorded(os.path.join(a.src, n))
            c = choose.assess(f, E, prof, a.use, a.floor, repo=meta.get("repo", ""))
            c["partial_of"] = getattr(f, "partial_of", None)
            cards.append(c)
        except Exception as ex:  # noqa: BLE001
            print("skip %s: %s" % (n, ex), file=sys.stderr)
    rec = choose.recommend(cards, prof, top=len(cards))
    ok = {c["file"] + "|" + c["repo"]: c for c in rec["recommended"]}
    refused = {c["file"] + "|" + c["repo"]: c["refused"] for c in rec["refused"]}
    out = ["# Modified (abliterated / heretic / uncensored) models: compatibility on the Pad 4",
           "", "Use: %s. Quality floor: %s. Profile: %s. Speeds are estimates (ranges) until measured on the tablet; "
           "quality is a prior from bits per weight until our KLD gate runs. Headers only were read; nothing was "
           "downloaded." % (a.use, a.floor, prof.get("name", a.profile)), ""]
    for f, _ in FAMS:
        group = [c for c in cards if fam(c) == f]
        if not group:
            continue
        runs = [c for c in group if (c["file"] + "|" + c["repo"]) in ok]
        runs.sort(key=lambda c: -(((row(c, c["best_now"]).get("estimate") or {}).get("tok_s")) or [0, 0])[1])
        out += ["## %s (%d files, %d recommendable)" % (f, len(group), len(runs)), "",
                "| File | Repo | Quant | GiB | Quality | Best engine now | Chips | tok/s | Cache MiB | Drafting | Later |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in runs:
            b = row(c, c["best_now"])
            st = b.get("settings") or {}
            later = row(c, c["best_later"])
            out.append("| %s | %s | %s | %.1f | %s | %s | %s | %s | %s | %s | %s |" % (
                c["file"], c["repo"], c["quant"], c["size_gib"], c["quality"], b.get("engine", "-"),
                b.get("chips", "-"), rng((b.get("estimate") or {}).get("tok_s")),
                st.get("cache_mb") or st.get("moe_cache_mib") or st.get("device_cache_mb") or "-",
                st.get("spec") or "none",
                ("%s %s" % (later.get("engine"), rng((later.get("estimate") or {}).get("tok_s")))) if later else "-"))
        rest = [c for c in group if (c["file"] + "|" + c["repo"]) not in ok]
        if rest:
            out += ["", "Not recommended:", ""]
            for c in rest:
                out.append("- %s (%s): %s" % (c["file"], c["repo"], refused.get(c["file"] + "|" + c["repo"], "?")))
        out.append("")
    open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("wrote %s: %d files, %d recommendable" % (a.out, len(cards), len(rec["recommended"])))


if __name__ == "__main__":
    main()
