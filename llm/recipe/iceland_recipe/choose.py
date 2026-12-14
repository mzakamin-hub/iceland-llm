"""Assess and recommend (D5): the library behind `iceland-recipe assess / recommend` and the studio browser.

assess(facts)      -> card: facts, quality class, one row per engine (status, why, estimate range, settings)
recommend(cards)   -> top N files for a use and quality floor, each with a one-line reason; files that do not
                      fit on the disk are refused (owner, 14 Dec: no size cap, only "does not fit")
"""
import re

from . import compat, optimize, plan2, profile as profmod
from .model import GIB

CHIP_WORDS = {"cpu": "CPU", "gpu": "GPU", "npu": "NPU"}


def chips_text(prefill, decode):
    return "%s prompt + %s writing" % (CHIP_WORDS[prefill], CHIP_WORDS[decode])


def assess(facts, engines, prof, use="chat", floor="near", measured=None, gates=None, licence="", repo=""):
    rows = plan2.plan_all(facts, engines, prof, use, measured=measured)
    qcls, qsrc = compat.quality(facts, gates)
    for r in rows:
        r["chips"] = chips_text(r["prefill"], r["decode"])
        if r["status"] != "no":
            opt = optimize.best(facts, engines[r["engine"]], prof, use, floor, measured=measured, engines=engines)
            if opt:
                r["settings"] = opt["settings"]
                r["estimate"] = opt["estimate"]
    best_now = next((r for r in rows if r["status"] in ("ok", "partial") and (r.get("estimate") or {}).get("point")), None)
    best_later = max((r for r in rows if r["status"] == "missing" and (r.get("estimate") or {}).get("point")),
                     key=lambda r: r["estimate"]["point"], default=None)
    return {
        "repo": repo, "file": facts.name, "format": facts.format, "arch": facts.arch, "quant": facts.quant,
        # disk: the file plus any companion file it cannot run without (e.g. the .tarkh PLE table)
        "size_gib": round((facts.file_bytes + (getattr(facts, "sidecar_bytes", 0) or 0)) / GIB, 2),
        "quality": qcls, "quality_source": qsrc,
        "dense_gib": round(facts.dense_bytes / GIB, 2), "expert_gib": round(facts.expert_bytes / GIB, 2),
        "bpw": round(facts.bpw(), 2), "moe": facts.is_moe, "has_mtp": facts.has_mtp,
        "meets_floor": compat.meets_floor(qcls, floor), "licence": licence, "use": use, "floor": floor,
        "rows": rows, "best_now": best_now and best_now["engine"],
        "best_later": best_later and best_later["engine"],
        "engines_ok": sum(1 for r in rows if r["status"] in ("ok", "partial")),
        "engines_possible": sum(1 for r in rows if r["status"] != "no"),
    }


def _pt(row):
    return ((row or {}).get("estimate") or {}).get("point") or 0.0


def recommend(cards, prof, top=3, installed=None):
    """Rank cards: within the floor, by the best runnable estimate now; ties by how many engines can read the
    file (shared-file rule), then by size. Files larger than the free disk are refused, not hidden."""
    free = profmod.value(prof, "disk.free_gib", 0.0)
    installed = set(installed or [])
    keep, refused, seen = [], [], set()
    for c in cards:
        key = (c["file"].lower(), round(c["size_gib"], 2))
        if key in seen:
            refused.append(dict(c, refused="duplicate of the same file in another repo"))
            continue
        seen.add(key)
        if not c["meets_floor"]:
            refused.append(dict(c, refused="quality %s below the floor %s" % (c["quality"], c["floor"])))
            continue
        if c["size_gib"] > free and c["file"] not in installed:
            refused.append(dict(c, refused="%.1f GiB does not fit the %.1f GiB free" % (c["size_gib"], free)))
            continue
        if not c["best_now"] and not c["best_later"]:
            refused.append(dict(c, refused="no engine can run it"))
            continue
        keep.append(c)

    def now(c):
        return _pt(next((r for r in c["rows"] if r["engine"] == c["best_now"]), None))

    def later(c):
        return _pt(next((r for r in c["rows"] if r["engine"] == c["best_later"]), None))
    keep.sort(key=lambda c: (-now(c), -c["engines_possible"], -later(c), c["size_gib"]))
    out = []
    for c in keep[:top]:
        out.append(dict(c, reason=reason(c, free, installed)))
    return {"recommended": out, "refused": refused, "free_gib": free, "considered": len(cards)}


_VARIANT_RE = re.compile(r"(?i)(abliterat\w*|uncensor\w*|heretic|heresy|decensor\w*)")


def variant(c):
    """'abliterated' etc. when the file or repo is a modified fine-tune of the base model (shown, not hidden)."""
    m = _VARIANT_RE.search(c["file"] + " " + (c.get("repo") or ""))
    return m.group(1).lower() if m else ""


def reason(c, free, installed=()):
    rows = {r["engine"]: r for r in c["rows"]}
    parts = []
    v = variant(c)
    if v:
        parts.append("modified fine-tune (%s)" % v)
    n = c["engines_possible"]
    parts.append("runs on %d engine%s" % (n, "" if n == 1 else "s"))
    parts.append({"lossless": "lossless", "near": "near-lossless", "unchecked": "unchecked quant",
                  "lossy": "lossy"}[c["quality"]] + (" (prior)" if c["quality_source"] == "prior" else ""))
    bn = rows.get(c["best_now"])
    if bn:
        lo, hi = bn["estimate"]["tok_s"]
        parts.append("%s now on %s (%s)" % (_range(lo, hi), bn["chips"], bn["engine"]))
    bl = rows.get(c["best_later"])
    if bl and _pt(bl) > _pt(bn):
        lo, hi = bl["estimate"]["tok_s"]
        parts.append("%s once %s" % (_range(lo, hi), bl["why"].split(";")[0]))
    parts.append("%.1f GB disk%s" % (c["size_gib"] * GIB / 1e9, "" if c["file"] not in installed else ", installed"))
    if c["size_gib"] < free:
        parts.append("%.0f GiB free after" % (free - c["size_gib"]))
    return ": ".join([c["quant"], ", ".join(parts)])


def _range(lo, hi):
    return ("%.1f tok/s" % lo) if abs(hi - lo) < 0.05 else ("%.1f-%.1f tok/s" % (lo, hi))
