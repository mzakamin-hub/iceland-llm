"""Settings optimizer (D5): for each ok / partial / missing candidate, a small grid over cache size x drafting,
each point scored by planner v2; the best point becomes the candidate's settings.

Lossy modes (Fast mode, fewer experts, 2-bit transcode, hot-bias, 2+2 slices) are never generated here.
"""
from . import compat, plan2, profile as profmod
from .model import GIB

CACHE_STEPS = (1.0, 0.75, 0.5)


def _round_down(x, step=0.25):
    return int(x / step) * step


def _spec_options(facts, eng, use):
    opts = ["none"]
    if "mtp" in eng.spec and facts.has_mtp:
        opts.append("mtp")
    if "ngram" in eng.spec:
        opts.append("ngram")
    if "lookup" in eng.spec and use == "coding":
        opts.append("lookup")
    return opts


def best(facts, eng, prof, use="chat", floor="near", measured=None, engines=None):
    """-> {"settings": {...}, "estimate": plan2 result, "grid": n} or None when nothing scores."""
    ctx = compat.USES[use]["ctx"]
    kv = "f16" if floor == "lossless" else "q8_0"
    cmax = plan2._cache_budget(facts, prof, ctx, eng, kv_factor=1.0 if kv == "f16" else 0.53) / GIB
    has_cache = eng.streaming["kind"] in ("own-cache", "odirect-cache") and facts.is_moe
    if has_cache:
        cmax = min(cmax, facts.expert_bytes / GIB)
        if eng.id.startswith("bmoe-cpu"):
            cmax = min(cmax, profmod.value(prof, "ram.budget_gib"))
        caches = sorted({_round_down(cmax * s) for s in CACHE_STEPS if cmax * s * 1024 >= eng.streaming["cache_min_mb"]},
                        reverse=True)
    else:
        caches = [None]
    pts = []
    for c in caches:
        for sp in _spec_options(facts, eng, use):
            e = plan2.estimate(facts, eng, prof, ctx=ctx, cache_gib=c, spec=sp, measured=measured, engines=engines)
            if e.get("point"):
                pts.append((e["point"], c, sp, e))
    if not pts:
        return None
    pts.sort(key=lambda p: (-p[0], -(p[1] or 0)))
    point, c, sp, est = pts[0]
    # keep drafting only when it is worth >= 15 % (v1 rule)
    if sp != "none":
        base = max((p for p in pts if p[2] == "none" and p[1] == c), key=lambda p: p[0], default=None)
        if base and point < base[0] * 1.15:
            point, c, sp, est = base
    return {"settings": settings_for(eng, facts, ctx, kv, c, sp, est), "estimate": est, "grid": len(pts)}


def settings_for(eng, facts, ctx, kv, cache_gib, spec, est):
    s = {"ctx": ctx, "kv": kv, "spec": spec}
    mb = int(cache_gib * 1024) if cache_gib else 0
    if eng.id == "bmoe-cpu":
        s.update(threads=6, io_threads=4, cache_mb=mb, stream=est.get("mode") or "odirect-lru")
    elif eng.id == "bmoe-vk":
        s.update(threads=6, io_threads=4, device_cache_mb=mb, devices="Vulkan0", cache_mb=0)
    elif eng.id == "llama-cpu":
        s.update(threads=6, load_mode="mlock" if est.get("mode") == "resident" else "mmap")
    elif eng.id == "llama-vk":
        s.update(threads=4, gpu_layers="all", cpu_moe=bool(facts.is_moe), moe_cache_mib=mb if facts.is_moe else 0,
                 load_mode="dio" if facts.is_moe else "mmap")
    elif eng.id == "llama-htp":
        s.update(threads=4, gpu_layers="all", device="HTP0")
    else:
        if mb:
            s["expert_cache_mb"] = mb
    return s
