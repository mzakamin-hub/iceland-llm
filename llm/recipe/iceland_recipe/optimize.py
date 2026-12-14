"""Settings optimizer (D5): for each ok / partial / missing candidate, a small grid over cache size x drafting,
each point scored by planner v2; the best point becomes the candidate's settings.

Lossy modes (Fast mode, fewer experts, 2-bit transcode, hot-bias, 2+2 slices) are never generated here.
Long context (use "long"): the largest context of the use's ctx_try that fits RAM with the floor's KV type.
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


def _kv_types(floor, use="chat"):
    if floor == "lossless":
        return ["f16"]
    if floor == "near" and use != "long":
        return ["q8_0"]
    # q4_0 KV: below the near floor in general; for the long use the owner accepted it (14 Dec) so 512K fits
    return ["q8_0", "q4_0"]


def _contexts(facts, eng, use, floor, prof):
    """-> [(ctx, kv)] to try, largest first. One entry for the ordinary uses."""
    u = compat.USES[use]
    kvs = _kv_types(floor, use)
    if not u.get("ctx_try"):
        return [(u["ctx"], kvs[0])]
    has_cache = eng.streaming["kind"] in ("own-cache", "odirect-cache") and facts.is_moe
    need_cache = (eng.streaming["cache_min_mb"] / 1024.0) if has_cache else 0.0
    top = min(eng.limits["max_ctx"], getattr(facts, "n_ctx_train", 0) or getattr(facts, "max_ctx", 0) or 1 << 30)
    out = []
    for ctx in u["ctx_try"]:
        if ctx > top:
            continue
        for kv in kvs:
            free = plan2._cache_budget(facts, prof, ctx, eng, kv_factor=compat.KV_FACTOR[kv]) / GIB
            if free >= max(need_cache, 0.25):
                out.append((ctx, kv))
                break
    return out[:2] or [(min(u["ctx"], top), kvs[0])]


def best(facts, eng, prof, use="chat", floor="near", measured=None, engines=None):
    """-> {"settings": {...}, "estimate": plan2 result, "grid": n} or None when nothing scores."""
    for ctx, kv in _contexts(facts, eng, use, floor, prof):
        r = _best_at(facts, eng, prof, use, ctx, kv, measured, engines)
        if r:
            return r
    return None


def _best_at(facts, eng, prof, use, ctx, kv, measured, engines):
    cmax = plan2._cache_budget(facts, prof, ctx, eng, kv_factor=compat.KV_FACTOR[kv]) / GIB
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
            e = plan2.estimate(facts, eng, prof, ctx=ctx, cache_gib=c, spec=sp, measured=measured, engines=engines,
                               kv=kv)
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
    return {"settings": settings_for(eng, facts, ctx, kv, c, sp, est, use), "estimate": est, "grid": len(pts)}


def settings_for(eng, facts, ctx, kv, cache_gib, spec, est, use="chat"):
    s = {"ctx": ctx, "kv": kv, "spec": spec}
    mb = int(cache_gib * 1024) if cache_gib else 0
    tables = getattr(facts, "table_bytes", 0) or getattr(facts, "sidecar_bytes", 0) or 0
    long_ctx = bool(compat.USES.get(use, {}).get("ctx_try"))
    if eng.id == "bmoe-cpu":
        s.update(threads=6, io_threads=4, cache_mb=mb, stream=est.get("mode") or "odirect-lru")
    elif eng.id == "bmoe-vk":
        s.update(threads=6, io_threads=4, device_cache_mb=mb, devices="Vulkan0", cache_mb=0)
    elif eng.id == "llama-cpu":
        s.update(threads=6, load_mode="mlock" if est.get("mode") == "resident" else "mmap")
    elif eng.id == "llama-vk":
        # llama.cpp reads the per-layer / n-gram table lazily only from an mmap'd file
        s.update(threads=4, gpu_layers="all", cpu_moe=bool(facts.is_moe), moe_cache_mib=mb if facts.is_moe else 0,
                 load_mode="mmap" if tables else ("dio" if facts.is_moe else "mmap"))
    elif eng.id == "llama-htp":
        s.update(threads=4, gpu_layers="all", device="HTP0")
    else:
        if mb:
            s["expert_cache_mb"] = mb
    # where the weights live: experts streamed from flash with a RAM cache, lookup tables read a row at a time
    if facts.is_moe and mb:
        s["experts"] = "flash"
    if tables:
        s["tables"] = "flash"
    if long_ctx and eng.id.startswith("bmoe") and getattr(facts, "row_bytes", 0) > (128 << 20):
        s["row_stream"] = True       # the token embedding rows too: frees their RAM for the long KV
    return s
