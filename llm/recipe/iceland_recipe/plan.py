"""Estimate planner: verdict (fits / streams / no-fit), cache size, hit curve, decode and prefill per
stream_mode, speculation. An estimate from the header alone; bmoe-server's measured planner and the
tablet benchmark replace it. Every constant names its source (BMoE = BigMoeOnEdge docs, 12 GB phone).

Decode time per token (s):
    t_cpu = active_bytes / decode_bw  +  token_demand / MOE_OVH_BW    (MoE overhead term, streamed MoE)
    t_io  = miss_bytes / (storage_seq * IO_EFF)                      miss = (1 - hit) * token_demand
    t     = max(t_cpu, t_io) + (1 - OVERLAP) * min(t_cpu, t_io)
Hit curve (global decayed-frequency cache, BMoE's default eviction):
    hit(c) = 1 - (1 - c) ** HIT_B,  c = cache / expert_bytes;  plain LRU: 0 below one token cycle.
"""
from . import device as devmod
from .model import GIB, MIB

# BMoE docs/benchmarks.md, Qwen3-30B-A3B on the phone: cache 2000 MiB -> 53 %, 4000 MiB -> 76 % hit.
HIT_B = 5.4
# Same runs: no overlap 3.47 tok/s, --overlap 3.98, 1/compute 6.2 tok/s at 225 MiB/token read:
# expert reads reach 0.46 x the sequential rate and overlap hides ~30 % of the shorter phase.
IO_EFF = 0.46
OVERLAP = 0.30
# MoE decode costs more CPU than its weight bytes: many small per-expert matmuls + routing (BMoE uses
# cached experts in place, no copy). Fitted: the phone's 0.161 s/token compute for Qwen3-30B-A3B beyond
# weight bandwidth (~0.11 s per ~1 GiB of routed expert bytes). Stage 0 (S0.4 dense vs S0.5 MoE) splits it.
COPY_BW_GBS = 9.5  # name kept for the API; it is the MoE overhead rate, not a copy
MIN_CACHE_GIB = 1.5           # BMoE cache_min_mb
KV_CTX_DEFAULT = 8192

# Speculation priors (BMoE docs/ngram.md, mtp.md): while streaming on the phone --ngram +29 %,
# --mtp -18 % (the drafts widen the read set). Resident (compute bound) priors are assumed.
SPEC_PRIOR = {("mtp", "stream"): 0.82, ("ngram", "stream"): 1.29,
              ("mtp", "resident"): 1.40, ("ngram", "resident"): 1.15}

# mode -> (lossless, engine flags or None when it needs our BMoE patches, gate)
MODES = {
    "resident": (True, ["--load-all"], None),
    "mmap": (True, [], None),
    "odirect-lru": (True, ["--moe-stream", "--overlap"], None),
    "pread-slab": (True, None, "M3b clean-room patch (tarkh idea)"),
    "prefetch": (True, ["--moe-stream", "--overlap", "--predict-prefetch"], None),
    "lazy-rows": (True, ["--moe-stream", "--overlap", "--row-stream"], None),
    "split-2+2": (False, None, "M8: 2+2-bit expert slices (q4elite method) + re-quant"),
    "hot-bias": (False, ["--moe-stream", "--overlap", "--expert-substitute", "0.1"], None),
    "dsp-fused": (True, None, "stages 2b + 5 and the FastRPC dynamic-mapping work"),
    "gpu-cache": (True, None, "stage 1: turnip test-backend-ops + 30 min no GPU hang"),
}
STREAM_MODES = [m for m in MODES if m != "resident"]


def hit_rate(cache_bytes, expert_bytes, token_demand, policy="decay"):
    if expert_bytes <= 0:
        return 1.0
    c = min(1.0, max(0.0, cache_bytes / expert_bytes))
    if c >= 1.0:
        return 1.0
    if policy == "lru" and cache_bytes < token_demand:
        return 0.0
    return 1.0 - (1.0 - c) ** HIT_B


def decode_time(t_cpu, t_io, overlap):
    return max(t_cpu, t_io) + (1.0 - overlap) * min(t_cpu, t_io)


def plan(shape, dev, ctx=KV_CTX_DEFAULT, kv_type_bytes=2.0, speculation="auto"):
    if isinstance(dev, str):
        dev = devmod.get(dev)
    gb = 1e9
    budget = (dev["ram_usable_gib"] - dev["desktop_reserve_gib"] - dev["runtime_overhead_gib"]) * GIB
    kv = shape.kv_bytes_per_token(kv_type_bytes) * ctx
    b = shape.bytes
    experts, rows, tables, mtp, dense = b["expert"], b["rows"], b["tables"], b["mtp"], b["dense"]
    token_demand = shape.token_demand_bytes
    notes = []
    if shape.unknown_types:
        notes.append("unknown ggml types %s: sizes taken from tensor offsets" % shape.unknown_types)
    if shape.sliding_window:
        notes.append("KV counted as full attention on every layer (sliding-window layers make it smaller)")
    if tables:
        notes.append("%.2f GiB of hashed per-layer / Engram tables stay on flash (mmap, random access): "
                     "needs random 4 KiB QD16 reads (stage 0 fio row, >= 300 MB/s)" % (tables / GIB))

    resident_need = dense + rows + tables + mtp + experts + kv
    # streaming: experts + big tables stay on flash; the MTP head is loaded only with --mtp
    stream_base = dense + rows + kv
    min_cache = max(MIN_CACHE_GIB * GIB, token_demand * 1.1) if shape.is_moe else 0
    disk_ok = shape.file_bytes <= dev["disk_free_gib"] * GIB

    if not disk_ok:
        verdict = "no-fit"
        notes.append("file %.1f GiB > free disk %.1f GiB" % (shape.file_bytes / GIB, dev["disk_free_gib"]))
    elif resident_need <= budget:
        verdict = "fits"
    elif shape.is_moe and stream_base - rows + min(min_cache, experts) <= budget:
        verdict = "streams"
    else:
        verdict = "no-fit"
        notes.append("dense model larger than RAM: only MoE experts can stream" if not shape.is_moe else
                     "resident part + minimum cache (%.2f GiB) > budget" % ((stream_base - rows + min_cache) / GIB))

    bw = dev["decode_eff_bw_gbs"] * gb
    copy_bw = COPY_BW_GBS * gb
    io_bw = dev["storage_seq_gbs"] * IO_EFF * gb
    accels = set(dev.get("accelerators") or [])

    def entry(mode, **kw):
        lossless, flags, gate = MODES[mode]
        e = {"mode": mode, "lossless": lossless, "runnable": flags is not None, "decode_tps": None}
        if gate:
            e["gate"] = gate
        e.update(kw)
        return e

    def stream(mode, base, miss_scale=1.0, hit_bonus=0.0, overlap=OVERLAP, io_scale=1.0, policy="decay",
               cache_cap=None, note=None):
        if base + min_cache > budget:
            return entry(mode, note="resident part %.2f GiB + minimum cache does not fit the %.2f GiB budget"
                         % (base / GIB, budget / GIB))
        cap = dev["cache_cap_gib"] * GIB if cache_cap is None else cache_cap
        cache = max(0.0, min(budget - base, cap, experts))
        h = min(1.0, hit_rate(cache, experts, token_demand, policy) + hit_bonus)
        miss = (1 - h) * token_demand * miss_scale
        t_cpu = shape.active_bytes / bw + token_demand / copy_bw
        t_io = miss / (io_bw * io_scale)
        t = decode_time(t_cpu, t_io, overlap)
        e = entry(mode, cache_gib=round(cache / GIB, 2), hit=round(h, 3), miss_mib_per_token=round(miss / MIB, 1),
                  t_cpu_s=round(t_cpu, 4), t_io_s=round(t_io, 4), decode_tps=round(1 / t, 2))
        if note:
            e["note"] = note
        return e

    modes = []
    if verdict == "fits":
        t_cpu = shape.active_bytes / bw
        modes.append(entry("resident", cache_gib=round(experts / GIB, 2), hit=1.0, miss_mib_per_token=0.0,
                           t_cpu_s=round(t_cpu, 4), t_io_s=0.0, decode_tps=round(1 / t_cpu, 2)))
    if shape.is_moe and verdict != "no-fit":
        modes.append(stream("mmap", stream_base, policy="lru", overlap=0.0, io_scale=0.5, cache_cap=budget,
                            note="page cache only, not pinned: long stalls (BMoE: aggregate collapses)"))
        modes.append(stream("odirect-lru", stream_base))
        modes.append(stream("pread-slab", stream_base,
                            note="no measurement yet: prior equal to odirect-lru, A/B at stage 3"))
        modes.append(stream("prefetch", stream_base, io_scale=0.85,
                            note="BMoE: --prefetch 2x slower on gpt-oss (top-4); router-ahead predictor open "
                                 "on top-8 models; prior = wasted reads, no gain"))
        if rows:
            modes.append(stream("lazy-rows", stream_base - rows,
                                note="%.2f GiB of token-embedding rows read on demand (--row-stream)" % (rows / GIB)))
        else:
            modes.append(entry("lazy-rows", note="no row-gathered table besides the tied output head"))
        modes.append(stream("split-2+2", stream_base, miss_scale=0.5,
                            note="cold misses read the 2-bit half only (lossy, KLD scored)"))
        modes.append(stream("hot-bias", stream_base, hit_bonus=0.08,
                            note="--expert-substitute: misses cut ~half in the paper; experimental (lossy)"))
        for mode, need in (("dsp-fused", "npu"), ("gpu-cache", "gpu")):
            if need in accels:
                modes.append(stream(mode, stream_base, overlap=0.8))
            else:
                modes.append(entry(mode))

    def ok(m):
        return m.get("decode_tps") and m["lossless"] and m["mode"] != "mmap"
    best = max((m for m in modes if ok(m)), key=lambda m: m["decode_tps"], default=None)
    chosen = max((m for m in modes if ok(m) and m["runnable"]), key=lambda m: m["decode_tps"], default=None)
    # take an extra engine option only when its predicted gain is >= 5 % over the proven path
    base_m = next((m for m in modes if m["mode"] in ("resident", "odirect-lru") and m.get("decode_tps")), None)
    if chosen and base_m and chosen is not base_m and chosen["decode_tps"] < base_m["decode_tps"] * 1.05:
        chosen = base_m

    spec = None
    if chosen:
        kind = speculation
        regime = "resident" if chosen["mode"] == "resident" else "stream"
        if kind == "auto":
            cands = [k for k in (("mtp",) if shape.has_mtp else ()) + ("ngram",)]
            kind = max(cands, key=lambda k: SPEC_PRIOR[(k, regime)])
        if kind != "none":
            f = SPEC_PRIOR[(kind, regime)]
            spec = {"kind": kind, "n_draft": 1 if kind == "mtp" else 3, "factor": f,
                    "decode_tps": round(chosen["decode_tps"] * f, 2), "worth_it": f >= 1.15,
                    "note": "prior from BMoE measurements; kept only if >= 15 % faster with identical greedy output"}
            if kind == "ngram":
                spec["note"] += " (gain depends on repetitive / copy-heavy text)"

    # prefill (CPU): 2 FLOP per weight, ~2 weights per byte at ~4-bit; streaming re-reads the missed
    # experts once per ubatch (every expert is routed to by some token of a 512-token batch)
    prefill = None
    if chosen:
        ubatch = 512
        t_comp = 2 * shape.active_bytes * 2 / (dev["prefill_gflops"] * 1e9)
        cache_b = (chosen.get("cache_gib") or 0) * GIB
        reread = max(0.0, experts - cache_b) if chosen["mode"] != "resident" else 0.0
        prefill = {"device": "cpu", "ubatch": ubatch,
                   "prefill_tps": round(1 / (t_comp + reread / io_bw / ubatch), 1),
                   "note": "NPU prefill (stage 2 / M7) expected 100-450 tok/s on long prompts"}

    return {
        "device": dev["name"], "verdict": verdict, "ctx": ctx,
        "budget_gib": round(budget / GIB, 2), "kv_gib": round(kv / GIB, 3),
        "resident_need_gib": round(resident_need / GIB, 2), "min_cache_gib": round(min_cache / GIB, 2),
        "chosen": chosen, "best_predicted": best, "modes": modes, "speculation": spec, "prefill": prefill,
        "assumed": sorted(k for k in ("decode_eff_bw_gbs", "prefill_gflops", "storage_rand4k_qd16_gbs",
                                       "runtime_overhead_gib") if k not in dev.get("measured", [])),
        "constants": {"HIT_B": HIT_B, "IO_EFF": IO_EFF, "OVERLAP": OVERLAP, "COPY_BW_GBS": COPY_BW_GBS},
        "notes": notes,
    }
