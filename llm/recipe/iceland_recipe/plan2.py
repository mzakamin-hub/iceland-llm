"""Planner v2 (D4): decode / prefill estimate per (file, engine, chip), as a range unless measured.

Constants, in priority order: measured (our measured.db rows) > published (another device with our SoC,
calibrated here, scaled to our storage) > default (v1 constants and the priors below).

Paths:
  cpu-stream   bmoe-cpu, llama-cpu: the v1 model (plan.plan) unchanged
  cpu-native   qwen4-engine: llama-cpu resident x its published speed-up
  gpu-cache    bmoe-vk, llama-vk, tensorfold-vk: t = max(t_gpu, t_io + t_up) + (1 - OVERLAP) * min(...)
  npu-stream   llama-distilled-qwen4-htp, hexpiston: t = active * K + miss / R, K and R fitted to the
               engine's published points (R scaled by our storage / theirs for the low end)
  npu-resident llama-htp: t = active / npu_bw, npu_bw from its published point
"""
from . import compat, plan as v1plan, profile as profmod
from .model import GIB

GB = 1e9
# Defaults (no published or measured value yet) -------------------------------------------------------------
GPU_EFF = 0.5          # share of gpu.bw_gbs a MoE decode reaches (assumed; stage 1 measures)
UPLOAD_BW_GBS = 10.0   # host -> GPU cache copy of a missed expert on unified memory (assumed)
GPU_PREFILL_X = 2.0    # GPU prefill vs CPU prefill (assumed; stage 1 pp512)
NPU_PREFILL = (100.0, 450.0)   # tok/s, v1 note (stage 2 / M7)
QWEN4_ENGINE_X = (1.0, 22.0 / 12.3)   # mladenrtl/qwen4-engine README: 22 vs 12.3 tok/s llama.cpp CPU, M3 Pro
DEFAULT_RANGE = (0.8, 1.15)    # estimate band when a main constant is a default
SPEC_PRIOR_ACCEL = {"mtp": 1.4, "dflash2": 1.6, "ngram": 1.15, "lookup": 1.15, "drafter": 1.4}

# Reference model for the published NPU points: Qwen4-35B-A3B at IQ4_NL, derived from the recorded IQ4_XS
# header (mradermacher tablefree) with the experts scaled by bits per weight (tools/calib-ref.py);
# tests/test_plan2.py re-derives it.
REF = {"qwen4-35b-a3b": {"IQ4_NL": {"expert_gib": 17.0818, "demand_gib": 0.5338, "active_gib": 2.4837},
                         "Q3_K": {"expert_gib": 13.0486, "demand_gib": 0.4078, "active_gib": 2.3577}}}

PATH = {"bmoe-cpu": "cpu-stream", "llama-cpu": "cpu-stream", "qwen4-engine": "cpu-native",
        "bmoe-vk": "gpu-cache", "llama-vk": "gpu-cache", "tensorfold-vk": "gpu-cache",
        "llama-distilled-qwen4-htp": "npu-stream", "hexpiston": "npu-stream", "llama-htp": "npu-resident",
        "tarkh-cpu": "cpu-own-stream", "strata": "no-build"}
# tarkh CPU (engine-own hot-expert pool + pread of cold experts): seconds per GiB of weights touched per token,
# from its published plain decode point (no drafting). The CPU of the publisher's phone is a generation older
# than ours; the band keeps the published K as its low end until our tablet measures.
TARKH_OURS_X = (1.0, 1.25)


def v1_device(prof):
    """v1 device dict from a v2 profile (measured fields replace the v1 priors)."""
    from . import device
    d = device.get("iceland")
    m = list(d.get("measured") or [])
    for k2, k1 in (("storage.seq_gbs", "storage_seq_gbs"), ("storage.rand4k_gbs", "storage_rand4k_qd16_gbs"),
                   ("cpu.bw_gbs", "decode_eff_bw_gbs"), ("cpu.prefill_gflops", "prefill_gflops"),
                   ("disk.free_gib", "disk_free_gib")):
        f = prof["fields"].get(k2)
        if f and f["value"] is not None:
            d[k1] = f["value"]
            if f["source"] == "measured" and k1 not in m:
                m.append(k1)
    d["measured"] = m
    d["name"] = prof.get("name", "iceland")
    return d


def _hit(cache, experts):
    return v1plan.hit_rate(cache, experts, 0)


def _ref(point):
    return (REF.get(point["model"]) or {}).get(point["quant"])


def fit_npu_stream(points, r_fixed_gbs=None):
    """K (s per active GiB) and R (effective miss read rate, GB/s at the publisher's storage) from published
    points. Two points: solve both. One point: R given (shared DSP DMA path), K solved."""
    rows = []
    for p in points:
        ref = _ref(p)
        if not ref:
            continue
        h = _hit(p["cache_gib"] * GIB, ref["expert_gib"] * GIB)
        miss_gb = (1 - h) * ref["demand_gib"] * GIB / GB
        rows.append((1.0 / p["tok_s"], ref["active_gib"], miss_gb, p["storage_gbs"]))
    if len(rows) >= 2:
        (t1, a1, m1, s1), (t2, a2, m2, s2) = rows[0], rows[-1]
        det = a1 * m2 - a2 * m1
        if abs(det) < 1e-12:
            return None
        k = (t1 * m2 - t2 * m1) / det
        inv_r = (a1 * t2 - a2 * t1) / det
        if k <= 0 or inv_r <= 0:
            return None
        return {"K": k, "R": 1.0 / inv_r, "storage_gbs": s1, "points": len(rows)}
    if len(rows) == 1 and r_fixed_gbs:
        t, a, m, s = rows[0]
        k = (t - m / r_fixed_gbs) / a
        return {"K": k, "R": r_fixed_gbs, "storage_gbs": s, "points": 1} if k > 0 else None
    return None


def _cache_budget(facts, prof, ctx, eng, kv_factor=0.53):
    budget = profmod.value(prof, "ram.budget_gib") * GIB
    kv = facts.kv_bytes_per_token * ctx * kv_factor
    reserve = (eng.streaming.get("npu_reserve_mb") or 0) << 20
    return max(0.0, budget - facts.dense_bytes - kv - reserve)


def estimate(facts, eng, prof, ctx=8192, cache_gib=None, spec=None, measured=None, engines=None, kv="q8_0"):
    """-> {"engine", "path", "tok_s": [lo, hi], "source", "cache_gib", "hit", "prefill_tok_s", "detail"}.
    kv: the KV cache type (f16 / q8_0 / q4_0); it sizes the KV against the RAM budget."""
    kvf = compat.KV_FACTOR.get(kv, 0.53)
    path = PATH.get(eng.id, "cpu-stream")
    out = {"engine": eng.id, "path": path, "decode": eng.decode_chip, "prefill": eng.prefill_chip}
    m = _measured(measured, eng.id, facts)
    storage = profmod.value(prof, "storage.seq_gbs", 2.3)
    if path == "cpu-stream" or path == "cpu-native":
        if facts.shape is None:
            return _none(out, "no GGUF shape")
        dev = v1_device(prof)
        if cache_gib is not None:
            dev["cache_cap_gib"] = cache_gib
        r = v1plan.plan(facts.shape, dev, ctx=ctx, kv_type_bytes=2.0 * kvf, speculation="none")
        if eng.id == "llama-cpu":
            mode = next((x for x in r["modes"] if x["mode"] == ("resident" if r["verdict"] == "fits" else "mmap")), None)
        else:
            mode = r["chosen"] if eng.id == "bmoe-cpu" else next((x for x in r["modes"] if x["mode"] == "resident"), None)
        if not mode or not mode.get("decode_tps"):
            return _none(out, "v1: %s" % r["verdict"])
        est = mode["decode_tps"]
        lo, hi = est * DEFAULT_RANGE[0], est * DEFAULT_RANGE[1]
        if path == "cpu-native":
            lo, hi = est * QWEN4_ENGINE_X[0], est * QWEN4_ENGINE_X[1]
        out.update(tok_s=[lo, hi], point=est, source="estimate", cache_gib=mode.get("cache_gib"), hit=mode.get("hit"),
                   mode=mode["mode"], prefill_tok_s=(r.get("prefill") or {}).get("prefill_tps"),
                   detail="v1 model, mode %s; assumed: %s" % (mode["mode"], ", ".join(r["assumed"]) or "none"))
    elif path == "gpu-cache":
        cache = _cache_budget(facts, prof, ctx, eng, kv_factor=kvf) if cache_gib is None else cache_gib * GIB
        cache = min(cache, facts.expert_bytes)
        h = _hit(cache, facts.expert_bytes) if facts.is_moe else 1.0
        if not facts.is_moe and facts.dense_bytes > _cache_budget(facts, prof, ctx, eng) + facts.dense_bytes:
            return _none(out, "dense model larger than RAM")
        miss = (1 - h) * facts.token_demand_bytes
        gbw = profmod.value(prof, "gpu.bw_gbs", 66.0) * GPU_EFF * GB
        active = facts.dense_bytes + facts.token_demand_bytes if facts.is_moe else facts.dense_bytes
        if active <= 0:
            return _none(out, "no weights read per token (not a language model file?)")
        # the v1 MoE overhead term (many small per-expert matmuls + routing) applies on the GPU too until
        # stage 1 measures it there
        t_gpu = active / gbw + facts.token_demand_bytes / (v1plan.COPY_BW_GBS * GB)

        def tps(stor):
            t_io = miss / (stor * v1plan.IO_EFF * GB) + miss / (UPLOAD_BW_GBS * GB)
            return 1.0 / v1plan.decode_time(t_gpu, t_io, v1plan.OVERLAP)
        est = tps(storage)
        lo, hi = est * DEFAULT_RANGE[0], est * DEFAULT_RANGE[1]
        src, det = "estimate", "gpu bw %s x %.2f; hit %.2f" % (profmod.source(prof, "gpu.bw_gbs"), GPU_EFF, h)
        pub = [p for p in eng.published if facts.arch.startswith(p["model"].split("-")[0]) and facts.quant.startswith(p["quant"])]
        if pub:
            his = max(p["tok_s"] for p in pub)
            los = min(p["tok_s"] for p in pub) * min(1.0, storage / pub[0]["storage_gbs"])
            lo, hi, est, src = los, his, (los + his) / 2, "published"
            det = "published %s, low end scaled to our storage %.2f GB/s" % ([p["tok_s"] for p in pub], storage)
        cpf = _cpu_prefill(facts, prof)
        out.update(tok_s=[lo, hi], point=est, source=src, cache_gib=round(cache / GIB, 2), hit=round(h, 3), detail=det,
                   prefill_tok_s=round(cpf * GPU_PREFILL_X, 1) if cpf else None)
        if eng.thermal_ratio:
            out["sustained_tok_s"] = [round(lo * eng.thermal_ratio, 2), round(hi * eng.thermal_ratio, 2)]
    elif path == "npu-stream":
        fit = _npu_fit(eng, engines)
        if not fit:
            return _none(out, "no published calibration")
        cache = _cache_budget(facts, prof, ctx, eng, kv_factor=kvf) if cache_gib is None else cache_gib * GIB
        cache = min(cache, facts.expert_bytes)
        if cache < eng.streaming["cache_min_mb"] << 20:
            return _none(out, "cache %.1f GiB below the engine's %d MiB minimum" % (cache / GIB, eng.streaming["cache_min_mb"]))
        h = _hit(cache, facts.expert_bytes)
        miss_gb = (1 - h) * facts.token_demand_bytes / GB
        active = (facts.dense_bytes + facts.token_demand_bytes) / GIB
        hi = 1.0 / (active * fit["K"] + miss_gb / fit["R"])
        lo = 1.0 / (active * fit["K"] + miss_gb / (fit["R"] * min(1.0, storage / fit["storage_gbs"])))
        out.update(tok_s=[lo, hi], point=(lo + hi) / 2, source="published", cache_gib=round(cache / GIB, 2), hit=round(h, 3),
                   prefill_tok_s=NPU_PREFILL[0],
                   detail="fit to %d published point(s): K %.4f s/GiB, R %.2f GB/s at %.1f GB/s storage"
                          % (fit["points"], fit["K"], fit["R"], fit["storage_gbs"]))
    elif path == "cpu-own-stream":
        p = next((p for p in eng.published if p.get("active_gib") and not p.get("spec")), None)
        if not p:
            return _none(out, "no published calibration")
        if not facts.is_moe:
            return _none(out, "estimate covers MoE files only")
        k = 1.0 / (p["tok_s"] * p["active_gib"])                 # s per GiB touched, publisher's CPU, all hot
        cache = _cache_budget(facts, prof, ctx, eng, kv_factor=kvf) if cache_gib is None else cache_gib * GIB
        if cache < facts.expert_bytes and cache < eng.streaming["cache_min_mb"] << 20:
            return _none(out, "cache %.1f GiB below the engine's %d MiB minimum" % (cache / GIB, eng.streaming["cache_min_mb"]))
        cache = min(cache, facts.expert_bytes)
        h = _hit(cache, facts.expert_bytes)
        miss = (1 - h) * facts.token_demand_bytes
        active = (facts.dense_bytes + facts.token_demand_bytes) / GIB

        def tps(x):
            t_cpu = active * k / x
            t_io = miss / (storage * v1plan.IO_EFF * GB)
            return 1.0 / v1plan.decode_time(t_cpu, t_io, v1plan.OVERLAP)
        lo, hi = tps(TARKH_OURS_X[0]), tps(TARKH_OURS_X[1])
        out.update(tok_s=[lo, hi], point=(lo + hi) / 2, source="published", cache_gib=round(cache / GIB, 2),
                   hit=round(h, 3), prefill_tok_s=_cpu_prefill(facts, prof),
                   detail="published plain point %.2f tok/s at %.2f GiB/token (%s); hit %.2f at our %.1f GB/s"
                          % (p["tok_s"], p["active_gib"], p.get("device", "?"), h, storage))
    elif path == "npu-resident":
        p = next((p for p in eng.published if p.get("active_gib")), None)
        if not p or facts.shape is None:
            return _none(out, "no published calibration")
        need = facts.dense_bytes + facts.expert_bytes
        if need > _cache_budget(facts, prof, ctx, eng) + facts.dense_bytes:
            return _none(out, "model does not fit in RAM (no expert streaming on this path)")
        npu_bw = p["active_gib"] * p["tok_s"]           # GiB/s of weights per token
        active = (facts.dense_bytes + facts.token_demand_bytes if facts.is_moe else facts.dense_bytes) / GIB
        est = npu_bw / active
        out.update(tok_s=[est * DEFAULT_RANGE[0], est], point=est, source="published", cache_gib=0.0, hit=1.0,
                   prefill_tok_s=NPU_PREFILL[0], detail="npu %.1f GiB/s from the published %s point" % (npu_bw, p["model"]))
    elif path == "no-build":
        return _none(out, "no build for this hardware (its published figures are from other chips)")
    else:
        return _none(out, "unknown path")
    # drafting: while expert reads dominate, drafts widen the read set (BMoE: MTP x0.82, n-gram x1.29 on the
    # phone); compute-bound GPU / NPU paths verify several tokens at about the cost of one. Published NPU
    # stream points already include the engine's own drafting.
    if spec and spec != "none":
        streaming = (path == "cpu-stream" and out.get("mode") != "resident") or \
                    (path == "gpu-cache" and (out.get("hit") or 1.0) < 0.95)
        if path == "npu-stream":
            f, why = 1.0, "published figure includes the engine's drafting"
        elif path == "cpu-own-stream":
            # its own lossless drafters; widen the read set while experts still miss
            f = SPEC_PRIOR_ACCEL.get(spec, 1.0) if (out.get("hit") or 0) >= 0.95 else \
                (v1plan.SPEC_PRIOR.get((spec, "stream")) or 1.0)
            why = "accelerator prior (assumed; experts mostly hot)" if (out.get("hit") or 0) >= 0.95 else "BMoE streaming prior"
        elif path.startswith("cpu") or streaming:
            f = v1plan.SPEC_PRIOR.get((spec, "stream" if streaming else "resident")) or 1.0
            why = "BMoE prior (%s)" % ("streaming" if streaming else "resident")
        else:
            f, why = SPEC_PRIOR_ACCEL.get(spec, 1.0), "accelerator prior (assumed)"
        out["spec"] = {"kind": spec, "factor": f, "why": why}
        out["tok_s"] = [out["tok_s"][0] * f, out["tok_s"][1] * f]
        out["point"] *= f
    if m:
        out.update(tok_s=[m["tg_tok_s"], m["tg_tok_s"]], point=m["tg_tok_s"], source="measured",
                   detail="measured %s (%s)" % (m["tg_tok_s"], m.get("date", "")))
    out["tok_s"] = [round(x, 2) for x in out["tok_s"]]
    out["point"] = round(out["point"], 2)
    return out


def _npu_fit(eng, engines):
    fit = fit_npu_stream(eng.published)
    if fit or not engines:
        return fit
    # one published point: borrow R from the two-point engine on the same DSP path
    ref = engines.get("llama-distilled-qwen4-htp")
    rf = fit_npu_stream(ref.published) if ref else None
    return fit_npu_stream(eng.published, r_fixed_gbs=rf["R"]) if rf else None


def _cpu_prefill(facts, prof):
    if facts.shape is None and not facts.dense_bytes:
        return None
    gf = profmod.value(prof, "cpu.prefill_gflops", 400.0)
    act = facts.dense_bytes + facts.token_demand_bytes
    return round(1 / (2 * act * 2 / (gf * 1e9)), 1)


def _measured(rows, engine, facts):
    best = None
    for r in rows or []:
        if r.get("engine") == engine and r.get("model") in (facts.name, getattr(facts, "sha", None)) and r.get("outcome", "ok") == "ok":
            if best is None or r.get("date", "") > best.get("date", ""):
                best = r
    return best


def _none(out, why):
    out.update(tok_s=None, point=None, source="none", detail=why)
    return out


def plan_all(facts, engines, prof, use="chat", measured=None):
    """Compatibility rows joined with estimates, sorted fastest first within status."""
    ctx = compat.USES[use]["ctx"]
    rows = []
    for e in engines.values():
        c = compat.check(facts, e, prof, use)
        est = estimate(facts, e, prof, ctx=ctx, measured=measured, engines=engines) if c["status"] != "no" else None
        c["estimate"] = est
        rows.append(c)
    order = {"ok": 0, "partial": 1, "missing": 2, "no": 3}
    rows.sort(key=lambda r: (order[r["status"]], -((r["estimate"] or {}).get("point") or 0)))
    return rows
