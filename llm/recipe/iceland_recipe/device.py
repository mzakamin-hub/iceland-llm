"""Device profiles: built-in measured profiles plus a probe of the machine this runs on.

Numbers marked "assumed" are priors until the stage 0 tablet run measures them; `plan` prints which.
"""
import os
import platform
import shutil

GIB = 1 << 30
GB = 1e9

# Calibration constants shared by all profiles (see plan.py for where each is used and its source).
PROFILES = {
    # OnePlus Pad 4 on mainline Linux (Arch ARM + KDE), SM8850.
    "iceland": {
        "desc": "OnePlus Pad 4 (SM8850), Arch Linux ARM + KDE Plasma, mainline kernel",
        "ram_usable_gib": 11.4,          # measured (MemTotal after carve-outs)
        "desktop_reserve_gib": 2.5,      # design 7g: left for KDE + apps
        "runtime_overhead_gib": 0.6,     # engine, compute buffers, ggml graph (assumed)
        "cache_cap_gib": 5.5,            # design 7g: mlocked expert cache ceiling
        "decode_threads": 6,
        "mem_bw_gbs": 73.0,              # measured DDR bandwidth (CPU)
        "decode_eff_bw_gbs": 35.0,       # assumed: weight bytes/s of llama.cpp CPU decode (stage 0 measures)
        "prefill_gflops": 400.0,         # assumed: CPU prefill (stage 0 measures)
        "storage_seq_gbs": 2.3,          # measured UFS sequential read
        "storage_rand4k_qd16_gbs": None, # unmeasured: stage 0 fio row
        "disk_free_gib": 100.0,          # measured ~100 GB free on btrfs
        "accelerators": [],              # NPU waits for FastRPC parity, GPU for stage 1
        "measured": ["ram_usable_gib", "mem_bw_gbs", "storage_seq_gbs", "disk_free_gib"],
    },
    # BigMoeOnEdge's 12 GB Snapdragon reference phone (docs/benchmarks.md), used to calibrate the model.
    "bmoe-phone": {
        "desc": "BigMoeOnEdge reference: 12 GB Android phone, Snapdragon class, UFS 4.x",
        "ram_usable_gib": 11.0,
        "desktop_reserve_gib": 3.0,
        "runtime_overhead_gib": 0.6,
        "cache_cap_gib": 4.0,
        "decode_threads": 6,
        "mem_bw_gbs": 70.0,
        "decode_eff_bw_gbs": 35.0,       # with plan.COPY_BW_GBS gives 1/compute 5.9 vs 6.2 measured (Qwen3-30B-A3B)
        "prefill_gflops": 400.0,
        "storage_seq_gbs": 4.0,
        "storage_rand4k_qd16_gbs": None,
        "disk_free_gib": 100.0,
        "accelerators": [],
        "measured": ["decode_eff_bw_gbs"],
    },
}


def get(name):
    if name not in PROFILES:
        raise KeyError("unknown device profile %r (known: %s)" % (name, ", ".join(sorted(PROFILES))))
    p = dict(PROFILES[name])
    p["name"] = name
    return p


def _meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def _cpu_features():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith(("features", "flags")):
                    return sorted(set(line.split(":", 1)[1].split()))
    except OSError:
        pass
    return []


def probe(path="."):
    """Profile of this machine from /proc and statvfs; bandwidths stay unmeasured (stage 0 / bench)."""
    mi = _meminfo()
    feats = _cpu_features()
    du = shutil.disk_usage(path)
    interesting = [f for f in feats if f in ("asimddp", "i8mm", "sve", "sve2", "sme", "bf16", "avx2", "avx512f", "avx512_vnni", "amx_int8")]
    p = dict(PROFILES["iceland"]) if platform.machine() == "aarch64" else {}
    p.update({
        "name": "probe",
        "desc": "probed: %s %s, %d CPUs" % (platform.system(), platform.machine(), os.cpu_count() or 0),
        "ram_usable_gib": round(mi.get("MemTotal", 0) / GIB, 2),
        "mem_available_gib": round(mi.get("MemAvailable", 0) / GIB, 2),
        "swap_gib": round(mi.get("SwapTotal", 0) / GIB, 2),
        "desktop_reserve_gib": p.get("desktop_reserve_gib", 2.5),
        "runtime_overhead_gib": p.get("runtime_overhead_gib", 0.6),
        "cache_cap_gib": p.get("cache_cap_gib", 64.0),
        "decode_threads": min(os.cpu_count() or 1, 8),
        "cpu_features": interesting,
        "disk_free_gib": round(du.free / GIB, 1),
        "mem_bw_gbs": p.get("mem_bw_gbs"),
        "decode_eff_bw_gbs": p.get("decode_eff_bw_gbs", 35.0),
        "prefill_gflops": p.get("prefill_gflops", 400.0),
        "storage_seq_gbs": p.get("storage_seq_gbs", 2.0),
        "storage_rand4k_qd16_gbs": None,
        "accelerators": [],
        "measured": ["ram_usable_gib", "disk_free_gib"],
    })
    return p
