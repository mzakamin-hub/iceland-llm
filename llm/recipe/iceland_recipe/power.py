"""Power profiles (design section 15): Everyday (default), Performance and Custom.

The owner's rule (15 Dec 2026): the app is designed around a cool, efficient everyday mode; peak speed is an explicit
choice. A profile turns into engine arguments and environment only. The app never writes clocks, governors or
thermal settings itself.

Everyday
  - Measured on the tablet (E1-E3, 15 Dec, 10-min chat): everyday 27.0 tok/s, shell max 28 C, gear 0; the old
    spin-wait profile 26.7 tok/s, shell 33 C, gear 3. A balanced-class NPU mode together with DSP sleep stalls decode
    at ~2 tok/s, so check() refuses that pair.
  - NPU host thread blocks instead of spin-waiting (GGML_HEXAGON_OPPOLL=0). The upstream default spins up to 50 ms,
    i.e. through every decode step. K1221 (21 Dec, Qwen3-4B Q4_0, llama.cpp 20dfac5 + iceland patch): spin 27.9 tok/s
    at 13 % CPU and NSP 95 C, block 27.3 tok/s at 3 % CPU and NSP 79 C. On the older engine (b344b48) a blocking
    wait gave 2.0 tok/s (E1, 15 Dec), so "block" needs the 21 Dec engine build or newer;
  - NPU power mode stays "burst" (the upstream default): with the CPU no longer spinning it is the fastest mode at
    a moderate temperature;
  - at most 4 CPU threads, and the CPU threadpool does not spin (llama.cpp --poll 0).
Cool
  - for long sessions: block + "high_performance" (K1221: 24.1 tok/s, -12 %, NSP 68 C). "balanced" (20.1 tok/s,
    -27 %) stays available through Custom.
Performance
  - the upstream behaviour: spin budget, "burst", up to 6 CPU threads (never 8: spinning threads on all cores cut
    memory bandwidth), FastRPC poll QoS 1000 us for the lowest NPU round trip.
Custom
  - starts as a copy of Everyday or Performance (key "base") and overrides any knob in KNOBS.
"""

NPU_POWER_MODES = ("low_power_saver", "power_saver", "high_power_saver", "low_balanced", "balanced",
                   "high_performance", "sustained_high_performance", "burst")
RPC_QOS = ("off", "pm", "adaptive", "poll")

# knob -> (type, check)
KNOBS = {
    "threads_max": int,        # CPU compute threads cap (1..6)
    "cpu_poll": int,           # llama.cpp --poll 0..100 (0 = threads sleep)
    "npu_wait": str,           # "block" | "spin" | "hybrid:<ms>" | "nap:<us>"
    "npu_power": str,          # one of NPU_POWER_MODES
    "npu_sleep": bool,         # allow the DSP to sleep between batches (iceland ggml-hexagon patch)
    "rpc_qos": str,            # "off" | "pm" | "adaptive" | "poll:<us>"
}

PROFILES = {
    "everyday": {"threads_max": 4, "cpu_poll": 0, "npu_wait": "block", "npu_power": "burst", "npu_sleep": False, "rpc_qos": "pm"},
    # cool: long sessions (K1221, 21 Dec: 24.1 tok/s and NSP 68 C, against burst 27.3 tok/s and 79 C)
    "cool": {"threads_max": 4, "cpu_poll": 0, "npu_wait": "block", "npu_power": "high_performance", "npu_sleep": False, "rpc_qos": "pm"},
    # performance: E4 (15 Dec) showed the NPU spin-wait gains <= 1.4 % prefill and 0 % decode, so it naps too;
    # cpu_poll 50 stays for the CPU-only engine (24.1 vs 22.7 tok/s)
    "performance": {"threads_max": 6, "cpu_poll": 50, "npu_wait": "nap:50", "npu_power": "burst",
                    "npu_sleep": False, "rpc_qos": "poll:1000"},
}
DEFAULT = "everyday"


class PowerError(ValueError):
    pass


def resolve(profile=None, custom=None):
    """-> the knob dict for a profile name, or for 'custom' with overrides (custom['base'] picks the start)."""
    name = (profile or DEFAULT).lower()
    if name == "custom":
        custom = dict(custom or {})
        base = custom.pop("base", DEFAULT)
        if base not in PROFILES:
            raise PowerError("custom base %r is not a profile" % base)
        k = dict(PROFILES[base])
        for key, val in custom.items():
            if key not in KNOBS:
                raise PowerError("unknown power knob %r" % key)
            k[key] = val
    elif name in PROFILES:
        k = dict(PROFILES[name])
    else:
        raise PowerError("unknown power profile %r" % profile)
    check(k)
    return k


def check(k):
    for key, typ in KNOBS.items():
        if not isinstance(k.get(key), typ) or (typ is int and isinstance(k.get(key), bool)):
            raise PowerError("power knob %s must be %s" % (key, typ.__name__))
    if not 1 <= k["threads_max"] <= 6:
        raise PowerError("threads_max must be 1..6 (8 spinning threads cut memory bandwidth)")
    if not 0 <= k["cpu_poll"] <= 100:
        raise PowerError("cpu_poll must be 0..100")
    if k["npu_power"] not in NPU_POWER_MODES:
        raise PowerError("npu_power must be one of %s" % ", ".join(NPU_POWER_MODES))
    w = k["npu_wait"]
    ok = w in ("block", "spin") or (w.startswith("hybrid:") and w[7:].isdigit() and 1 <= int(w[7:]) <= 1000) \
        or (w.startswith("nap:") and w[4:].isdigit() and 10 <= int(w[4:]) <= 5000)
    if not ok:
        raise PowerError("npu_wait must be block, spin, hybrid:<1..1000 ms> or nap:<10..5000 us>")
    # DSP sleep only takes effect up to "balanced" (htp/main.c patch) and there it stalls decode: refuse it
    if k.get("npu_sleep") and NPU_POWER_MODES.index(k["npu_power"]) <= NPU_POWER_MODES.index("balanced"):
        raise PowerError("npu_sleep with a balanced or saver NPU power mode stalls decode (~2 tok/s); turn npu_sleep off (above balanced it has no effect)")
    q = k["rpc_qos"]
    if q not in ("off", "pm", "adaptive") and not (q.startswith("poll:") and q[5:].isdigit()
                                                   and 100 <= int(q[5:]) <= 5000):
        raise PowerError("rpc_qos must be off, pm, adaptive or poll:<100..5000 us> (10000 is rejected by FastRPC)")


def _oppoll(w):
    return "0" if w == "block" else "1" if w in ("spin",) or w.startswith("nap:") else w[7:]


def apply(eng, threads, knobs):
    """-> (threads, extra_args, env) for engine `eng` (a registry Engine) under the knob dict."""
    threads = max(1, min(int(threads), knobs["threads_max"]))
    args, env = [], {}
    if eng.binary == "llama-server":
        args += ["--poll", str(knobs["cpu_poll"])]
    uses_npu = "npu" in (eng.phases.get("prefill", []) + eng.phases.get("decode", []))
    if uses_npu:
        env["GGML_HEXAGON_OPPOLL"] = _oppoll(knobs["npu_wait"])
        env["GGML_HEXAGON_OPPOLL_NAP_US"] = knobs["npu_wait"][4:] if knobs["npu_wait"].startswith("nap:") else "0"
        env["GGML_HEXAGON_POWER_MODE"] = knobs["npu_power"]
        env["GGML_HEXAGON_HTP_SLEEP"] = "1" if knobs["npu_sleep"] else "0"
        env["GGML_HEXAGON_RPC_QOS"] = knobs["rpc_qos"]
    return threads, args, env
