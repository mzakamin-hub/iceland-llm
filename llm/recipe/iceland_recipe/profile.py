"""Device profile v2 (D2): the v1 profile plus chip facts, every value with its source.

    profile = build(base="iceland", vulkaninfo=TEXT, mapprobe=(TEXT, rc), fastrpc=(TEXT, rc), skels={...})

Sources: "measured" (a benchmark row), "probed" (read on this boot), "default" (a prior). The probes themselves
run only on the tablet, from a kit or the studio, after the owner's go; here we only parse their recorded output.
`requirement(profile, name)` answers ok / missing / unknown for registry `requires` names.
"""
import json
import os
import re
import time

from . import device

GIB = 1 << 30
VERSION = 2

# v1 keys that a stage 0 row measures; the rest of the v1 profile counts as "default"
_V1_MEASURED = ("ram_usable_gib", "mem_bw_gbs", "storage_seq_gbs", "disk_free_gib", "decode_eff_bw_gbs",
                "prefill_gflops", "storage_rand4k_qd16_gbs")


def _f(value, source, note=None):
    d = {"value": value, "source": source}
    if note:
        d["note"] = note
    return d


def parse_vulkaninfo(text):
    """`vulkaninfo --summary` -> first GPU's facts. Recognises turnip (DRIVER_ID_MESA_TURNIP / 'turnip'),
    lavapipe and llvmpipe (software)."""
    if not text or "Devices:" not in text:
        return None
    blocks = re.split(r"\nGPU\d+:\n", text)
    out = []
    for b in blocks[1:]:
        kv = {}
        for line in b.splitlines():
            m = re.match(r"^\s+(\w+)\s*=\s*(.+?)\s*$", line)
            if m and m.group(1) not in kv:
                kv[m.group(1)] = m.group(2)
        out.append(kv)
    if not out:
        return None
    hw = [g for g in out if "CPU" not in g.get("deviceType", "")] or out
    g = hw[0]
    drv = (g.get("driverID", "") + " " + g.get("driverName", "")).lower()
    info = g.get("driverInfo", "")
    m = re.search(r"Mesa (\d+)\.(\d+)", info)
    return {
        "device": g.get("deviceName", ""),
        "type": g.get("deviceType", ""),
        "api": g.get("apiVersion", ""),
        "driver": "turnip" if "turnip" in drv else ("lavapipe" if ("llvmpipe" in drv or "lavapipe" in drv) else g.get("driverName", "")),
        "mesa": "%s.%s" % (m.group(1), m.group(2)) if m else "",
        "software": "CPU" in g.get("deviceType", ""),
    }


def parse_mapprobe(text, rc):
    """S2.4 mapping probe output (contract v1) -> extended maps, max GiB mapped, HVX, VTCM, reason."""
    lines = {}
    for line in (text or "").splitlines():
        if not line.startswith("MAPPROBE "):
            continue
        parts = line.split()[1:]
        tag = parts[0] if parts and "=" not in parts[0] else "head"
        kv = dict(p.split("=", 1) for p in parts if "=" in p)
        if tag == "head" and "result" in kv:
            tag = "result"
        lines.setdefault(tag, kv)
    head, mp, res = lines.get("head", {}), lines.get("map", {}), lines.get("result", {})
    if not res and rc is None:
        return None
    flag = mp.get("flag", "none")
    mapped_mib = int(mp.get("total_mib", 0) or 0) if flag != "none" else 0
    return {
        "version": int(head.get("version", 0) or 0),
        "extended_maps": flag in ("DELAYED_EXTENDED", "EXTENDED") and res.get("result") == "PASS",
        "map_flag": flag,
        "max_map_gib": round(mapped_mib / 1024, 2),
        "hvx": head.get("hvx") == "1",
        "vtcm_kib": int(head.get("vtcm_kib", 0) or 0),
        "result": res.get("result", "FAIL" if rc else ""),
        "reason": res.get("reason", {0: "ok", 2: "map", 3: "setup"}.get(rc, "rc%s" % rc)),
        "rc": rc,
    }


def parse_fastrpc_test(text, rc):
    """fastrpc_test baseline on the CDSP with an unsigned PD: rc 0 and a PASS / success line."""
    ok = rc == 0 and bool(re.search(r"(?i)\b(pass|success)", text or ""))
    return {"cdsp": ok, "rc": rc}


def build(base="iceland", vulkaninfo=None, mapprobe=None, fastrpc=None, skels=None, measured=None,
          boot_id="", kernel="", thermal_c=None):
    """Profile v2 from a v1 base profile and recorded probe outputs. Missing probes stay 'unknown'."""
    v1 = device.get(base) if isinstance(base, str) else dict(base)
    meas = set(v1.get("measured") or [])
    p = {"profile_version": VERSION, "name": v1.get("name", "probe"), "desc": v1.get("desc", ""),
         "boot_id": boot_id, "kernel": kernel, "created": int(time.time()), "fields": {}}
    F = p["fields"]
    budget = v1["ram_usable_gib"] - v1["desktop_reserve_gib"] - v1["runtime_overhead_gib"]
    F["ram.total_gib"] = _f(v1["ram_usable_gib"], "measured" if "ram_usable_gib" in meas else "default")
    F["ram.budget_gib"] = _f(round(budget, 2), "default", "RAM - desktop reserve - runtime overhead (v1 rule)")
    F["cpu.bw_gbs"] = _f(v1["decode_eff_bw_gbs"], "measured" if "decode_eff_bw_gbs" in meas else "default")
    F["cpu.prefill_gflops"] = _f(v1["prefill_gflops"], "measured" if "prefill_gflops" in meas else "default")
    F["cpu.threads"] = _f(v1["decode_threads"], "default")
    F["storage.seq_gbs"] = _f(v1["storage_seq_gbs"], "measured" if "storage_seq_gbs" in meas else "default")
    F["storage.rand4k_gbs"] = _f(v1.get("storage_rand4k_qd16_gbs"),
                                 "measured" if v1.get("storage_rand4k_qd16_gbs") else "unknown")
    F["disk.free_gib"] = _f(v1["disk_free_gib"], "measured" if "disk_free_gib" in meas else "default")
    for k, v in (measured or {}).items():
        F[k] = _f(v, "measured")

    vk = parse_vulkaninfo(vulkaninfo) if vulkaninfo is not None else None
    if vulkaninfo is None:
        F["vulkan.driver"] = _f(None, "unknown")
    else:
        F["vulkan.driver"] = _f(vk["driver"] if vk else "none", "probed")
        F["vulkan.device"] = _f(vk["device"] if vk else "", "probed")
        F["vulkan.mesa"] = _f(vk["mesa"] if vk else "", "probed")
        F["vulkan.api"] = _f(vk["api"] if vk else "", "probed")
    F.setdefault("gpu.bw_gbs", _f(66.0, "default", "clpeak on tb323fu's mesa-a8xx build (published, same GPU)"))

    if fastrpc is None:
        F["fastrpc.cdsp"] = _f(None, "unknown")
    else:
        F["fastrpc.cdsp"] = _f(parse_fastrpc_test(*fastrpc)["cdsp"], "probed")
    if mapprobe is None:
        F["fastrpc.extended_maps"] = _f(None, "unknown")
        F["fastrpc.max_map_gib"] = _f(None, "unknown")
    else:
        mp = parse_mapprobe(*mapprobe)
        F["fastrpc.extended_maps"] = _f(bool(mp and mp["extended_maps"]), "probed", mp and mp["reason"])
        F["fastrpc.max_map_gib"] = _f(mp["max_map_gib"] if mp else 0.0, "probed")
        if mp and mp["vtcm_kib"]:
            F["npu.vtcm_kib"] = _f(mp["vtcm_kib"], "probed")
            F["npu.hvx"] = _f(mp["hvx"], "probed")
    for name, present in (skels or {}).items():
        F["skel:" + name] = _f(bool(present), "probed")
    if thermal_c is not None:
        F["thermal.max_c"] = _f(thermal_c, "probed")
        F["thermal.class"] = _f("hot" if thermal_c >= 45 else ("warm" if thermal_c >= 38 else "cool"), "probed")
    return p


def value(profile, key, default=None):
    f = profile["fields"].get(key)
    return default if f is None or f["value"] is None else f["value"]


def source(profile, key):
    f = profile["fields"].get(key)
    return f["source"] if f else "unknown"


_REQ_RE = re.compile(r"^(?P<key>[a-z0-9_.:-]+?)(?:(?P<op>>=)(?P<ver>[\d.]+))?$")


def requirement(profile, name):
    """-> ("ok" | "missing" | "unknown", why)."""
    m = _REQ_RE.match(name)
    if not m:
        return "unknown", "bad requirement %r" % name
    key, ver = m.group("key"), m.group("ver")
    if key == "vulkan.turnip":
        f = profile["fields"].get("vulkan.driver")
        if not f or f["source"] == "unknown":
            return "unknown", "Vulkan not probed yet"
        if f["value"] != "turnip":
            return "missing", "Vulkan driver is %s, not turnip" % (f["value"] or "none")
        if ver:
            have = value(profile, "vulkan.mesa", "")
            if not have or _vt(have) < _vt(ver):
                return "missing", "turnip Mesa %s < %s" % (have or "?", ver)
        return "ok", "turnip Mesa %s" % value(profile, "vulkan.mesa", "?")
    f = profile["fields"].get(key)
    if f is None or f["source"] == "unknown":
        hint = {"fastrpc.extended_maps": "run the S2.4 mapping probe", "fastrpc.cdsp": "run fastrpc_test"}.get(key)
        if key.startswith("skel:"):
            hint = "the skel is built locally with the Hexagon SDK"
        return "unknown", "%s not probed%s" % (key, ": " + hint if hint else "")
    if f["value"]:
        return "ok", key
    why = {"fastrpc.extended_maps": "no extended maps on this boot (F5 boot needed)",
           "fastrpc.cdsp": "no unsigned CDSP session"}.get(key, "%s missing" % key)
    if key.startswith("skel:"):
        why = "skel %s not installed (local SDK build)" % key[5:]
    return "missing", why


def _vt(s):
    return tuple(int(x) for x in s.split(".") if x.isdigit())


def save(profile, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def load_cached(path, boot_id, kernel):
    """Cached profile, or None when the boot or kernel changed."""
    try:
        with open(path, encoding="utf-8") as f:
            p = json.load(f)
    except (OSError, ValueError):
        return None
    if p.get("profile_version") != VERSION or p.get("boot_id") != boot_id or p.get("kernel") != kernel:
        return None
    return p


def current_boot():
    def rd(p):
        try:
            with open(p) as f:
                return f.read().strip()
        except OSError:
            return ""
    return rd("/proc/sys/kernel/random/boot_id"), rd("/proc/sys/kernel/osrelease")


# --- fake profiles (tests, PC previews): what each tablet boot is expected to report ---------------------------

_FIX = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "probe")


def _fixture(name):
    with open(os.path.join(_FIX, name), encoding="utf-8") as f:
        return f.read()


# Tablet storage measured by the q92pf fio row (14 Dec): sequential QD8 and random 4 KiB QD16.
MEASURED_TABLET = {"storage.seq_gbs": 2.93, "storage.rand4k_gbs": 0.458}


def fake(kind):
    """plain: q92pf boot (turnip, CDSP, no extended maps); f5: F5 boot (extended maps, skels built);
    no-turnip: software Vulkan only, nothing probed on the NPU."""
    if kind == "plain":
        return build("iceland", vulkaninfo=_fixture("vulkaninfo-turnip.txt"),
                     mapprobe=(_fixture("mapprobe-plain.txt"), 2), fastrpc=("fastrpc_test: PASS", 0),
                     skels={"libggml-htp-v81.so": True, "distilled-qwen4": False, "hexpiston": False},
                     measured=MEASURED_TABLET, boot_id="fake-plain", kernel="fake")
    if kind == "f5":
        return build("iceland", vulkaninfo=_fixture("vulkaninfo-turnip.txt"),
                     mapprobe=(_fixture("mapprobe-f5.txt"), 0), fastrpc=("fastrpc_test: PASS", 0),
                     skels={"libggml-htp-v81.so": True, "distilled-qwen4": True, "hexpiston": True},
                     measured=MEASURED_TABLET, boot_id="fake-f5", kernel="fake")
    if kind == "no-turnip":
        return build("iceland", vulkaninfo=_fixture("vulkaninfo-lavapipe.txt"), measured=MEASURED_TABLET,
                     boot_id="fake-nt", kernel="fake")
    raise KeyError("fake profile %r (plain, f5, no-turnip)" % kind)


FAKES = ("plain", "f5", "no-turnip")
