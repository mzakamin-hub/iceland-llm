"""Compatibility check (D3): model file x engine x chip -> ok / partial / missing:<what> / no:<why>.

Model facts come from GGUF headers (ModelShape) or a safetensors JSON header (TensorFold's NVFP4 files).
Order of the checks (design section 5): format + arch, tensor types on the decode chip, memory, requirements
against the device profile, limits for the use case. A `no` hides nothing: the card shows every row.
"""
import json
import re
import struct

from . import gguf, profile as profmod
from .model import EXPERT_RE, GIB, MIB

USES = {
    "coding": {"ctx": 32768, "vision": False, "sampling": False},
    "chat": {"ctx": 8192, "vision": False, "sampling": True},
    "vision": {"ctx": 8192, "vision": True, "sampling": True},
    "small": {"ctx": 8192, "vision": False, "sampling": True},
}
ENGINE_OVERHEAD_GIB = 0.6     # v1 runtime_overhead_gib
SMALL_FLOAT_TYPES = ("F32", "F16", "BF16")
SMALL_FLOAT_SHARE = 0.05      # below 5 % of the weights a float type is treated as host-side, not a refusal
# GGUF general.architecture values of drafters and projectors (BMoE / llama.cpp spec + mtmd)
NOT_A_MODEL = ("dflash", "dspark", "eagle3", "clip", "mmproj")


def _bpw(type_name):
    for _, (name, block, nbytes) in gguf.GGML_TYPES.items():
        if name == type_name:
            return nbytes * 8.0 / block
    return {"NVFP4": 4.5, "F8_E4M3": 8.0, "U8": 8.0}.get(type_name, 16.0)


class Facts:
    """What the selection needs to know about one model file (all shards)."""

    def __init__(self, fmt, arch, name, file_bytes, type_bytes, is_moe, dense_bytes, expert_bytes,
                 token_demand_bytes, kv_bytes_per_token, has_mtp=False, has_vision=False, shape=None, quant=""):
        self.format, self.arch, self.name = fmt, arch, name
        self.file_bytes = file_bytes
        self.type_bytes = type_bytes          # {(cls, type): bytes} for 2-D+ weights; cls in dense / expert
        self.is_moe = is_moe
        self.dense_bytes, self.expert_bytes = dense_bytes, expert_bytes
        self.token_demand_bytes = token_demand_bytes
        self.kv_bytes_per_token = kv_bytes_per_token
        self.has_mtp, self.has_vision = has_mtp, has_vision
        self.shape = shape
        self.quant = quant or _quant_label(name) or self.main_type()

    def main_type(self, cls=None):
        tb = {}
        for (c, t), b in self.type_bytes.items():
            if cls is None or c == cls:
                tb[t] = tb.get(t, 0) + b
        return max(tb, key=tb.get) if tb else ""

    def bpw(self, cls="expert"):
        items = [(t, b) for (c, t), b in self.type_bytes.items() if c == cls] or \
                [(t, b) for (c, t), b in self.type_bytes.items()]
        tot = sum(b for _, b in items)
        if not tot:
            return 0.0
        # bytes-weighted mean of the per-type bits per weight
        return sum(_bpw(t) * b for t, b in items) / tot

    def types(self):
        return sorted({t for (_, t) in self.type_bytes})


_QUANT_RE = re.compile(r"(?i)(UD-)?(IQ\d_[A-Z]+|Q\d_K_[A-Z]+|Q\d_K|Q\d_\d|MXFP4(?:_MOE)?|NVFP4|F16|BF16|F32)")


def _quant_label(name):
    m = None
    for m in _QUANT_RE.finditer(name or ""):
        pass
    return (m.group(0).upper() if m else "")


def from_shape(shape, name=None, mmproj=False):
    tb = {}
    for t in shape.tensors:
        if len(t.dims) < 2:
            continue
        cls = "expert" if EXPERT_RE.search(t.name) else "dense"
        tb[(cls, t.type_name)] = tb.get((cls, t.type_name), 0) + (t.nbytes or 0)
    return Facts("gguf", shape.arch, name or shape.name, shape.file_bytes, tb, shape.is_moe,
                 shape.bytes["dense"] + shape.bytes["rows"], shape.bytes["expert"], shape.token_demand_bytes,
                 shape.kv_bytes_per_token(), has_mtp=shape.has_mtp, has_vision=mmproj, shape=shape)


def parse_safetensors_header(blob):
    """First bytes of a .safetensors file -> its JSON header (8-byte little-endian length, then JSON)."""
    if len(blob) < 8:
        raise ValueError("short safetensors header")
    n = struct.unpack("<Q", blob[:8])[0]
    if n > 100 << 20 or len(blob) < 8 + n:
        raise ValueError("safetensors header length %d" % n)
    return json.loads(blob[8:8 + n].decode("utf-8"))


def from_safetensors(headers, arch, name, n_expert=0, n_expert_used=0, kv_bytes_per_token=0):
    """Facts from the JSON headers of all shards. NVFP4 (modelopt layout): packed U8 weights with
    `weight_scale` (F8_E4M3) and `weight_scale_2` (F32) beside them."""
    tb, file_bytes, nvfp4 = {}, 0, False
    names = set()
    for h in headers:
        for k, v in h.items():
            if k == "__metadata__":
                continue
            names.add(k)
    for h in headers:
        for k, v in h.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            n = b - a
            file_bytes += n
            if len(v["shape"]) < 2 or k.endswith(("weight_scale", "weight_scale_2", "input_scale")):
                continue
            t = v["dtype"]
            if t == "U8" and (k.rsplit(".", 1)[0] + ".weight_scale_2") in names:
                t, nvfp4 = "NVFP4", True
            cls = "expert" if re.search(r"\.experts\.\d+\.", k) else "dense"
            tb[(cls, t)] = tb.get((cls, t), 0) + n
    dense = sum(b for (c, _), b in tb.items() if c == "dense")
    expert = sum(b for (c, _), b in tb.items() if c == "expert")
    demand = expert / n_expert * n_expert_used if n_expert and n_expert_used else 0
    return Facts("nvfp4-safetensors" if nvfp4 else "safetensors", arch, name, file_bytes, tb, expert > 0,
                 dense, expert, demand, kv_bytes_per_token, quant="NVFP4" if nvfp4 else "")


# --- quality class (design section 8) ---------------------------------------------------------------------------

def quality(facts, gates=None):
    """-> (class, source). A gate result (KLD / top-1 against a higher quant) wins; else a prior by bits per
    weight of the expert (or all) weights: >= 7.5 lossless-like, >= 4.0 near, >= 2.7 unchecked, below lossy."""
    key = facts.name
    if gates and key in gates:
        g = gates[key]
        ok = g.get("kld", 1) <= 0.05 and g.get("top1", 0) >= 0.92
        return ("near" if ok else "lossy"), "gate"
    b = facts.bpw()
    if b >= 15.5:
        return "lossless", "prior"
    if b >= 4.0:
        return "near", "prior"
    if b >= 2.7:
        return "unchecked", "prior"
    return "lossy", "prior"


QUALITY_ORDER = ("lossless", "near", "unchecked", "lossy")


def meets_floor(cls, floor):
    return QUALITY_ORDER.index(cls) <= QUALITY_ORDER.index(floor)


# --- the check --------------------------------------------------------------------------------------------------

def check(facts, eng, prof, use="chat", ctx=None):
    """One row: {"engine", "status", "why", "chips", "cpu_share", "requires"}."""
    u = USES[use]
    ctx = ctx or u["ctx"]
    row = {"engine": eng.id, "state": eng.state, "prefill": eng.prefill_chip, "decode": eng.decode_chip,
           "cpu_share": 0.0, "requires": {}, "notes": []}

    def done(status, why=""):
        row["status"], row["why"] = status, why
        return row

    # 1. format + arch (drafters and projectors are helpers of a model, never a model to run)
    if facts.arch in NOT_A_MODEL:
        return done("no", "%s file: a helper of a model, not a model" % facts.arch)
    if facts.format not in eng.formats:
        return done("no", "needs %s" % " or ".join(eng.formats))
    if not eng.runs_arch(facts.arch):
        return done("no", "arch %s not supported" % facts.arch)
    # 2. tensor types on the decode chip
    chip = eng.decode_chip
    total = sum(facts.type_bytes.values()) or 1
    off, host = {}, {}
    for (_, t), b in facts.type_bytes.items():
        if not eng.runs_type(t, chip):
            off[t] = off.get(t, 0) + b
    # small float tensors (norm-adjacent gates, ssm / attention extras): every engine keeps those on the host
    for t in list(off):
        if t in SMALL_FLOAT_TYPES and off[t] / total < SMALL_FLOAT_SHARE:
            host[t] = off.pop(t)
    if host:
        row["notes"].append("%s tensors (%.1f %%) assumed host-side" % (",".join(sorted(host)),
                                                                        100.0 * sum(host.values()) / total))
    if off:
        worst = max(off, key=off.get)
        if eng.on_unsupported == "refuse" or not eng.runs_type(worst, "cpu"):
            return done("no", "type %s not on %s" % (worst, chip))
        row["cpu_share"] = round(sum(off.values()) / total, 3)
        row["notes"].append("%s on the CPU (%.0f %% of the weights)" % (",".join(sorted(off)), 100 * row["cpu_share"]))
    # 3. memory
    budget = profmod.value(prof, "ram.budget_gib") * GIB
    # KV at q8_0 (about 0.53 x f16) when the engine can set it; the optimizer may pick f16 later
    kv = facts.kv_bytes_per_token * ctx * (0.53 if "kv" in eng.flags else 1.0)
    st = eng.streaming
    reserve = (st.get("npu_reserve_mb") or 0) * MIB
    if st["kind"] in ("own-cache", "odirect-cache") and facts.is_moe:
        need = facts.dense_bytes + kv + max(st["cache_min_mb"] * MIB, facts.token_demand_bytes * 1.1) + reserve
        what = "dense part + KV + minimum cache"
    else:
        need = facts.dense_bytes + facts.expert_bytes + kv + reserve
        what = "whole model + KV (no expert streaming)"
    row["need_gib"] = round(need / GIB, 2)
    if need > budget:
        return done("no", "memory: %s %.1f GiB > budget %.1f GiB" % (what, need / GIB, budget / GIB))
    # 4. limits for the use case
    lim = eng.limits
    if ctx > lim["max_ctx"]:
        return done("no", "context %dK > engine limit %dK" % (ctx // 1024, lim["max_ctx"] // 1024))
    if u["vision"] and not (lim["vision"] and facts.has_vision):
        return done("no", "no image input" if facts.has_vision else "model has no projector (mmproj)")
    if u["sampling"] and lim["greedy_only"]:
        row["notes"].append("greedy only (no sampling)")
    # 5. requirements + build state
    missing = []
    for r in eng.requires:
        st_r, why = profmod.requirement(prof, r)
        row["requires"][r] = st_r
        if st_r != "ok":
            missing.append(why)
    if eng.state in ("pr", "port"):
        missing.append({"pr": "engine is an open PR: pin and build it", "port": "engine needs a port to aarch64 Linux"}[eng.state])
    if missing:
        return done("missing", "; ".join(missing))
    return done("partial" if row["cpu_share"] else "ok", "; ".join(row["notes"]))


def matrix(facts, engines, prof, use="chat", ctx=None):
    return [check(facts, e, prof, use, ctx) for e in engines.values()]
