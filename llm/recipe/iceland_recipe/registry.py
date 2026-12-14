"""Engine registry (D1): registry/engines.toml -> checked Engine records.

Every entry is facts with sources. `check()` returns the problems: missing / mistyped fields, facts without a
source, unknown chips or states, and flags that do not exist in the engine's recorded --help.
"""
import fnmatch
import json
import os
import re

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None

HERE = os.path.dirname(os.path.realpath(__file__))
DEFAULT_PATH = os.path.join(HERE, "registry", "engines.toml")
# recorded --help / --describe-params of our own engine builds; shipped with the package (the launcher checks
# every flag against them at run time)
FLAGS_DIR = os.path.join(HERE, "registry", "flags")

CHIPS = ("cpu", "gpu", "npu")
# built > prepared (build path ready) > source (upstream builds for aarch64 Linux from its source, not built by us
# yet) > pr / port
STATES = ("built", "prepared", "source", "pr", "port")
FORMATS = ("gguf", "nvfp4-safetensors", "pack:htp-v1", "pack:hexpiston", "tarkh", "pack:strata")
STREAM_KINDS = ("none", "page-cache", "odirect-cache", "own-cache")
APIS = ("openai", "adapter")
ON_UNSUPPORTED = ("cpu", "refuse")
SPEC_KINDS = ("mtp", "ngram", "drafter", "dflash2", "lookup", "suffix")

_FIELDS = {
    "id": str, "name": str, "binary": str, "bin_dir": str, "version": str, "source": str, "licence": str,
    "state": str, "formats": list, "archs": list, "on_unsupported": str, "api": str, "help": str,
    "lossless": bool, "lossy_modes": list, "spec": list, "requires": list, "types": dict, "phases": dict,
    "streaming": dict, "limits": dict, "flags": dict, "sources": dict,
}
# facts that must name where they come from
SOURCED = ("version", "licence", "formats", "types", "streaming", "lossless", "spec", "limits", "flags")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class RegistryError(ValueError):
    pass


class Engine:
    def __init__(self, d):
        self.raw = d
        for k in _FIELDS:
            setattr(self, k, d.get(k))
        self.env = d.get("env") or {}
        self.published = (d.get("published") or {}).get("points") or []
        self.thermal_ratio = (d.get("published") or {}).get("thermal_ratio")

    def chips(self, phase="decode"):
        return list(self.phases.get(phase) or [])

    @property
    def decode_chip(self):
        """Main chip that writes the answer (first listed)."""
        return self.chips("decode")[0]

    @property
    def prefill_chip(self):
        return self.chips("prefill")[0]

    def runs_arch(self, arch):
        return any(fnmatch.fnmatchcase(arch or "", p) for p in self.archs)

    def runs_type(self, type_name, chip):
        lst = self.types.get(chip) or []
        return "*" in lst or type_name in lst

    def summary(self):
        return {"id": self.id, "name": self.name, "state": self.state, "licence": self.licence,
                "formats": self.formats, "prefill": self.chips("prefill"), "decode": self.chips("decode"),
                "lossless": self.lossless, "lossy_modes": self.lossy_modes, "requires": self.requires,
                "api": self.api, "limits": self.limits, "source": self.source}


def load(path=DEFAULT_PATH):
    if tomllib is None:
        raise RegistryError("the registry needs Python >= 3.11 (tomllib)")
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    if doc.get("format") != 1:
        raise RegistryError("registry format %r unsupported" % doc.get("format"))
    errs = check_doc(doc)
    if errs:
        raise RegistryError("; ".join(errs))
    return {e["id"]: Engine(e) for e in doc["engine"]}


def check_doc(doc, flags_dir=FLAGS_DIR):
    errs = []
    seen = set()
    for i, e in enumerate(doc.get("engine") or []):
        where = e.get("id") or "engine[%d]" % i
        n0 = len(errs)
        for k, t in _FIELDS.items():
            if k not in e:
                errs.append("%s: missing %s" % (where, k))
            elif not isinstance(e[k], t) or (t is not bool and isinstance(e[k], bool)):
                errs.append("%s: %s has type %s" % (where, k, type(e[k]).__name__))
        if len(errs) > n0:
            continue
        if not _ID_RE.match(e["id"]):
            errs.append("%s: bad id" % where)
        if e["id"] in seen:
            errs.append("%s: duplicate id" % where)
        seen.add(e["id"])
        if e["state"] not in STATES:
            errs.append("%s: state %r unknown" % (where, e["state"]))
        if e["api"] not in APIS:
            errs.append("%s: api %r unknown" % (where, e["api"]))
        if e["on_unsupported"] not in ON_UNSUPPORTED:
            errs.append("%s: on_unsupported %r unknown" % (where, e["on_unsupported"]))
        for f in e["formats"]:
            if f not in FORMATS:
                errs.append("%s: format %r unknown" % (where, f))
        for s in e["spec"]:
            if s not in SPEC_KINDS:
                errs.append("%s: spec %r unknown" % (where, s))
        for chip in e["types"]:
            if chip not in CHIPS:
                errs.append("%s: types.%s is no chip" % (where, chip))
        for ph in ("prefill", "decode"):
            chips = e["phases"].get(ph)
            if not chips or any(c not in CHIPS for c in chips):
                errs.append("%s: phases.%s must list chips" % (where, ph))
            elif chips[0] not in e["types"]:
                errs.append("%s: phases.%s chip %s has no types list" % (where, ph, chips[0]))
        st = e["streaming"]
        if st.get("kind") not in STREAM_KINDS:
            errs.append("%s: streaming.kind %r unknown" % (where, st.get("kind")))
        if not isinstance(st.get("cache_min_mb"), int):
            errs.append("%s: streaming.cache_min_mb missing" % where)
        lim = e["limits"]
        for k, t in (("max_ctx", int), ("greedy_only", bool), ("vision", bool)):
            if not isinstance(lim.get(k), t):
                errs.append("%s: limits.%s missing" % (where, k))
        if e["lossless"] is not True and not e["lossy_modes"]:
            errs.append("%s: lossy engine without lossy_modes" % where)
        for k in SOURCED:
            if not (e["sources"].get(k) or "").strip():
                errs.append("%s: fact %s has no source" % (where, k))
        for k in ("requires", "published", "env", "thermal_ratio"):
            present = bool(e.get(k)) if k != "thermal_ratio" else ("thermal_ratio" in (e.get("published") or {}))
            if present and not (e["sources"].get(k) or "").strip():
                errs.append("%s: fact %s has no source" % (where, k))
        for p in (e.get("published") or {}).get("points") or []:
            for k in ("tok_s", "cache_gib", "storage_gbs", "quant", "model"):
                if k not in p:
                    errs.append("%s: published point without %s" % (where, k))
        if e["state"] in ("built", "prepared"):
            if not e["help"]:
                errs.append("%s: built engine without a recorded --help" % where)
            else:
                known = help_flags(e["help"], flags_dir)
                if known is None:
                    errs.append("%s: recorded help %s missing" % (where, e["help"]))
                else:
                    for setting, flag in e["flags"].items():
                        if flag not in known:
                            errs.append("%s: flags.%s = %s not in %s" % (where, setting, flag, e["help"]))
    if not seen:
        errs.append("no engines")
    return errs


_FLAG_RE = re.compile(r"(?<![\w-])(--?[A-Za-z][A-Za-z0-9-]*)")
_help_cache = {}


def help_flags(name, flags_dir=FLAGS_DIR):
    """Set of flags an engine's recorded help knows (bmoe-params.json or llama-server --help text)."""
    path = os.path.join(flags_dir, name)
    if path in _help_cache:
        return _help_cache[path]
    if not os.path.exists(path):
        return None
    if name.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        out = set()
        for p in data:
            for k in ("flag", "short"):
                if p.get(k):
                    out.add(p[k])
            for sw in p.get("switches") or []:      # bool parameters: --x / --no-x switches
                out.add(sw["flag"])
        # server-level flags documented in the server help beside the engine parameters
        sh = os.path.join(flags_dir, "bmoe-server-help.txt")
        if os.path.exists(sh):
            with open(sh, encoding="utf-8") as f:
                for line in f:
                    m = re.match(r"^\s+(--[a-z][a-z0-9-]*)", line)
                    if m:
                        out.add(m.group(1))
    else:
        out = set()
        with open(path, encoding="utf-8") as f:
            for line in f:
                # llama.cpp's help: flags in the first 40 columns, description after; continuation lines indented
                if line.startswith("-"):
                    for tok in re.split(r"[,\s]+", line[:40]):
                        if _FLAG_RE.fullmatch(tok):
                            out.add(tok)
    _help_cache[path] = out
    return out
