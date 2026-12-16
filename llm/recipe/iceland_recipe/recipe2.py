"""Recipe format 2 (D5): a ranked list of engine candidates, each with its requirements and settings, plus a
[measured] block written only by our runs. Format 1 recipes still load (recipe.py) and run as one candidate.

    [recipe] [model] [[candidate]]... [guards] [measured]
"""
import datetime
import re

from . import compat, optimize, plan as v1plan, recipe as r1, registry as regmod
from . import power as powermod

FORMAT = 2
TOOL = "iceland-recipe 0.2"
# settings keys each candidate may carry (anything else is refused)
SETTING_KEYS = {"ctx": int, "kv": str, "spec": str, "threads": int, "io_threads": int, "cache_mb": int,
                "stream": str, "device_cache_mb": int, "devices": str, "load_mode": str, "gpu_layers": str,
                "cpu_moe": bool, "moe_cache_mib": int, "device": str, "expert_cache_mb": int, "draft": int,
                # where weights live: "experts" flash (streamed, RAM cache) / ram; "tables" (per-layer / n-gram
                # lookup tables) flash / ram; row_stream: token-embedding rows from flash too (BMoE)
                "experts": str, "tables": str, "row_stream": bool, "row_stream_mb": int}
KV_TYPES = ("f16", "q8_0", "q4_0")
LOAD_MODES = ("mmap", "mlock", "dio", "none")
SPECS = ("none", "mtp", "ngram", "lookup", "dflash2", "drafter")
LOSSY_STREAMS = r1.LOSSY_MODES
DEFAULT_GUARDS = {"on_ac_only": False, "pause_on_ac_loss": True, "skin_c_max": 42.0, "min_mem_available_gib": 2.0,
                  "idle_exit_min": 10, "max_swap_mib": 0}


class RecipeError(r1.RecipeError):
    pass


# --- writer: v1 writer + arrays of tables with inline settings ------------------------------------------------

def _inline(d):
    return "{ " + ", ".join("%s = %s" % (r1._key(k), r1._val(v)) for k, v in d.items() if v is not None) + " }"


def dumps(doc):
    lines = []
    for sec in ("recipe", "model"):
        lines.append("[%s]" % sec)
        for k, v in doc[sec].items():
            if v is not None:
                lines.append("%s = %s" % (r1._key(k), r1._val(v)))
        lines.append("")
    for c in doc["candidate"]:
        lines.append("[[candidate]]")
        for k, v in c.items():
            if v is None:
                continue
            lines.append("%s = %s" % (r1._key(k), _inline(v) if isinstance(v, dict) else r1._val(v)))
        lines.append("")
    for sec in ("guards", "measured"):
        lines.append("[%s]" % sec)
        for k, v in (doc.get(sec) or {}).items():
            lines.append("%s = %s" % (r1._key(k), r1._val(v)))
        lines.append("")
    return "\n".join(lines)


def loads(text):
    return r1.loads(text)


def version(doc):
    return (doc.get("recipe") or {}).get("format")


# --- build ------------------------------------------------------------------------------------------------------

def build(facts, rows, engines, prof, use, floor="near", repo="", revision="", files=None, paths=None, name=None,
          measured=None, max_candidates=4):
    """Recipe v2 from planner rows (plan2.plan_all): every non-`no` row in rank order gets a candidate."""
    files = files or []
    qcls, qsrc = compat.quality(facts)
    cands = []
    for row in rows:
        if row["status"] == "no" or len(cands) >= max_candidates:
            continue
        eng = engines[row["engine"]]
        opt = optimize.best(facts, eng, prof, use, floor, measured=measured, engines=engines)
        if not opt:
            continue
        est = opt["estimate"]
        cands.append({"engine": eng.id, "requires": list(eng.requires), "prefill": eng.prefill_chip,
                      "decode": eng.decode_chip, "status": row["status"], "why": row.get("why") or "",
                      "settings": opt["settings"], "estimate_tok_s": [float(x) for x in est["tok_s"]],
                      "estimate_source": est["source"]})
    if not cands:
        raise RecipeError("no engine can run %s for %s" % (facts.name, use))
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()
    return {
        "recipe": {"format": FORMAT, "name": name or r1._slug("%s-%s" % (facts.name, use)), "use": use,
                   "quality_floor": floor, "created": now, "tool": TOOL},
        "model": {"repo": repo, "revision": revision, "files": [f.get("path", "") for f in files],
                  "sha256": [f.get("sha256") or "" for f in files], "paths": list(paths or []),
                  "format": facts.format, "arch": facts.arch, "quant": facts.quant, "quality": qcls,
                  "quality_source": qsrc, "size_gib": round(facts.file_bytes / (1 << 30), 2), "has_mtp": facts.has_mtp,
                  "mmproj": ""},
        "candidate": cands,
        "guards": dict(DEFAULT_GUARDS),
        "measured": {},
    }


# --- validate ---------------------------------------------------------------------------------------------------

def validate(doc, engines=None):
    engines = engines or regmod.load()
    errs = []
    for sec in ("recipe", "model", "candidate", "guards"):
        if sec not in doc:
            errs.append("missing [%s]" % sec)
    if errs:
        return errs
    if doc["recipe"].get("format") != FORMAT:
        errs.append("recipe.format must be 2")
    if not isinstance(doc["recipe"].get("name"), str) or not doc["recipe"]["name"]:
        errs.append("recipe.name missing")
    if doc["recipe"].get("use") not in compat.USES:
        errs.append("recipe.use %r unknown" % doc["recipe"].get("use"))
    floor = doc["recipe"].get("quality_floor", "near")
    if floor not in compat.QUALITY_ORDER or floor == "lossy":
        errs.append("recipe.quality_floor %r not allowed as a default" % floor)
    q = doc["model"].get("quality")
    if q in compat.QUALITY_ORDER and floor in compat.QUALITY_ORDER and not compat.meets_floor(q, floor):
        if not doc["recipe"].get("allow_below_floor"):
            errs.append("model quality %s is below the floor %s" % (q, floor))
    cands = doc["candidate"]
    if not isinstance(cands, list) or not cands:
        return errs + ["no [[candidate]]"]
    for i, c in enumerate(cands):
        w = "candidate %d" % (i + 1)
        eng = engines.get(c.get("engine"))
        if eng is None:
            errs.append("%s: engine %r not in the registry" % (w, c.get("engine")))
            continue
        if list(c.get("requires") or []) != list(eng.requires):
            errs.append("%s: requires differ from the registry" % w)
        s = c.get("settings")
        if not isinstance(s, dict):
            errs.append("%s: settings missing" % w)
            continue
        n0 = len(errs)
        for k, v in s.items():
            t = SETTING_KEYS.get(k)
            if t is None:
                errs.append("%s: setting %s unknown" % (w, k))
            elif not isinstance(v, t) or (t is int and isinstance(v, bool)):
                errs.append("%s: setting %s has type %s" % (w, k, type(v).__name__))
        if len(errs) > n0:
            continue
        if not 256 <= s.get("ctx", 0) <= eng.limits["max_ctx"]:
            errs.append("%s: ctx outside 256..%d" % (w, eng.limits["max_ctx"]))
        if s.get("kv", "f16") not in KV_TYPES:
            errs.append("%s: kv %r unknown" % (w, s.get("kv")))
        if floor == "lossless" and s.get("kv", "f16") != "f16":
            errs.append("%s: lossless floor needs kv f16" % w)
        if s.get("kv") == "q4_0" and (floor == "lossless" or (floor == "near" and doc["recipe"].get("use") != "long")):
            errs.append("%s: kv q4_0 is below the %s floor" % (w, floor))
        if s.get("tables") not in (None, "flash", "ram"):
            errs.append("%s: tables %r unknown (flash / ram)" % (w, s.get("tables")))
        if s.get("spec", "none") not in SPECS or (s.get("spec", "none") != "none" and s["spec"] not in eng.spec):
            errs.append("%s: spec %r not supported by %s" % (w, s.get("spec"), eng.id))
        if s.get("stream") and s["stream"] not in v1plan.MODES:
            errs.append("%s: stream %r unknown" % (w, s["stream"]))
        if s.get("stream") in LOSSY_STREAMS:
            errs.append("%s: lossy stream %s is never a recipe default" % (w, s["stream"]))
        if s.get("load_mode") and s["load_mode"] not in LOAD_MODES:
            errs.append("%s: load_mode %r unknown" % (w, s["load_mode"]))
        if eng.id.startswith("bmoe") and 0 < s.get("cache_mb", 0) < 1500:
            errs.append("%s: bmoe-server refuses a cache under 1500 MiB" % w)
        e = c.get("estimate_tok_s")
        if e is not None and (not isinstance(e, list) or len(e) != 2):
            errs.append("%s: estimate_tok_s must be [low, high]" % w)
    g = doc["guards"]
    if g.get("max_swap_mib", 0) != 0:
        errs.append("guards.max_swap_mib must be 0")
    if g.get("skin_c_max", 42) > 45:
        errs.append("guards.skin_c_max above 45 C")
    if g.get("min_mem_available_gib", 2.0) < 1.0:
        errs.append("guards.min_mem_available_gib below 1 GiB")
    return errs


# --- engine command lines ---------------------------------------------------------------------------------------

def candidate_args(doc, index, port=8765, engines=None, power_profile=None, power_custom=None):
    """-> (engine, args, env) for candidate `index` (0-based). Raises RecipeError when the engine's flags are
    not pinned yet (pr / port engines) or the model is not downloaded."""
    engines = engines or regmod.load()
    c = doc["candidate"][index]
    eng = engines[c["engine"]]
    if eng.state in ("pr", "port", "source") or not eng.flags:
        raise RecipeError("%s: flags not pinned yet (engine state %s)" % (eng.id, eng.state))
    paths = doc["model"].get("paths") or []
    if not paths or not paths[0]:
        raise RecipeError("model.paths is empty (download first)")
    s = c["settings"]
    F = eng.flags
    a = [F["model"], paths[0], F["port"], str(port)]
    if eng.binary == "llama-server":
        a += ["--host", "127.0.0.1", "--jinja"]
    knobs = powermod.resolve(power_profile, power_custom)
    threads, p_args, p_env = powermod.apply(eng, s.get("threads", 6), knobs)
    a += [F["threads"], str(threads), F["ctx"], str(s["ctx"])]
    kv = s.get("kv", "f16")
    a += [F["kv"], kv, F["kv_v"], kv]
    if eng.id == "bmoe-cpu":
        mode_flags = v1plan.MODES.get(s.get("stream", "odirect-lru"), (None, None))[1]
        if mode_flags is None:
            raise RecipeError("stream %s needs the iceland BMoE patches" % s.get("stream"))
        a += list(mode_flags)
        if "--moe-stream" in mode_flags:
            a += [F["cache_mb"], str(s.get("cache_mb", 0)), F["io_threads"], str(s.get("io_threads", 4))]
        if s.get("row_stream") and "--row-stream" not in a:
            a += ["--row-stream", F["row_stream_mb"], str(s.get("row_stream_mb", 64))]
    elif eng.id == "bmoe-vk":
        a += ["--moe-stream", "--overlap", F["devices"], s.get("devices", "Vulkan0"),
              F["device_cache_mb"], str(s.get("device_cache_mb", 0)), F["cache_mb"], str(s.get("cache_mb", 0)),
              F["io_threads"], str(s.get("io_threads", 4))]
    elif eng.id == "llama-cpu":
        a += [F["load_mode"], s.get("load_mode", "mmap")]
    elif eng.id == "llama-vk":
        a += [F["gpu_layers"], s.get("gpu_layers", "all")]
        if s.get("cpu_moe"):
            a += [F["cpu_moe"], F["moe_cache_mib"], str(s.get("moe_cache_mib", 0))]
        a += [F["load_mode"], s.get("load_mode", "mmap")]
    if eng.binary == "llama-server" and s.get("tables") == "flash":
        if s.get("load_mode", "mmap") not in ("mmap",) and eng.id != "llama-htp":
            raise RecipeError("tables on flash need load_mode mmap (llama.cpp lazy reads)")
        a += [F["lazy_mode"], "on"]
    # run-time add-ons (LoRA adapters, control vectors): llama-server only
    adds = doc["model"].get("lora") or [], doc["model"].get("control_vector") or []
    if adds[0] or adds[1]:
        if eng.binary != "llama-server":
            raise RecipeError("%s cannot apply a LoRA / control vector" % eng.id)
        for p in adds[0]:
            a += [F["lora"], p]
        if adds[1]:
            a += [F["control_vector"], ",".join("%s:%s" % (p, doc["model"].get("control_vector_scale", 1.0))
                                               for p in adds[1])]
    elif eng.id == "llama-htp":
        a += [F["gpu_layers"], s.get("gpu_layers", "all"), F["device"], s.get("device", "HTP0")]
    sp = s.get("spec", "none")
    if eng.binary == "bmoe-server":
        if sp == "mtp":
            a.append("--mtp")
        elif sp == "ngram":
            a.append("--ngram")
        if sp != "none" and s.get("draft"):
            a += [F["draft"], str(s["draft"])]
    else:
        if sp == "mtp":
            a += ["--spec-type", "draft-mtp"]
        elif sp == "ngram":
            a += ["--spec-type", "ngram-simple"]
        if sp in ("mtp",) and s.get("draft"):
            a += [F["draft"], str(s["draft"])]
        if not doc["model"].get("mmproj"):
            a.append("--no-mmproj")
    if doc["model"].get("mmproj"):
        a += [F["mmproj"], doc["model"]["mmproj"]]
    env = dict(eng.env)
    env.update(p_env)
    return eng, a + p_args, env


def from_v1(doc):
    """A format 1 recipe as a v2 candidate list: bmoe-server first, llama-server as its fallback."""
    return [("v1:bmoe-server", lambda port: ("bmoe-server", r1.engine_args(doc, port=port))),
            ("v1:llama-server", lambda port: ("llama-server", r1.llama_args(doc, port=port)))]


_FLAG_TOKEN = re.compile(r"^--?[A-Za-z][A-Za-z0-9-]*$")


def unknown_flags(args, eng):
    """Flags in `args` that the engine's recorded help does not know (D5 gate)."""
    known = regmod.help_flags(eng.help) or set()
    return [x for x in args if _FLAG_TOKEN.match(x) and x not in known]
