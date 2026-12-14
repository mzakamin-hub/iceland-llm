"""TOML recipes: one file per model + device + mode. Written by `plan`, edited in the studio, read by the
engine unit (`iceland-llm@<recipe>`), which turns it into bmoe-server arguments.

Format version 1. Sections: [recipe] [model] [engine] [compute] [memory] [io] [speculation] [guards]
[predicted] [measured]. Reading uses tomllib (Python >= 3.11); writing is a small writer for the value
types used here (str, int, float, bool, flat lists, one level of sub-tables).
"""
import datetime
import math
import re

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

FORMAT = 1
STREAM_MODES = ("resident", "mmap", "odirect-lru", "pread-slab", "prefetch", "lazy-rows", "split-2+2",
                "hot-bias", "dsp-fused", "gpu-cache")
LOSSY_MODES = ("split-2+2", "hot-bias")
SPEC_KINDS = ("none", "mtp", "ngram", "drafter", "dflash")  # "dflash" = old name of drafter + dflash2
DRAFTER_TYPES = ("dflash2", "dflash", "dspark", "eagle3", "simple")
ENGINES = ("bmoe-server", "llama-server")
DEVICES = ("cpu", "gpu", "npu")
from .plan import MODES as _MODES

# stream_mode -> bmoe-server flags (None: needs our BMoE patches, M3b / M8, or a stage gate)
ENGINE_MODES = {m: v[1] for m, v in _MODES.items()}
assert set(ENGINE_MODES) == set(STREAM_MODES)
_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class RecipeError(ValueError):
    pass


# --- writer ---------------------------------------------------------------------------------------

def _q(s):
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append("\\u%04x" % ord(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _val(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            raise RecipeError("non-finite float")
        r = repr(v)
        return r if ("." in r or "e" in r) else r + ".0"
    if isinstance(v, str):
        return _q(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_val(x) for x in v) + "]"
    raise RecipeError("cannot write %r" % (type(v),))


def _key(k):
    return k if _KEY_RE.match(k) else _q(k)


def dumps(doc):
    lines = []

    def table(path, d):
        scalars = [(k, v) for k, v in d.items() if not isinstance(v, dict) and v is not None]
        subs = [(k, v) for k, v in d.items() if isinstance(v, dict)]
        if path:
            lines.append("")
            lines.append("[" + ".".join(_key(p) for p in path) + "]")
        for k, v in scalars:
            if isinstance(v, (list, tuple)) and any(isinstance(x, dict) for x in v):
                raise RecipeError("arrays of tables are not used in recipes")
            lines.append("%s = %s" % (_key(k), _val(v)))
        for k, v in subs:
            table(path + [k], v)

    table([], doc)
    return "\n".join(lines).lstrip("\n") + "\n"


def loads(text):
    if tomllib is None:
        raise RecipeError("reading recipes needs Python >= 3.11 (tomllib)")
    return tomllib.loads(text)


# --- build + validate -----------------------------------------------------------------------------

def from_plan(shape, plan_result, repo=None, files=None, revision=None, model_path=None, mode=None,
              ctx=None, name=None, mmproj=None, mmproj_sha256=None):
    chosen = plan_result.get("chosen") or {}
    mode = mode or chosen.get("mode") or "odirect-lru"
    m = next((x for x in plan_result["modes"] if x["mode"] == mode), chosen)
    spec = plan_result.get("speculation") or {}
    files = files or []
    doc = {
        "recipe": {"format": FORMAT, "name": name or _slug("%s-%s-%s" % (shape.name or shape.arch, plan_result["device"], mode)),
                   "created": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
                   "tool": "iceland-recipe 0.1"},
        "model": {"repo": repo or "", "revision": revision or "", "path": model_path or "",
                  "files": [f["path"] for f in files], "sha256": [f.get("sha256") or "" for f in files],
                  "arch": shape.arch, "experts": shape.n_expert, "experts_used": shape.n_expert_used,
                  "size_gib": round(shape.file_bytes / (1 << 30), 2), "has_mtp": shape.has_mtp,
                  # image input: the projector (mmproj) GGUF; "" = text only
                  "mmproj": mmproj or "", "mmproj_sha256": mmproj_sha256 or "", "image_max_tokens": 0},
        "engine": {"name": "bmoe-server", "min_version": "0.55.1", "fallback": "llama-server"},
        "compute": {"decode": "cpu", "prefill": "cpu", "threads": 6},
        "memory": {"ctx": ctx or plan_result["ctx"], "kv_type": "f16",
                   "cache_gib": float(m.get("cache_gib") or 0.0), "mlock": True, "swap_max": 0},
        "io": {"stream_mode": mode, "lanes": 4, "odirect": mode not in ("resident", "mmap", "pread-slab"),
               "path": "/var/lib/iceland-llm/models"},
        "speculation": {"kind": (spec.get("kind") if spec.get("worth_it") else None) or "none",
                        "draft": int(spec.get("n_draft") or 0) if spec.get("worth_it") else 0,
                        "draft_model": "", "drafter_type": "", "mtp_head": "",
                        "ngram_min": 0, "ngram_max": 0, "p_min": 0.0},
        "guards": {"on_ac_only": False, "pause_on_ac_loss": True, "skin_c_max": 42.0,
                   "min_mem_available_gib": 2.0, "idle_exit_min": 10},
        "predicted": {"verdict": plan_result["verdict"], "decode_tps": float(m.get("decode_tps") or 0.0),
                      "hit": float(m.get("hit") or 0.0),
                      "prefill_tps": float((plan_result.get("prefill") or {}).get("prefill_tps") or 0.0),
                      "spec_decode_tps": float(spec.get("decode_tps") or 0.0),
                      "lossless": mode not in LOSSY_MODES,
                      "modes": {x["mode"]: float(x["decode_tps"]) for x in plan_result["modes"] if x.get("decode_tps")}},
        "measured": {},
    }
    return doc


def _slug(s):
    return re.sub(r"[^a-z0-9.+-]+", "-", s.lower()).strip("-")[:80]


_SCHEMA = {
    "recipe": {"format": int, "name": str},
    "model": {"arch": str},
    "engine": {"name": str},
    "compute": {"decode": str, "prefill": str, "threads": int},
    "memory": {"ctx": int, "cache_gib": (int, float), "mlock": bool, "swap_max": int},
    "io": {"stream_mode": str, "lanes": int},
    "speculation": {"kind": str, "draft": int},
    "guards": {"skin_c_max": (int, float), "min_mem_available_gib": (int, float)},
}


def validate(doc):
    """-> list of problems (empty = valid)."""
    errs = []
    for sec, keys in _SCHEMA.items():
        if sec not in doc or not isinstance(doc[sec], dict):
            errs.append("missing section [%s]" % sec)
            continue
        for k, t in keys.items():
            v = doc[sec].get(k)
            if v is None:
                errs.append("missing %s.%s" % (sec, k))
            elif not isinstance(v, t) or (t is int and isinstance(v, bool)):
                errs.append("%s.%s has type %s" % (sec, k, type(v).__name__))
    if errs:
        return errs
    if doc["recipe"]["format"] != FORMAT:
        errs.append("recipe.format %r unsupported" % doc["recipe"]["format"])
    if doc["io"]["stream_mode"] not in STREAM_MODES:
        errs.append("io.stream_mode %r unknown" % doc["io"]["stream_mode"])
    errs += _validate_spec(doc)
    errs += _validate_vision(doc)
    if doc["engine"]["name"] not in ENGINES:
        errs.append("engine.name %r unknown" % doc["engine"]["name"])
    for k in ("decode", "prefill"):
        if doc["compute"][k] not in DEVICES:
            errs.append("compute.%s %r unknown" % (k, doc["compute"][k]))
    if not 1 <= doc["compute"]["threads"] <= 16:
        errs.append("compute.threads out of range")
    if doc["memory"]["cache_gib"] < 0 or doc["memory"]["ctx"] < 256:
        errs.append("memory.cache_gib / ctx out of range")
    cache_mb = doc["memory"]["cache_gib"] * 1024
    if doc["engine"]["name"] == "bmoe-server" and 0 < cache_mb < 1500 and not doc["memory"].get("force_cache"):
        errs.append("memory.cache_gib below 1.46 GiB: bmoe-server refuses a cache under 1500 MiB "
                    "(use 0 = no cache, >= 1.5, or memory.force_cache = true)")
    if doc["memory"]["swap_max"] != 0:
        errs.append("memory.swap_max must be 0 (the cache must never be swapped)")
    if not 1 <= doc["io"]["lanes"] <= 16:
        errs.append("io.lanes out of range")
    if doc["guards"]["skin_c_max"] > 45:
        errs.append("guards.skin_c_max above 45 C")
    if doc["guards"]["min_mem_available_gib"] < 1.0:
        errs.append("guards.min_mem_available_gib below 1 GiB")
    mode = doc["io"]["stream_mode"]
    lossless = (doc.get("predicted") or {}).get("lossless")
    if mode in LOSSY_MODES and lossless is True:
        errs.append("lossy stream_mode %s marked lossless" % mode)
    gated_ok = bool(doc["recipe"].get("allow_gated"))
    if "npu" in (doc["compute"]["decode"], doc["compute"]["prefill"]) and not gated_ok:
        errs.append("npu compute is gated (stage 2 / FastRPC parity)")
    if doc["compute"]["decode"] == "gpu" and not gated_ok:
        errs.append("gpu decode is gated (stage 1 turnip PASS)")
    return errs


def _spec(doc):
    """Speculation section with defaults filled in and the old "dflash" kind mapped to drafter/dflash2."""
    s = dict(doc.get("speculation") or {})
    s.setdefault("kind", "none")
    s.setdefault("draft", 0)
    for k in ("draft_model", "drafter_type", "mtp_head"):
        s[k] = s.get(k) or ""
    for k in ("ngram_min", "ngram_max"):
        s[k] = int(s.get(k) or 0)
    s["p_min"] = float(s.get("p_min") or 0.0)
    if s["kind"] == "dflash":
        s["kind"] = "drafter"
        s["drafter_type"] = s["drafter_type"] or "dflash2"
    if s["kind"] == "drafter" and not s["drafter_type"]:
        s["drafter_type"] = "dflash2"
    return s


def _validate_spec(doc):
    errs = []
    raw = doc["speculation"]
    if raw["kind"] not in SPEC_KINDS:
        return ["speculation.kind %r unknown" % raw["kind"]]
    for k, t in (("draft_model", str), ("drafter_type", str), ("mtp_head", str), ("ngram_min", int),
                 ("ngram_max", int), ("p_min", (int, float))):
        v = raw.get(k)
        if v is not None and (not isinstance(v, t) or isinstance(v, bool)):
            errs.append("speculation.%s has type %s" % (k, type(v).__name__))
    if errs:
        return errs
    s = _spec(doc)
    if not 0 <= s["draft"] <= 8:
        errs.append("speculation.draft out of range (0 = engine default, max 8)")
    if not 0.0 <= s["p_min"] <= 1.0:
        errs.append("speculation.p_min out of range")
    if s["ngram_min"] < 0 or s["ngram_max"] < 0 or (s["ngram_max"] and s["ngram_min"] > s["ngram_max"]):
        errs.append("speculation.ngram_min / ngram_max out of range")
    if s["kind"] == "drafter":
        if s["drafter_type"] not in DRAFTER_TYPES:
            errs.append("speculation.drafter_type %r unknown" % s["drafter_type"])
        if not s["draft_model"]:
            errs.append("speculation.kind drafter needs speculation.draft_model")
    if s["kind"] == "mtp" and not (doc["model"].get("has_mtp") or s["mtp_head"]):
        errs.append("speculation.kind mtp needs a model with an MTP head or speculation.mtp_head")
    return errs


def _vision(doc):
    m = doc.get("model") or {}
    return (m.get("mmproj") or ""), int(m.get("image_max_tokens") or 0)


def _validate_vision(doc):
    m = doc["model"]
    errs = []
    for k, t in (("mmproj", str), ("mmproj_sha256", str), ("image_max_tokens", int)):
        v = m.get(k)
        if v is not None and (not isinstance(v, t) or isinstance(v, bool)):
            errs.append("model.%s has type %s" % (k, type(v).__name__))
    if errs:
        return errs
    mm, imt = _vision(doc)
    if mm and not mm.lower().endswith(".gguf"):
        errs.append("model.mmproj must be a .gguf projector file")
    if mm and mm == (m.get("path") or ""):
        errs.append("model.mmproj is the model file itself")
    sha = m.get("mmproj_sha256") or ""
    if sha and not re.fullmatch(r"[0-9a-f]{64}", sha):
        errs.append("model.mmproj_sha256 is not a sha256 hex digest")
    if not 0 <= imt <= 4096:
        errs.append("model.image_max_tokens out of range (0 = engine default, max 4096)")
    if imt and not mm:
        errs.append("model.image_max_tokens needs model.mmproj")
    return errs


def engine_args(doc, port=8765, engine=None):
    """Argument list for the recipe's engine (bmoe-server, or the llama-server fallback); raises when the
    mode needs patches we have not built."""
    errs = validate(doc)
    if errs:
        raise RecipeError("; ".join(errs))
    engine = engine or doc["engine"]["name"]
    if engine == "llama-server":
        return llama_args(doc, port)
    if engine != "bmoe-server":
        raise RecipeError("engine %r unknown" % engine)
    mode = doc["io"]["stream_mode"]
    flags = ENGINE_MODES[mode]
    if flags is None:
        raise RecipeError("stream_mode %s needs the iceland BMoE patches (M3b / M8)" % mode)
    m = doc["model"]
    path = m.get("path") or ""
    if not path:
        raise RecipeError("model.path is empty (download first)")
    args = ["--model", path, "--port", str(port), "--threads", str(doc["compute"]["threads"]),
            "-c", str(doc["memory"]["ctx"])] + list(flags)
    mm, imt = _vision(doc)
    # bmoe-server pairs a projector found beside the model by itself: the recipe names it to be explicit
    if mm:
        args += ["--mmproj", mm]
        if imt:
            args += ["--image-max-tokens", str(imt)]
    if "--moe-stream" in flags:
        args += ["--cache-mb", str(int(doc["memory"]["cache_gib"] * 1024)), "--io-threads", str(doc["io"]["lanes"])]
        if doc["memory"].get("force_cache"):
            args.append("--force-cache")
        if not doc["io"].get("odirect", True):
            args.append("--no-odirect")
    s = _spec(doc)
    if s["kind"] == "mtp":
        args.append("--mtp")
        if s["mtp_head"]:
            args += ["--mtp-head", s["mtp_head"]]
    elif s["kind"] == "ngram":
        args.append("--ngram")
        if s["ngram_min"]:
            args += ["--ngram-min-match", str(s["ngram_min"])]
        if s["ngram_max"]:
            args += ["--ngram-max-match", str(s["ngram_max"])]
    elif s["kind"] == "drafter":
        args += ["--drafter", "--drafter-file", s["draft_model"]]  # BMoE reads the drafter kind from its header
    if s["kind"] != "none":
        if s["draft"]:
            args += ["--draft", str(s["draft"])]
        if s["p_min"]:
            args += ["--mtp-p-min", repr(s["p_min"])]
    return args


# Lossless stream modes that llama-server can only serve as plain mmap (page cache, no expert streaming).
_LLAMA_AS_MMAP = ("mmap", "odirect-lru", "prefetch", "lazy-rows")


def llama_args(doc, port=8765):
    """Upstream llama-server arguments: the fallback engine. Resident -> loaded (+ --mlock); lossless
    streaming modes -> plain mmap; lossy or gated modes are refused."""
    mode = doc["io"]["stream_mode"]
    path = doc["model"].get("path") or ""
    if not path:
        raise RecipeError("model.path is empty (download first)")
    if mode != "resident" and mode not in _LLAMA_AS_MMAP:
        raise RecipeError("stream_mode %s has no llama-server equivalent" % mode)
    args = ["--model", path, "--port", str(port), "--host", "127.0.0.1", "--threads", str(doc["compute"]["threads"]),
            "-c", str(doc["memory"]["ctx"]), "--jinja"]
    if mode == "resident" and doc["memory"].get("mlock"):
        args += ["--load-mode", "mlock"]
    mm, imt = _vision(doc)
    if mm:
        args += ["--mmproj", mm]
        if imt:
            args += ["--image-max-tokens", str(imt)]
    else:
        args.append("--no-mmproj")  # text only: never fetch a projector by itself (offline service)
    s = _spec(doc)
    if s["kind"] == "mtp":
        if s["mtp_head"]:
            raise RecipeError("llama-server reads the MTP head from the model file only")
        args += ["--spec-type", "draft-mtp"]
    elif s["kind"] == "ngram":
        args += ["--spec-type", "ngram-simple"]
        if s["ngram_min"]:
            args += ["--spec-ngram-simple-size-n", str(s["ngram_min"])]
    elif s["kind"] == "drafter":
        args += ["--spec-type", "draft-" + s["drafter_type"], "--spec-draft-model", s["draft_model"]]
    if s["kind"] in ("mtp", "drafter"):
        if s["draft"]:
            args += ["--spec-draft-n-max", str(s["draft"])]
        if s["p_min"]:
            args += ["--spec-draft-p-min", repr(s["p_min"])]
    return args
