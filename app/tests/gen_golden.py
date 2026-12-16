#!/usr/bin/env python3
"""Golden files for the Rust port: the Python reference (llm/recipe/iceland_recipe) is the test oracle.

    python3 app/tests/gen_golden.py        # from the repository root; rewrites app/tests/golden/

Writes hand-written recipes (fake model paths, no model files needed) as TOML through recipe2.dumps, then
records what the Python gives for them: recipe2.candidate_args per candidate x power profile, recipe2.validate,
power.resolve / power.apply, and profile.requirement on the three fake device profiles.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "llm", "recipe"))

from iceland_recipe import power, profile, recipe2, registry  # noqa: E402

OUT = os.path.join(HERE, "golden")
E = registry.load()
PORT = 8766
POWER_RUNS = [("everyday", None), ("cool", None), ("performance", None),
              ("custom", {"base": "performance", "threads_max": 3, "npu_wait": "spin", "rpc_qos": "adaptive"})]


def cand(engine, settings, **kw):
    e = E[engine]
    c = {"engine": engine, "requires": list(e.requires), "prefill": e.prefill_chip, "decode": e.decode_chip,
         "settings": settings, "estimate_tok_s": [1.0, 2.0]}
    c.update(kw)
    return c


def doc(name, cands, use="coding", floor="near", model=None, guards=None, recipe_extra=None):
    m = {"repo": "example/Fake-Model-GGUF", "revision": "0" * 40, "files": ["fake-model.gguf"], "sha256": [""],
         "paths": ["/nonexistent/models/fake-model.gguf"], "quality": "near", "mmproj": ""}
    m.update(model or {})
    r = {"format": 2, "name": name, "use": use, "quality_floor": floor}
    r.update(recipe_extra or {})
    g = dict(recipe2.DEFAULT_GUARDS)
    g.update(guards or {})
    return {"recipe": r, "model": m, "candidate": cands, "guards": g, "measured": {}}


RECIPES = {
    "r01-llama-cpu": doc("r01", [cand("llama-cpu", {"ctx": 4096, "threads": 6, "kv": "f16"})]),
    "r02-chain": doc("r02", [
        cand("bmoe-vk", {"ctx": 32768, "kv": "q8_0", "cache_mb": 3000, "device_cache_mb": 3000, "devices": "Vulkan0",
                         "io_threads": 4, "threads": 8, "spec": "mtp", "draft": 2}),
        cand("llama-vk", {"ctx": 32768, "kv": "q8_0", "gpu_layers": "all", "cpu_moe": True, "moe_cache_mib": 4500,
                          "load_mode": "dio", "spec": "ngram"}),
        cand("bmoe-cpu", {"ctx": 32768, "kv": "q8_0", "stream": "odirect-lru", "cache_mb": 5500, "io_threads": 6,
                          "spec": "ngram", "draft": 3, "row_stream": True, "row_stream_mb": 128}),
    ]),
    "r03-htp": doc("r03", [
        cand("llama-htp", {"ctx": 8192, "kv": "f16", "threads": 6, "spec": "ngram", "gpu_layers": "all",
                           "device": "HTP0"}),
        cand("llama-cpu", {"ctx": 8192, "tables": "flash", "load_mode": "mmap"}),
    ]),
    "r04-lora": doc("r04", [
        cand("llama-htp", {"ctx": 8192}),
        cand("llama-vk", {"ctx": 8192, "spec": "mtp", "draft": 2}),
        cand("bmoe-cpu", {"ctx": 8192, "cache_mb": 2000}),
    ], model={"lora": ["/nonexistent/a.gguf", "/nonexistent/b.gguf"], "control_vector": ["/nonexistent/cv.gguf"],
              "control_vector_scale": 0.5}),
    "r05-bmoe-modes": doc("r05", [
        cand("bmoe-cpu", {"ctx": 4096, "stream": "lazy-rows", "row_stream": True, "cache_mb": 2000}),
        cand("bmoe-cpu", {"ctx": 4096, "stream": "prefetch", "cache_mb": 2000}),
        cand("bmoe-cpu", {"ctx": 4096, "stream": "pread-slab"}),
        cand("bmoe-cpu", {"ctx": 4096, "stream": "mmap", "spec": "mtp", "draft": 1}),
        cand("bmoe-cpu", {"ctx": 4096, "stream": "resident", "threads": 2}),
    ]),
    "r06-mmproj": doc("r06", [
        cand("llama-cpu", {"ctx": 8192}),
        cand("bmoe-cpu", {"ctx": 8192, "cache_mb": 2000}),
    ], use="vision", model={"mmproj": "/nonexistent/models/mmproj.gguf"}),
    "r07-pending": doc("r07", [
        cand("llama-distilled-qwen4-htp", {"ctx": 8192}),
        cand("tensorfold-vk", {"ctx": 8192}),
        cand("llama-cpu", {"ctx": 8192, "tables": "flash", "load_mode": "dio"}),
        cand("llama-htp", {"ctx": 8192, "tables": "flash", "load_mode": "dio"}),
    ]),
    "r08-nopaths": doc("r08", [cand("llama-cpu", {"ctx": 4096})], model={"paths": []}),
    "r09-cv-int-scale": doc("r09", [cand("llama-cpu", {"ctx": 4096})],
                            model={"control_vector": ["/nonexistent/x.gguf", "/nonexistent/y.gguf"],
                                   "control_vector_scale": 2}),
    # validate() cases
    "v01-many-errors": doc("v01", [
        {"engine": "nope", "settings": {"ctx": 4096}},
        cand("llama-cpu", {"ctx": 4096, "warp": 1}),
        cand("llama-cpu", {"ctx": "big"}),
        cand("llama-cpu", {"ctx": 100, "kv": "q4_0", "tables": "disk", "spec": "dflash2", "load_mode": "zip"}),
        cand("bmoe-cpu", {"ctx": 4096, "stream": "hot-bias", "cache_mb": 1000}, requires=["x"]),
        cand("llama-vk", {"ctx": 4096, "stream": "bogus", "cpu_moe": 1}),
        cand("llama-vk", {"ctx": 4096, "stream": "bogus"}, estimate_tok_s=[1.0]),
        cand("llama-htp", {"ctx": 200000, "kv": "q5_1"}),
        cand("llama-htp", {"ctx": 4096, "spec": "mtp"}),
    ], use="chess", floor="lossy", guards={"max_swap_mib": 512, "skin_c_max": 50.0, "min_mem_available_gib": 0.5}),
    "v02-lossless": doc("v02", [cand("llama-cpu", {"ctx": 4096, "kv": "q8_0"}),
                                cand("llama-cpu", {"ctx": 4096, "kv": "q4_0"})], floor="lossless"),
    "v03-long-q4": doc("v03", [cand("llama-cpu", {"ctx": 262144, "kv": "q4_0"})], use="long",
                       model={"quality": "lossy"}, recipe_extra={"allow_below_floor": True}),
    "v04-format1": doc("v04", [cand("llama-cpu", {"ctx": 4096})], recipe_extra={"format": 1, "name": ""}),
}

POWER_CASES = [
    [None, None], ["everyday", None], ["Performance", None], ["", None], ["turbo", None], ["custom", None],
    ["custom", {"base": "performance", "threads_max": 3, "npu_power": "sustained_high_performance"}],
    ["custom", {"threads_max": 8}], ["custom", {"threads_max": 0}], ["custom", {"threads_max": "4"}],
    ["custom", {"rpc_qos": "poll:10000"}], ["custom", {"rpc_qos": "poll:100"}], ["custom", {"rpc_qos": "poll:99"}],
    ["custom", {"rpc_qos": "poll:"}], ["custom", {"rpc_qos": "off"}],
    ["custom", {"warp": 1}], ["custom", {"npu_wait": "hybrid:0"}], ["custom", {"npu_wait": "hybrid:1000"}],
    ["custom", {"npu_wait": "hybrid:1001"}], ["custom", {"npu_wait": "spin"}], ["custom", {"npu_wait": "busy"}],
    ["custom", {"cpu_poll": 101}], ["custom", {"cpu_poll": True}], ["custom", {"cpu_poll": 100}],
    ["custom", {"npu_sleep": 1}], ["custom", {"base": "turbo"}], ["custom", {"npu_power": "max"}],
    ["custom", {"base": "everyday", "npu_power": "low_power_saver", "npu_wait": "hybrid:7"}],
    ["everyday", {"threads_max": 99}],
    ["custom", {"npu_wait": "nap:9"}], ["custom", {"npu_wait": "nap:10"}], ["custom", {"npu_wait": "nap:5000"}],
    ["custom", {"npu_wait": "nap:5001"}], ["custom", {"npu_wait": "nap:"}], ["custom", {"npu_wait": "nap:x"}],
    ["custom", {"base": "performance", "npu_wait": "nap:300"}],
    # cool profile; DSP sleep is refused with a balanced-or-lower NPU mode
    ["cool", None], ["Cool", None], ["custom", {"base": "cool"}],
    ["custom", {"base": "cool", "npu_sleep": True}],
    ["custom", {"base": "everyday", "npu_sleep": True}],
    ["custom", {"npu_power": "power_saver", "npu_sleep": True}],
    ["custom", {"npu_power": "low_balanced", "npu_sleep": True}],
    ["custom", {"npu_power": "sustained_high_performance", "npu_sleep": True}],
    ["custom", {"npu_power": "high_performance", "npu_sleep": True}],
    ["custom", {"npu_power": "balanced", "npu_sleep": False}],
]


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "recipes"))
    os.makedirs(os.path.join(OUT, "profiles"))

    ca, va = [], []
    for name, d in RECIPES.items():
        path = os.path.join(OUT, "recipes", name + ".toml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(recipe2.dumps(d))
        with open(path, encoding="utf-8") as f:
            back = recipe2.loads(f.read())          # the oracle runs on what it reads back, as the launcher does
        va.append({"recipe": name, "errors": recipe2.validate(back, E)})
        if name.startswith("v"):
            continue
        for i in range(len(back["candidate"])):
            for prof, custom in POWER_RUNS:
                row = {"recipe": name, "index": i, "power": prof, "custom": custom, "port": PORT}
                try:
                    eng, args, env = recipe2.candidate_args(back, i, port=PORT, engines=E, power_profile=prof,
                                                            power_custom=custom)
                    row["result"] = {"engine": eng.id, "args": args, "env": env}
                except recipe2.RecipeError as e:
                    row["error"] = {"kind": "RecipeError", "message": str(e)}
                except power.PowerError as e:
                    row["error"] = {"kind": "PowerError", "message": str(e)}
                except Exception as e:  # noqa: BLE001 - KeyError etc.: the Rust port must refuse too
                    row["error"] = {"kind": type(e).__name__, "message": str(e)}
                ca.append(row)

    pw = []
    for prof, custom in POWER_CASES:
        row = {"profile": prof, "custom": custom}
        try:
            row["knobs"] = power.resolve(prof, custom)
        except power.PowerError as e:
            row["error"] = str(e)
        pw.append(row)

    ap = []
    for eid in sorted(E):
        for prof in ("everyday", "cool", "performance"):
            for threads in (1, 4, 6, 8):
                t, args, env = power.apply(E[eid], threads, power.resolve(prof))
                ap.append({"engine": eid, "profile": prof, "threads": threads,
                           "result": {"threads": t, "args": args, "env": env}})

    names = sorted({r for e in E.values() for r in e.requires} |
                   {"vulkan.turnip>=25.0", "vulkan.turnip>=99", "bad req!", "nothing.here", "skel:hexpiston"})
    rq = []
    for kind in profile.FAKES:
        p = profile.fake(kind)
        profile.save(p, os.path.join(OUT, "profiles", kind + ".json"))
        for n in names:
            st, why = profile.requirement(p, n)
            rq.append({"profile": kind, "name": n, "status": st, "why": why})

    for fn, data in (("candidate_args.json", ca), ("validate.json", va), ("power.json", pw), ("apply.json", ap),
                     ("requirement.json", rq)):
        with open(os.path.join(OUT, fn), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, sort_keys=True)
            f.write("\n")
    print("golden: %d candidate_args, %d validate, %d power, %d apply, %d requirement rows"
          % (len(ca), len(va), len(pw), len(ap), len(rq)))


if __name__ == "__main__":
    main()
