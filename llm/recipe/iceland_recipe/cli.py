"""iceland-recipe command line. JSON on stdout with --json (for the studio), text otherwise."""
import argparse
import json
import os
import sys

from . import __version__, device, gguf, hf, model, plan as planmod, recipe
from . import choose, compat, measured as measmod, plan2, profile as profmod, recipe2, registry


def _out(args, obj, text):
    if args.json:
        json.dump(obj, sys.stdout, indent=1, default=repr)
        sys.stdout.write("\n")
    else:
        print(text)


def _is_tarkh(path):
    import gzip
    import json
    with gzip.open(path, "rb") as g:
        return json.loads(g.readline()).get("format") == "tarkh"


def _load_shape(args):
    """Model shape from --recorded FILE, a local .gguf (all shards), or repo + --file over HF."""
    if args.recorded:
        meta, hdrs = hf.load_recorded(args.recorded)
        return model.ModelShape(hdrs, meta["name"]), meta["shards"], meta["repo"], meta["revision"], None
    if args.model and os.path.exists(args.model):
        paths = [args.model]
        m = hf.SPLIT_RE.match(os.path.basename(args.model))
        if m:
            d = os.path.dirname(args.model)
            n = int(m.group("n"))
            paths = [os.path.join(d, "%s-%05d-of-%05d.gguf" % (m.group("base"), i, n)) for i in range(1, n + 1)]
        hdrs = [gguf.parse_file(p) for p in paths]
        return model.ModelShape(hdrs, os.path.basename(paths[0])), [{"path": p} for p in paths], "", "", paths[0]
    if not args.file:
        raise SystemExit("give a local .gguf, --recorded FILE, or REPO --file NAME")
    info = hf.model_info(args.model, args.revision)
    rev = info["sha"]
    entry = next((e for e in hf.gguf_files(args.model, rev) if e["name"] == args.file or args.file in [s["path"] for s in e["shards"]]), None)
    if entry is None:
        raise SystemExit("no GGUF %r in %s" % (args.file, args.model))
    hdrs = [hf.header(args.model, s["path"], rev, s["size"]) for s in entry["shards"]]
    return model.ModelShape(hdrs, entry["name"]), entry["shards"], args.model, rev, None


def cmd_hf(args):
    if args.action == "search":
        res = hf.search(args.target, args.limit)
        _out(args, res, "\n".join("%-60s %10s dl" % (r["id"], r["downloads"]) for r in res))
    elif args.action == "files":
        info = hf.model_info(args.target, args.revision)
        files = hf.gguf_files(args.target, info["sha"])
        info["files"] = files
        lines = ["%s @ %s  license=%s gated=%s" % (args.target, info["sha"], info["license"], info["gated"])]
        lines += ["  %-56s %7.2f GiB %s" % (f["name"], f["size"] / 2 ** 30, "(%d shards)" % len(f["shards"]) if len(f["shards"]) > 1 else "")
                  for f in files]
        _out(args, info, "\n".join(lines))
    elif args.action == "header":
        args.model, args.recorded = args.target, None
        shape, shards, repo, rev, _ = _load_shape(args)
        s = shape.summary()
        s.update({"repo": repo, "revision": rev, "shards": shards})
        _out(args, s, "\n".join("%-18s %s" % (k, v) for k, v in s.items()))
    elif args.action == "record":
        info = hf.model_info(args.target, args.revision)
        entry = next((e for e in hf.gguf_files(args.target, info["sha"]) if e["name"] == args.file), None)
        if entry is None:
            raise SystemExit("no GGUF %r" % args.file)
        meta = hf.record(args.target, entry, info["sha"], args.out)
        _out(args, meta, "recorded %d shard header(s) of %s to %s" % (len(meta["shards"]), args.file, args.out))


def cmd_probe(args):
    p = device.probe(args.path) if args.profile == "probe" else device.get(args.profile)
    _out(args, p, "\n".join("%-26s %s" % (k, v) for k, v in p.items()))


def _plan_text(shape, r):
    s = shape.summary()
    lines = ["model   %s (%s) %.2f GiB, %s" % (s["name"], s["arch"], s["file_gib"],
                                               "MoE %d/%d experts" % (s["experts_used"], s["experts"]) if s["moe"] else "dense"),
             "bytes   dense %.2f  experts %.2f  rows %.2f  tables %.2f  mtp %.2f GiB; token demand %.0f MiB" % (
                 s["dense_gib"], s["expert_gib"], s["rows_gib"], s["tables_gib"], s["mtp_gib"], s["token_demand_mib"]),
             "device  %s: budget %.2f GiB, KV %.2f GiB at ctx %d" % (r["device"], r["budget_gib"], r["kv_gib"], r["ctx"]),
             "verdict %s" % r["verdict"]]
    lines.append("%-12s %8s %6s %10s %8s  %s" % ("mode", "cache", "hit", "miss MiB", "tok/s", ""))
    for m in r["modes"]:
        tags = ("" if m["lossless"] else "[lossy] ") + ("" if m["runnable"] else "[needs %s] " % m.get("gate", "patch"))
        if m.get("decode_tps"):
            lines.append("%-12s %8.2f %6.1f %10.1f %8.2f  %s%s" % (m["mode"], m["cache_gib"], m["hit"] * 100,
                         m["miss_mib_per_token"], m["decode_tps"], tags, m.get("note", "")))
        else:
            lines.append("%-12s %8s %6s %10s %8s  %s%s" % (m["mode"], "-", "-", "-", "-", tags, m.get("note", "")))
    if r["chosen"]:
        lines.append("chosen  %s: %.2f tok/s decode" % (r["chosen"]["mode"], r["chosen"]["decode_tps"]))
    b = r.get("best_predicted")
    if b and b is not r["chosen"] and (not r["chosen"] or b["mode"] != r["chosen"]["mode"]):
        lines.append("best    %s: %.2f tok/s predicted once built (%s)" % (b["mode"], b["decode_tps"], b.get("gate", "")))
    if r["speculation"]:
        sp = r["speculation"]
        lines.append("spec    %s (draft %d): x%.2f prior -> %.2f tok/s%s" % (
            sp["kind"], sp["n_draft"], sp["factor"], sp["decode_tps"], "" if sp["worth_it"] else " (not worth it: off)"))
    if r["prefill"]:
        lines.append("prefill cpu ~%.0f tok/s" % r["prefill"]["prefill_tps"])
    lines.append("assumed %s (estimate until measured)" % ", ".join(r["assumed"]))
    for n in r["notes"]:
        lines.append("note    " + n)
    return "\n".join(lines)


def cmd_plan(args):
    shape, shards, repo, rev, path = _load_shape(args)
    dev = device.probe() if args.device == "probe" else device.get(args.device)
    r = planmod.plan(shape, dev, ctx=args.ctx, speculation=args.spec)
    if args.write:
        doc = recipe.from_plan(shape, r, repo=repo, files=shards, revision=rev, model_path=path, mode=args.mode, ctx=args.ctx)
        errs = recipe.validate(doc)
        if errs:
            raise SystemExit("recipe invalid: " + "; ".join(errs))
        with open(args.write, "w") as f:
            f.write(recipe.dumps(doc))
        r["recipe"] = args.write
    _out(args, {"model": shape.summary(), "plan": r}, _plan_text(shape, r) + ("\nrecipe  " + args.write if args.write else ""))


def cmd_recipe(args):
    with open(args.file, "rb") as f:
        doc = recipe.loads(f.read().decode())
    if recipe2.version(doc) == 2:
        engines = registry.load()
        errs = recipe2.validate(doc, engines)
        res = {"file": args.file, "format": 2, "valid": not errs, "errors": errs}
        lines = ["valid (format 2)" if not errs else "INVALID:\n  " + "\n  ".join(errs)]
        if args.action == "args" and not errs:
            res["candidates"] = []
            for i, c in enumerate(doc["candidate"]):
                try:
                    eng, a, env = recipe2.candidate_args(doc, i, engines=engines)
                    res["candidates"].append({"engine": eng.id, "binary": eng.binary, "args": a, "env": env})
                    lines.append("%d. %s: %s%s %s" % (i + 1, eng.id, "".join("%s=%s " % kv for kv in env.items()),
                                                      eng.binary, " ".join(a)))
                except recipe2.RecipeError as e:
                    res["candidates"].append({"engine": c["engine"], "error": str(e)})
                    lines.append("%d. %s: not runnable (%s)" % (i + 1, c["engine"], e))
        _out(args, res, "\n".join(lines))
        return 0 if not errs else 1
    errs = recipe.validate(doc)
    res = {"file": args.file, "valid": not errs, "errors": errs}
    if args.action == "args" and not errs:
        res["args"] = recipe.engine_args(doc)
    _out(args, res, ("valid" if not errs else "INVALID:\n  " + "\n  ".join(errs)) +
         ("\nbmoe-server " + " ".join(res["args"]) if res.get("args") else ""))
    return 0 if not errs else 1


# --- v2: registry, assess, recommend, make-recipe ---------------------------------------------------------------

def _profile(name):
    """plain | f5 | no-turnip (fake boots) | base (v1 iceland values) | cached | PATH to a profile json."""
    if name in profmod.FAKES:
        return profmod.fake(name)
    if name == "base":
        return profmod.build("iceland")
    if name == "cached":
        boot, kern = profmod.current_boot()
        p = profmod.load_cached(os.path.expanduser("~/.cache/iceland-llm/profile.json"), boot, kern)
        if p is None:
            raise SystemExit("no cached profile for this boot (run the T1 probes)")
        return p
    with open(name, encoding="utf-8") as f:
        return json.load(f)


def _facts(args):
    if args.recorded:
        try:
            f, meta = compat.facts_from_recorded(args.recorded)
        except ValueError as e:
            raise SystemExit("%s: %s" % (os.path.basename(args.recorded), e))
        return f, f.shape, meta["shards"], meta.get("repo"), meta.get("revision"), None
    shape, shards, repo, rev, path = _load_shape(args)
    name = shards[0].get("path", "").rsplit("/", 1)[-1].replace(".gguf", "") if shards and not args.recorded else shape.name
    name = (name or shape.name).rsplit("/", 1)[-1]
    return compat.from_shape(shape, name), shape, shards, repo, rev, path


def cmd_registry(args):
    engines = registry.load()
    if args.action == "check":
        _out(args, {"engines": len(engines), "errors": []}, "registry OK: %d engines" % len(engines))
        return 0
    res = [e.summary() for e in engines.values()]
    _out(args, res, "\n".join("%-28s %-8s %-4s>%-4s %-9s %s" % (e.id, e.state, e.prefill_chip, e.decode_chip,
                                                               "lossless" if e.lossless else "lossy", ",".join(e.requires) or "-")
                             for e in engines.values()))


def _card_text(c):
    lines = ["%s  %s %s %.1f GiB  quality %s (%s)%s" % (c["file"], c["arch"], c["quant"], c["size_gib"], c["quality"],
                                                       c["quality_source"], "" if c["meets_floor"] else "  BELOW FLOOR " + c["floor"])]
    for r in c["rows"]:
        est = r.get("estimate") or {}
        t = est.get("tok_s")
        lines.append("  %-27s %-8s %-22s %-14s %s" % (
            r["engine"], r["status"], r["chips"], ("%.1f-%.1f %s" % (t[0], t[1], est["source"][:4])) if t else "-",
            r.get("why") or ""))
    return "\n".join(lines)


def cmd_assess(args):
    engines = registry.load()
    prof = _profile(args.profile)
    f, *_ = _facts(args)
    card = choose.assess(f, engines, prof, args.use, args.floor, measured=measmod.load_rows(args.measured))
    _out(args, card, _card_text(card))


def cmd_recommend(args):
    engines = registry.load()
    prof = _profile(args.profile)
    meas = measmod.load_rows(args.measured)
    cards = []
    paths = sorted(os.path.join(args.source, n) for n in os.listdir(args.source) if n.endswith(".hdr.gz"))
    for p in paths:
        try:
            f, meta = compat.facts_from_recorded(p)
        except (gguf.GGUFError, OSError, ValueError, KeyError) as e:
            print("skip %s: %s" % (os.path.basename(p), e), file=sys.stderr)
            continue
        try:
            cards.append(choose.assess(f, engines, prof, args.use, args.floor, measured=meas, repo=meta.get("repo", "")))
        except (ArithmeticError, ValueError, KeyError) as e:
            print("skip %s: %s" % (os.path.basename(p), e), file=sys.stderr)
    res = choose.recommend(cards, prof, top=args.top)
    lines = ["%d files considered, %.0f GiB free; use %s, floor %s" % (res["considered"], res["free_gib"], args.use, args.floor)]
    for i, c in enumerate(res["recommended"], 1):
        lines.append("%d. %s  [%s]\n   %s" % (i, c["file"], c["repo"], c["reason"]))
    why = {}
    for r in res["refused"]:
        k = r["refused"].split(":")[0].split(" below")[0].split(" does not")[0]
        k = "too large for the disk" if "does not fit" in r["refused"] else k
        why[k] = why.get(k, 0) + 1
    lines.append("refused: %d (%s)" % (len(res["refused"]), ", ".join("%s %d" % kv for kv in sorted(why.items()))))
    _out(args, res, "\n".join(lines))


def cmd_make_recipe(args):
    engines = registry.load()
    prof = _profile(args.profile)
    f, shape, shards, repo, rev, path = _facts(args)
    rows = plan2.plan_all(f, engines, prof, args.use, measured=measmod.load_rows(args.measured))
    paths = [args.path] if args.path else ([path] if path else [])
    doc = recipe2.build(f, rows, engines, prof, args.use, args.floor, repo=repo, revision=rev, files=shards,
                        paths=paths, name=args.name)
    errs = recipe2.validate(doc, engines)
    if errs:
        raise SystemExit("recipe invalid: " + "; ".join(errs))
    text = recipe2.dumps(doc)
    if args.write:
        with open(args.write, "w", encoding="utf-8") as fh:
            fh.write(text)
    _out(args, doc, text if not args.write else "wrote %s (%d candidates)" % (args.write, len(doc["candidate"])))


def cmd_later(args):
    stage = {"optimize": "M4", "bench": "M3", "tune": "M3", "validate": "M5"}[args.cmd]
    print("iceland-recipe %s: planned for milestone %s, not in this build" % (args.cmd, stage), file=sys.stderr)
    return 2


def main(argv=None):
    p = argparse.ArgumentParser(prog="iceland-recipe", description="iceland-llm model planner and recipes")
    p.add_argument("--version", action="version", version="iceland-recipe " + __version__)
    p.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("hf", help="Hugging Face: search, files, header, record")
    h.add_argument("action", choices=["search", "files", "header", "record"])
    h.add_argument("target", help="query or owner/repo")
    h.add_argument("--file", help="GGUF name (split base name or path)")
    h.add_argument("--revision")
    h.add_argument("--limit", type=int, default=20)
    h.add_argument("--out", help="record: output .hdr.gz")
    h.set_defaults(fn=cmd_hf)

    d = sub.add_parser("probe-device", help="device profile (built-in or probed)")
    d.add_argument("profile", nargs="?", default="probe", help="probe | " + " | ".join(sorted(device.PROFILES)))
    d.add_argument("--path", default=".")
    d.set_defaults(fn=cmd_probe)

    pl = sub.add_parser("plan", help="estimate plan for a model on a device; --write writes a recipe")
    pl.add_argument("model", nargs="?", help="local .gguf or owner/repo")
    pl.add_argument("--file")
    pl.add_argument("--revision")
    pl.add_argument("--recorded", help="recorded header file (.hdr.gz)")
    pl.add_argument("--device", default="iceland")
    pl.add_argument("--ctx", type=int, default=planmod.KV_CTX_DEFAULT)
    pl.add_argument("--spec", default="auto", choices=["auto", "none", "mtp", "ngram"])
    pl.add_argument("--mode", choices=recipe.STREAM_MODES, help="recipe stream_mode (default: the planner's)")
    pl.add_argument("--write", metavar="RECIPE.toml")
    pl.set_defaults(fn=cmd_plan)

    r = sub.add_parser("recipe", help="check a recipe or print its engine arguments")
    r.add_argument("action", choices=["check", "args"])
    r.add_argument("file")
    r.set_defaults(fn=cmd_recipe)

    rg = sub.add_parser("registry", help="engine registry: list | check")
    rg.add_argument("action", choices=["list", "check"])
    rg.set_defaults(fn=cmd_registry)

    def model_args(x):
        x.add_argument("model", nargs="?", help="local .gguf or owner/repo")
        x.add_argument("--file")
        x.add_argument("--revision")
        x.add_argument("--recorded", help="recorded header file (.hdr.gz)")

    def sel_args(x):
        x.add_argument("--use", default="chat", choices=sorted(compat.USES))
        x.add_argument("--floor", default="near", choices=["lossless", "near", "unchecked"],
                       help="quality floor (default near; lossy is never a default)")
        x.add_argument("--profile", default="plain", help="plain | f5 | no-turnip | base | cached | PATH")
        x.add_argument("--measured", help="measured.db (tablet only)")

    a = sub.add_parser("assess", help="one model file against every engine: status, chips, estimate, settings")
    model_args(a)
    sel_args(a)
    a.set_defaults(fn=cmd_assess)

    rc = sub.add_parser("recommend", help="rank model files (recorded headers) for a use and quality floor")
    rc.add_argument("--from", dest="source", required=True, help="directory of recorded .hdr.gz headers")
    rc.add_argument("--top", type=int, default=3)
    sel_args(rc)
    rc.set_defaults(fn=cmd_recommend)

    mk = sub.add_parser("make-recipe", help="recipe format 2 (ranked engine candidates) for one model file")
    model_args(mk)
    sel_args(mk)
    mk.add_argument("--name")
    mk.add_argument("--path", help="where the model file is (or will be) on the tablet")
    mk.add_argument("--write", metavar="RECIPE.toml")
    mk.set_defaults(fn=cmd_make_recipe)

    for later in ("optimize", "bench", "tune", "validate"):
        x = sub.add_parser(later, help="(later milestone)")
        x.add_argument("rest", nargs="*")
        x.set_defaults(fn=cmd_later)

    args = p.parse_args(argv)
    try:
        return args.fn(args) or 0
    except (gguf.GGUFError, recipe.RecipeError, registry.RegistryError, KeyError) as e:
        print("iceland-recipe: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
