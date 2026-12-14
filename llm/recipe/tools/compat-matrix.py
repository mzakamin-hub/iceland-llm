#!/usr/bin/env python3
"""D3 matrix: every recorded coding-scan quant x every registry engine, on the fake boots.
Output: TSV (file, quant, arch, GiB, quality, then one status column per engine and boot) + a summary.
    compat-matrix.py [HDR_DIR] [OUT.tsv] [--use coding]"""
import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import compat, hf, model, profile, registry  # noqa: E402

HERE = os.path.dirname(os.path.realpath(__file__))


def main(argv):
    use = "coding"
    if "--use" in argv:
        use = argv[argv.index("--use") + 1]
        del argv[argv.index("--use"):argv.index("--use") + 2]
    src = argv[0] if argv else os.path.join(HERE, "..", "tests", "data", "extra", "code")
    out = argv[1] if len(argv) > 1 else "compat-matrix.tsv"
    E = registry.load()
    profs = {k: profile.fake(k) for k in ("plain", "f5")}
    cols = ["%s@%s" % (e, b) for b in profs for e in E]
    tally = collections.Counter()
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        f.write("\t".join(["file", "quant", "arch", "gib", "quality"] + cols) + "\n")
        for name in sorted(os.listdir(src)):
            if not name.endswith(".hdr.gz"):
                continue
            try:
                meta, hdrs = hf.load_recorded(os.path.join(src, name))
                s = model.ModelShape(hdrs, meta["name"])
            except Exception as e:  # noqa: BLE001 - a broken fixture is reported, not fatal
                print("skip %s: %s" % (name, e), file=sys.stderr)
                continue
            fa = compat.from_shape(s, meta["name"].rsplit("/", 1)[-1])
            cells = []
            for b, p in profs.items():
                for e in E.values():
                    r = compat.check(fa, e, p, use)
                    cell = r["status"] + (":" + r["why"] if r["status"] != "ok" and r["why"] else "")
                    cells.append(cell.replace("\t", " "))
                    tally[(b, e.id, r["status"])] += 1
            f.write("\t".join([fa.name, fa.quant, fa.arch, "%.1f" % (fa.file_bytes / (1 << 30)),
                               "%s/%s" % compat.quality(fa)] + cells) + "\n")
            n += 1
    print("files %d -> %s (use %s)" % (n, out, use))
    for b in profs:
        for e in E:
            print("%-6s %-27s %s" % (b, e, " ".join("%s=%d" % (s, tally[(b, e, s)]) for s in ("ok", "partial", "missing", "no")
                                                    if tally[(b, e, s)])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
