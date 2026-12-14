#!/usr/bin/env python3
"""D7: studio browser preview. Recorded headers -> assess -> recommend -> bundle JSON + static HTML page.
    browser-preview.py HDR_DIR OUT.html [--use coding] [--profile plain] [--top 3]"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import choose, compat, hf, model, preview, profile, registry  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--use", default="coding")
    p.add_argument("--floor", default="near")
    p.add_argument("--profile", default="plain")
    p.add_argument("--top", type=int, default=3)
    a = p.parse_args(argv)
    E = registry.load()
    prof = profile.fake(a.profile) if a.profile in profile.FAKES else profile.build("iceland")
    cards, shards = [], {}
    for n in sorted(os.listdir(a.src)):
        if not n.endswith(".hdr.gz"):
            continue
        try:
            meta, hdrs = hf.load_recorded(os.path.join(a.src, n))
            f = compat.from_shape(model.ModelShape(hdrs, meta["name"]), meta["name"].rsplit("/", 1)[-1])
            cards.append(choose.assess(f, E, prof, a.use, a.floor, repo=meta.get("repo", "")))
            shards[f.name] = meta.get("shards") or []
        except Exception as ex:  # noqa: BLE001 - one bad fixture must not stop the preview
            print("skip %s: %s" % (n, ex), file=sys.stderr)
    b = preview.bundle(cards, prof, a.use, a.floor, shards, E, top=a.top)
    with open(a.out.rsplit(".", 1)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(b, fh, indent=1, default=repr)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(preview.render(b))
    print("wrote %s (%d cards, %d recommended)" % (a.out, len(cards), len(b["recommend"]["recommended"])))


if __name__ == "__main__":
    main()
