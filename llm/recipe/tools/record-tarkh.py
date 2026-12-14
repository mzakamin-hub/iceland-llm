#!/usr/bin/env python3
"""Record the header of .tarkh (TARKH001) files by HTTP range reads: 8-byte magic, u64 LE JSON length H, H bytes of
JSON manifest. No tensor payload is read.
    record-tarkh.py REPO OUT_DIR [--max-mib 256]"""
import argparse
import gzip
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf  # noqa: E402

MAGIC = b"TARKH001"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("out")
    p.add_argument("--revision", default="main")
    p.add_argument("--max-mib", type=int, default=256)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tree = hf.get_json("/api/models/%s/tree/%s?recursive=true" % (a.repo, a.revision))
    files = [f for f in tree if f.get("path", "").endswith(".tarkh")]
    # companion files a model cannot run without (per-layer-embedding tables) and optional drafter packs
    side = [{"path": f["path"], "size": f.get("size") or (f.get("lfs") or {}).get("size"),
             "sha256": (f.get("lfs") or {}).get("oid")} for f in files if "_ple" in f["path"].lower()]
    packs = [{"path": f["path"], "size": f.get("size") or (f.get("lfs") or {}).get("size"),
              "sha256": (f.get("lfs") or {}).get("oid")} for f in tree if f.get("path", "").endswith(".pack")]
    for f in files:
        path = f["path"]
        out = os.path.join(a.out, (a.repo.replace("/", "-") + "-" + path.replace("/", "-")).lower() + ".hdr.gz")
        if os.path.exists(out):
            print("%s: recorded already" % path)
            continue
        lfs = f.get("lfs") or {}
        size, sha = f.get("size") or lfs.get("size"), lfs.get("oid")
        rf = hf.RangeFetch(hf.resolve_url(a.repo, path, a.revision))
        head = rf(0, 16)
        if head[:8] != MAGIC:
            print("%s: magic %r, skipped" % (path, head[:8]))
            continue
        n = struct.unpack("<Q", head[8:16])[0]
        if n > a.max_mib << 20:
            print("%s: manifest %d bytes > cap, skipped" % (path, n))
            continue
        blob = rf(16, n)
        man = json.loads(blob.decode("utf-8"))
        config, data_start = None, None
        cf = (man.get("files") or {}).get("config.json")
        if cf:
            # payloads start 64-byte aligned after the manifest (TARKH-FORMAT.md); try the next alignments too
            for al in (64, 4096, 1):
                start = (16 + n + al - 1) // al * al
                try:
                    config = json.loads(rf(start + cf["offset"], cf["nbytes"]).decode("utf-8"))
                    data_start = start
                    break
                except (ValueError, UnicodeDecodeError):
                    continue
        meta = {"repo": a.repo, "revision": a.revision, "name": path[:-6], "format": "tarkh",
                "data_start": data_start, "config": config,
                "sidecars": side if config and "_ple" not in path.lower() and
                (config.get("text_config", config).get("ple_layer_ids")) else [],
                "drafters": packs if "_ple" not in path.lower() else [],
                "shards": [{"path": path, "size": size, "sha256": sha, "header_len": 16 + n}]}
        print("  config.json:", "found at data start %s" % data_start if config else "not found")
        with gzip.open(out, "wb") as g:
            g.write(json.dumps(meta).encode() + b"\n")
            g.write(head + blob)
        print("%s: size %s, manifest %.2f MiB -> %s" % (path, size, n / 2**20, os.path.basename(out)))


if __name__ == "__main__":
    main()
