#!/usr/bin/env python3
"""Detailed byte map of a recorded model: per class x ggml type, per-layer expert sizes, special tensors,
architecture keys. Usage: inspect-model.py file.hdr.gz"""
import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf, model, gguf  # noqa: E402

GIB, MIB = 1 << 30, 1 << 20


def main():
    meta, hdrs = hf.load_recorded(sys.argv[1])
    s = model.ModelShape(hdrs, meta["name"])
    h0 = hdrs[0]
    print("==", meta["repo"], meta["name"], "shards", len(hdrs))
    for k in sorted(h0.kv):
        if k.startswith(h0.arch + ".") or k.startswith("general.") and k in ("general.file_type", "general.size_label", "general.alignment", "general.quantized_by"):
            print("  %s = %r" % (k, h0.kv[k]))
    # classify again, keeping per-tensor class
    cls_type = collections.defaultdict(int)
    per_kind = collections.defaultdict(lambda: collections.Counter())
    special = []
    for t in s.tensors:
        n = t.nbytes or 0
        name = t.name
        layer = model._layer(name)
        if any(x in name for x in model.MTP_NAMES) or (s.nextn_layers and layer is not None and layer >= s.n_layers - s.nextn_layers):
            c = "mtp"
        elif model.EXPERT_RE.search(name):
            c = "expert"
        elif any(x in name for x in model.LAZY_NAMES):
            c = "tables"
        elif name == "token_embd.weight":
            c = "rows"
        else:
            c = "dense"
        cls_type[(c, t.type_name)] += n
        kind = name.split(".", 2)[-1] if layer is not None else name
        per_kind[c][(kind, t.type_name)] += n
        if c in ("tables", "mtp", "rows") or layer is None:
            special.append((name, t.dims, t.type_name, n))
    print("-- bytes by class x type (GiB)")
    for (c, ty), n in sorted(cls_type.items(), key=lambda kv: (kv[0][0], -kv[1])):
        print("  %-7s %-8s %8.3f" % (c, ty, n / GIB))
    for c in ("dense", "expert"):
        print("-- top %s tensor kinds (GiB)" % c)
        for (k, ty), n in per_kind[c].most_common(14):
            print("  %-40s %-8s %7.3f" % (k, ty, n / GIB))
    print("-- non-layer / special tensors")
    for name, dims, ty, n in special[:40]:
        print("  %-44s %-26s %-8s %9.1f MiB" % (name, dims, ty, n / MIB))
    el = s.expert_layer_bytes
    sizes = sorted(el.values())
    print("-- expert layers %d, entry MiB min %.2f max %.2f; layers %s" % (len(el), sizes[0] / s.n_expert / MIB, sizes[-1] / s.n_expert / MIB, sorted(k for k in el)[:3]))
    print("-- summary", s.summary())


if __name__ == "__main__":
    main()
