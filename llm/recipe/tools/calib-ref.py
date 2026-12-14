#!/usr/bin/env python3
"""Derive plan2.REF (Qwen4-35B-A3B byte classes at IQ4_NL and Q3_K) from the recorded IQ4_XS header.
Experts scale by bits per weight (IQ4_NL 4.5, Q3_K 3.4375 vs IQ4_XS 4.25); the dense part stays as recorded."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf, model  # noqa: E402

GIB = 1 << 30
REC = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "extra",
                   "mradermacher-qwen4-35b-a3b-tablefree_iq4_xs.hdr.gz")


def derive(path=REC):
    meta, hdrs = hf.load_recorded(path)
    s = model.ModelShape(hdrs, meta["name"])
    exp_bpw = {}
    for t in s.tensors:
        if model.EXPERT_RE.search(t.name):
            exp_bpw[t.type_name] = exp_bpw.get(t.type_name, 0) + (t.nbytes or 0)
    out = {"source": os.path.basename(path), "expert_types": {k: round(v / GIB, 3) for k, v in exp_bpw.items()}}
    dense = s.bytes["dense"]
    for q, bpw in (("IQ4_NL", 4.5), ("Q3_K", 3.4375)):
        f = bpw / 4.25
        e = s.bytes["expert"] * f
        d = s.token_demand_bytes * f
        out[q] = {"expert_gib": round(e / GIB, 4), "demand_gib": round(d / GIB, 4), "active_gib": round((dense + d) / GIB, 4)}
    return out


if __name__ == "__main__":
    print(json.dumps(derive(), indent=1))
