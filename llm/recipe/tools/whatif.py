#!/usr/bin/env python3
"""What-if planner sweeps: re-plan a recorded model under re-quantisation, top-k and constant changes.
Usage: whatif.py qwen4  (the Qwen4-35B-A3B study; prints a markdown table)"""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import device, gguf, hf, model, plan  # noqa: E402

GIB, MIB = 1 << 30, 1 << 20
DATA = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data")


def requant(headers, rules):
    """rules: list of (predicate(tensor, cls), type_name). First matching rule wins. Returns new headers."""
    hs = copy.deepcopy(headers)
    for h in hs:
        for t in h.tensors:
            for pred, tname in rules:
                if pred(t):
                    tid = gguf.TYPE_BY_NAME[tname]
                    try:
                        t.nbytes = gguf.type_nbytes(tid, t.dims)
                    except gguf.GGUFError:
                        break  # shape not a whole number of blocks: keep the tensor as it is
                    t.type_id = tid
                    break
        h.file_size = None
    return hs


def is_expert(t):
    return bool(model.EXPERT_RE.search(t.name))


def is_dense_q8(t):
    return (not is_expert(t) and t.type_name == "Q8_0" and "nextn" not in t.name
            and "per_layer_token_embd" not in t.name)


def kind(t, k):
    return is_expert(t) and k in t.name


def shape_of(headers, name, topk=None):
    s = model.ModelShape(headers, name)
    if topk:
        s.n_expert_used = topk
    return s


def row(label, s, dev, note=""):
    r = plan.plan(s, dev)
    c = r["chosen"] or {}
    return ("| %s | %.1f | %.2f | %.2f | %.0f | %.2f | %.1f | %.3f | %.3f | **%.2f** | %s |" % (
        label, s.file_bytes / GIB, s.bytes["dense"] / GIB, s.bytes["expert"] / GIB, s.token_demand_bytes / MIB,
        c.get("cache_gib", 0), 100 * c.get("hit", 0), c.get("t_cpu_s", 0), c.get("t_io_s", 0),
        c.get("decode_tps", 0) or 0, note), r)


HEAD = ("| Variant | File GiB | Dense GiB | Experts GiB | Demand MiB/tok | Cache GiB | Hit % | t_cpu s | t_io s | tok/s | Note |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|")


def qwen4():
    dev = device.get("iceland")
    base_meta, base = hf.load_recorded(os.path.join(DATA, "qwen4-35b-a3b-ud-q4kxl.hdr.gz"))
    pub = [("UD-Q5_K_XL", "ud-q5_k_xl"), ("UD-Q4_K_XL", None), ("UD-Q4_K_S", "ud-q4_k_s"), ("UD-IQ4_XS", "ud-iq4_xs"),
           ("UD-Q3_K_XL", "ud-q3_k_xl"), ("UD-IQ3_S", "ud-iq3_s"), ("UD-IQ3_XXS", "ud-iq3_xxs"),
           ("UD-Q2_K_XL", "ud-q2_k_xl"), ("UD-IQ2_M", "ud-iq2_m")]
    print("### A. Published Unsloth quants (iceland profile, decode_bw 35 GB/s assumed)\n")
    print(HEAD)
    shapes = {}
    for label, tag in pub:
        hs = base if tag is None else hf.load_recorded(os.path.join(DATA, "qwen4", tag + ".hdr.gz"))[1]
        s = shape_of(hs, label)
        shapes[label] = hs
        types = ",".join("%s %.1f" % (k, v / GIB) for k, v in sorted(_cls_types(s, "expert").items(), key=lambda kv: -kv[1])[:3])
        line, _ = row(label, s, dev, "experts: " + types + "; dense: " + _dense_types(s))
        print(line)

    print("\n### B. Re-quant targets for the M4 optimizer (from the BF16 / Q8 source; byte maths only)\n")
    print(HEAD)
    dense_q6 = (is_dense_q8, "Q6_K")
    variants = [
        ("UD-Q4_K_XL as published", [], None, "reference"),
        ("dense Q8_0 -> Q6_K", [dense_q6], None, "experts unchanged"),
        ("dense Q6_K + experts IQ4_XS", [dense_q6, (is_expert, "IQ4_XS")], None, "~4.25 bpw experts"),
        ("dense Q6_K + gate/up IQ3_S, down Q4_K", [dense_q6, (lambda t: kind(t, "ffn_down_exps"), "Q4_K"),
                                                   (is_expert, "IQ3_S")], None, "imatrix rule set M4-a"),
        ("dense Q6_K + gate/up IQ3_XXS, down IQ4_XS", [dense_q6, (lambda t: kind(t, "ffn_down_exps"), "IQ4_XS"),
                                                       (is_expert, "IQ3_XXS")], None, "imatrix rule set M4-b"),
        ("dense Q6_K + experts Q2_K", [dense_q6, (is_expert, "Q2_K")], None, "2.6 bpw: quality risk"),
    ]
    for label, rules, k, note in variants:
        s = shape_of(requant(base, rules) if rules else base, label, k)
        print(row(label, s, dev, note)[0])

    print("\n### C. Lossy runtime knobs on M4-a (reported separately, never a PASS)\n")
    print(HEAD)
    m4a = requant(base, variants[3][1])
    for k in (8, 7, 6):
        s = shape_of(m4a, "M4-a top-k %d" % k, k)
        print(row("M4-a, --n-expert-used %d" % k, s, dev, "lossless" if k == 8 else "lossy (turbo top-k)")[0])

    print("\n### D. Sensitivity to the two unmeasured constants (UD-Q4_K_XL and M4-a)\n")
    print("| decode_bw GB/s | MoE overhead | UD-Q4_K_XL tok/s | M4-a tok/s |\n|---|---|---|---|")
    keep = plan.COPY_BW_GBS
    for bw in (25.0, 35.0, 50.0):
        for cp, cpl in ((keep, "fitted (phone)"), (1e6, "none (dense-like)")):
            plan.COPY_BW_GBS = cp
            d = dict(dev, decode_eff_bw_gbs=bw)
            a = plan.plan(shape_of(base, "a"), d)["chosen"]["decode_tps"]
            b = plan.plan(shape_of(m4a, "b"), d)["chosen"]["decode_tps"]
            print("| %.0f | %s | %.2f | %.2f |" % (bw, cpl, a, b))
    plan.COPY_BW_GBS = keep

    # the n-gram table: per-token reads
    s = shape_of(base, "x")
    tbl = next(t for t in s.tensors if "per_layer_token_embd" in t.name)
    heads = s_h(base, "ple.heads_per_ngram") or 8
    row_b = tbl.nbytes / tbl.dims[1]
    print("\n### E. n-gram (PLE) table\n")
    print("- table %s %s, %.2f GiB; row %d B; ngram_size %s, %s heads per n-gram, used by layer(s) %s" % (
        tbl.dims, tbl.type_name, tbl.nbytes / GIB, row_b, s_h(base, "ple.ngram_size"), heads, s_h(base, "ple.layers")))
    print("- per token: 16 hashed rows -> 16 random 4 KiB page reads = 64 KiB (BMoE: mmap + MADV_RANDOM)")
    for tps in (5, 10, 20):
        print("  - at %d tok/s: %d IOPS, %.1f MB/s random 4 KiB" % (tps, 16 * tps, 16 * tps * 4096 / 1e6))


def s_h(headers, key):
    return headers[0].akey(key)


def _cls_types(s, cls):
    out = {}
    for t in s.tensors:
        if cls == "expert" and model.EXPERT_RE.search(t.name):
            out[t.type_name] = out.get(t.type_name, 0) + (t.nbytes or 0)
    return out


def _dense_types(s):
    out = {}
    for t in s.tensors:
        if not model.EXPERT_RE.search(t.name) and "per_layer_token_embd" not in t.name and "nextn" not in t.name \
                and t.name != "token_embd.weight" and not t.name.startswith("blk.40."):
            out[t.type_name] = out.get(t.type_name, 0) + (t.nbytes or 0)
    return ",".join("%s %.2f" % (k, v / GIB) for k, v in sorted(out.items(), key=lambda kv: -kv[1])[:2])


if __name__ == "__main__":
    {"qwen4": qwen4}[sys.argv[1] if len(sys.argv) > 1 else "qwen4"]()
