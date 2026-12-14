#!/usr/bin/env python3
"""Record AtomicChat Qwen4 'AD' quants + HauhauCS Qwen3.5-4B headers, compare to Unsloth, check vocab match."""
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import gguf, hf, model, plan  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "extra")
GIB, MIB = 1 << 30, 1 << 20
WANT = [("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "Qwen4-35B-A3B-Uncensored-AD-IQ3_S", "atomic-ad-iq3_s"),
        ("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS", "atomic-ad-iq4_xs"),
        ("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS", "atomic-ad-iq2_xs"),
        ("HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive", "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M", "hauhau-qwen35-4b-q4km")]


def vocab(path):
    """(pre, n_tokens, sha of the token strings, eos) from the first shard's raw header."""
    meta, hs = hf.load_recorded(path)
    h = gguf.parse_bytes(hs[0].raw, keep_arrays=10 ** 7)
    toks = h.kv.get("tokenizer.ggml.tokens") or []
    sha = hashlib.sha256("\0".join(toks).encode()).hexdigest()[:16] if isinstance(toks, list) else "?"
    return h.kv.get("tokenizer.ggml.pre"), len(toks), sha, h.kv.get("tokenizer.ggml.eos_token_id")


def main():
    os.makedirs(D, exist_ok=True)
    for repo, name, tag in WANT:
        dest = os.path.join(D, tag + ".hdr.gz")
        if not os.path.exists(dest):
            info = hf.model_info(repo)
            e = next(x for x in hf.gguf_files(repo, info["sha"]) if x["name"] == name)
            hf.record(repo, e, info["sha"], dest)
        meta, hs = hf.load_recorded(dest)
        s = model.ModelShape(hs, tag)
        r = plan.plan(s, "iceland")
        c = r["chosen"] or {}
        ex = {}
        for t in s.tensors:
            if model.EXPERT_RE.search(t.name):
                ex[t.type_name] = ex.get(t.type_name, 0) + t.nbytes
        dn = {}
        for t in s.tensors:
            if not model.EXPERT_RE.search(t.name) and "per_layer" not in t.name:
                dn[t.type_name] = dn.get(t.type_name, 0) + t.nbytes
        tb = [t for t in s.tensors if "per_layer_token_embd" in t.name]
        print("== %s (%s) %.2f GiB arch=%s layers=%d experts=%s/%s" % (tag, name, s.file_bytes / GIB, s.arch, s.n_layers,
              s.n_expert_used, s.n_expert))
        print("   dense %.2f GiB [%s]" % (s.bytes["dense"] / GIB, ", ".join("%s %.2f" % (k, v / GIB) for k, v in sorted(dn.items(), key=lambda kv: -kv[1])[:4])))
        print("   experts %.2f GiB [%s]" % (s.bytes["expert"] / GIB, ", ".join("%s %.2f" % (k, v / GIB) for k, v in sorted(ex.items(), key=lambda kv: -kv[1])[:4])))
        if tb:
            print("   n-gram table %s %.2f GiB" % (tb[0].type_name, tb[0].nbytes / GIB))
        print("   verdict %s, chosen %s, hit %.1f %%, %.2f tok/s, mtp %s" % (r["verdict"], c.get("mode"), 100 * (c.get("hit") or 0),
              c.get("decode_tps") or 0, s.has_mtp))
        print("   vocab pre=%s n=%d sha=%s eos=%s" % vocab(dest))
    print("== reference Unsloth UD-Q4_K_XL vocab pre=%s n=%d sha=%s eos=%s" % vocab(
        os.path.join(D, "..", "qwen4-35b-a3b-ud-q4kxl.hdr.gz")))


if __name__ == "__main__":
    main()
