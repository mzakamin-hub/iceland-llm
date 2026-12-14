#!/usr/bin/env python3
"""Record the headers of the Qwen4-35B-A3B quants (header bytes only) into tests/data/qwen4/."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf  # noqa: E402

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QUANTS = ["UD-Q4_K_S", "UD-IQ4_XS", "UD-Q3_K_XL", "UD-IQ3_S", "UD-IQ3_XXS", "UD-Q2_K_XL", "UD-IQ2_M", "UD-Q5_K_XL"]


def main():
    out = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "tests", "data", "qwen4")
    os.makedirs(out, exist_ok=True)
    info = hf.model_info(REPO)
    files = {e["name"].split("/")[-1].replace("Qwen4-35B-A3B-", ""): e for e in hf.gguf_files(REPO, info["sha"])}
    for q in QUANTS:
        dest = os.path.join(out, q.lower() + ".hdr.gz")
        if os.path.exists(dest):
            print("have", q)
            continue
        e = files.get(q)
        if not e:
            print("missing", q)
            continue
        try:
            m = hf.record(REPO, e, info["sha"], dest)
            print("recorded", q, "%.2f GiB" % (e["size"] / 2 ** 30), [s["header_len"] for s in m["shards"]])
        except Exception as ex:
            print("FAIL", q, ex)


if __name__ == "__main__":
    main()
