#!/usr/bin/env python3
"""Record GGUF headers (header bytes only, gzip) of the reference models into tests/data.
Usage: record-fixtures.py [outdir]. Network: HF API + range reads of the headers (a few MiB each)."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import hf  # noqa: E402

FIXTURES = [  # (tag, repo, regex on the GGUF name)
    ("qwen3-30b-a3b-ud-q4kxl", "unsloth/Qwen3-30B-A3B-GGUF", r"^Qwen3-30B-A3B-UD-Q4_K_XL$"),
    ("qwen3-30b-a3b-q4km", "unsloth/Qwen3-30B-A3B-GGUF", r"^Qwen3-30B-A3B-Q4_K_M$"),
    ("gpt-oss-120b-mxfp4", "ggml-org/gpt-oss-120b-GGUF", r"^gpt-oss-120b-MXFP4$"),
    ("qwen3-8b-q4km", "Qwen/Qwen3-8B-GGUF", r"^Qwen3-8B-Q4_K_M$"),
    ("glm-4.5-air-q4km", "unsloth/GLM-4.5-Air-GGUF", r"^Q4_K_M/GLM-4.5-Air-Q4_K_M$"),
    ("gemma-3n-e4b-q4km", "unsloth/gemma-3n-E4B-it-GGUF", r"gemma-3n-E4B-it-Q4_K_M$"),
    ("qwen4-35b-a3b-ud-q4kxl", "unsloth/Qwen4-35B-A3B-GGUF", r"UD-Q4_K_XL$"),
    ("qwen3.6-35b-a3b-mtp-q4km", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF", r"(UD-Q4_K_XL|Q4_K_M)$"),
]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "tests", "data")
    os.makedirs(out, exist_ok=True)
    for tag, repo, rx in FIXTURES:
        dest = os.path.join(out, tag + ".hdr.gz")
        if os.path.exists(dest):
            print("have", dest)
            continue
        try:
            info = hf.model_info(repo)
            files = [e for e in hf.gguf_files(repo, info["sha"]) if e["kind"] == "model"]
            match = [e for e in files if re.search(rx, e["name"])]
            if not match:
                print("NO MATCH", repo, rx, "names:", [e["name"] for e in files][:30])
                continue
            meta = hf.record(repo, match[0], info["sha"], dest)
            print("recorded", tag, match[0]["name"], "%.2f GiB" % (match[0]["size"] / 2 ** 30),
                  "headers", [s["header_len"] for s in meta["shards"]], "license", info["license"])
        except Exception as e:  # keep going; report
            print("FAIL", tag, type(e).__name__, e)


if __name__ == "__main__":
    main()
