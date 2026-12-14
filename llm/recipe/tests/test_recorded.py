"""Facts about real models, from header bytes recorded off Hugging Face (tools/record-fixtures.py)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from iceland_recipe import hf, model  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")

DATA = os.path.join(os.path.dirname(__file__), "data")
GIB = 1 << 30


def load(tag):
    path = os.path.join(DATA, tag + ".hdr.gz")
    if not os.path.exists(path):
        raise unittest.SkipTest("fixture %s not recorded" % tag)
    meta, hdrs = hf.load_recorded(path)  # set_file_size cross-checks every tensor size
    return meta, hdrs, model.ModelShape(hdrs, meta["name"])


class TestRecorded(unittest.TestCase):
    def test_all_fixtures_consistent(self):
        tags = sorted(f[:-7] for f in os.listdir(DATA) if f.endswith(".hdr.gz"))
        self.assertGreaterEqual(len(tags), 8)
        for tag in tags:
            with self.subTest(tag=tag):
                meta, hdrs, s = load(tag)
                self.assertEqual(s.unknown_types, [])
                self.assertTrue(all(len(x["sha256"] or "") == 64 for x in meta["shards"]))
                self.assertEqual(len(meta["revision"]), 40)
                # every byte of the files is header, padding or a classified tensor
                tensor_bytes = sum(s.bytes.values())
                hdr = sum(h.data_start for h in hdrs)
                self.assertLessEqual(tensor_bytes + hdr, s.file_bytes)
                self.assertGreater((tensor_bytes + hdr) / s.file_bytes, 0.995)

    def test_qwen3_30b(self):
        _, _, s = load("qwen3-30b-a3b-ud-q4kxl")
        self.assertEqual((s.arch, s.n_layers, s.n_expert, s.n_expert_used), ("qwen3moe", 48, 128, 8))
        self.assertTrue(s.is_moe)
        self.assertEqual(s.moe_layers, 48)
        self.assertAlmostEqual(s.bytes["expert"] / GIB, 15.5, delta=0.3)
        self.assertAlmostEqual(s.token_demand_bytes, s.bytes["expert"] * 8 / 128, delta=1)
        self.assertFalse(s.has_mtp)
        self.assertGreater(s.kv_bytes_per_token(), 0)

    def test_gpt_oss(self):
        _, _, s = load("gpt-oss-120b-mxfp4")
        self.assertEqual((s.arch, s.n_layers, s.n_expert, s.n_expert_used), ("gpt-oss", 36, 128, 4))
        self.assertIn("MXFP4", s.types)
        self.assertGreater(s.sliding_window, 0)

    def test_dense(self):
        _, _, s = load("qwen3-8b-q4km")
        self.assertFalse(s.is_moe)
        self.assertEqual(s.token_demand_bytes, 0)
        self.assertEqual(s.bytes["expert"], 0)

    def test_split_and_mtp(self):
        meta, hdrs, s = load("glm-4.5-air-q4km")
        self.assertEqual(len(hdrs), 2)
        self.assertEqual(s.split_count, 2)
        self.assertTrue(s.has_mtp)       # GLM's nextn layer
        self.assertGreater(s.nextn_layers, 0)
        _, _, q = load("qwen3.6-35b-a3b-mtp-q4km")
        self.assertTrue(q.has_mtp)
        self.assertEqual(q.n_expert, 256)
        self.assertGreater(q.full_attn_interval, 1)  # hybrid linear attention: fewer KV layers

    def test_ple_and_engram(self):
        _, _, g = load("gemma-3n-e4b-q4km")
        self.assertTrue(g.has_ple)
        self.assertGreater(g.bytes["rows"], 1 * GIB)  # token-indexed PLE rows
        _, _, q = load("qwen4-35b-a3b-ud-q4kxl")
        self.assertGreater(q.bytes["tables"], 10 * GIB)  # hashed n-gram / Engram table stays on flash
        self.assertTrue(q.is_moe)


if __name__ == "__main__":
    unittest.main()
