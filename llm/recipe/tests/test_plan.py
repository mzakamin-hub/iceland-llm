import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from iceland_recipe import device, plan  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")
from test_recorded import load  # noqa: E402

GIB = 1 << 30


class TestHitCurve(unittest.TestCase):
    def test_shape(self):
        E, d = 100.0, 6.0
        prev = -1
        for c in range(0, 101, 5):
            h = plan.hit_rate(c, E, d)
            self.assertGreaterEqual(h, prev)
            prev = h
        self.assertEqual(plan.hit_rate(0, E, d), 0.0)
        self.assertEqual(plan.hit_rate(E, E, d), 1.0)
        self.assertEqual(plan.hit_rate(5, 0, d), 1.0)

    def test_lru_cliff(self):
        self.assertEqual(plan.hit_rate(5.9, 100, 6.0, "lru"), 0.0)
        self.assertGreater(plan.hit_rate(6.1, 100, 6.0, "lru"), 0.2)
        self.assertGreater(plan.hit_rate(5.9, 100, 6.0, "decay"), 0.2)

    def test_overlap(self):
        self.assertEqual(plan.decode_time(1.0, 0.5, 1.0), 1.0)
        self.assertEqual(plan.decode_time(1.0, 0.5, 0.0), 1.5)


class TestPlan(unittest.TestCase):
    def test_calibration_bmoe_phone(self):
        """Reproduce BMoE's measured phone run: Qwen3-30B-A3B, cache 4000 MiB, 76 % hit, 3.98 tok/s."""
        _, _, s = load("qwen3-30b-a3b-q4km")
        r = plan.plan(s, device.get("bmoe-phone"))
        m = next(x for x in r["modes"] if x["mode"] == "odirect-lru")
        self.assertAlmostEqual(m["cache_gib"], 4.0, delta=0.01)
        self.assertAlmostEqual(m["hit"], 0.76, delta=0.04)
        self.assertAlmostEqual(m["decode_tps"], 3.98, delta=3.98 * 0.15)
        self.assertAlmostEqual(1 / m["t_cpu_s"], 6.2, delta=6.2 * 0.15)

    def test_verdicts_on_iceland(self):
        want = {"qwen3-8b-q4km": "fits", "gemma-3n-e4b-q4km": "fits", "qwen3-30b-a3b-ud-q4kxl": "streams",
                "gpt-oss-120b-mxfp4": "streams", "qwen3.6-35b-a3b-mtp-q4km": "streams",
                "qwen4-35b-a3b-ud-q4kxl": "streams", "glm-4.5-air-q4km": "no-fit"}
        for tag, v in want.items():
            with self.subTest(tag=tag):
                _, _, s = load(tag)
                r = plan.plan(s, "iceland")
                self.assertEqual(r["verdict"], v)
                if v == "no-fit":
                    self.assertIsNone(r["chosen"])
                    continue
                c = r["chosen"]
                self.assertTrue(c["runnable"] and c["lossless"])
                self.assertNotEqual(c["mode"], "mmap")
                self.assertGreater(c["decode_tps"], 0)
                self.assertLessEqual(c["cache_gib"], 5.5 + 1e-9 if v == "streams" else 1e9)
                if v == "fits":
                    self.assertEqual(c["mode"], "resident")
                for m in r["modes"]:
                    self.assertIn(m["mode"], plan.MODES)
                    if not m["lossless"]:
                        self.assertNotEqual(m["mode"], c["mode"])

    def test_streaming_ranges(self):
        """Sanity bands for iceland (UFS 2.3 GB/s): 30B-A3B class 3-8 tok/s, 120B class 0.5-2."""
        _, _, s = load("qwen3-30b-a3b-ud-q4kxl")
        self.assertTrue(3 <= plan.plan(s, "iceland")["chosen"]["decode_tps"] <= 8)
        _, _, s = load("gpt-oss-120b-mxfp4")
        self.assertTrue(0.5 <= plan.plan(s, "iceland")["chosen"]["decode_tps"] <= 2)

    def test_more_cache_never_slower(self):
        _, _, s = load("qwen3-30b-a3b-ud-q4kxl")
        dev = device.get("iceland")
        prev = 0
        for cap in (2.0, 3.0, 4.0, 5.5):
            dev["cache_cap_gib"] = cap
            t = next(m for m in plan.plan(s, dev)["modes"] if m["mode"] == "odirect-lru")["decode_tps"]
            self.assertGreaterEqual(t, prev)
            prev = t

    def test_disk_and_budget(self):
        _, _, s = load("qwen3-30b-a3b-ud-q4kxl")
        dev = device.get("iceland")
        dev["disk_free_gib"] = 10
        self.assertEqual(plan.plan(s, dev)["verdict"], "no-fit")
        dev = device.get("iceland")
        dev["ram_usable_gib"] = 5.0
        self.assertEqual(plan.plan(s, dev)["verdict"], "no-fit")
        r = plan.plan(s, "iceland")
        self.assertAlmostEqual(r["budget_gib"], 11.4 - 2.5 - 0.6, places=2)

    def test_tables_note_and_spec(self):
        _, _, s = load("qwen4-35b-a3b-ud-q4kxl")
        r = plan.plan(s, "iceland")
        self.assertTrue(any("random 4 KiB" in n for n in r["notes"]))
        self.assertEqual(r["speculation"]["kind"], "ngram")  # MTP loses while streaming (BMoE)
        _, _, d = load("qwen3-8b-q4km")
        self.assertEqual(plan.plan(d, "iceland", speculation="none")["speculation"], None)
        self.assertIn("decode_eff_bw_gbs", r["assumed"])

    def test_gated_modes(self):
        _, _, s = load("qwen3-30b-a3b-ud-q4kxl")
        r = plan.plan(s, "iceland")
        for name in ("dsp-fused", "gpu-cache", "pread-slab", "split-2+2"):
            m = next(x for x in r["modes"] if x["mode"] == name)
            self.assertFalse(m["runnable"])
        dev = device.get("iceland")
        dev["accelerators"] = ["npu"]
        m = next(x for x in plan.plan(s, dev)["modes"] if x["mode"] == "dsp-fused")
        self.assertIsNotNone(m["decode_tps"])


if __name__ == "__main__":
    unittest.main()
