"""D4: planner v2 - v1 numbers unchanged for bmoe-cpu, published points reproduced within 15 %, ranges."""
import importlib.util
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import compat, device, hf, model, plan, plan2, profile, registry  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")
from iceland_recipe.model import GIB  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
ROOT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")


def shape(name):
    meta, hdrs = hf.load_recorded(os.path.join(D, name))
    return model.ModelShape(hdrs, meta["name"]), meta["name"]


class TestPlan2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = registry.load()
        cls.base = profile.build("iceland")        # v1 values only, nothing measured beyond v1
        cls.plain = profile.fake("plain")

    def test_v1_unchanged_for_bmoe_cpu(self):
        for n in ("qwen3-30b-a3b-ud-q4kxl.hdr.gz", "qwen4-35b-a3b-ud-q4kxl.hdr.gz", "gpt-oss-120b-mxfp4.hdr.gz",
                  "glm-4.5-air-q4km.hdr.gz"):
            s, name = shape(n)
            v1 = plan.plan(s, "iceland", ctx=8192, speculation="none")
            f = compat.from_shape(s, name)
            e = plan2.estimate(f, self.E["bmoe-cpu"], self.base, ctx=8192)
            if v1["chosen"] is None:
                self.assertIsNone(e["point"], n)
                continue
            self.assertEqual(e["point"], round(v1["chosen"]["decode_tps"], 2), n)
            self.assertEqual(e["mode"], v1["chosen"]["mode"])

    def test_v1_device_roundtrip(self):
        d = plan2.v1_device(self.base)
        v = device.get("iceland")
        for k in ("storage_seq_gbs", "decode_eff_bw_gbs", "prefill_gflops", "cache_cap_gib", "ram_usable_gib"):
            self.assertEqual(d[k], v[k], k)

    def test_reference_bytes_rederived(self):
        spec = importlib.util.spec_from_file_location("calib", os.path.join(ROOT, "tools", "calib-ref.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        got = m.derive()
        for q in ("IQ4_NL", "Q3_K"):
            for k, v in plan2.REF["qwen4-35b-a3b"][q].items():
                self.assertAlmostEqual(got[q][k], v, delta=v * 0.01, msg="%s %s" % (q, k))

    def _reproduce(self, eng_id):
        eng = self.E[eng_id]
        fit = plan2._npu_fit(eng, self.E)
        self.assertIsNotNone(fit, eng_id)
        for p in eng.published:
            ref = plan2.REF[p["model"]][p["quant"]]
            h = plan2._hit(p["cache_gib"] * GIB, ref["expert_gib"] * GIB)
            miss_gb = (1 - h) * ref["demand_gib"] * GIB / 1e9
            tps = 1 / (ref["active_gib"] * fit["K"] + miss_gb / fit["R"])
            self.assertLess(abs(tps - p["tok_s"]) / p["tok_s"], 0.15, "%s %s" % (eng_id, p))
        return fit

    def test_published_points_distilled(self):
        fit = self._reproduce("llama-distilled-qwen4-htp")
        self.assertGreater(fit["R"], 1.0)
        self.assertLess(fit["R"], 10.0)

    def test_published_points_hexpiston(self):
        self._reproduce("hexpiston")

    def test_npu_range_scales_with_our_storage(self):
        s, name = shape("extra/mradermacher-qwen4-35b-a3b-tablefree_iq4_xs.hdr.gz")
        f = compat.from_shape(s, name)
        e = plan2.estimate(f, self.E["llama-distilled-qwen4-htp"], self.plain, ctx=32768, cache_gib=3.0)
        lo, hi = e["tok_s"]
        self.assertEqual(e["source"], "published")
        self.assertLess(lo, hi)
        self.assertGreater(hi, 5)
        self.assertLess(hi, 15)

    def test_tensorfold_published_band(self):
        f = compat.Facts("nvfp4-safetensors", "qwen4_moe", "Qwen4-35B-A3B-NVFP4", 47e9, {("expert", "NVFP4"): 44e9,
                         ("dense", "BF16"): 3e9}, True, 3e9, 44e9, 1.4e9, 40000, quant="NVFP4")
        e = plan2.estimate(f, self.E["tensorfold-vk"], self.plain, ctx=8192)
        self.assertEqual(e["source"], "published")
        self.assertEqual(e["tok_s"][1], 11.3)
        self.assertAlmostEqual(e["tok_s"][0], 10.5 * 2.93 / 4.2, places=1)
        self.assertIn("sustained_tok_s", e)

    def test_measured_wins(self):
        s, name = shape("qwen3-30b-a3b-ud-q4kxl.hdr.gz")
        f = compat.from_shape(s, name)
        rows = [{"engine": "bmoe-cpu", "model": name, "tg_tok_s": 4.71, "date": "2026-12-20", "outcome": "ok"}]
        e = plan2.estimate(f, self.E["bmoe-cpu"], self.plain, measured=rows)
        self.assertEqual((e["source"], e["tok_s"]), ("measured", [4.71, 4.71]))

    def test_plan_all_sorts_runnable_first(self):
        s, name = shape("qwen4-35b-a3b-ud-q4kxl.hdr.gz")
        rows = plan2.plan_all(compat.from_shape(s, name), self.E, self.plain, "coding")
        st = [r["status"] for r in rows]
        self.assertEqual(st, sorted(st, key=["ok", "partial", "missing", "no"].index))
        self.assertTrue(all(r["estimate"] and r["estimate"]["tok_s"] for r in rows if r["status"] == "ok"))


if __name__ == "__main__":
    unittest.main()
