"""Qwen4-35B-A3B study (tools/whatif.py): the facts the optimisation advice rests on."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from iceland_recipe import hf, model, plan  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")
import whatif  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "data", "qwen4")
GIB = 1 << 30
ORDER = ["ud-q5_k_xl", "ud-q4_k_s", "ud-iq4_xs", "ud-q3_k_xl", "ud-iq3_xxs", "ud-q2_k_xl", "ud-iq2_m"]


def shape(tag):
    p = os.path.join(D, tag + ".hdr.gz")
    if not os.path.exists(p):
        raise unittest.SkipTest("qwen4 fixtures not recorded")
    meta, hs = hf.load_recorded(p)
    return hs, model.ModelShape(hs, tag)


class TestQwen4(unittest.TestCase):
    def test_table_constant_across_quants(self):
        for tag in ORDER:
            with self.subTest(tag=tag):
                _, s = shape(tag)
                # IQ4_NL n-gram table (10.73 GiB) in every quant up to Q4; UD-Q5_K_XL keeps it larger (14.3 GiB)
                want = 14.31 if tag == "ud-q5_k_xl" else 10.73
                self.assertAlmostEqual(s.bytes["tables"] / GIB, want, delta=0.01)
                self.assertEqual((s.n_expert, s.n_expert_used, s.nextn_layers), (256, 8, 1))

    def test_smaller_experts_faster(self):
        prev = 0
        for tag in ORDER:
            _, s = shape(tag)
            tps = plan.plan(s, "iceland")["chosen"]["decode_tps"]
            self.assertGreater(tps, prev, tag)
            prev = tps

    def test_requant_bytes(self):
        hs, s = shape("ud-q5_k_xl")
        q = model.ModelShape(whatif.requant(hs, [(whatif.is_expert, "IQ4_XS")]), "x")
        # routed experts of the 40 main layers (the nextn layer's experts are classed mtp)
        n_el = sum(t.nelements for t in s.tensors if model.EXPERT_RE.search(t.name) and not t.name.startswith("blk.40."))
        self.assertAlmostEqual(q.bytes["expert"], n_el * 136 / 256, delta=1)
        self.assertEqual(q.bytes["tables"], s.bytes["tables"])  # untouched
        d = model.ModelShape(whatif.requant(hs, [(whatif.is_dense_q8, "Q6_K")]), "d")
        self.assertLess(d.bytes["dense"], s.bytes["dense"])
        self.assertEqual(d.bytes["expert"], s.bytes["expert"])


if __name__ == "__main__":
    unittest.main()
