"""TARKH001 (.tarkh) support: manifest parsing, facts, compat with the tarkh engine, the cpu-own-stream estimate.
The constructed manifest runs everywhere; the recorded headers (kept local) re-derive the calibration constant."""
import glob
import json
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import compat, plan2, profile, registry  # noqa: E402
from iceland_recipe.model import GIB  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
TARKH = os.path.join(D, "extra", "tarkh")
CONFIG = {"text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 4, "num_experts": 4,
                          "num_experts_per_tok": 1, "num_key_value_heads": 2, "head_dim": 8,
                          "layer_types": ["linear_attention"] * 3 + ["full_attention"], "mtp_num_hidden_layers": 1,
                          "max_position_embeddings": 4096}}


def manifest():
    t = {"model.language_model.embed_tokens.weight": {"kind": "int8row", "shape": [1000, 64],
                                                      "u8": {"offset": 0, "nbytes": 64000},
                                                      "scale": {"offset": 64000, "nbytes": 4000}},
         "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": {
             "kind": "tvq", "code": "tvq2p5", "shape": [64, 64], "packed": {"offset": 0, "nbytes": 1280},
             "codebook": {"offset": 0, "nbytes": 0}, "s_row": {"offset": 0, "nbytes": 0}},
         "L0.in.x.perm": {"kind": "perm", "dtype": "U16", "shape": [64], "data": {"offset": 0, "nbytes": 128}}}
    for e in range(4):
        t["model.language_model.layers.0.mlp.experts.%d.down_proj.weight" % e] = {
            "kind": "tvq", "code": "tvq2", "shape": [64, 128], "packed": {"offset": 0, "nbytes": 2048},
            "codebook": {"offset": 0, "nbytes": 0}, "s_row": {"offset": 0, "nbytes": 0}}
    return {"format": "tarkh", "version": 1, "model_type": "qwen4_moe",
            "names": {"experts": "mlp.experts"}, "tensors": t, "files": {}}


class TestTarkh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = registry.load()
        cls.f5 = profile.fake("f5")

    def test_parse_header(self):
        js = json.dumps(manifest()).encode()
        raw = b"TARKH001" + struct.pack("<Q", len(js)) + js
        self.assertEqual(compat.parse_tarkh(raw)["model_type"], "qwen4_moe")
        with self.assertRaises(ValueError):
            compat.parse_tarkh(b"GGUF" + raw[4:])
        with self.assertRaises(ValueError):
            compat.parse_tarkh(raw[:-5])

    def test_facts(self):
        f = compat.from_tarkh(manifest(), CONFIG, "Qwen4-35B-A3B-Tarkh-v2-M", 10 << 20, sidecar_bytes=5 << 20)
        self.assertEqual(f.format, "tarkh")
        self.assertEqual(f.quant, "TARKH-M")
        self.assertEqual(f.expert_bytes, 4 * 2048)
        self.assertEqual(f.dense_bytes, 68000 + 1280)       # embeddings (int8row) + attention; 1-D perm skipped
        self.assertEqual(f.token_demand_bytes, 2048)         # 1 of 4 experts
        self.assertEqual(f.kv_bytes_per_token, 2 * 1 * 2 * 8 * 2)   # one full-attention layer, f16
        self.assertAlmostEqual(f.type_bpw["TVQ2"], 2.0)
        self.assertAlmostEqual(f.bpw("expert"), 2.0)
        self.assertTrue(f.has_mtp)
        self.assertEqual(compat.quality(f), ("lossy", "prior"))

    def test_engine_registered_and_checked(self):
        e = self.E["tarkh-cpu"]
        self.assertEqual(e.state, "source")
        self.assertIn("AGPL", e.licence)
        f = compat.from_tarkh(manifest(), CONFIG, "Qwen4-35B-A3B-Tarkh-v2", 10 << 20)
        r = compat.check(f, e, self.f5, "chat")
        self.assertEqual(r["status"], "missing")
        self.assertIn("build it from source", r["why"])
        # a GGUF-only engine refuses the format, and the tarkh engine refuses GGUF
        self.assertEqual(compat.check(f, self.E["bmoe-cpu"], self.f5, "chat")["status"], "no")

    def test_estimate_path(self):
        f = compat.from_tarkh(manifest(), CONFIG, "Qwen4-35B-A3B-Tarkh-v2", 10 << 20)
        est = plan2.estimate(f, self.E["tarkh-cpu"], self.f5, ctx=4096)
        self.assertEqual(est["path"], "cpu-own-stream")
        self.assertEqual(est["source"], "published")
        lo, hi = est["tok_s"]
        self.assertGreater(hi, lo)


@unittest.skipUnless(glob.glob(os.path.join(TARKH, "*.tarkh.hdr.gz")), "recorded .tarkh headers not present")
class TestTarkhRecorded(unittest.TestCase):
    def test_calibration_constant_matches_header(self):
        p = glob.glob(os.path.join(TARKH, "*qwen4-35b-a3b-tarkh-v2.tarkh.hdr.gz"))[0]
        f, meta = compat.facts_from_recorded(p)
        pt = next(x for x in registry.load()["tarkh-cpu"].published if not x.get("spec"))
        self.assertAlmostEqual((f.dense_bytes + f.token_demand_bytes) / GIB, pt["active_gib"], places=3)
        self.assertAlmostEqual(f.expert_bytes / GIB, pt["cache_gib"], places=2)
        self.assertGreater(f.sidecar_bytes, 5 * GIB)          # the PLE table counts on disk

    def test_ple_table_is_not_a_model(self):
        p = glob.glob(os.path.join(TARKH, "*ple.tarkh.hdr.gz"))[0]
        with self.assertRaises(ValueError):
            compat.facts_from_recorded(p)


if __name__ == "__main__":
    unittest.main()
