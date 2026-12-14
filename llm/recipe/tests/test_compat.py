"""D3: compatibility check - snapshot of known answers on recorded headers + constructed safetensors."""
import copy
import json
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import compat, hf, model, profile, registry  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
CODE = os.path.join(D, "extra", "code")
QWEN4_IQ4XS = os.path.join(CODE, "synthetic0x-qwen4-35b-a3b-heretic-gguf-qwen4-35b-a3b-heretic-iq4-xs.hdr.gz")
QWEN4_IQ3XXS = os.path.join(CODE, "synthetic0x-qwen4-35b-a3b-heretic-gguf-qwen4-35b-a3b-heretic-iq3-xxs.hdr.gz")
GLM_IQ3XXS = os.path.join(CODE, "bartowski-zai-org-glm-4.7-flash-gguf-zai-org-glm-4.7-flash-iq3-xxs.hdr.gz")
DENSE_8B = os.path.join(D, "qwen3-8b-q4km.hdr.gz")


def facts(path):
    meta, hdrs = hf.load_recorded(path)
    return compat.from_shape(model.ModelShape(hdrs, meta["name"]), meta["name"])


def as_type(f, new_type):
    """Same model with every expert / dense weight retyped (the IQ4_NL file of the same model)."""
    g = copy.copy(f)
    g.type_bytes = {}
    for (c, t), b in f.type_bytes.items():
        k = (c, new_type if t not in ("F32", "F16", "BF16") else t)
        g.type_bytes[k] = g.type_bytes.get(k, 0) + b
    g.quant = new_type
    return g


def nvfp4_header(n_layers=2, n_expert=4):
    h = {"__metadata__": {"format": "pt"}}
    off = 0

    def add(name, dtype, shape, nbytes):
        nonlocal off
        h[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    for l in range(n_layers):
        add("model.layers.%d.self_attn.q_proj.weight" % l, "BF16", [64, 64], 64 * 64 * 2)
        for e in range(n_expert):
            p = "model.layers.%d.mlp.experts.%d.down_proj" % (l, e)
            add(p + ".weight", "U8", [64, 32], 64 * 32)
            add(p + ".weight_scale", "F8_E4M3", [64, 4], 256)
            add(p + ".weight_scale_2", "F32", [], 4)
    j = json.dumps(h).encode()
    return struct.pack("<Q", len(j)) + j


class TestCompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = registry.load()
        cls.plain, cls.f5, cls.nt = (profile.fake(k) for k in profile.FAKES)
        cls.q4 = facts(QWEN4_IQ4XS)
        cls.q4x = facts(QWEN4_IQ3XXS)
        cls.glm = facts(GLM_IQ3XXS)
        cls.d8 = facts(DENSE_8B)

    def row(self, f, eng, prof, use="coding"):
        return compat.check(f, self.E[eng], prof, use)

    def test_tensorfold_needs_safetensors(self):
        r = self.row(self.q4, "tensorfold-vk", self.plain)
        self.assertEqual((r["status"], r["why"]), ("no", "needs nvfp4-safetensors"))

    def test_hexpiston_needs_its_pack(self):
        self.assertEqual(self.row(self.q4, "hexpiston", self.f5)["why"], "needs pack:hexpiston")

    def test_iq3xxs_not_on_npu(self):
        r = self.row(self.q4x, "llama-distilled-qwen4-htp", self.f5)
        self.assertEqual((r["status"], r["why"]), ("no", "type IQ3_XXS not on npu"))

    def test_iq3xxs_on_htp_falls_back_to_cpu(self):
        r = compat.check(self.d8, self.E["llama-htp"], self.plain, "chat")
        self.assertEqual(r["status"], "ok")                 # Q4_K_M dense 8B: all types on the NPU
        g = as_type(self.d8, "IQ3_XXS")
        r = compat.check(g, self.E["llama-htp"], self.plain, "chat")
        self.assertEqual(r["status"], "partial")
        self.assertIn("IQ3_XXS on the CPU", r["notes"][0])

    def test_distilled_needs_iq4nl_and_arch(self):
        r = self.row(self.q4, "llama-distilled-qwen4-htp", self.f5)
        self.assertEqual(r["why"], "type IQ4_XS not on npu")
        nl = as_type(self.q4, "IQ4_NL")
        r = self.row(nl, "llama-distilled-qwen4-htp", self.plain)
        self.assertEqual(r["status"], "missing")
        self.assertIn("F5 boot", r["why"])
        r = self.row(nl, "llama-distilled-qwen4-htp", self.f5)
        self.assertEqual(r["status"], "missing")
        self.assertEqual(r["why"], "engine is an open PR: pin and build it")
        r = self.row(as_type(self.glm, "IQ4_NL"), "llama-distilled-qwen4-htp", self.f5)
        self.assertTrue(r["why"].startswith("arch "))

    def test_streamers_ok_resident_only_engines_no(self):
        self.assertEqual(self.row(self.q4, "bmoe-cpu", self.plain)["status"], "ok")
        self.assertEqual(self.row(self.q4, "llama-vk", self.plain)["status"], "ok")
        r = self.row(self.q4, "llama-cpu", self.plain)
        self.assertEqual(r["status"], "no")
        self.assertTrue(r["why"].startswith("memory: whole model"))
        self.assertEqual(self.row(self.q4, "llama-htp", self.plain)["status"], "no")

    def test_no_turnip(self):
        r = self.row(self.q4, "llama-vk", self.nt)
        self.assertEqual(r["status"], "missing")
        self.assertIn("lavapipe", r["why"])

    def test_vision_needs_projector(self):
        r = compat.check(self.d8, self.E["bmoe-cpu"], self.plain, "vision")
        self.assertEqual((r["status"], r["why"]), ("no", "model has no projector (mmproj)"))

    def test_safetensors_nvfp4(self):
        h = compat.parse_safetensors_header(nvfp4_header())
        f = compat.from_safetensors([h], "qwen4_moe", "Qwen4-35B-A3B-NVFP4", n_expert=4, n_expert_used=2)
        self.assertEqual(f.format, "nvfp4-safetensors")
        self.assertIn(("expert", "NVFP4"), f.type_bytes)
        r = compat.check(f, self.E["tensorfold-vk"], self.plain, "chat")
        self.assertEqual(r["status"], "missing")
        self.assertIn("port", r["why"])
        self.assertEqual(compat.check(f, self.E["bmoe-cpu"], self.plain, "chat")["why"], "needs gguf")

    def test_head_only_file_is_not_a_model(self):
        # an MTP head shipped beside the full file: only the last block (+ embeddings / output) is in it
        meta, hdrs = hf.load_recorded(QWEN4_IQ4XS)
        s = model.ModelShape(hdrs, meta["name"])
        last = "blk.%d." % (s.n_layers - 1)
        s.tensors = [t for t in s.tensors if t.name.startswith(last) or not t.name.startswith("blk.")]
        f = compat.from_shape(s, "mtp-head")
        self.assertEqual(f.partial_of, "1 of %d layers" % s.n_layers)
        r = compat.check(f, self.E["bmoe-cpu"], self.f5, "coding")
        self.assertEqual(r["status"], "no")
        self.assertIn("part of a model", r["why"])
        self.assertFalse(hasattr(self.q4, "partial_of"))

    def test_drafter_is_not_a_model(self):
        g = copy.copy(self.d8)
        g.arch = "dflash"
        for eng in self.E.values():
            r = compat.check(g, eng, self.f5, "coding")
            self.assertEqual(r["status"], "no")
            self.assertIn("not a model", r["why"])

    def test_quality_prior(self):
        self.assertEqual(compat.quality(self.q4), ("near", "prior"))
        self.assertEqual(compat.quality(self.q4x)[0], "unchecked")
        iq2 = as_type(self.q4, "IQ2_XXS")
        iq2.name = "x-IQ2_XXS"
        self.assertEqual(compat.quality(iq2)[0], "lossy")
        self.assertEqual(compat.quality(self.q4, {self.q4.name: {"kld": 0.03, "top1": 0.95}}), ("near", "gate"))
        self.assertEqual(compat.quality(self.q4, {self.q4.name: {"kld": 0.09, "top1": 0.95}}), ("lossy", "gate"))


if __name__ == "__main__":
    unittest.main()
