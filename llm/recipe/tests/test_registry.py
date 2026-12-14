"""D1: engine registry - schema, sources, flags against the recorded --help."""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import registry  # noqa: E402

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None


def _doc():
    with open(registry.DEFAULT_PATH, "rb") as f:
        return tomllib.load(f)


class TestRegistry(unittest.TestCase):
    def test_loads_and_is_clean(self):
        engs = registry.load()
        self.assertEqual(registry.check_doc(_doc()), [])
        self.assertEqual(len(engs), 11)
        for want in ("bmoe-cpu", "bmoe-vk", "llama-cpu", "llama-vk", "llama-htp", "llama-distilled-qwen4-htp",
                     "tensorfold-vk", "hexpiston", "qwen4-engine"):
            self.assertIn(want, engs)

    def test_every_fact_sourced(self):
        for e in _doc()["engine"]:
            for k in registry.SOURCED:
                self.assertTrue(e["sources"].get(k), "%s.%s" % (e["id"], k))

    def test_missing_source_is_caught(self):
        d = _doc()
        del d["engine"][0]["sources"]["types"]
        self.assertTrue(any("fact types has no source" in x for x in registry.check_doc(d)))

    def test_mistyped_field_is_caught(self):
        d = _doc()
        d["engine"][1]["lossless"] = "yes"
        self.assertTrue(any("lossless has type str" in x for x in registry.check_doc(d)))

    def test_unknown_chip_and_state(self):
        d = _doc()
        d["engine"][0]["state"] = "maybe"
        d["engine"][1]["phases"]["decode"] = ["tpu"]
        errs = registry.check_doc(d)
        self.assertTrue(any("state 'maybe'" in x for x in errs))
        self.assertTrue(any("phases.decode" in x for x in errs))

    def test_built_engine_flags_exist_in_recorded_help(self):
        # every flag of a built / prepared engine is in its recorded --help (bmoe-params.json, llama-server help)
        for e in registry.load().values():
            if e.state in ("built", "prepared"):
                known = registry.help_flags(e.help)
                self.assertIsNotNone(known, e.id)
                for k, f in e.flags.items():
                    self.assertIn(f, known, "%s flags.%s" % (e.id, k))

    def test_fake_flag_is_caught(self):
        d = copy.deepcopy(_doc())
        d["engine"][3]["flags"]["moe_cache_mib"] = "--moe-cache-gib"
        self.assertTrue(any("--moe-cache-gib not in" in x for x in registry.check_doc(d)))

    def test_lossy_engine_needs_modes(self):
        d = _doc()
        d["engine"][0]["lossless"] = False
        d["engine"][0]["lossy_modes"] = []
        self.assertTrue(any("lossy engine without lossy_modes" in x for x in registry.check_doc(d)))

    def test_arch_patterns_and_types(self):
        e = registry.load()
        self.assertTrue(e["llama-distilled-qwen4-htp"].runs_arch("qwen4exp"))
        self.assertFalse(e["llama-distilled-qwen4-htp"].runs_arch("qwen3moe"))
        self.assertTrue(e["bmoe-cpu"].runs_type("IQ3_XXS", "cpu"))
        self.assertFalse(e["llama-htp"].runs_type("IQ3_XXS", "npu"))
        self.assertTrue(e["llama-htp"].runs_type("IQ4_NL", "npu"))


if __name__ == "__main__":
    unittest.main()
