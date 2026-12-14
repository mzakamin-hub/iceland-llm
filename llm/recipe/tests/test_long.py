"""Long context, flash-resident lookup tables (Qwen4 per-layer / n-gram table) and run-time add-ons (LoRA, control
vectors). Command-line tests run everywhere; the recorded-header tests need the local headers."""
import glob
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import compat, optimize, profile, recipe2, registry  # noqa: E402

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "extra", "new3")


def doc(engine, settings, **model):
    m = {"paths": ["/models/x-00001-of-00002.gguf"]}
    m.update(model)
    return {"model": m, "candidate": [{"engine": engine, "settings": settings}]}


class TestArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = registry.load()

    def test_llama_reads_tables_lazily(self):
        _, a, _ = recipe2.candidate_args(doc("llama-vk", {"ctx": 262144, "kv": "q8_0", "cpu_moe": True,
                                                          "moe_cache_mib": 3072, "load_mode": "mmap",
                                                          "tables": "flash"}), 0, engines=self.E)
        i = a.index("--lazy-mode")
        self.assertEqual(a[i + 1], "on")
        self.assertEqual(a[a.index("--load-mode") + 1], "mmap")
        self.assertEqual(recipe2.unknown_flags(a, self.E["llama-vk"]), [])

    def test_lazy_tables_refuse_direct_io(self):
        with self.assertRaises(recipe2.RecipeError):
            recipe2.candidate_args(doc("llama-vk", {"ctx": 8192, "load_mode": "dio", "tables": "flash"}), 0,
                                   engines=self.E)

    def test_bmoe_row_stream(self):
        _, a, _ = recipe2.candidate_args(doc("bmoe-cpu", {"ctx": 524288, "kv": "q8_0", "cache_mb": 2048,
                                                          "stream": "odirect-lru", "row_stream": True}), 0,
                                         engines=self.E)
        self.assertIn("--row-stream", a)
        self.assertEqual(recipe2.unknown_flags(a, self.E["bmoe-cpu"]), [])

    def test_addons_llama_only(self):
        d = doc("llama-cpu", {"ctx": 8192}, lora=["/m/repair-lora.gguf"], control_vector=["/m/cvec.gguf"])
        _, a, _ = recipe2.candidate_args(d, 0, engines=self.E)
        self.assertEqual(a[a.index("--lora") + 1], "/m/repair-lora.gguf")
        self.assertEqual(a[a.index("--control-vector-scaled") + 1], "/m/cvec.gguf:1.0")
        d["candidate"][0]["engine"] = "bmoe-cpu"
        d["candidate"][0]["settings"].update(stream="odirect-lru", cache_mb=2048)
        with self.assertRaises(recipe2.RecipeError):
            recipe2.candidate_args(d, 0, engines=self.E)


@unittest.skipUnless(glob.glob(os.path.join(D, "*.hdr.gz")), "recorded headers not present")
class TestRecorded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = registry.load()
        cls.f5 = profile.fake("f5")

    def facts(self, pat):
        return compat.facts_from_recorded(glob.glob(os.path.join(D, pat))[0])[0]

    def test_table_counted_on_flash_not_ram(self):
        f = self.facts("*uncensored-ad-iq4-xs.hdr.gz")
        self.assertGreater(f.table_bytes, 11 << 30)            # the per-layer n-gram table (shard 2)
        self.assertLess(f.dense_bytes, 4 << 30)                 # not in the resident weights
        self.assertEqual(f.n_ctx_train, 1048576)

    def test_long_context_picks_largest_that_fits(self):
        f = self.facts("*uncensored-ad-iq4-xs.hdr.gz")
        near = optimize.best(f, self.E["bmoe-cpu"], self.f5, "long", "near")
        loose = optimize.best(f, self.E["bmoe-cpu"], self.f5, "long", "unchecked")
        # owner, 14 Dec: q4_0 KV is accepted for the long use, so 512K fits on the near floor
        self.assertEqual(near["settings"]["kv"], "q4_0")
        self.assertGreaterEqual(near["settings"]["ctx"], 524288)
        chat = optimize.best(f, self.E["bmoe-cpu"], self.f5, "chat", "near")
        self.assertEqual(chat["settings"]["kv"], "q8_0")
        self.assertGreaterEqual(loose["settings"]["ctx"], near["settings"]["ctx"])
        for r in (near, loose):
            s = r["settings"]
            self.assertEqual(s["tables"], "flash")
            self.assertEqual(s["experts"], "flash")
            ram = f.dense_bytes + f.kv_bytes_per_token * s["ctx"] * compat.KV_FACTOR[s["kv"]] + s["cache_mb"] * (1 << 20)
            self.assertLessEqual(ram, profile.value(self.f5, "ram.budget_gib") * (1 << 30))

    def test_addons_and_trunks_are_not_models(self):
        for pat, word in (("*cvec*", "control vector"), ("*repair-lora*", "LoRA"), ("*trunk40*", "per-layer table")):
            r = compat.check(self.facts(pat), self.E["llama-cpu"], self.f5, "chat")
            self.assertEqual(r["status"], "no")
            self.assertIn(word, r["why"])


if __name__ == "__main__":
    unittest.main()
