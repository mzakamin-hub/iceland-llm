"""D5: optimizer + recipe v2 - round trip, flags in the engine's help, lossy never default, v1 still loads."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import compat, hf, model, plan, plan2, profile, recipe, recipe2, registry  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")


def facts(name):
    meta, hdrs = hf.load_recorded(os.path.join(D, name))
    s = model.ModelShape(hdrs, meta["name"])
    return compat.from_shape(s, meta["name"]), s, meta


class TestRecipe2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = registry.load()
        cls.plain = profile.fake("plain")
        cls.f, cls.s, cls.meta = facts("qwen4-35b-a3b-ud-q4kxl.hdr.gz")
        rows = plan2.plan_all(cls.f, cls.E, cls.plain, "coding")
        cls.doc = recipe2.build(cls.f, rows, cls.E, cls.plain, "coding", files=cls.meta["shards"],
                                paths=["/var/lib/iceland-llm/models/x.gguf"], repo=cls.meta["repo"],
                                revision=cls.meta["revision"])

    def test_valid_and_round_trip(self):
        self.assertEqual(recipe2.validate(self.doc, self.E), [])
        text = recipe2.dumps(self.doc)
        back = recipe2.loads(text)
        self.assertEqual(recipe2.validate(back, self.E), [])
        self.assertEqual(back["candidate"], self.doc["candidate"])
        self.assertEqual(back["model"], self.doc["model"])
        self.assertEqual(recipe2.dumps(back), text)

    def test_candidates_ranked_runnable_first(self):
        st = [c["status"] for c in self.doc["candidate"]]
        self.assertEqual(st, sorted(st, key=["ok", "partial", "missing"].index))
        self.assertIn(self.doc["candidate"][0]["engine"], ("llama-vk", "bmoe-vk", "bmoe-cpu"))

    def test_every_generated_flag_in_help(self):
        n = 0
        for i, c in enumerate(self.doc["candidate"]):
            eng = self.E[c["engine"]]
            if eng.state in ("pr", "port", "source"):
                with self.assertRaises(recipe2.RecipeError):
                    recipe2.candidate_args(self.doc, i, engines=self.E)
                continue
            e, args, env = recipe2.candidate_args(self.doc, i, engines=self.E)
            self.assertEqual(recipe2.unknown_flags(args, eng), [], "%s: %s" % (eng.id, args))
            n += 1
        self.assertGreaterEqual(n, 2)

    def test_all_engines_all_specs_flags_in_help(self):
        # every built engine x every spec it lists: the generated command line uses known flags only
        for eng in self.E.values():
            if eng.state not in ("built", "prepared"):
                continue
            for sp in ["none"] + [x for x in eng.spec if x in ("mtp", "ngram")]:
                s = {"ctx": 8192, "kv": "q8_0", "spec": sp, "draft": 2, "threads": 4}
                s.update({k: v for k, v in {"cache_mb": 4096, "stream": "odirect-lru", "io_threads": 4,
                                            "device_cache_mb": 3000, "devices": "Vulkan0", "load_mode": "dio",
                                            "gpu_layers": "all", "cpu_moe": True, "moe_cache_mib": 3000,
                                            "device": "HTP0"}.items()})
                doc = {"recipe": {"format": 2}, "model": {"paths": ["/m.gguf"], "mmproj": ""},
                       "candidate": [{"engine": eng.id, "settings": s}]}
                _, args, _ = recipe2.candidate_args(doc, 0, engines=self.E)
                self.assertEqual(recipe2.unknown_flags(args, eng), [], "%s %s: %s" % (eng.id, sp, args))

    def test_lossy_never_default(self):
        for c in self.doc["candidate"]:
            self.assertNotIn(c["settings"].get("stream"), recipe.LOSSY_MODES)
        bad = recipe2.loads(recipe2.dumps(self.doc))
        bmoe = next(c for c in bad["candidate"] if c["engine"] == "bmoe-cpu")
        bmoe["settings"]["stream"] = "hot-bias"
        self.assertTrue(any("lossy stream" in e for e in recipe2.validate(bad, self.E)))
        bad["recipe"]["quality_floor"] = "lossy"
        self.assertTrue(any("quality_floor" in e for e in recipe2.validate(bad, self.E)))

    def test_lossless_floor_uses_f16_kv(self):
        doc = recipe2.loads(recipe2.dumps(self.doc))
        doc["recipe"]["quality_floor"] = "lossless"
        self.assertTrue(any("needs kv f16" in e for e in recipe2.validate(doc, self.E)))

    def test_unknown_setting_and_engine_refused(self):
        doc = recipe2.loads(recipe2.dumps(self.doc))
        doc["candidate"][0]["settings"]["turbo"] = True
        doc["candidate"].append({"engine": "nope", "settings": {}})
        errs = recipe2.validate(doc, self.E)
        self.assertTrue(any("setting turbo unknown" in e for e in errs))
        self.assertTrue(any("'nope' not in the registry" in e for e in errs))

    def test_v1_recipe_still_loads(self):
        r = plan.plan(self.s, "iceland")
        d1 = recipe.from_plan(self.s, r, model_path="/m.gguf")
        text = recipe.dumps(d1)
        doc = recipe2.loads(text)
        self.assertEqual(recipe2.version(doc), 1)
        self.assertEqual(recipe.validate(doc), [])
        cands = recipe2.from_v1(doc)
        self.assertEqual(cands[0][1](8765)[0], "bmoe-server")
        self.assertEqual(cands[1][1](8765)[0], "llama-server")


if __name__ == "__main__":
    unittest.main()
