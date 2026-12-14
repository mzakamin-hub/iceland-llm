"""Image input (projector / mmproj GGUF) in the recipe, for both engines, checked against the real flag lists
of our own builds (tests/data/flags/)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from iceland_recipe import recipe  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")
from test_recipe import make  # noqa: E402
from test_spec import bmoe_flags, flags_in, llama_flags  # noqa: E402

TAG = "qwen3.6-35b-a3b-mtp-q4km"
SHA = "a" * 64


def doc_with(mm=None, engine="bmoe-server", mode="resident", **model):
    d = recipe.loads(recipe.dumps(make(TAG, mode=mode, model_path="/m/x.gguf")))
    if mm is not None:
        d["model"]["mmproj"] = mm
    d["model"].update(model)
    d["engine"]["name"] = engine
    return d


class TestVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.known = {"bmoe-server": bmoe_flags(), "llama-server": llama_flags()}

    def test_default_is_text_only_and_roundtrips(self):
        d = doc_with()
        self.assertEqual(d["model"]["mmproj"], "")
        self.assertEqual(d["model"]["image_max_tokens"], 0)
        self.assertEqual(recipe.validate(d), [])
        self.assertNotIn("--mmproj", recipe.engine_args(d))
        self.assertIn("--no-mmproj", recipe.engine_args(d, engine="llama-server"))  # never fetches one itself
        d2 = recipe.loads(recipe.dumps(doc_with("/m/p.gguf", mmproj_sha256=SHA, image_max_tokens=512)))
        self.assertEqual((d2["model"]["mmproj"], d2["model"]["image_max_tokens"]), ("/m/p.gguf", 512))

    def test_real_flags_both_engines(self):
        for engine, known in self.known.items():
            for mode in ("resident", "odirect-lru"):
                for extra in ({}, {"image_max_tokens": 1024}):
                    with self.subTest(engine=engine, mode=mode, extra=extra):
                        d = doc_with("/m/p.gguf", engine, mode, **extra)
                        self.assertEqual(recipe.validate(d), [])
                        a = recipe.engine_args(d)
                        self.assertEqual(a[a.index("--mmproj") + 1], "/m/p.gguf")
                        if extra:
                            self.assertEqual(a[a.index("--image-max-tokens") + 1], "1024")
                        self.assertEqual([f for f in flags_in(a) if f not in known], [], a)
        self.assertIn("--no-mmproj", self.known["llama-server"])

    def test_validation(self):
        bad = [
            (dict(mm="/m/p.bin"), ".gguf"),
            (dict(mm="/m/x.gguf"), "model file itself"),
            (dict(mm="/m/p.gguf", mmproj_sha256="xyz"), "sha256"),
            (dict(mm="/m/p.gguf", image_max_tokens=9999), "image_max_tokens"),
            (dict(image_max_tokens=256), "needs model.mmproj"),
            (dict(mm=5), "model.mmproj has type"),
            (dict(mm="/m/p.gguf", image_max_tokens=True), "image_max_tokens has type"),
        ]
        for kw, word in bad:
            with self.subTest(kw=kw):
                errs = recipe.validate(doc_with(**kw))
                self.assertTrue(any(word in e for e in errs), errs)

    def test_from_plan_carries_projector(self):
        d = make(TAG, mode="resident", model_path="/m/x.gguf", mmproj="/m/p.gguf", mmproj_sha256=SHA)
        self.assertEqual((d["model"]["mmproj"], d["model"]["mmproj_sha256"]), ("/m/p.gguf", SHA))
        self.assertEqual(recipe.validate(d), [])


if __name__ == "__main__":
    unittest.main()
