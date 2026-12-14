import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from iceland_recipe import cli, plan, recipe  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")
from test_recorded import DATA, load  # noqa: E402


def make(tag="qwen3-30b-a3b-ud-q4kxl", **kw):
    meta, _, s = load(tag)
    r = plan.plan(s, "iceland")
    return recipe.from_plan(s, r, repo=meta["repo"], files=meta["shards"], revision=meta["revision"], **kw)


class TestRecipe(unittest.TestCase):
    def test_roundtrip_and_valid(self):
        doc = make()
        text = recipe.dumps(doc)
        back = recipe.loads(text)
        self.assertEqual(back, json.loads(json.dumps(doc)))  # all types survive
        self.assertEqual(recipe.validate(back), [])
        self.assertEqual(back["io"]["stream_mode"], "odirect-lru")
        self.assertEqual(back["memory"]["swap_max"], 0)
        self.assertEqual(back["predicted"]["verdict"], "streams")
        self.assertIn("odirect-lru", back["predicted"]["modes"])
        self.assertEqual(len(back["model"]["sha256"][0]), 64)

    def test_every_mode_writes_valid(self):
        for mode in recipe.STREAM_MODES:
            with self.subTest(mode=mode):
                doc = recipe.loads(recipe.dumps(make(mode=mode)))
                self.assertEqual(recipe.validate(doc), [])
                self.assertEqual(doc["predicted"]["lossless"], mode not in recipe.LOSSY_MODES)

    def test_escaping(self):
        doc = {"a": {"s": 'q"b\\n\nt\t\x01é', "k-y": 1, "with space": 2.0, "l": [1, 2], "e": []}}
        self.assertEqual(recipe.loads(recipe.dumps(doc)), doc)

    def test_validation_errors(self):
        doc = recipe.loads(recipe.dumps(make()))
        doc["memory"]["swap_max"] = 1
        doc["io"]["stream_mode"] = "warp"
        doc["guards"]["skin_c_max"] = 60.0
        doc["compute"]["prefill"] = "npu"
        errs = " ".join(recipe.validate(doc))
        for word in ("swap_max", "stream_mode", "skin_c_max", "npu"):
            self.assertIn(word, errs)
        doc = recipe.loads(recipe.dumps(make(mode="split-2+2")))
        doc["predicted"]["lossless"] = True
        self.assertTrue(any("lossy" in e for e in recipe.validate(doc)))
        self.assertTrue(recipe.validate({}))

    def test_engine_args(self):
        doc = make(model_path="/var/lib/iceland-llm/models/q.gguf")
        a = recipe.engine_args(doc)
        self.assertEqual(a[:2], ["--model", "/var/lib/iceland-llm/models/q.gguf"])
        for flag in ("--moe-stream", "--overlap", "--cache-mb", "--io-threads"):
            self.assertIn(flag, a)
        self.assertEqual(a[a.index("--cache-mb") + 1], str(int(doc["memory"]["cache_gib"] * 1024)))
        with self.assertRaises(recipe.RecipeError):
            recipe.engine_args(make(mode="pread-slab", model_path="/x.gguf"))
        with self.assertRaises(recipe.RecipeError):
            recipe.engine_args(make())  # no model path yet
        a = recipe.engine_args(make("qwen3-8b-q4km", model_path="/m.gguf"))
        self.assertIn("--load-all", a)
        self.assertNotIn("--cache-mb", a)

    def test_cli_plan_write_check(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.toml")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["--json", "plan", "--recorded", os.path.join(DATA, "gpt-oss-120b-mxfp4.hdr.gz"),
                               "--write", out])
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertEqual(res["plan"]["verdict"], "streams")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["--json", "recipe", "check", out])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["valid"])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["optimize"]), 2)

    def test_cli_text_and_probe(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["plan", "--recorded", os.path.join(DATA, "qwen3.6-35b-a3b-mtp-q4km.hdr.gz")])
            cli.main(["probe-device", "iceland"])
            cli.main(["--json", "probe-device"])
        t = buf.getvalue()
        self.assertIn("verdict streams", t)
        self.assertIn("storage_seq_gbs", t)


if __name__ == "__main__":
    unittest.main()
