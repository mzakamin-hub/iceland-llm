"""Speculation plumbing (n-gram, MTP, draft models) for both engines, checked against the flag lists of our
own builds: tests/data/flags/bmoe-params.json (bmoe-cli --describe-params, BMoE 0.55.1) and
tests/data/flags/llama-server-help.txt (llama-server --help, upstream b344b48)."""
import json
import os
import re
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

FLAGS = os.path.join(os.path.dirname(__file__), "data", "flags")


def bmoe_flags():
    d = json.load(open(os.path.join(FLAGS, "bmoe-params.json")))
    items = d if isinstance(d, list) else d.get("params") or d.get("options") or list(d.values())[0]
    out = set()
    for it in items:
        for k in ("flag", "short"):
            if it.get(k):
                out.add(it[k])
        for sw in it.get("switches") or []:
            out.add(sw["flag"])
    # bmoe-server's own options (--host, --port, ...) come from its --help
    for line in open(os.path.join(FLAGS, "bmoe-server-help.txt"), encoding="utf-8"):
        m = re.match(r"^\s+(-\w, )?(--[a-z0-9-]+)", line)
        if m:
            out.add(m.group(2))
    return out


def llama_flags():
    out = set()
    for line in open(os.path.join(FLAGS, "llama-server-help.txt"), encoding="utf-8"):
        if line.startswith("-"):
            head = line[:40]  # the description column starts at 40
            for tok in re.split(r"[,\s]+", head):
                if tok.startswith("-"):
                    out.add(tok)
    return out


def flags_in(args):
    return [a for a in args if a.startswith("-") and not re.match(r"^-?\d", a)]


VARIANTS = [
    {"kind": "none"},
    {"kind": "ngram"},
    {"kind": "ngram", "ngram_min": 3, "ngram_max": 12, "draft": 4},
    {"kind": "mtp", "draft": 1},
    {"kind": "mtp", "draft": 2, "p_min": 0.5},
    {"kind": "drafter", "draft_model": "/m/d.gguf", "draft": 7},
    {"kind": "drafter", "draft_model": "/m/d.gguf", "drafter_type": "eagle3"},
    {"kind": "dflash", "draft_model": "/m/d.gguf"},  # old name
]


def with_spec(tag, mode, spec, engine="bmoe-server"):
    doc = recipe.loads(recipe.dumps(make(tag, mode=mode, model_path="/m/x.gguf")))
    doc["speculation"].update(spec)
    doc["engine"]["name"] = engine
    return doc


class TestSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmoe, cls.llama = bmoe_flags(), llama_flags()

    def test_flag_lists_loaded(self):
        for f in ("--mtp", "--ngram", "--drafter", "--drafter-file", "--draft", "--moe-stream", "--cache-mb"):
            self.assertIn(f, self.bmoe)
        for f in ("--spec-type", "--spec-draft-model", "--spec-draft-n-max", "--load-mode", "--model", "-c"):
            self.assertIn(f, self.llama)

    def test_every_variant_uses_real_flags(self):
        # an MTP model (qwen3.6 mtp) so that kind=mtp validates
        for spec in VARIANTS:
            for engine, known in (("bmoe-server", self.bmoe), ("llama-server", self.llama)):
                for mode in ("resident", "odirect-lru"):
                    with self.subTest(spec=spec, engine=engine, mode=mode):
                        doc = with_spec("qwen3.6-35b-a3b-mtp-q4km", mode, spec, engine)
                        self.assertEqual(recipe.validate(doc), [])
                        args = recipe.engine_args(doc)
                        unknown = [f for f in flags_in(args) if f not in known]
                        self.assertEqual(unknown, [], args)

    def test_mapping(self):
        a = recipe.engine_args(with_spec("qwen3.6-35b-a3b-mtp-q4km", "odirect-lru",
                                         {"kind": "drafter", "draft_model": "/d.gguf", "draft": 7}))
        self.assertEqual(a[a.index("--drafter-file") + 1], "/d.gguf")
        self.assertEqual(a[a.index("--draft") + 1], "7")
        a = recipe.engine_args(with_spec("qwen3.6-35b-a3b-mtp-q4km", "odirect-lru",
                                         {"kind": "dflash", "draft_model": "/d.gguf"}, "llama-server"))
        self.assertEqual(a[a.index("--spec-type") + 1], "draft-dflash2")
        self.assertNotIn("--moe-stream", a)  # llama-server: streaming modes run as plain mmap
        a = recipe.engine_args(with_spec("qwen3.6-35b-a3b-mtp-q4km", "resident", {"kind": "mtp", "draft": 2},
                                         "llama-server"))
        self.assertEqual(a[a.index("--load-mode") + 1], "mlock")
        self.assertEqual(a[a.index("--spec-type") + 1], "draft-mtp")
        a = recipe.engine_args(with_spec("qwen3.6-35b-a3b-mtp-q4km", "odirect-lru", {"kind": "ngram", "draft": 0}))
        self.assertIn("--ngram", a)
        self.assertNotIn("--draft", a)  # 0 = engine default

    def test_validation(self):
        bad = [
            ({"kind": "drafter"}, "draft_model"),
            ({"kind": "drafter", "draft_model": "/d", "drafter_type": "medusa"}, "drafter_type"),
            ({"kind": "ngram", "draft": 9}, "draft"),
            ({"kind": "ngram", "ngram_min": 8, "ngram_max": 4}, "ngram"),
            ({"kind": "mtp", "p_min": 1.5}, "p_min"),
            ({"kind": "warp"}, "kind"),
            ({"kind": "ngram", "ngram_min": "3"}, "ngram_min"),
        ]
        for spec, word in bad:
            with self.subTest(spec=spec):
                errs = recipe.validate(with_spec("qwen3.6-35b-a3b-mtp-q4km", "odirect-lru", spec))
                self.assertTrue(any(word in e for e in errs), errs)
        # mtp on a model without an MTP head needs mtp_head
        doc = with_spec("qwen3-30b-a3b-ud-q4kxl", "odirect-lru", {"kind": "mtp"})
        self.assertTrue(any("mtp" in e for e in recipe.validate(doc)))
        doc["speculation"]["mtp_head"] = "/m/head.gguf"
        self.assertEqual(recipe.validate(doc), [])
        self.assertIn("--mtp-head", recipe.engine_args(doc))
        with self.assertRaises(recipe.RecipeError):
            recipe.engine_args(doc, engine="llama-server")
        with self.assertRaises(recipe.RecipeError):  # lossy mode has no llama-server equivalent
            recipe.engine_args(with_spec("qwen3-30b-a3b-ud-q4kxl", "hot-bias", {}, "llama-server"))
        small = with_spec("qwen3-30b-a3b-ud-q4kxl", "odirect-lru", {})
        small["memory"]["cache_gib"] = 1.0
        self.assertTrue(any("1500 MiB" in e for e in recipe.validate(small)))
        small["memory"]["force_cache"] = True
        self.assertEqual(recipe.validate(small), [])
        self.assertIn("--force-cache", recipe.engine_args(small))
        doc["engine"]["name"] = "vllm"
        self.assertTrue(any("engine.name" in e for e in recipe.validate(doc)))


if __name__ == "__main__":
    unittest.main()
