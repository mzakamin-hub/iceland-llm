"""D7: browser screens checked against recorded headers - every card row on the page, escaping, sheet."""
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import choose, compat, hf, model, preview, profile, recipe2, registry  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
FILES = ["qwen4-35b-a3b-ud-q4kxl.hdr.gz", "qwen3-30b-a3b-ud-q4kxl.hdr.gz", "qwen3-8b-q4km.hdr.gz",
         "gpt-oss-120b-mxfp4.hdr.gz"]


class TestPreview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = registry.load()
        cls.prof = profile.fake("plain")
        cls.cards, cls.shards = [], {}
        for n in FILES:
            meta, hdrs = hf.load_recorded(os.path.join(D, n))
            f = compat.from_shape(model.ModelShape(hdrs, meta["name"]), meta["name"].rsplit("/", 1)[-1])
            cls.cards.append(choose.assess(f, cls.E, cls.prof, "coding", "near", repo=meta.get("repo", "")))
            cls.shards[f.name] = meta.get("shards") or []
        cls.b = preview.bundle(cls.cards, cls.prof, "coding", "near", cls.shards, cls.E, top=3)
        cls.html = preview.render(cls.b)

    def test_screens_present(self):
        for sid in ("find", "recommend", "cards", "howto", "assumed"):
            self.assertIn('id="%s"' % sid, self.html)
        for _, label in preview.SHELVES:
            self.assertIn(label, self.html)

    def test_every_card_row_on_the_page(self):
        for c in self.b["recommend"]["recommended"]:
            self.assertIn(preview.e(c["file"]), self.html)
            self.assertIn(preview.e(c["reason"]), self.html)
            for r in c["rows"]:
                self.assertIn('data-engine="%s" data-status="%s"' % (r["engine"], r["status"]), self.html)

    def test_recommendation_order_and_refusals(self):
        rec = self.b["recommend"]
        self.assertEqual(rec["considered"], len(FILES))
        self.assertLessEqual(len(rec["recommended"]), 3)
        self.assertLessEqual(len(rec["recommended"]) + len(rec["refused"]), len(FILES))
        self.assertTrue(rec["recommended"])
        pos = [self.html.index(preview.e(c["file"])) for c in rec["recommended"]]
        self.assertEqual(pos, sorted(pos))

    def test_sheet_recipe_valid_and_files_listed(self):
        s = self.b["sheet"]
        self.assertTrue(s["files"])
        for f in s["files"]:
            self.assertIn(preview.e(f["path"]), self.html)
        doc = recipe2.loads(s["recipe_text"])
        self.assertEqual(doc["recipe"]["format"], 2)
        self.assertTrue(doc["candidate"])
        self.assertGreater(s["first_load_s"], 5)

    def test_header_strings_are_escaped(self):
        c = dict(self.cards[0])
        c["file"] = '<script>alert("x")</script>'
        c["reason"] = "<img src=x onerror=1>"
        c["repo"] = "evil/<b>"
        b = dict(self.b)
        b["recommend"] = dict(self.b["recommend"], recommended=[c], refused=[])
        b["sheet"] = None
        h = preview.render(b)
        self.assertNotIn("<script>alert", h)
        self.assertNotIn("<img src=x", h)
        self.assertNotIn("evil/<b>", h)
        self.assertEqual(len(re.findall(r"<script", h)), 0)

    def test_duplicates_refused(self):
        rec = choose.recommend(self.cards + [dict(self.cards[2], repo="someone/reupload")], self.prof, top=5)
        self.assertEqual(sum(1 for r in rec["refused"] if r["refused"].startswith("duplicate")), 1)

    def test_no_download_action(self):
        self.assertNotRegex(self.html.lower(), r"<a [^>]*href=\"https?://|<form|fetch\(")


if __name__ == "__main__":
    unittest.main()
