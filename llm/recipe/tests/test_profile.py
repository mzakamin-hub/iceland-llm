"""D2: device profile v2 - parsers, sources, cache, fake profiles, requirements."""
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
from iceland_recipe import profile  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "probe")


def rd(n):
    with open(os.path.join(FIX, n), encoding="utf-8") as f:
        return f.read()


class TestParsers(unittest.TestCase):
    def test_vulkaninfo_turnip(self):
        v = profile.parse_vulkaninfo(rd("vulkaninfo-turnip.txt"))
        self.assertEqual(v["driver"], "turnip")
        self.assertEqual(v["mesa"], "26.2")
        self.assertFalse(v["software"])
        self.assertIn("840", v["device"])

    def test_vulkaninfo_lavapipe(self):
        v = profile.parse_vulkaninfo(rd("vulkaninfo-lavapipe.txt"))
        self.assertEqual(v["driver"], "lavapipe")
        self.assertTrue(v["software"])

    def test_vulkaninfo_none(self):
        self.assertIsNone(profile.parse_vulkaninfo("ERROR: [Loader Message] vkCreateInstance failed"))

    def test_mapprobe_plain_refused(self):
        m = profile.parse_mapprobe(rd("mapprobe-plain.txt"), 2)
        self.assertFalse(m["extended_maps"])
        self.assertEqual(m["reason"], "map")
        self.assertEqual(m["vtcm_kib"], 8192)
        self.assertEqual(m["max_map_gib"], 0.0)

    def test_mapprobe_f5_pass(self):
        m = profile.parse_mapprobe(rd("mapprobe-f5.txt"), 0)
        self.assertTrue(m["extended_maps"])
        self.assertEqual(m["map_flag"], "DELAYED_EXTENDED")
        self.assertEqual(m["max_map_gib"], 9.0)

    def test_mapprobe_memory_limited(self):
        m = profile.parse_mapprobe("MAPPROBE version=1 domain=cdsp pd=unsigned hvx=1 vtcm_kib=8192 alloc=udmabuf "
                                   "slab_cap_mib=256\nMAPPROBE result=FAIL reason=memory-limited\n", 3)
        self.assertFalse(m["extended_maps"])
        self.assertEqual(m["reason"], "memory-limited")


class TestProfile(unittest.TestCase):
    def test_every_field_has_a_source(self):
        for k in profile.FAKES:
            p = profile.fake(k)
            for name, f in p["fields"].items():
                self.assertIn(f["source"], ("measured", "probed", "default", "unknown"), name)

    def test_fake_requirements(self):
        plain, f5, nt = (profile.fake(k) for k in profile.FAKES)
        self.assertEqual(profile.requirement(plain, "vulkan.turnip")[0], "ok")
        self.assertEqual(profile.requirement(plain, "fastrpc.cdsp")[0], "ok")
        self.assertEqual(profile.requirement(plain, "fastrpc.extended_maps")[0], "missing")
        self.assertIn("F5", profile.requirement(plain, "fastrpc.extended_maps")[1])
        self.assertEqual(profile.requirement(f5, "fastrpc.extended_maps")[0], "ok")
        self.assertEqual(profile.requirement(f5, "skel:distilled-qwen4")[0], "ok")
        self.assertEqual(profile.requirement(nt, "vulkan.turnip")[0], "missing")
        self.assertEqual(profile.requirement(nt, "fastrpc.cdsp")[0], "unknown")
        self.assertEqual(profile.requirement(plain, "vulkan.turnip>=26.2")[0], "ok")
        self.assertEqual(profile.requirement(plain, "vulkan.turnip>=27.0")[0], "missing")

    def test_measured_storage_overrides_default(self):
        p = profile.fake("plain")
        self.assertEqual(profile.value(p, "storage.seq_gbs"), 2.93)
        self.assertEqual(profile.source(p, "storage.seq_gbs"), "measured")
        b = profile.build("iceland")
        self.assertEqual(profile.value(b, "storage.seq_gbs"), 2.3)

    def test_cache_by_boot_and_kernel(self):
        p = profile.fake("plain")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "profile.json")
            profile.save(p, path)
            self.assertIsNotNone(profile.load_cached(path, "fake-plain", "fake"))
            self.assertIsNone(profile.load_cached(path, "other-boot", "fake"))
            self.assertIsNone(profile.load_cached(path, "fake-plain", "6.20"))

    def test_no_identifiers_in_fixtures(self):
        for n in os.listdir(FIX):
            t = rd(n)
            for u in re.findall(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", t):
                self.assertEqual(set(u) - {"0", "-"}, set(), n)
            self.assertNotRegex(t, r"(?i)serialno|([0-9a-f]{2}:){5}[0-9a-f]{2}")


if __name__ == "__main__":
    unittest.main()
