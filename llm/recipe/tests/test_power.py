import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from iceland_recipe import power, recipe2, registry as regmod  # noqa: E402

ENG = regmod.load()


class NpuHeap(unittest.TestCase):
    def test_heap_check(self):
        import tempfile
        from iceland_recipe import launch
        self.assertFalse(launch.npu_heap_ok("/nonexistent/dma_heap"))
        with tempfile.NamedTemporaryFile() as f:
            self.assertTrue(launch.npu_heap_ok(f.name))


class PowerProfiles(unittest.TestCase):
    def test_everyday_is_default_and_cool(self):
        k = power.resolve()
        self.assertEqual(k, power.PROFILES["everyday"])
        t, args, env = power.apply(ENG["llama-htp"], 6, k)
        self.assertEqual(t, 4)
        self.assertEqual(args, ["--poll", "0"])
        self.assertEqual(env["GGML_HEXAGON_OPPOLL"], "0")
        self.assertEqual(env["GGML_HEXAGON_OPPOLL_NAP_US"], "0")
        self.assertEqual(env["GGML_HEXAGON_POWER_MODE"], "burst")
        self.assertEqual(env["GGML_HEXAGON_HTP_SLEEP"], "0")

    def test_cool_blocks_at_high_performance(self):
        t, args, env = power.apply(ENG["llama-htp"], 6, power.resolve("cool"))
        self.assertEqual((t, args), (4, ["--poll", "0"]))
        self.assertEqual(env["GGML_HEXAGON_OPPOLL"], "0")
        self.assertEqual(env["GGML_HEXAGON_POWER_MODE"], "high_performance")

    def test_npu_engine_uses_fp16_hmx(self):
        # K1221: MM_SELECT=3 (W8A8) mean KLD 0.016 / max 4.2 vs CPU, MM_SELECT=2 (FP16 HMX) 0.0011 / 0.042
        self.assertEqual(ENG["llama-htp"].env["GGML_HEXAGON_MM_SELECT"], "2")

    def test_performance_naps_on_the_npu(self):
        # E4: the NPU spin-wait gave <= 1.4 % prefill and 0 % decode, so performance naps too
        t, args, env = power.apply(ENG["llama-htp"], 8, power.resolve("performance"))
        self.assertEqual(t, 6)
        self.assertEqual(args, ["--poll", "50"])
        self.assertEqual(env["GGML_HEXAGON_OPPOLL"], "1")
        self.assertEqual(env["GGML_HEXAGON_OPPOLL_NAP_US"], "50")
        self.assertEqual(env["GGML_HEXAGON_POWER_MODE"], "burst")
        self.assertEqual(env["GGML_HEXAGON_RPC_QOS"], "poll:1000")

    def test_cpu_engine_gets_no_npu_env(self):
        t, args, env = power.apply(ENG["llama-cpu"], 6, power.resolve())
        self.assertEqual((t, args, env), (4, ["--poll", "0"], {}))

    def test_bmoe_gets_threads_only(self):
        t, args, env = power.apply(ENG["bmoe-cpu"], 6, power.resolve())
        self.assertEqual((t, args, env), (4, [], {}))

    def test_custom_overrides_and_checks(self):
        k = power.resolve("custom", {"base": "performance", "threads_max": 3, "npu_power": "sustained_high_performance"})
        self.assertEqual((k["threads_max"], k["npu_wait"]), (3, "nap:50"))
        for bad in ({"threads_max": 8}, {"rpc_qos": "poll:10000"}, {"warp": 1}, {"npu_wait": "hybrid:0"}, {"npu_wait": "nap:5"}):
            with self.assertRaises(power.PowerError):
                power.resolve("custom", bad)
        with self.assertRaises(power.PowerError):
            power.resolve("turbo")
        # balanced-class NPU mode + DSP sleep stalls decode (E1/E2b): refused; burst + sleep is allowed (no effect)
        with self.assertRaises(power.PowerError):
            power.resolve("custom", {"base": "cool", "npu_power": "balanced", "npu_sleep": True})
        self.assertTrue(power.resolve("custom", {"base": "everyday", "npu_sleep": True})["npu_sleep"])
        self.assertEqual(power.resolve("cool")["npu_power"], "high_performance")

    def test_candidate_args_carry_the_profile(self):
        doc = {"candidate": [{"engine": "llama-cpu", "settings": {"ctx": 4096, "threads": 6, "kv": "f16"}}],
               "model": {"paths": ["/nonexistent/m.gguf"]}}
        eng, a, env = recipe2.candidate_args(doc, 0, engines=ENG)
        self.assertEqual(a[a.index("--threads") + 1], "4")
        self.assertEqual(a[a.index("--poll") + 1], "0")
        eng, a, env = recipe2.candidate_args(doc, 0, engines=ENG, power_profile="performance")
        self.assertEqual(a[a.index("--threads") + 1], "6")
        self.assertEqual(a[a.index("--poll") + 1], "50")


if __name__ == "__main__":
    unittest.main()
