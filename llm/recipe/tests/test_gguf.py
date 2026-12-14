import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from iceland_recipe import gguf  # noqa: E402


def tiny_moe(alignment=32):
    kv = {"general.architecture": "qwen3moe", "general.name": "tiny", "qwen3moe.block_count": 2,
          "qwen3moe.expert_count": 4, "qwen3moe.expert_used_count": 2, "qwen3moe.embedding_length": 64,
          "qwen3moe.attention.head_count": 4, "qwen3moe.attention.head_count_kv": 2,
          "tokenizer.ggml.tokens": ["tok%d" % i for i in range(100)], "flag": True, "neg": -5,
          "big": 1 << 40, "f": 0.5, "floats": [0.25, 0.5]}
    t = [("token_embd.weight", [64, 100], "Q8_0"), ("output.weight", [64, 100], "Q6_K" if False else "Q8_0")]
    for i in range(2):
        t += [("blk.%d.attn_q.weight" % i, [64, 64], "F16"),
              ("blk.%d.ffn_gate_exps.weight" % i, [64, 32, 4], "Q4_0"),
              ("blk.%d.ffn_up_exps.weight" % i, [64, 32, 4], "Q4_0"),
              ("blk.%d.ffn_down_exps.weight" % i, [32, 64, 4], "Q4_0")]
    return kv, t, gguf.write(kv, t, alignment)


class TestGGUF(unittest.TestCase):
    def test_roundtrip(self):
        kv, t, data = tiny_moe()
        h = gguf.parse_bytes(data, keep_arrays=8)
        self.assertEqual(h.version, 3)
        self.assertEqual(h.arch, "qwen3moe")
        self.assertEqual(h.akey("expert_count"), 4)
        self.assertEqual(h.kv["flag"], True)
        self.assertEqual(h.kv["neg"], -5)
        self.assertEqual(h.kv["big"], 1 << 40)
        self.assertAlmostEqual(h.kv["f"], 0.5)
        self.assertEqual(h.kv["floats"], [0.25, 0.5])
        self.assertIsInstance(h.kv["tokenizer.ggml.tokens"], gguf.ArraySummary)
        self.assertEqual(len(h.kv["tokenizer.ggml.tokens"]), 100)
        self.assertEqual([x.name for x in h.tensors], [x[0] for x in t])
        self.assertEqual(h.tensors[0].nbytes, 64 * 100 // 32 * 34)
        self.assertEqual(h.data_start % 32, 0)
        h.set_file_size(len(data))  # sizes consistent with offsets

    def test_file_and_alignment(self):
        _, _, data = tiny_moe(alignment=4096)
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(data)
        try:
            h = gguf.parse_file(f.name)
            self.assertEqual(h.alignment, 4096)
            self.assertTrue(all((h.data_start + x.offset) % 4096 == 0 for x in h.tensors))
            self.assertEqual(h.file_size, len(data))
        finally:
            os.unlink(f.name)

    def test_overlap_detected(self):
        _, _, data = tiny_moe()
        h = gguf.parse_bytes(data)
        with self.assertRaises(gguf.GGUFError):
            h.set_file_size(h.data_start + 10)  # last tensor cannot fit

    def test_unknown_type_sized_from_offsets(self):
        _, _, data = tiny_moe()
        h = gguf.parse_bytes(data)
        t = h.tensors[1]
        t.type_id, t.nbytes = 99, None
        h.set_file_size(len(data))
        self.assertEqual(t.nbytes, h.tensors[2].offset - t.offset)

    def test_errors(self):
        _, _, data = tiny_moe()
        with self.assertRaises(gguf.GGUFError):
            gguf.parse_bytes(b"GGML" + data[4:])
        with self.assertRaises(gguf.GGUFError):
            gguf.parse_bytes(data[:200])
        bad = bytearray(data)
        bad[4:8] = (9).to_bytes(4, "little")
        with self.assertRaises(gguf.GGUFError):
            gguf.parse_bytes(bytes(bad))

    def test_reader_chunks(self):
        _, _, data = tiny_moe()
        calls = []

        def fetch(s, n):
            calls.append((s, n))
            return data[s:s + n]
        r = gguf.Reader(fetch, chunk=64)
        r.read(10)
        r.read(200)
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(calls[0], (0, 64))


if __name__ == "__main__":
    unittest.main()
