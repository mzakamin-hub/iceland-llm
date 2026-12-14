"""D6: launcher candidate chain with fake engines on the PC - forced failure of candidate 1 falls back to 2,
missing requirements skip without a start, smoke failures fall back, measured.db rows, status file, signals."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")
sys.path.insert(0, ROOT)
from iceland_recipe import adapter, compat, hf, measured, model, plan2, profile, recipe2, registry  # noqa: E402
# recorded model headers are kept local (not in the public repo): skip this module where they are absent
import glob as _glob  # noqa: E402
import unittest as _unittest  # noqa: E402
if not _glob.glob(os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "*.hdr.gz")):
    raise _unittest.SkipTest("recorded model headers not present")

D = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")

OK_ENGINE = r'''#!/usr/bin/env python3
import http.server, json, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
mode = "%s"
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if mode == "smoke-fail":
            self.send_response(500); self.end_headers(); return
        b = json.dumps({"choices": [{"text": " hi"}], "timings": {"predicted_per_second": 7.5}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''
FAIL_ENGINE = "#!/bin/sh\necho 'fake: cannot open device' >&2\nexit 1\n"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class TestLaunch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.E = registry.load()
        meta, hdrs = hf.load_recorded(os.path.join(D, "qwen4-35b-a3b-ud-q4kxl.hdr.gz"))
        f = compat.from_shape(model.ModelShape(hdrs, meta["name"]), "Qwen4-35B-A3B-UD-Q4_K_XL")
        plain = profile.fake("plain")
        rows = plan2.plan_all(f, cls.E, plain, "coding")
        cls.doc = recipe2.build(f, rows, cls.E, plain, "coding", files=meta["shards"],
                                paths=["/tmp/iceland-fake-model.gguf"], name="fake2")
        # the launcher tests fix their own order (the planner's order is tested in test_recipe2)
        want = ["bmoe-vk", "llama-vk", "bmoe-cpu"]
        cls.doc["candidate"].sort(key=lambda c: want.index(c["engine"]) if c["engine"] in want else 99)

    def setUp(self):
        self.procs = []
        self.t = tempfile.mkdtemp(prefix="iceland-launch-")
        self.lib, self.conf, self.run = (os.path.join(self.t, x) for x in ("lib", "conf", "run"))
        os.makedirs(os.path.join(self.conf, "recipes"))
        self.db = os.path.join(self.t, "measured.db")
        self.prof = os.path.join(self.t, "profile.json")
        self.port = free_port()

    def tearDown(self):
        # never leave a launcher (and its fake engine) behind, also when an assertion failed
        for p in self.procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            for s in (p.stderr,):
                if s:
                    s.close()
        shutil.rmtree(self.t, ignore_errors=True)

    def engine(self, bin_dir, binary, script):
        d = os.path.join(self.lib, "bin", bin_dir)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, binary)
        with open(p, "w") as f:
            f.write(script)
        os.chmod(p, 0o755)

    def write(self, doc, prof="plain"):
        with open(os.path.join(self.conf, "recipes", "fake2.toml"), "w") as f:
            f.write(recipe2.dumps(doc))
        profile.save(profile.fake(prof), self.prof)

    def launch(self):
        env = dict(os.environ, ICELAND_LLM_HEALTH_TIMEOUT="10")
        p = subprocess.Popen([sys.executable, "-I", os.path.join(ROOT, "iceland-llm-launch"), "fake2",
                              "--lib", self.lib, "--conf", self.conf, "--profile", self.prof, "--db", self.db,
                              "--port", str(self.port), "--runtime-dir", self.run], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.procs.append(p)
        return p

    def wait_status(self, proc, timeout=30):
        st = os.path.join(self.run, "iceland-llm", "fake2.status.json")
        t0 = time.time()
        while time.time() - t0 < timeout and proc.poll() is None:
            if os.path.exists(st):
                with open(st) as f:
                    return json.load(f)
            time.sleep(0.2)
        return None

    def finish(self, proc):
        proc.send_signal(signal.SIGTERM)
        try:
            _, err = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
        return proc.returncode, err

    def test_fallback_after_forced_failure(self):
        order = [c["engine"] for c in self.doc["candidate"]]
        self.assertEqual(order[:3], ["bmoe-vk", "llama-vk", "bmoe-cpu"])
        self.engine("bmoe-vk", "bmoe-server", FAIL_ENGINE)            # candidate 1 fails at start
        self.engine("llama-vk", "llama-server", OK_ENGINE % "ok")      # candidate 2 runs
        self.engine("bmoe", "bmoe-server", OK_ENGINE % "ok")
        self.write(self.doc)
        p = self.launch()
        st = self.wait_status(p)
        self.assertIsNotNone(st, "launcher ended: %s" % (p.stderr.read() if p.poll() is not None else ""))
        self.assertEqual(st["engine"], "llama-vk")
        self.assertIn("bmoe-vk unavailable: exited rc 1", st["text"])
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % self.port, timeout=5) as r:
            self.assertEqual(r.status, 200)
        rc, err = self.finish(p)
        self.assertFalse(os.path.exists(os.path.join(self.run, "iceland-llm", "fake2.status.json")))
        rows = measured.load_rows(self.db)
        self.assertEqual([(r["engine"], r["outcome"]) for r in rows],
                         [("bmoe-vk", "fail:exited rc 1"), ("llama-vk", "ok")])
        self.assertEqual(rows[1]["tg_tok_s"], 7.5)
        self.assertEqual(rows[1]["model_sha"], self.doc["model"]["sha256"][0])
        for r in rows:   # no prompts / outputs / identifiers
            self.assertFalse(set(json.dumps(r).lower().split('"')) & {"prompt", "hello", " hi", "serial"})

    def test_missing_requirement_skips_without_start(self):
        self.engine("bmoe-vk", "bmoe-server", FAIL_ENGINE)
        self.engine("llama-vk", "llama-server", FAIL_ENGINE)
        self.engine("bmoe", "bmoe-server", OK_ENGINE % "ok")
        self.write(self.doc, prof="no-turnip")
        p = self.launch()
        st = self.wait_status(p)
        self.assertEqual(st["engine"], "bmoe-cpu")
        self.assertIn("not turnip", st["text"])
        self.finish(p)
        self.assertEqual([r["engine"] for r in measured.load_rows(self.db)], ["bmoe-cpu"])   # GPU ones never started

    def test_smoke_failure_falls_back(self):
        self.engine("bmoe-vk", "bmoe-server", OK_ENGINE % "smoke-fail")
        self.engine("llama-vk", "llama-server", OK_ENGINE % "ok")
        self.write(self.doc)
        p = self.launch()
        st = self.wait_status(p)
        self.assertEqual(st["engine"], "llama-vk")
        self.finish(p)
        self.assertEqual(measured.load_rows(self.db)[0]["outcome"], "fail:smoke HTTP 500")

    def test_nothing_starts(self):
        self.write(self.doc)
        p = self.launch()
        _, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 4)
        self.assertIn("no candidate started", err)

    def test_engine_exit_code_passes_through(self):
        self.engine("bmoe-vk", "bmoe-server", OK_ENGINE % "ok")
        self.write(self.doc)
        p = self.launch()
        self.assertEqual(self.wait_status(p)["engine"], "bmoe-vk")
        rc, _ = self.finish(p)
        self.assertNotEqual(rc, 4)

    def test_measured_db_refuses_private_keys(self):
        db = measured.connect(self.db)
        with self.assertRaises(ValueError):
            measured.add(db, engine="x", outcome="ok", prompt="secret")
        with self.assertRaises(ValueError):
            measured.add(db, engine="x", outcome="ok", settings={"serial": "1"})

    def test_adapter_stub_answers_501(self):
        srv = adapter.http.server.ThreadingHTTPServer(("127.0.0.1", self.port),
                                                      adapter.make_handler(adapter.Backend("hexpiston")))
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % self.port, timeout=5) as r:
                self.assertEqual(json.loads(r.read())["engine"], "hexpiston")
            req = urllib.request.Request("http://127.0.0.1:%d/v1/completions" % self.port, data=b'{"prompt":"x"}',
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(cm.exception.code, 501)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
