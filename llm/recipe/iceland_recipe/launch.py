"""Launcher (D6): run a format 2 recipe's candidates in order, with fallback.

For each candidate: requirements against the cached device profile (missing -> skip; unknown -> try), engine
arguments from recipe2, start, wait for /health, a 4-token smoke completion, the memory guard. The first that
passes keeps running under this process (signals are forwarded; our exit code is the engine's). Each attempt
appends one row to measured.db (no prompts, outputs or identifiers). A status file tells the studio what runs:
"running on: GPU (NPU unavailable: no extended maps on this boot)".

    iceland-llm-launch NAME [--lib DIR] [--conf DIR] [--profile PATH] [--db PATH] [--port N] [--runtime-dir DIR]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from . import measured as measmod, profile as profmod, recipe2, registry as regmod

HEALTH_TIMEOUT_S = float(os.environ.get("ICELAND_LLM_HEALTH_TIMEOUT", "900"))   # big models load for minutes
SMOKE_TIMEOUT_S = 120.0
SMOKE = {"prompt": "Hello", "max_tokens": 4, "temperature": 0}
CHIP = {"cpu": "CPU", "gpu": "GPU", "npu": "NPU"}


def log(msg):
    sys.stderr.write("iceland-llm-launch: %s\n" % msg)
    sys.stderr.flush()


def mem_available_gib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1 << 20)
    except OSError:
        pass
    return None


def peak_rss_mib(pid):
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def _get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


DMA_HEAP = "/dev/dma_heap/system"


def npu_heap_ok(path=None):
    """True when this process may allocate from the system DMA heap (group npu, udev rule 64-fastrpc-npu-dma-heap).
    Without it rpcmem falls back to FastRPC's 32-bit window and buffers of a few hundred MiB fail."""
    path = path or os.environ.get("ICELAND_DMA_HEAP", DMA_HEAP)
    try:
        os.close(os.open(path, os.O_RDWR))
        return True
    except OSError:
        return False


def wait_health(proc, port, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return "exited rc %d" % proc.returncode
        try:
            st, _ = _get("http://127.0.0.1:%d/health" % port, 2)
            if st == 200:
                return None
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.25)
    return "no /health after %.0f s" % timeout


def smoke(port):
    """-> (error or None, tg_tok_s or None)."""
    try:
        st, body = _post("http://127.0.0.1:%d/v1/completions" % port, SMOKE, SMOKE_TIMEOUT_S)
    except urllib.error.HTTPError as e:
        return "smoke HTTP %d" % e.code, None
    except (urllib.error.URLError, OSError) as e:
        return "smoke: %s" % getattr(e, "reason", e), None
    try:
        d = json.loads(body)
    except ValueError:
        return "smoke: no JSON", None
    if not d.get("choices"):
        return "smoke: no choices", None
    t = d.get("timings") or {}
    return None, t.get("predicted_per_second")


def stop(proc, grace=20):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class Launcher:
    def __init__(self, name, lib, conf, profile_path, db_path, port, runtime_dir, engines=None,
                 power_profile=None, power_custom=None):
        self.power_profile, self.power_custom = power_profile, power_custom
        self.name, self.lib, self.conf, self.port = name, lib, conf, port
        self.engines = engines or regmod.load()
        self.prof = None
        if profile_path and os.path.exists(profile_path):
            with open(profile_path, encoding="utf-8") as f:
                self.prof = json.load(f)
        self.db_path = db_path
        self.status_path = os.path.join(runtime_dir, "iceland-llm", "%s.status.json" % name)
        self.skipped = []

    def recipe(self):
        with open(os.path.join(self.conf, "recipes", self.name + ".toml"), encoding="utf-8") as f:
            return recipe2.loads(f.read())

    def record(self, eng, cand, doc, outcome, tg=None, rss=None):
        try:
            db = measmod.connect(self.db_path)
            measmod.add(db, recipe=self.name, engine=eng.id, prefill=eng.prefill_chip, decode=eng.decode_chip,
                        model=(doc["model"].get("files") or [""])[0].rsplit("/", 1)[-1],
                        model_sha=(doc["model"].get("sha256") or [""])[0], settings=cand.get("settings") or {},
                        tg_tok_s=tg, rss_mib=rss, outcome=outcome)
            db.close()
        except Exception as e:  # noqa: BLE001 - the measurement log must never stop the engine
            log("measured.db: %s" % e)

    def write_status(self, eng, pid):
        os.makedirs(os.path.dirname(self.status_path), exist_ok=True)
        why = "; ".join("%s unavailable: %s" % (s["engine"], s["why"]) for s in self.skipped)
        st = {"recipe": self.name, "engine": eng.id, "pid": pid, "port": self.port,
              "chips": {"prefill": eng.prefill_chip, "decode": eng.decode_chip},
              "text": "running on: %s%s" % (CHIP[eng.decode_chip], " (%s)" % why if why else ""),
              "skipped": self.skipped, "since": int(time.time())}
        tmp = self.status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, self.status_path)
        log(st["text"])

    def try_candidate(self, doc, i):
        """-> running Popen or None (reason appended to self.skipped)."""
        cand = doc["candidate"][i]
        eng = self.engines.get(cand["engine"])
        if eng is None:
            self.skipped.append({"engine": cand["engine"], "why": "not in the registry"})
            return None, None
        if self.prof is not None:
            miss = []
            for r in eng.requires:
                st, why = profmod.requirement(self.prof, r)
                if st == "missing":
                    miss.append(why)
            if miss:
                self.skipped.append({"engine": eng.id, "why": "; ".join(miss)})
                log("skip %s: %s" % (eng.id, "; ".join(miss)))
                return None, eng
        try:
            eng, args, env_add = recipe2.candidate_args(doc, i, port=self.port, engines=self.engines,
                                                        power_profile=self.power_profile,
                                                        power_custom=self.power_custom)
        except recipe2.RecipeError as e:
            self.skipped.append({"engine": eng.id, "why": str(e)})
            log("skip %s: %s" % (eng.id, e))
            return None, eng
        if "GGML_HEXAGON_OPPOLL" in env_add and not npu_heap_ok():
            why = "NPU memory heap %s not accessible (user not in group npu?)" % DMA_HEAP
            self.skipped.append({"engine": eng.id, "why": why})
            log("skip %s: %s" % (eng.id, why))
            return None, eng
        d = os.path.join(self.lib, "bin", eng.bin_dir)
        exe = os.path.join(d, eng.binary)
        if not os.access(exe, os.X_OK):
            self.skipped.append({"engine": eng.id, "why": "not installed (%s)" % exe})
            log("skip %s: not installed" % eng.id)
            return None, eng
        g = doc.get("guards") or {}
        ma = mem_available_gib()
        if ma is not None and ma < g.get("min_mem_available_gib", 2.0):
            self.skipped.append({"engine": eng.id, "why": "MemAvailable %.1f GiB below the guard" % ma})
            return None, eng
        env = dict(os.environ)
        env.update(env_add)
        env["LD_LIBRARY_PATH"] = d + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        log("start %s: %s %s" % (eng.id, eng.binary, " ".join(args)))
        proc = subprocess.Popen([exe] + args, env=env)
        err = wait_health(proc, self.port, HEALTH_TIMEOUT_S)
        tg = None
        if not err:
            err, tg = smoke(self.port)
        if not err:
            ma = mem_available_gib()
            if ma is not None and ma < g.get("min_mem_available_gib", 2.0):
                err = "guard: MemAvailable %.1f GiB after load" % ma
        rss = peak_rss_mib(proc.pid)
        if err:
            stop(proc)
            self.skipped.append({"engine": eng.id, "why": err})
            self.record(eng, cand, doc, "fail:" + err, rss=rss)
            log("fail %s: %s" % (eng.id, err))
            return None, eng
        self.record(eng, cand, doc, "ok", tg=tg, rss=rss)
        return proc, eng

    def run(self):
        doc = self.recipe()
        if recipe2.version(doc) != 2:
            log("not a format 2 recipe")
            return 2
        errs = recipe2.validate(doc, self.engines)
        if errs:
            log("recipe invalid: " + "; ".join(errs))
            return 3
        for i in range(len(doc["candidate"])):
            proc, eng = self.try_candidate(doc, i)
            if proc is None:
                continue

            def fwd(sig, _frame):
                if proc.poll() is None:
                    proc.send_signal(sig)
            for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(s, fwd)
            self.write_status(eng, proc.pid)
            rc = proc.wait()
            try:
                os.remove(self.status_path)
            except OSError:
                pass
            return rc if rc >= 0 else 128 - rc
        log("no candidate started: " + "; ".join("%s: %s" % (s["engine"], s["why"]) for s in self.skipped))
        return 4


def main(argv=None):
    home = os.path.expanduser("~")
    p = argparse.ArgumentParser(prog="iceland-llm-launch")
    p.add_argument("name")
    p.add_argument("--lib", default=os.environ.get("ICELAND_LLM_LIB", os.path.join(home, ".local/lib/iceland-llm")))
    p.add_argument("--conf", default=os.environ.get("ICELAND_LLM_CONF", os.path.join(home, ".config/iceland-llm")))
    p.add_argument("--profile", default=os.path.join(home, ".cache/iceland-llm/profile.json"))
    p.add_argument("--db", default=measmod.DEFAULT_PATH)
    p.add_argument("--port", type=int, default=int(os.environ.get("ENGINE_PORT", "8765")))
    p.add_argument("--power", default=os.environ.get("ICELAND_LLM_POWER", "everyday"),
                   help="everyday (default), performance or custom")
    p.add_argument("--power-custom", default=None, help="JSON file with the custom knobs (and base)")
    p.add_argument("--runtime-dir", default=os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
    a = p.parse_args(argv)
    if not all(c.isalnum() or c in "._+-" for c in a.name):
        log("bad recipe name")
        return 2
    custom = None
    if a.power_custom:
        with open(a.power_custom, encoding="utf-8") as f:
            custom = json.load(f)
    return Launcher(a.name, a.lib, a.conf, a.profile, a.db, a.port, a.runtime_dir,
                    power_profile=a.power, power_custom=custom).run()


if __name__ == "__main__":
    sys.exit(main())
