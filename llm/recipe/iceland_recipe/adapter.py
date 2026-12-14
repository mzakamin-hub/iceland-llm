"""Adapter stub (D6) for CLI-only engines (registry api = "adapter": hexpiston, qwen4-engine).

It gives such an engine the same local endpoint as the others: GET /health, POST /v1/completions and
/v1/chat/completions on 127.0.0.1. The engine side (one long-lived CLI process fed prompt by prompt) is written
with each port; until then every completion answers 501 "engine not built", so the launcher falls back.

    python3 -m iceland_recipe.adapter ENGINE_ID --port N
"""
import argparse
import http.server
import json
import sys


class Backend:
    """One long-lived engine process. The port of each engine fills in start() and complete()."""

    def __init__(self, engine_id):
        self.engine_id = engine_id
        self.ready = False

    def start(self):
        return False

    def complete(self, prompt, max_tokens, temperature):
        raise NotImplementedError("%s: engine not built" % self.engine_id)


def make_handler(backend):
    class H(http.server.BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "engine": backend.engine_id, "ready": backend.ready})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 4 << 20:
                return self._send(413, {"error": "request too large"})
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad JSON"})
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                return self._send(404, {"error": "not found"})
            prompt = req.get("prompt") or ""
            try:
                text = backend.complete(prompt, int(req.get("max_tokens") or 16), float(req.get("temperature") or 0))
            except NotImplementedError as e:
                return self._send(501, {"error": str(e)})
            self._send(200, {"choices": [{"text": text, "index": 0}]})

        def log_message(self, *a):
            pass
    return H


def main(argv=None):
    p = argparse.ArgumentParser(prog="iceland-llm-adapter")
    p.add_argument("engine")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args(argv)
    b = Backend(a.engine)
    b.start()
    http.server.ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(b)).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
