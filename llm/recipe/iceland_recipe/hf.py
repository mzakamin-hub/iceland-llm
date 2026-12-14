"""Hugging Face Hub access: search, model info, file tree and GGUF headers by HTTP range reads.

No download beyond the header bytes. The token (only needed for gated repos) is read from the
environment variable HF_TOKEN or from KWallet / the Secret Service; it is never printed or logged.
"""
import gzip
import json
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request

from . import gguf

API = os.environ.get("ICELAND_HF_ENDPOINT", "https://huggingface.co")
UA = "iceland-recipe/0.1"
SPLIT_RE = re.compile(r"^(?P<base>.*)-(?P<i>\d{5})-of-(?P<n>\d{5})\.gguf$")


def _token():
    t = os.environ.get("HF_TOKEN")
    if t:
        return t.strip()
    for cmd in (["kwallet-query", "-r", "huggingface-token", "kdewallet", "-f", "iceland-llm"],
                ["secret-tool", "lookup", "service", "huggingface", "user", "iceland-llm"]):
        if shutil.which(cmd[0]):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            except (OSError, subprocess.SubprocessError):
                continue
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
    return None


def _request(url, headers=None, use_token=False):
    h = {"User-Agent": UA}
    if headers:
        h.update(headers)
    if use_token:
        tok = _token()
        if tok:
            h["Authorization"] = "Bearer " + tok
    return urllib.request.Request(url, headers=h)


def get_json(path, use_token=False):
    with urllib.request.urlopen(_request(API + path, use_token=use_token), timeout=30) as r:
        return json.load(r)


def search(query, limit=20, gguf_only=True):
    q = {"search": query, "limit": str(limit), "sort": "downloads", "direction": "-1"}
    if gguf_only:
        q["filter"] = "gguf"
    return [{"id": m["id"], "downloads": m.get("downloads"), "likes": m.get("likes"),
             "updated": m.get("lastModified")}
            for m in get_json("/api/models?" + urllib.parse.urlencode(q))]


def model_info(repo, revision=None):
    path = "/api/models/%s" % repo
    if revision:
        path += "/revision/%s" % revision
    info = get_json(path + "?expand[]=gguf&expand[]=gated&expand[]=cardData&expand[]=sha", use_token=True)
    card = info.get("cardData") or {}
    return {"repo": repo, "sha": info.get("sha"), "gated": info.get("gated"),
            "license": card.get("license"), "base_model": card.get("base_model"),
            "gguf": {k: v for k, v in (info.get("gguf") or {}).items() if k != "chat_template"}}


def gguf_files(repo, revision="main"):
    """GGUF files grouped into models: a split set (-0000i-of-0000n) is one entry with its shards."""
    tree = get_json("/api/models/%s/tree/%s?recursive=true" % (repo, revision), use_token=True)
    groups = {}
    for f in tree:
        p = f.get("path", "")
        if not p.endswith(".gguf"):
            continue
        lfs = f.get("lfs") or {}
        shard = {"path": p, "size": f.get("size") or lfs.get("size"), "sha256": lfs.get("oid")}
        m = SPLIT_RE.match(p)
        key = m.group("base") if m else p[:-5]
        groups.setdefault(key, []).append(shard)
    out = []
    for key, shards in sorted(groups.items()):
        shards.sort(key=lambda s: s["path"])
        out.append({"name": key, "shards": shards, "size": sum(s["size"] or 0 for s in shards),
                    "kind": "mmproj" if "mmproj" in key.lower() else "model"})
    return out


def resolve_url(repo, path, revision="main"):
    return "%s/%s/resolve/%s/%s" % (API, repo, revision, urllib.parse.quote(path))


class RangeFetch:
    """fetch(start, n) over HTTP Range requests; counts the bytes fetched."""

    def __init__(self, url):
        self.url, self.fetched = url, 0

    def __call__(self, start, n):
        req = _request(self.url, {"Range": "bytes=%d-%d" % (start, start + n - 1)}, use_token=True)
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:
                raise gguf.GGUFError("server ignored the Range request (status %d)" % r.status)
            b = r.read()
        self.fetched += len(b)
        return b


def header(repo, path, revision="main", size=None):
    f = RangeFetch(resolve_url(repo, path, revision))
    h = gguf.parse(f)
    h.fetched = f.fetched
    if size:
        h.set_file_size(size)
    return h


def record(repo, entry, revision, out_path):
    """Record the header bytes of every shard (gzip + JSON sidecar) for offline tests and planning."""
    shards = []
    blobs = []
    for s in entry["shards"]:
        h = header(repo, s["path"], revision)
        blobs.append(h.raw)
        shards.append({"path": s["path"], "size": s["size"], "sha256": s["sha256"], "header_len": len(h.raw)})
    meta = {"repo": repo, "revision": revision, "name": entry["name"], "shards": shards}
    with gzip.open(out_path, "wb") as g:
        g.write(json.dumps(meta).encode() + b"\n")
        for b in blobs:
            g.write(b)
    return meta


def load_recorded(path):
    """-> (meta, [Header per shard]) from a file written by record()."""
    with gzip.open(path, "rb") as g:
        data = g.read()
    nl = data.index(b"\n")
    meta = json.loads(data[:nl])
    pos = nl + 1
    hdrs = []
    for s in meta["shards"]:
        blob = data[pos:pos + s["header_len"]]
        pos += s["header_len"]
        h = gguf.parse_bytes(blob)
        if s.get("size"):
            h.set_file_size(s["size"])
        hdrs.append(h)
    return meta, hdrs
