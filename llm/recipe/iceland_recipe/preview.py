"""Studio browser preview (D7): the HF browser's screens as one static HTML page, rendered from the same JSON
the CLI gives the studio (`bundle()`), until the Kirigami app exists. Every string from a model header or repo
is escaped: header text is data, never markup.

Screens: 1 Find (shelves), 2 Recommendation, 3 Model card (file x engine), 4 How to run (files, recipe, engine
order, settings, what is missing on this tablet, first load), 5 Assumptions (profile values still defaults).
"""
import html

from . import choose, plan2, profile as profmod, recipe2
from .model import GIB

SHELVES = [("coding", "Coding"), ("chat", "Daily chat"), ("vision", "Vision"), ("small", "Small and fast")]
SETTING_HELP = {
    "ctx": "context: tokens of the conversation the model keeps in view",
    "kv": "type of the stored attention keys/values (q8_0 halves f16's memory; f16 is exact)",
    "spec": "drafting: guesses several tokens and checks them in one pass (same answer)",
    "threads": "CPU threads that compute",
    "io_threads": "parallel flash reads for missed experts",
    "cache_mb": "RAM that keeps experts once read (MiB)",
    "stream": "how experts are read from flash",
    "device_cache_mb": "experts kept in GPU-visible memory and computed there (MiB)",
    "devices": "compute devices beside the CPU",
    "load_mode": "how the file is read at load (dio = direct I/O, no page cache)",
    "gpu_layers": "layers held on the GPU",
    "cpu_moe": "expert weights stay on the host; the cache below holds the hot ones on the GPU",
    "moe_cache_mib": "GPU cache for MoE experts (MiB)",
    "device": "the accelerator that runs the layers",
    "expert_cache_mb": "the engine's own expert cache (MiB)",
}
STATUS_WORD = {"ok": "runs", "partial": "runs (part on CPU)", "missing": "not yet", "no": "no"}


def e(x):
    return html.escape("" if x is None else str(x), quote=True)


def bundle(cards, prof, use, floor, shards_by_file, engines, top=3, measured=None):
    """Everything the screens show, as JSON-able data."""
    rec = choose.recommend(cards, prof, top=top)
    sheet = None
    if rec["recommended"]:
        c = rec["recommended"][0]
        sheet = how_to_run(c, prof, engines, shards_by_file.get(c["file"]) or [])
    assumed = sorted(k for k, f in prof["fields"].items() if f["source"] in ("default", "unknown"))
    return {"use": use, "floor": floor, "profile": prof.get("name", ""), "assumed": assumed,
            "free_gib": profmod.value(prof, "disk.free_gib"), "shelves": SHELVES, "recommend": rec, "sheet": sheet}


def how_to_run(card, prof, engines, shards):
    rows = [r for r in card["rows"] if r["status"] != "no" and r.get("settings")]
    free = profmod.value(prof, "disk.free_gib", 0.0)
    storage = profmod.value(prof, "storage.seq_gbs", 2.3)
    # first load: the resident part (dense + tables) read once at the sequential rate, plus engine start-up
    first_load_s = round(card["dense_gib"] * GIB / (storage * 1e9) + 5, 0)
    cands = []
    for r in rows:
        eng = engines[r["engine"]]
        cands.append({"engine": r["engine"], "chips": r["chips"], "status": r["status"], "why": r.get("why") or "",
                      "tok_s": (r.get("estimate") or {}).get("tok_s"), "source": (r.get("estimate") or {}).get("source"),
                      "settings": r["settings"], "requires": list(eng.requires),
                      "requires_state": r.get("requires") or {}})
    doc = {"recipe": {"format": 2, "name": "preview", "use": card["use"], "quality_floor": card["floor"]},
           "model": {"files": [s.get("path", "") for s in shards], "sha256": [s.get("sha256") or "" for s in shards],
                     "quant": card["quant"], "quality": card["quality"]},
           "candidate": [{"engine": c["engine"], "requires": c["requires"], "settings": c["settings"],
                          "estimate_tok_s": c["tok_s"] or [0.0, 0.0]} for c in cands[:4]],
           "guards": dict(recipe2.DEFAULT_GUARDS), "measured": {}}
    missing = [{"engine": c["engine"], "why": c["why"]} for c in cands if c["status"] == "missing"]
    return {"file": card["file"], "repo": card["repo"], "files": shards, "size_gib": card["size_gib"],
            "free_after_gib": round(free - card["size_gib"], 1), "candidates": cands, "recipe_text": recipe2.dumps(doc),
            "missing": missing, "first_load_s": first_load_s, "storage_gbs": storage}


CSS = """
:root{--bg:#fbfaf8;--fg:#1d1d1f;--mute:#6b6b70;--line:#e3e1dc;--card:#fff;--ok:#1f7a4d;--part:#8a6100;--miss:#2f5fa7;--no:#9b2c2c;--accent:#2f5fa7}
@media (prefers-color-scheme:dark){:root{--bg:#151517;--fg:#ececef;--mute:#9a9aa2;--line:#2c2c31;--card:#1d1d20;--ok:#5cc28f;--part:#e0b040;--miss:#7fa7e8;--no:#e57d7d;--accent:#7fa7e8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 20px 60px}h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:36px 0 10px}
.sub{color:var(--mute);margin:0 0 18px}.screen{border-top:1px solid var(--line);padding-top:6px}
.shelves{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}.shelf{border:1px solid var(--line);border-radius:999px;padding:5px 14px;background:var(--card)}
.shelf.on{border-color:var(--accent);color:var(--accent);font-weight:600}.search{width:100%;max-width:520px;padding:8px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
.rec{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:10px 0}
.rec b{font-size:15px}.why{color:var(--mute);font-size:14px}.repo{color:var(--mute);font-size:13px}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:14px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mute);font-weight:600;font-size:12.5px}
td.num{font-variant-numeric:tabular-nums;white-space:nowrap}.st{font-weight:600;white-space:nowrap}
.ok{color:var(--ok)}.partial{color:var(--part)}.missing{color:var(--miss)}.no{color:var(--no)}
pre{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;overflow:auto;font-size:12.5px}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:4px 14px;font-size:14px}.kv dt{color:var(--mute)}.kv dd{margin:0}
.tag{display:inline-block;font-size:12px;border:1px solid var(--line);border-radius:6px;padding:0 6px;margin-left:6px;color:var(--mute)}
.note{color:var(--mute);font-size:13px}
"""


def _range(t):
    if not t:
        return "-"
    return ("%.1f" % t[0]) if abs(t[1] - t[0]) < 0.05 else ("%.1f-%.1f" % (t[0], t[1]))


def render(b):
    r = b["recommend"]
    out = ["<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
           "content=\"width=device-width,initial-scale=1\"><title>iceland-llm studio: model browser (preview)</title>"
           "<style>%s</style></head><body><main>" % CSS]
    out.append("<h1>Model browser</h1><p class=\"sub\">Preview of the studio screens from recorded headers. "
               "Device profile: %s. Use: %s. Quality floor: %s. Nothing is downloaded from this page.</p>"
               % (e(b["profile"]), e(b["use"]), e(b["floor"])))
    # 1 find
    out.append("<section class=\"screen\" id=\"find\"><h2>1. Find</h2>"
               "<input class=\"search\" placeholder=\"Search Hugging Face models\" aria-label=\"Search\">"
               "<div class=\"shelves\">%s</div></section>"
               % "".join("<span class=\"shelf%s\">%s</span>" % (" on" if k == b["use"] else "", e(v)) for k, v in b["shelves"]))
    # 2 recommendation
    out.append("<section class=\"screen\" id=\"recommend\"><h2>2. Recommended for %s</h2>"
               "<p class=\"note\">%d files assessed, %.0f GiB free on the tablet. Ranked by the best speed that runs "
               "today, then by how many engines can read the file.</p>" % (e(b["use"]), r["considered"], r["free_gib"]))
    for i, c in enumerate(r["recommended"], 1):
        out.append("<div class=\"rec\"><b>%d. %s</b><span class=\"tag\">%s</span><div class=\"repo\">%s</div>"
                   "<div class=\"why\">%s</div></div>" % (i, e(c["file"]), e(c["quality"]), e(c["repo"]), e(c["reason"])))
    refused = {}
    for c in r["refused"]:
        refused.setdefault(c["refused"].split(":")[0], []).append(c["file"])
    if refused:
        out.append("<p class=\"note\">Not recommended: %s.</p>" % "; ".join(
            "%s (%d)" % (e(k), len(v)) for k, v in sorted(refused.items(), key=lambda kv: -len(kv[1]))))
    out.append("</section>")
    # 3 model cards
    out.append("<section class=\"screen\" id=\"cards\"><h2>3. Model cards</h2>")
    for c in r["recommended"]:
        out.append("<h3>%s <span class=\"tag\">%s %s</span><span class=\"tag\">%.1f GiB</span>"
                   "<span class=\"tag\">%s (%s)</span></h3>" % (e(c["file"]), e(c["arch"]), e(c["quant"]), c["size_gib"],
                                                               e(c["quality"]), e(c["quality_source"])))
        out.append("<table><thead><tr><th>Engine</th><th>Chips</th><th>Status</th><th>tok/s</th><th>Source</th>"
                   "<th>Why / what is missing</th></tr></thead><tbody>")
        for row in c["rows"]:
            est = row.get("estimate") or {}
            out.append("<tr data-engine=\"%s\" data-status=\"%s\"><td>%s</td><td>%s</td><td class=\"st %s\">%s</td>"
                       "<td class=\"num\">%s</td><td>%s</td><td>%s</td></tr>" % (
                           e(row["engine"]), e(row["status"]), e(row["engine"]), e(row["chips"]), e(row["status"]),
                           e(STATUS_WORD[row["status"]]), e(_range(est.get("tok_s"))), e(est.get("source") or ""),
                           e(row.get("why") or "")))
        out.append("</tbody></table>")
    out.append("</section>")
    # 4 how to run
    s = b["sheet"]
    if s:
        out.append("<section class=\"screen\" id=\"howto\"><h2>4. How to run: %s</h2>" % e(s["file"]))
        out.append("<dl class=\"kv\"><dt>Download</dt><dd>%s</dd><dt>Disk</dt><dd>%.1f GiB; %.1f GiB free after</dd>"
                   "<dt>First load</dt><dd>about %.0f s (resident part read at %.2f GB/s), then the cache warms</dd></dl>"
                   % ("<br>".join("%s &middot; %.2f GiB &middot; <code>%s</code>" % (e(f.get("path")), (f.get("size") or 0) / GIB,
                                                                                     e((f.get("sha256") or "")[:16] + "...")) for f in s["files"]) or "-",
                      s["size_gib"], s["free_after_gib"], s["first_load_s"], s["storage_gbs"]))
        out.append("<h3>Engine order</h3><table><thead><tr><th>#</th><th>Engine</th><th>Chips</th><th>tok/s</th>"
                   "<th>Status on this tablet</th></tr></thead><tbody>")
        for i, c in enumerate(s["candidates"], 1):
            out.append("<tr><td>%d</td><td>%s</td><td>%s</td><td class=\"num\">%s</td><td class=\"st %s\">%s%s</td></tr>"
                       % (i, e(c["engine"]), e(c["chips"]), e(_range(c["tok_s"])), e(c["status"]), e(STATUS_WORD[c["status"]]),
                          (": " + e(c["why"])) if c["why"] else ""))
        out.append("</tbody></table><p class=\"note\">The launcher starts the first engine that passes its checks and "
                   "falls back to the next one on failure.</p>")
        first = s["candidates"][0] if s["candidates"] else None
        if first:
            out.append("<h3>Settings (%s)</h3><dl class=\"kv\">%s</dl>" % (e(first["engine"]), "".join(
                "<dt>%s = %s</dt><dd>%s</dd>" % (e(k), e(v), e(SETTING_HELP.get(k, ""))) for k, v in first["settings"].items())))
        if s["missing"]:
            out.append("<h3>What is missing on this tablet</h3><ul>%s</ul>" % "".join(
                "<li><b>%s</b>: %s</li>" % (e(m["engine"]), e(m["why"])) for m in s["missing"]))
        out.append("<h3>Recipe (format 2)</h3><pre>%s</pre></section>" % e(s["recipe_text"]))
    # 5 assumptions
    out.append("<section class=\"screen\" id=\"assumed\"><h2>5. Assumptions</h2><p class=\"note\">Profile values that are "
               "still defaults or not probed; estimates become measurements after the tablet runs: %s.</p></section>"
               % e(", ".join(b["assumed"]) or "none"))
    out.append("</main></body></html>")
    return "\n".join(out)
