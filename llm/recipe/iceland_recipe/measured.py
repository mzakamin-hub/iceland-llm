"""measured.db (D6): one row per engine run, on the tablet only (owner, 14 Dec: never exported or published).

Holds: date, recipe name, engine, chips, the model's first-file sha256 and name, settings, tok/s, peak RSS,
max temperature, greedy match, outcome. Never prompts, outputs, or device identifiers (serial, MACs, boot id).
"""
import datetime
import json
import os
import sqlite3

DEFAULT_PATH = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
                            "iceland-llm", "measured.db")
COLUMNS = ("date", "recipe", "engine", "prefill", "decode", "model", "model_sha", "settings", "tg_tok_s",
           "pp_tok_s", "rss_mib", "temp_max_c", "greedy_match", "outcome")
_SCHEMA = """CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, date TEXT NOT NULL, recipe TEXT, engine TEXT NOT NULL, prefill TEXT, decode TEXT,
  model TEXT, model_sha TEXT, settings TEXT, tg_tok_s REAL, pp_tok_s REAL, rss_mib REAL, temp_max_c REAL,
  greedy_match INTEGER, outcome TEXT NOT NULL)"""
_FORBIDDEN_KEYS = ("prompt", "output", "content", "serial", "mac", "ssid", "boot_id", "address", "messages")


def connect(path=DEFAULT_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    db = sqlite3.connect(path)
    db.execute(_SCHEMA)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return db


def add(db, **row):
    bad = [k for k in row if k not in COLUMNS]
    if bad:
        raise ValueError("measured.db has no column %s" % bad)
    s = row.get("settings")
    if isinstance(s, dict):
        if any(k in _FORBIDDEN_KEYS for k in s):
            raise ValueError("settings may not hold %s" % [k for k in s if k in _FORBIDDEN_KEYS])
        row["settings"] = json.dumps(s, sort_keys=True)
    row.setdefault("date", datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat())
    if "greedy_match" in row and row["greedy_match"] is not None:
        row["greedy_match"] = int(bool(row["greedy_match"]))
    keys = sorted(row)
    db.execute("INSERT INTO runs (%s) VALUES (%s)" % (",".join(keys), ",".join("?" * len(keys))),
               [row[k] for k in keys])
    db.commit()


def rows(db, engine=None):
    q = "SELECT %s FROM runs" % ",".join(COLUMNS)
    args = []
    if engine:
        q += " WHERE engine = ?"
        args.append(engine)
    out = []
    for r in db.execute(q + " ORDER BY date", args):
        d = dict(zip(COLUMNS, r))
        if d["settings"]:
            d["settings"] = json.loads(d["settings"])
        out.append(d)
    return out


def load_rows(path):
    if not path or not os.path.exists(path):
        return []
    db = connect(path)
    try:
        return rows(db)
    finally:
        db.close()
