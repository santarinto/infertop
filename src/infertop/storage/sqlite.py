"""SQLite persistence primitives and schema migrations for infertop history."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from infertop import runtime
from infertop.sources import history_parse

SCHEMA_VERSION = 2
_DB_CACHE: dict[str, Any] = {}


def clear_db_cache():
    _DB_CACHE.clear()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def upgrade_legacy(record):
    if "source_path" in record:
        return record
    name = record["run_id"]
    record.update(source="legacy", source_path=f"{name}/meta.json", protocol=history_parse.protocol(record["protocol"]))
    for point in record["measurements"]:
        point.update(
            source="legacy", source_path=f"{name}/{point['source']}", protocol=history_parse.protocol(point["protocol"])
        )
    for gate in record["gate_stages"]:
        gate.update(source="legacy", source_path=f"{name}/checkpoints.log")
    for verification in record["verifications"]:
        verification.update(source="legacy", source_path=f"{name}/{verification['source']}")
    return record


def initialize(conn):
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return 0
    conn.execute("BEGIN IMMEDIATE")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return 0
    if version not in (0, 1):
        raise sqlite3.DatabaseError(f"unsupported infertop database version {version}")
    conn.execute("""CREATE TABLE IF NOT EXISTS runs(
        run_id TEXT PRIMARY KEY,
        meta_mtime_ns INTEGER NOT NULL,
        payload TEXT NOT NULL
    )""")
    records = conn.execute("SELECT run_id, payload FROM runs").fetchall()
    conn.executemany(
        "UPDATE runs SET payload=? WHERE run_id=?",
        [(encoded(upgrade_legacy(json.loads(payload))), name) for name, payload in records],
    )
    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    return len(records)


def read_runs(db):
    if not db.is_file():
        return []
    path = db.resolve()
    try:
        info = path.stat()
    except OSError:
        return []
    key = (str(path), info.st_ino, info.st_mtime_ns, info.st_size)
    cached = _DB_CACHE.get(str(path))
    if cached and cached[0] == key:
        return cached[1]
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
        runs = [upgrade_legacy(json.loads(payload)) for (payload,) in conn.execute("SELECT payload FROM runs")]
    _DB_CACHE[str(path)] = (key, runs)
    return runs


def db_path(value=None):
    if value:
        return Path(value).expanduser()
    configured = runtime.settings().db
    if configured is None:
        raise ValueError("history database path is not configured (use --db or config db)")
    return Path(configured).expanduser()
