"""SQLite persistence backend and schema migrations for infertop history."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from infertop import runtime
from infertop.storage.base import SCHEMA_VERSION as SCHEMA_VERSION
from infertop.storage.base import encoded as encoded
from infertop.storage.base import upgrade_legacy as upgrade_legacy

_DB_CACHE: dict[str, Any] = {}


def clear_db_cache():
    _DB_CACHE.clear()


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


class SQLiteStorage:
    """SQLite backend; the database file is the only state."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        self._ready = False

    def close(self):
        return None

    def schema_version(self) -> int:
        if not self.path.is_file():
            return 0
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
                row = conn.execute("PRAGMA user_version").fetchone()
                return int(row[0]) if row else 0
        except sqlite3.Error:
            return 0

    def migrate(self) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=15)) as conn, conn:
            migrated = initialize(conn)
        self._ready = True
        clear_db_cache()
        return migrated

    def _ensure(self):
        if not self._ready:
            self.migrate()

    def read_runs(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        path = self.path.resolve()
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

    def raw_rows(self) -> list[tuple[str, int, str]]:
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
            return [
                (str(run_id), int(stamp), str(payload))
                for run_id, stamp, payload in conn.execute(
                    "SELECT run_id, meta_mtime_ns, payload FROM runs ORDER BY run_id"
                )
            ]

    def stamps(self) -> dict[str, int]:
        self._ensure()
        with closing(sqlite3.connect(self.path, timeout=15)) as conn:
            return {str(run_id): int(stamp) for run_id, stamp in conn.execute("SELECT run_id, meta_mtime_ns FROM runs")}

    def get_stamp(self, run_id: str) -> int | None:
        self._ensure()
        with closing(sqlite3.connect(self.path, timeout=15)) as conn:
            row = conn.execute("SELECT meta_mtime_ns FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return int(row[0]) if row else None

    def upsert_run(
        self,
        run_id: str,
        meta_mtime_ns: int,
        payload: str,
        *,
        require_stamp: int | None = None,
    ) -> int:
        self._ensure()
        with closing(sqlite3.connect(self.path, timeout=15)) as conn, conn:
            if require_stamp is None:
                cursor = conn.execute(
                    """INSERT INTO runs VALUES (?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        meta_mtime_ns=excluded.meta_mtime_ns, payload=excluded.payload
                    WHERE excluded.meta_mtime_ns >= runs.meta_mtime_ns
                    AND runs.payload != excluded.payload""",
                    (run_id, meta_mtime_ns, payload),
                )
            else:
                cursor = conn.execute(
                    """INSERT INTO runs VALUES (?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET payload=excluded.payload
                    WHERE runs.meta_mtime_ns = ? AND runs.payload != excluded.payload""",
                    (run_id, meta_mtime_ns, payload, require_stamp),
                )
            updated = cursor.rowcount
        clear_db_cache()
        return updated

    def upsert_many(self, entries: list[tuple[str, int, str]]) -> int:
        self._ensure()
        updated = 0
        with closing(sqlite3.connect(self.path, timeout=15)) as conn, conn:
            for run_id, meta_mtime_ns, payload in entries:
                cursor = conn.execute(
                    """INSERT INTO runs VALUES (?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        meta_mtime_ns=excluded.meta_mtime_ns, payload=excluded.payload
                    WHERE excluded.meta_mtime_ns >= runs.meta_mtime_ns
                    AND runs.payload != excluded.payload""",
                    (run_id, meta_mtime_ns, payload),
                )
                updated += cursor.rowcount
        clear_db_cache()
        return updated


def read_runs(db):
    return SQLiteStorage(db).read_runs()


def db_path(value=None):
    if value:
        return Path(value).expanduser()
    settings = runtime.settings()
    if settings.db is not None:
        return Path(settings.db).expanduser()
    data_dir = settings.data_dir
    if data_dir is None:
        raise ValueError("history database path is not configured (use --db, config db or data_dir)")
    return Path(data_dir) / "history.db"
