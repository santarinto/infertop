"""Optional PostgreSQL backend using psycopg 3 and JSONB payloads."""

import configparser
import json
import os
import re
from pathlib import Path

from infertop.config import validate_postgres_dsn, validate_postgres_service
from infertop.storage.base import SCHEMA_VERSION, encoded, upgrade_legacy

TABLE_SQL = """CREATE TABLE IF NOT EXISTS runs(
    run_id TEXT PRIMARY KEY,
    meta_mtime_ns BIGINT NOT NULL,
    payload JSONB NOT NULL
)"""
COMMENT_SQL = f"COMMENT ON TABLE runs IS 'infertop schema_version={SCHEMA_VERSION}'"
VERSION_RE = re.compile(r"infertop schema_version=(\d+)")


def service_file_paths():
    explicit = os.getenv("PGSERVICEFILE")
    if explicit:
        return [Path(explicit).expanduser()]
    paths = [Path.home() / ".pg_service.conf"]
    sysconf = os.getenv("PGSYSCONFDIR")
    if sysconf:
        paths.append(Path(sysconf) / "pg_service.conf")
    return paths


def resolve_service(service):
    """Expand a libpq service section into conninfo options."""
    for path in service_file_paths():
        if not path.is_file():
            continue
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read(path, encoding="utf-8")
        except (OSError, configparser.Error):
            continue
        if not parser.has_section(service):
            continue
        options = dict(parser.items(service))
        if "password" in options:
            raise ValueError("PostgreSQL password must come from ~/.pgpass or PGPASSWORD, not pg_service.conf")
        return options
    return None


def conninfo_from_service_options(options):
    def quote(value):
        return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"

    return " ".join(f"{key}={quote(value)}" for key, value in options.items())


class PostgresStorage:
    """Thin psycopg 3 backend; the schema is one runs table with JSONB payload."""

    def __init__(self, dsn=None, service=None):
        if dsn and service:
            raise ValueError("specify either postgres DSN or service name, not both")
        if dsn:
            validate_postgres_dsn(dsn)
            self.conninfo = dsn
        elif service:
            validate_postgres_service(service)
            options = resolve_service(service)
            self.conninfo = conninfo_from_service_options(options) if options else f"service={service}"
        else:
            raise ValueError("postgres storage requires a DSN or libpq service name")
        self._psycopg = None
        self._ready = False

    def _driver(self):
        if self._psycopg is None:
            try:
                import psycopg
            except ImportError as error:
                raise RuntimeError(
                    "PostgreSQL storage requires psycopg 3; install with: pip install 'infertop[postgres]'"
                ) from error
            self._psycopg = psycopg
        return self._psycopg

    def _connect(self):
        return self._driver().connect(self.conninfo)

    def close(self):
        return None

    def _table_version(self, conn):
        exists = conn.execute("SELECT to_regclass('runs')").fetchone()[0]
        if exists is None:
            return 0, False
        description = conn.execute("SELECT obj_description('runs'::regclass, 'pg_class')").fetchone()[0] or ""
        match = VERSION_RE.search(description)
        return (int(match[1]) if match else 0), True

    def schema_version(self) -> int:
        with self._connect() as conn:
            version, _exists = self._table_version(conn)
            return version

    def migrate(self) -> int:
        with self._connect() as conn:
            version, exists = self._table_version(conn)
            if not exists:
                conn.execute(TABLE_SQL)
                conn.execute(COMMENT_SQL)
                self._ready = True
                return 0
            if version == SCHEMA_VERSION:
                self._ready = True
                return 0
            if version not in (0, 1):
                raise ValueError(f"unsupported infertop database version {version}")
            rows = conn.execute("SELECT run_id, payload::text FROM runs").fetchall()
            conn.executemany(
                "UPDATE runs SET payload=%s::jsonb WHERE run_id=%s",
                [(encoded(upgrade_legacy(json.loads(payload))), run_id) for run_id, payload in rows],
            )
            conn.execute(COMMENT_SQL)
        self._ready = True
        return len(rows)

    def _ensure(self):
        if not self._ready:
            self.migrate()

    def read_runs(self):
        with self._connect() as conn:
            rows = conn.execute("SELECT payload::text FROM runs")
            return [upgrade_legacy(json.loads(payload)) for (payload,) in rows]

    def raw_rows(self):
        with self._connect() as conn:
            return [
                (str(run_id), int(stamp), str(payload))
                for run_id, stamp, payload in conn.execute(
                    "SELECT run_id, meta_mtime_ns, payload::text FROM runs ORDER BY run_id"
                )
            ]

    def stamps(self):
        self._ensure()
        with self._connect() as conn:
            return {
                str(run_id): int(stamp)
                for run_id, stamp in conn.execute("SELECT run_id, meta_mtime_ns FROM runs")
            }

    def get_stamp(self, run_id: str):
        self._ensure()
        with self._connect() as conn:
            row = conn.execute("SELECT meta_mtime_ns FROM runs WHERE run_id=%s", (run_id,)).fetchone()
            return int(row[0]) if row else None

    def upsert_run(self, run_id, meta_mtime_ns, payload, *, require_stamp=None):
        self._ensure()
        with self._connect() as conn:
            if require_stamp is None:
                cursor = conn.execute(
                    """INSERT INTO runs(run_id, meta_mtime_ns, payload)
                    VALUES (%s, %s, %s::jsonb)
                    ON CONFLICT (run_id) DO UPDATE SET
                        meta_mtime_ns=EXCLUDED.meta_mtime_ns,
                        payload=EXCLUDED.payload
                    WHERE EXCLUDED.meta_mtime_ns >= runs.meta_mtime_ns
                    AND runs.payload IS DISTINCT FROM EXCLUDED.payload""",
                    (run_id, meta_mtime_ns, payload),
                )
            else:
                cursor = conn.execute(
                    """INSERT INTO runs(run_id, meta_mtime_ns, payload)
                    VALUES (%s, %s, %s::jsonb)
                    ON CONFLICT (run_id) DO UPDATE SET payload=EXCLUDED.payload
                    WHERE runs.meta_mtime_ns = %s
                    AND runs.payload IS DISTINCT FROM EXCLUDED.payload""",
                    (run_id, meta_mtime_ns, payload, require_stamp),
                )
            return max(cursor.rowcount, 0)

    def upsert_many(self, entries):
        self._ensure()
        updated = 0
        with self._connect() as conn:
            for run_id, meta_mtime_ns, payload in entries:
                cursor = conn.execute(
                    """INSERT INTO runs(run_id, meta_mtime_ns, payload)
                    VALUES (%s, %s, %s::jsonb)
                    ON CONFLICT (run_id) DO UPDATE SET
                        meta_mtime_ns=EXCLUDED.meta_mtime_ns,
                        payload=EXCLUDED.payload
                    WHERE EXCLUDED.meta_mtime_ns >= runs.meta_mtime_ns
                    AND runs.payload IS DISTINCT FROM EXCLUDED.payload""",
                    (run_id, meta_mtime_ns, payload),
                )
                updated += max(cursor.rowcount, 0)
        return updated
