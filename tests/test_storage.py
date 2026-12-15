"""Storage contract and migration tests for SQLite and optional PostgreSQL."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from infertop import runtime
from infertop.config import Settings
from infertop.services import history
from infertop.storage import SCHEMA_VERSION, PostgresStorage, SQLiteStorage, encoded, payload_hash

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SRC = ROOT / "src"
PG_DSN = os.getenv("INFERTOP_TEST_PG_DSN")


def record(run_id, value=1):
    return {
        "run_id": run_id,
        "kind": "bench",
        "status": "done",
        "source": "recorded",
        "source_path": f"{run_id}/meta.json",
        "started_at": "2026-01-01T00:00:00+00:00",
        "started": 1,
        "finished_at": 2,
        "exit_code": 0,
        "protocol": {},
        "gate_stages": [],
        "verifications": [],
        "measurements": [{"value": value}],
    }


class StorageContract:
    """Shared behavior expected from every backend."""

    def make_storage(self):
        raise NotImplementedError

    def setUp(self):
        self.addCleanup(runtime.reset)
        self.storage = self.make_storage()
        self.addCleanup(self.storage.close)
        self.storage.migrate()

    def test_migrate_and_schema_version(self):
        self.assertEqual(self.storage.schema_version(), SCHEMA_VERSION)
        self.assertEqual(self.storage.migrate(), 0)
        self.assertEqual(self.storage.schema_version(), SCHEMA_VERSION)

    def test_upsert_read_and_stamp_semantics(self):
        run_id = self.id_prefix + "semantics"
        first = record(run_id, 1)
        self.assertEqual(self.storage.upsert_run(run_id, 100, encoded(first)), 1)
        read = {row["run_id"]: row for row in self.storage.read_runs()}
        self.assertEqual(read[run_id]["measurements"][0]["value"], 1)
        self.assertEqual(self.storage.get_stamp(run_id), 100)
        self.assertEqual(self.storage.stamps()[run_id], 100)
        self.assertEqual(self.storage.upsert_run(run_id, 100, encoded(first)), 0)
        second = record(run_id, 2)
        self.assertEqual(self.storage.upsert_run(run_id, 100, encoded(second)), 1)
        read = {row["run_id"]: row for row in self.storage.read_runs()}
        self.assertEqual(read[run_id]["measurements"][0]["value"], 2)
        third = record(run_id, 3)
        self.assertEqual(self.storage.upsert_run(run_id, 99, encoded(third)), 0)
        read = {row["run_id"]: row for row in self.storage.read_runs()}
        self.assertEqual(read[run_id]["measurements"][0]["value"], 2)
        self.assertEqual(self.storage.get_stamp(run_id), 100)
        self.assertEqual(self.storage.get_stamp(self.id_prefix + "missing"), None)

    def test_require_stamp_semantics_and_many(self):
        fixed = self.id_prefix + "fixed"
        self.assertEqual(self.storage.upsert_run(fixed, -1, encoded(record(fixed, 1)), require_stamp=-1), 1)
        self.assertEqual(self.storage.upsert_run(fixed, -1, encoded(record(fixed, 1)), require_stamp=-1), 0)
        self.assertEqual(self.storage.upsert_run(fixed, -1, encoded(record(fixed, 2)), require_stamp=-1), 1)
        self.assertEqual(self.storage.upsert_run(fixed, -1, encoded(record(fixed, 3)), require_stamp=-1), 1)
        archived = self.id_prefix + "archived"
        self.assertEqual(self.storage.upsert_run(archived, 500, encoded(record(archived, 1))), 1)
        self.assertEqual(self.storage.upsert_run(archived, -1, encoded(record(archived, 2)), require_stamp=-1), 0)
        self.assertEqual(self.storage.get_stamp(archived), 500)
        entries = [
            (self.id_prefix + f"many-{i}", 10 + i, encoded(record(self.id_prefix + f"many-{i}", i)))
            for i in range(3)
        ]
        self.assertEqual(self.storage.upsert_many(entries), 3)
        self.assertEqual(self.storage.upsert_many(entries), 0)
        rows = {run_id: (stamp, payload_hash(payload)) for run_id, stamp, payload in self.storage.raw_rows()}
        for run_id, stamp, payload in entries:
            self.assertEqual(rows[run_id], (stamp, payload_hash(payload)))

    def test_legacy_payload_is_upgraded_on_read(self):
        run_id = self.id_prefix + "legacy"
        legacy = {
            "run_id": run_id,
            "kind": "bench",
            "status": "done",
            "protocol": history.history_parse.protocol({}),
            "measurements": [],
            "gate_stages": [],
            "verifications": [],
        }
        self.assertEqual(self.storage.upsert_run(run_id, 1, encoded(legacy)), 1)
        row = next(r for r in self.storage.read_runs() if r["run_id"] == run_id)
        self.assertEqual(row["source"], "legacy")
        self.assertEqual(row["source_path"], f"{run_id}/meta.json")


class SQLiteStorageTests(StorageContract, unittest.TestCase):
    id_prefix = "sqlite-test-"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history.db"
        super().setUp()

    def make_storage(self):
        return SQLiteStorage(self.path)

    def test_migrate_storage_sqlite_to_sqlite_and_cli(self):
        first = self.id_prefix + "source-1"
        second = self.id_prefix + "source-2"
        self.storage.upsert_run(first, 10, encoded(record(first, 1)))
        self.storage.upsert_run(second, 20, encoded(record(second, 2)))
        target = self.path.parent / "target.db"
        result = history.migrate_storage(f"sqlite:{self.path}", f"sqlite:{target}")
        self.assertEqual((result["rows"], result["updated"], result["verified"]), (2, 2, True))
        self.assertEqual(
            {run_id: payload_hash(payload) for run_id, _stamp, payload in SQLiteStorage(target).raw_rows()},
            {run_id: payload_hash(payload) for run_id, _stamp, payload in self.storage.raw_rows()},
        )
        again = history.migrate_storage(f"sqlite:{self.path}", f"sqlite:{target}")
        self.assertEqual((again["rows"], again["updated"], again["verified"]), (2, 0, True))
        with self.assertRaises(FileNotFoundError):
            history.migrate_storage(f"sqlite:{self.path.parent / 'missing.db'}", f"sqlite:{target}")

        env = dict(os.environ, PYTHONPATH=str(SRC), HOME=str(self.path.parent))
        out = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "infertop",
                "migrate-storage",
                "--from",
                f"sqlite:{self.path}",
                "--to",
                f"sqlite:{target}",
            ],
            env=env,
            text=True,
            timeout=15,
        )
        payload = json.loads(out)
        self.assertEqual((payload["rows"], payload["verified"]), (2, True))

    def test_migration_verification_detects_payload_mismatch(self):
        run_id = self.id_prefix + "conflict"
        self.storage.upsert_run(run_id, 10, encoded(record(run_id, 1)))
        target = self.path.parent / "conflict.db"
        other = SQLiteStorage(target)
        other.migrate()
        other.upsert_run(run_id, 20, encoded(record(run_id, 99)))
        with self.assertRaises(ValueError):
            history.migrate_storage(f"sqlite:{self.path}", f"sqlite:{target}")


@unittest.skipUnless(PG_DSN, "set INFERTOP_TEST_PG_DSN to run PostgreSQL storage tests")
class PostgresStorageTests(StorageContract, unittest.TestCase):
    id_prefix = "pg-test-"

    def setUp(self):
        try:
            import psycopg
        except ImportError:
            self.skipTest("psycopg is not installed")
        with psycopg.connect(PG_DSN) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS runs("
                "run_id TEXT PRIMARY KEY, meta_mtime_ns BIGINT NOT NULL, payload JSONB NOT NULL)"
            )
            conn.execute("DELETE FROM runs")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmpdir = Path(tmp.name)
        super().setUp()

    def make_storage(self):
        return PostgresStorage(dsn=PG_DSN)

    def test_migrate_from_sqlite_to_postgres(self):
        source_path = self.tmpdir / "source.db"
        source = SQLiteStorage(source_path)
        source.migrate()
        for index in range(2):
            run_id = self.id_prefix + f"from-sqlite-{index}"
            source.upsert_run(run_id, 100 + index, encoded(record(run_id, index)))
        settings = Settings(storage="postgres", postgres_dsn=PG_DSN, data_dir=self.tmpdir)
        result = history.migrate_storage(f"sqlite:{source_path}", "postgres", settings)
        self.assertEqual((result["rows"], result["updated"], result["verified"]), (2, 2, True))
        again = history.migrate_storage(f"sqlite:{source_path}", "postgres", settings)
        self.assertEqual((again["rows"], again["updated"]), (2, 0))


if __name__ == "__main__":
    unittest.main()
