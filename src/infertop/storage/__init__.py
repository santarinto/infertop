"""History storage backends and selection."""

from pathlib import Path

from infertop import runtime
from infertop.storage.base import SCHEMA_VERSION, Storage, encoded, payload_hash, upgrade_legacy
from infertop.storage.hw import HW_SCHEMA_VERSION, HwStorage, PostgresHwStore, open_hw_store
from infertop.storage.postgres import PostgresStorage
from infertop.storage.sqlite import SQLiteStorage, clear_db_cache

__all__ = [
    "HW_SCHEMA_VERSION",
    "HwStorage",
    "PostgresHwStore",
    "PostgresStorage",
    "SCHEMA_VERSION",
    "SQLiteStorage",
    "Storage",
    "clear_db_cache",
    "encoded",
    "open_hw_store",
    "open_storage",
    "payload_hash",
    "upgrade_legacy",
]


def default_sqlite_path(settings=None):
    settings = settings or runtime.settings()
    if settings.db is not None:
        return Path(settings.db).expanduser()
    if settings.data_dir is None:
        raise ValueError("history database path is not configured (use --db, config db or data_dir)")
    return Path(settings.data_dir).expanduser() / "history.db"


def open_storage(settings=None, db=None):
    """Create the configured storage backend; an explicit db path forces SQLite."""
    if db is not None:
        return SQLiteStorage(Path(db).expanduser())
    settings = settings or runtime.settings()
    if settings.storage == "postgres":
        return PostgresStorage(dsn=settings.postgres_dsn, service=settings.postgres_service)
    return SQLiteStorage(default_sqlite_path(settings))


def storage_from_spec(spec, settings=None):
    """Open a migration endpoint: sqlite:PATH, postgres[:DSN], or a backend name."""
    text = (spec or "").strip()
    if text.startswith("sqlite:"):
        path = text[len("sqlite:") :].strip()
        if not path:
            raise ValueError("sqlite storage spec requires a path: sqlite:PATH")
        return SQLiteStorage(Path(path).expanduser())
    if text == "sqlite":
        return SQLiteStorage(default_sqlite_path(settings))
    if text == "postgres":
        settings = settings or runtime.settings()
        return PostgresStorage(dsn=settings.postgres_dsn, service=settings.postgres_service)
    if text.startswith("postgres:"):
        dsn = text[len("postgres:") :].strip()
        if dsn:
            return PostgresStorage(dsn=dsn)
        settings = settings or runtime.settings()
        return PostgresStorage(dsn=settings.postgres_dsn, service=settings.postgres_service)
    raise ValueError(f"unknown storage spec: {spec!r} (expected sqlite:PATH or postgres)")
