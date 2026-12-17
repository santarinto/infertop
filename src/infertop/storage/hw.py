"""PostgreSQL storage for structured hardware microbenchmark facts."""

import json
from datetime import UTC
from typing import Any, Protocol

from infertop.storage.postgres import HW_SCHEMA_VERSION, PostgresStorage

HW_COLUMNS = (
    "host",
    "category",
    "metric",
    "value",
    "unit",
    "device",
    "payload_bytes",
    "experiment_id",
    "measured_at",
    "source_ref",
    "caveat",
    "extra",
)

_FACT_SELECT = (
    "SELECT host, category, metric, value, unit, device, payload_bytes, "
    "experiment_id, measured_at, source_ref, caveat, extra::text FROM hw_facts"
)


class HwStorage(Protocol):
    """Minimal contract used by the hardware fact services and CLI."""

    def ensure(self) -> None: ...

    def upsert_facts(self, facts: list[dict[str, Any]]) -> dict[str, int]: ...

    def query_facts(self, filters: dict[str, str | None] | None = None) -> list[dict[str, Any]]: ...

    def count(self) -> int: ...


def _row_to_fact(row: tuple[Any, ...]) -> dict[str, Any]:
    (
        host,
        category,
        metric,
        value,
        unit,
        device,
        payload_bytes,
        experiment_id,
        measured_at,
        source_ref,
        caveat,
        extra,
    ) = row
    measured_at = measured_at.replace(tzinfo=UTC) if measured_at.tzinfo is None else measured_at.astimezone(UTC)
    parsed_extra = json.loads(extra) if isinstance(extra, str) else (extra or {})
    return {
        "host": str(host),
        "category": str(category),
        "metric": str(metric),
        "value": float(value),
        "unit": str(unit),
        "device": str(device or ""),
        "payload_bytes": int(payload_bytes) if payload_bytes is not None else None,
        "experiment_id": str(experiment_id),
        "measured_at": measured_at,
        "source_ref": str(source_ref),
        "caveat": str(caveat or ""),
        "extra": parsed_extra if isinstance(parsed_extra, dict) else {},
    }


def _filter_clause(filters: dict[str, str | None]):
    clauses: list[str] = []
    params: list[Any] = []
    columns = {
        "host": "host",
        "category": "category",
        "experiment": "experiment_id",
        "device": "device",
    }
    for key, column in columns.items():
        value = filters.get(key)
        if value:
            clauses.append(f"{column} = %s")
            params.append(value)
    metric = filters.get("metric")
    if metric:
        if "*" in metric or "%" in metric:
            pattern = metric.replace("*", "%")
            clauses.append("metric LIKE %s")
            params.append(pattern)
        else:
            clauses.append("metric = %s")
            params.append(metric)
    return clauses, params


class PostgresHwStore:
    """Upsert/query backend for hw_facts in the infertop PostgreSQL database."""

    def __init__(self, dsn=None, service=None):
        self.storage = PostgresStorage(dsn=dsn, service=service)

    def ensure(self) -> None:
        self.storage.migrate()

    def connect(self):
        return self.storage.connect()

    def count(self) -> int:
        self.ensure()
        with self.connect() as conn:
            row = conn.execute("SELECT count(*) FROM hw_facts").fetchone()
            return int(row[0]) if row else 0

    def _upsert_one(self, conn, fact: dict[str, Any]) -> str:
        extra = json.dumps(fact.get("extra") or {}, sort_keys=True, separators=(",", ":"), allow_nan=False)
        cursor = conn.execute(
            """INSERT INTO hw_facts(
                host, category, metric, value, unit, device, payload_bytes,
                experiment_id, measured_at, source_ref, caveat, extra
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT ON CONSTRAINT hw_facts_natural_key DO UPDATE SET
                value=EXCLUDED.value,
                unit=EXCLUDED.unit,
                source_ref=EXCLUDED.source_ref,
                caveat=EXCLUDED.caveat,
                extra=EXCLUDED.extra
            WHERE (hw_facts.value, hw_facts.unit, hw_facts.source_ref, hw_facts.caveat, hw_facts.extra)
                IS DISTINCT FROM
                (EXCLUDED.value, EXCLUDED.unit, EXCLUDED.source_ref, EXCLUDED.caveat, EXCLUDED.extra)
            RETURNING (xmax = 0) AS inserted""",
            (
                fact["host"],
                fact["category"],
                fact["metric"],
                fact["value"],
                fact["unit"],
                fact["device"],
                fact["payload_bytes"],
                fact["experiment_id"],
                fact["measured_at"],
                fact["source_ref"],
                fact["caveat"],
                extra,
            ),
        )
        row = cursor.fetchone()
        if row is None:
            return "unchanged"
        return "inserted" if bool(row[0]) else "updated"

    def upsert_facts(self, facts: list[dict[str, Any]]) -> dict[str, int]:
        counts = {"received": len(facts), "inserted": 0, "updated": 0, "unchanged": 0}
        if not facts:
            self.ensure()
            return counts
        self.ensure()
        with self.connect() as conn:
            for fact in facts:
                counts[self._upsert_one(conn, fact)] += 1
        return counts

    def query_facts(self, filters: dict[str, str | None] | None = None) -> list[dict[str, Any]]:
        self.ensure()
        clauses, params = _filter_clause(filters or {})
        sql = _FACT_SELECT
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += (
            " ORDER BY host, experiment_id, category, device, metric,"
            " payload_bytes NULLS FIRST, measured_at"
        )
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_fact(tuple(row)) for row in rows]


def open_hw_store(settings):
    """Open the configured PostgreSQL hw store, with a clear error for SQLite setups."""
    if settings.storage != "postgres":
        raise ValueError(
            'infertop hw requires PostgreSQL storage (set storage = "postgres" and postgres_service or postgres_dsn)'
        )
    if not (settings.postgres_dsn or settings.postgres_service):
        raise ValueError("postgres storage requires postgres_dsn or postgres_service")
    return PostgresHwStore(dsn=settings.postgres_dsn, service=settings.postgres_service)


__all__ = [
    "HW_COLUMNS",
    "HW_SCHEMA_VERSION",
    "HwStorage",
    "PostgresHwStore",
    "open_hw_store",
]
