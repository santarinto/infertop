"""Storage backend protocol and shared payload helpers."""

import hashlib
import json
from typing import Any, Protocol

from infertop.sources import history_parse

SCHEMA_VERSION = 2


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


def canonical_payload(payload):
    value = json.loads(payload) if isinstance(payload, str) else payload
    return encoded(value)


def payload_hash(payload):
    return hashlib.sha256(canonical_payload(payload).encode("utf-8")).hexdigest()


class Storage(Protocol):
    """Minimal history storage contract implemented by SQLite and PostgreSQL."""

    def schema_version(self) -> int: ...

    def migrate(self) -> int: ...

    def read_runs(self) -> list[dict[str, Any]]: ...

    def raw_rows(self) -> list[tuple[str, int, str]]: ...

    def stamps(self) -> dict[str, int]: ...

    def get_stamp(self, run_id: str) -> int | None: ...

    def upsert_run(
        self,
        run_id: str,
        meta_mtime_ns: int,
        payload: str,
        *,
        require_stamp: int | None = None,
    ) -> int: ...

    def upsert_many(self, entries: list[tuple[str, int, str]]) -> int: ...

    def close(self) -> None: ...
