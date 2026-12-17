"""Structured hardware microbenchmark facts: parsing, import/export and rendering."""

import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from infertop.storage.hw import HW_COLUMNS, HW_SCHEMA_VERSION, HwStorage

TEXT_RE = re.compile(r"[^a-z0-9]+")
INT_RE = re.compile(r"^[+-]?\d+$")
NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
DEFAULT_TSV_CATEGORY_MAP = {
    "control": "sm_compute",
    "mma": "sm_compute",
    "ldmatrix": "sm_compute",
    "pointer_chase": "sm_cache_dram",
}
EMPTY_MARKERS = {"", "na", "n/a", "-", "none"}


def snake_case(value: Any) -> str:
    """Normalize a label to lowercase snake_case."""
    text = TEXT_RE.sub("_", str(value).strip().lower())
    return re.sub(r"_+", "_", text).strip("_")


def normalize_metric_pattern(value: str) -> str:
    """Normalize a metric filter while preserving SQL wildcards."""
    text = re.sub(r"[^a-z0-9_%]+", "_", value.strip().lower().replace("*", "%"))
    return re.sub(r"_+", "_", text).strip("_")


def parse_measured_at(value: Any) -> datetime:
    """Parse ISO-8601 (or epoch seconds) into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(float(value), UTC)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("measured_at must be an ISO-8601 timestamp or epoch seconds")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"invalid measured_at timestamp: {value!r}") from error
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _required_text(raw: dict[str, Any], key: str, aliases: tuple[str, ...] = ()) -> str:
    value = raw.get(key)
    if value in (None, ""):
        for alias in aliases:
            value = raw.get(alias)
            if value not in (None, ""):
                break
    if value in (None, "") or not str(value).strip():
        raise ValueError(f"fact is missing required field: {key}")
    return str(value).strip()


def _coerce_value(raw: dict[str, Any]) -> float:
    value = raw.get("value")
    if isinstance(value, bool) or value in (None, ""):
        raise ValueError("fact is missing a numeric value")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"fact value must be numeric: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"fact value must be finite: {value!r}")
    return number


def _coerce_payload_bytes(raw: dict[str, Any]) -> int | None:
    value = raw.get("payload_bytes")
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValueError("payload_bytes must be an integer or null")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("payload_bytes must be an integer or null")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"payload_bytes must be an integer or null: {value!r}") from error
    if result < 0:
        raise ValueError("payload_bytes must be non-negative")
    return result


def normalize_fact(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate one fact object and return the canonical in-memory shape."""
    if not isinstance(raw, dict):
        raise ValueError("each fact must be a JSON object")
    host = _required_text(raw, "host")
    category = snake_case(_required_text(raw, "category"))
    metric = snake_case(_required_text(raw, "metric"))
    unit = _required_text(raw, "unit")
    experiment_id = _required_text(raw, "experiment_id", aliases=("experiment",))
    if not category or not metric:
        raise ValueError("category and metric must contain letters or digits")
    extra = raw.get("extra")
    if extra is None:
        extra = {}
    if not isinstance(extra, dict):
        raise ValueError("extra must be a JSON object")
    try:
        json.dumps(extra, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"extra must be JSON-serializable: {error}") from error
    measured_raw = raw.get("measured_at")
    measured_at = datetime.now(UTC) if measured_raw in (None, "") else parse_measured_at(measured_raw)
    return {
        "host": host,
        "category": category,
        "metric": metric,
        "value": _coerce_value(raw),
        "unit": unit,
        "device": str(raw.get("device") or "").strip(),
        "payload_bytes": _coerce_payload_bytes(raw),
        "experiment_id": experiment_id,
        "measured_at": measured_at,
        "source_ref": str(raw.get("source_ref") or "").strip(),
        "caveat": str(raw.get("caveat") or "").strip(),
        "extra": extra,
    }


def fact_to_json(fact: dict[str, Any]) -> dict[str, Any]:
    measured_at = fact["measured_at"]
    if not isinstance(measured_at, datetime):
        measured_at = parse_measured_at(measured_at)
    if measured_at.tzinfo is None:
        measured_at = measured_at.replace(tzinfo=UTC)
    return {
        "host": fact["host"],
        "category": fact["category"],
        "metric": fact["metric"],
        "value": float(fact["value"]),
        "unit": fact["unit"],
        "device": fact.get("device", ""),
        "payload_bytes": fact.get("payload_bytes"),
        "experiment_id": fact["experiment_id"],
        "measured_at": measured_at.astimezone(UTC).isoformat(),
        "source_ref": fact.get("source_ref", ""),
        "caveat": fact.get("caveat", ""),
        "extra": fact.get("extra") or {},
    }


def load_facts_text(text: str) -> list[dict[str, Any]]:
    """Load JSON (object/array or {facts:[...]}) or JSONL into raw fact objects."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty JSON input")
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return _load_jsonl(text)
    if isinstance(payload, dict) and isinstance(payload.get("facts"), list):
        items = payload["facts"]
    elif isinstance(payload, dict):
        items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError("JSON input must be an object, an array of objects, or JSONL")
    if not all(isinstance(item, dict) for item in items):
        raise ValueError("every JSON fact must be an object")
    return items


def _load_jsonl(text: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON on line {line_number}: {error.msg}") from error
        if not isinstance(item, dict):
            raise ValueError(f"JSONL line {line_number} must be an object")
        items.append(item)
    if not items:
        raise ValueError("no JSON facts found")
    return items


def _typed_cell(value: str) -> Any:
    text = value.strip()
    if text == "":
        return ""
    if INT_RE.fullmatch(text):
        return int(text)
    if NUM_RE.fullmatch(text):
        return float(text)
    return value


def _meaningful(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in EMPTY_MARKERS else text


def _tsv_metric_identity(raw_category: str, row: dict[str, str]) -> str:
    parts: list[str] = []
    category_part = snake_case(raw_category)
    if category_part:
        parts.append(category_part)
    series_part = snake_case(_meaningful(row.get("series") or row.get("name")))
    if series_part:
        if category_part and series_part.startswith(category_part):
            parts[0] = series_part
        else:
            parts.append(series_part)
    for key in ("variant", "volume_name"):
        part = snake_case(_meaningful(row.get(key)))
        if part and (not parts or parts[-1] != part):
            parts.append(part)
    chain = snake_case(_meaningful(row.get("chain_length")))
    if chain:
        parts.append("chain" + chain)
    return snake_case("_".join(parts) or "fact")


def _tsv_category(raw_category: str, override: str | None, category_map: dict[str, str]) -> str:
    if override:
        return snake_case(override)
    key = raw_category.strip().lower()
    mapped = category_map.get(key) or category_map.get(snake_case(raw_category)) or raw_category
    return snake_case(mapped or "microbenchmark")


def _tsv_extra(
    row: dict[str, str],
    fieldnames: list[str],
    defaults: dict[str, Any],
    commit: str | None,
) -> dict[str, Any]:
    extra = dict(defaults)
    for column in fieldnames:
        if not column:
            continue
        value = row.get(column)
        if value is not None:
            extra[column] = _typed_cell(value)
    if "series_intercept_cycles" in extra:
        extra["ols_intercept"] = extra["series_intercept_cycles"]
    if "series_slope_cycles_per_op" in extra:
        extra["ols_slope"] = extra["series_slope_cycles_per_op"]
    footprint = {}
    for key, source_key in (
        ("nodes", "footprint_nodes"),
        ("sectors_32b", "footprint_sectors_32b"),
        ("lines_128b", "footprint_lines_128b"),
    ):
        if source_key in extra:
            footprint[key] = extra[source_key]
    if footprint:
        extra["footprint"] = footprint
    if commit:
        extra["commit"] = commit
    return extra


def _combine_caveat(base: str, notes: str) -> str:
    values = [value.strip() for value in (base, notes) if value and value.strip()]
    return "; ".join(dict.fromkeys(values))


def _tsv_value_column(row: dict[str, str], requested: str | None, fieldnames: list[str]) -> str:
    if requested:
        if requested not in fieldnames:
            raise ValueError(f"TSV has no value column {requested!r}")
        return requested
    if "series_slope_cycles_per_op" in fieldnames:
        return "series_slope_cycles_per_op"
    if "value" in fieldnames:
        return "value"
    raise ValueError("TSV must contain series_slope_cycles_per_op or value (or pass --value-column)")


def _tsv_payload_bytes(row: dict[str, str]) -> int | None:
    raw = _meaningful(row.get("volume_bytes") or row.get("payload_bytes"))
    if not raw:
        return None
    try:
        value = int(float(raw))
    except ValueError:
        return None
    return value if value > 0 else None


def parse_tsv_facts(
    path: Path,
    *,
    host: str,
    experiment_id: str,
    device: str = "",
    measured_at: str | datetime | None = None,
    source_ref: str | None = None,
    commit: str | None = None,
    caveat: str = "",
    category: str | None = None,
    category_map: dict[str, str] | None = None,
    value_column: str | None = None,
    unit: str = "cycles/op",
    extra: dict[str, Any] | None = None,
    include_unverified: bool = False,
) -> dict[str, Any]:
    """Parse a summary.tsv microbenchmark table into normalized hw facts."""
    path = Path(path).expanduser()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        fieldnames = [name for name in (reader.fieldnames or []) if name]
        if not fieldnames:
            raise ValueError(f"TSV file has no header line: {path}")
        rows = list(reader)
    value_column_name = _tsv_value_column(rows[0] if rows else {}, value_column, fieldnames)
    resolved_map = {snake_case(key): snake_case(value) for key, value in DEFAULT_TSV_CATEGORY_MAP.items()}
    if category_map:
        resolved_map.update({snake_case(key): snake_case(value) for key, value in category_map.items()})
    stamp = (
        parse_measured_at(measured_at)
        if measured_at is not None
        else datetime.fromtimestamp(path.stat().st_mtime, UTC)
    )
    provenance = source_ref or f"tsv:{path.name}"
    defaults = dict(extra or {})
    facts: list[dict[str, Any]] = []
    skipped_unverified = skipped_invalid = 0
    for row in rows:
        if not any((value or "").strip() for value in row.values()):
            continue
        verify = (row.get("verify_ok") or "").strip().lower()
        if verify and verify not in ("1", "true", "yes", "y", "ok") and not include_unverified:
            skipped_unverified += 1
            continue
        raw_value = (row.get(value_column_name) or "").strip()
        if not raw_value:
            skipped_invalid += 1
            continue
        try:
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError
        except ValueError:
            skipped_invalid += 1
            continue
        raw_category = (row.get("category") or "").strip()
        mapped_category = _tsv_category(raw_category, category, resolved_map)
        identity = _tsv_metric_identity(raw_category, row)
        suffix = snake_case(unit.replace("/", " per ")) or "value"
        metric = snake_case(f"{identity}_{suffix}")
        fact = normalize_fact(
            {
                "host": host,
                "category": mapped_category,
                "metric": metric,
                "value": value,
                "unit": unit,
                "device": device,
                "payload_bytes": _tsv_payload_bytes(row),
                "experiment_id": experiment_id,
                "measured_at": stamp,
                "source_ref": provenance,
                "caveat": _combine_caveat(caveat, row.get("notes") or ""),
                "extra": _tsv_extra(row, fieldnames, defaults, commit),
            }
        )
        facts.append(fact)
    return {
        "facts": facts,
        "rows": len(rows),
        "parsed": len(facts),
        "skipped_unverified": skipped_unverified,
        "skipped_invalid": skipped_invalid,
    }


def query_facts(store: HwStorage, filters: dict[str, str | None] | None = None) -> list[dict[str, Any]]:
    normalized: dict[str, str | None] = {}
    for key in ("host", "experiment", "device"):
        value = (filters or {}).get(key)
        normalized[key] = value.strip() if isinstance(value, str) and value.strip() else None
    category = (filters or {}).get("category")
    normalized["category"] = snake_case(category) if category else None
    metric = (filters or {}).get("metric")
    if metric:
        wildcard = "*" in metric or "%" in metric
        normalized["metric"] = normalize_metric_pattern(metric) if wildcard else snake_case(metric)
    else:
        normalized["metric"] = None
    return store.query_facts(normalized)


def import_tsv(store: HwStorage, path: Path, **kwargs) -> dict[str, Any]:
    parsed = parse_tsv_facts(path, **kwargs)
    store.ensure()
    counts = store.upsert_facts(parsed["facts"])
    return {
        "file": Path(path).name,
        "rows": parsed["rows"],
        "parsed": parsed["parsed"],
        "skipped_unverified": parsed["skipped_unverified"],
        "skipped_invalid": parsed["skipped_invalid"],
        **counts,
    }


def import_json(store: HwStorage, text: str) -> dict[str, Any]:
    items = load_facts_text(text)
    facts = [normalize_fact(item) for item in items]
    store.ensure()
    counts = store.upsert_facts(facts)
    return {"parsed": len(facts), **counts}


def put_fact(store: HwStorage, raw: dict[str, Any]) -> dict[str, Any]:
    fact = normalize_fact(raw)
    store.ensure()
    counts = store.upsert_facts([fact])
    return {**counts, "fact": fact_to_json(fact)}


def init_store(store: HwStorage) -> dict[str, Any]:
    store.ensure()
    return {
        "ready": True,
        "table": "hw_facts",
        "schema_version": HW_SCHEMA_VERSION,
        "rows": store.count(),
    }


def _fit(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    if width <= 2:
        return text[:width]
    return text[: width - 2] + ".."


def _table_cell(fact: dict[str, Any], key: str) -> str:
    if key == "value":
        return f"{float(fact['value']):.12g}"
    if key == "payload_bytes":
        return "-" if fact.get("payload_bytes") is None else str(fact["payload_bytes"])
    if key == "measured_at":
        return parse_measured_at(fact["measured_at"]).isoformat()
    value = fact.get(key)
    if value in (None, ""):
        return "-"
    return str(value)


def render_table(facts: list[dict[str, Any]]) -> str:
    columns = [
        ("HOST", "host", 12),
        ("CATEGORY", "category", 14),
        ("METRIC", "metric", 44),
        ("DEVICE", "device", 14),
        ("VALUE", "value", 14),
        ("UNIT", "unit", 10),
        ("PAYLOAD", "payload_bytes", 12),
        ("EXPERIMENT", "experiment_id", 14),
        ("MEASURED_AT", "measured_at", 25),
        ("SOURCE_REF", "source_ref", 32),
    ]
    rows = [[_fit(_table_cell(fact, key), width) for _, key, width in columns] for fact in facts]
    widths = [
        max(len(header), width, *(len(row[index]) for row in rows))
        for index, (header, _key, width) in enumerate(columns)
    ]
    lines = ["  ".join(header.ljust(widths[index]) for index, (header, _key, _width) in enumerate(columns))]
    lines.append("  ".join("-" * width for width in widths))
    lines.extend("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)) for row in rows)
    return "\n".join(lines)


def _tsv_clean(value: Any) -> str:
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def render_tsv(facts: list[dict[str, Any]]) -> str:
    lines = ["\t".join(HW_COLUMNS)]
    for fact in facts:
        item = fact_to_json(fact)
        extra = json.dumps(item["extra"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        fields = [
            item["host"],
            item["category"],
            item["metric"],
            repr(item["value"]),
            item["unit"],
            item["device"],
            "" if item["payload_bytes"] is None else str(item["payload_bytes"]),
            item["experiment_id"],
            item["measured_at"],
            item["source_ref"],
            item["caveat"],
            extra,
        ]
        lines.append("\t".join(_tsv_clean(value) for value in fields))
    return "\n".join(lines)


def render_json(facts: list[dict[str, Any]], *, export: bool = False) -> str:
    items = [fact_to_json(fact) for fact in facts]
    if not export:
        return json.dumps(items, sort_keys=True, indent=2, allow_nan=False)
    by_category = Counter(item["category"] for item in items)
    by_experiment = Counter(item["experiment_id"] for item in items)
    by_host = Counter(item["host"] for item in items)
    payload = {
        "schema_version": HW_SCHEMA_VERSION,
        "count": len(items),
        "by_category": dict(sorted(by_category.items())),
        "by_experiment": dict(sorted(by_experiment.items())),
        "by_host": dict(sorted(by_host.items())),
        "facts": items,
    }
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)


def _md_escape(value: Any) -> str:
    return _tsv_clean(value).replace("|", "\\|")


def render_markdown(facts: list[dict[str, Any]]) -> str:
    items = [fact_to_json(fact) for fact in facts]
    by_category = Counter(item["category"] for item in items)
    by_experiment = Counter(item["experiment_id"] for item in items)
    lines = ["# Hardware facts summary", ""]
    lines.append(f"- Total facts: {len(items)}")
    lines.append(f"- Hosts: {', '.join(sorted({item['host'] for item in items})) or '-'}")
    lines.extend(["", "## Counts by category", "", "| Category | Facts |", "|---|---:|"])
    for category, count in sorted(by_category.items()):
        lines.append(f"| {_md_escape(category)} | {count} |")
    lines.extend(["", "## Counts by experiment", "", "| Experiment | Facts |", "|---|---:|"])
    for experiment, count in sorted(by_experiment.items()):
        lines.append(f"| {_md_escape(experiment)} | {count} |")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[item["category"]].append(item)
    for category in sorted(grouped):
        lines.extend(["", f"## {category}", ""])
        lines.append("| Host | Metric | Device | Value | Unit | Payload | Experiment | Measured at | Caveat | Source |")
        lines.append("|---|---|---|---:|---|---:|---|---|---|---|")
        for item in grouped[category]:
            payload = "" if item["payload_bytes"] is None else str(item["payload_bytes"])
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md_escape(item["host"]),
                        _md_escape(item["metric"]),
                        _md_escape(item["device"]),
                        _md_escape(f"{float(item['value']):.12g}"),
                        _md_escape(item["unit"]),
                        _md_escape(payload),
                        _md_escape(item["experiment_id"]),
                        _md_escape(item["measured_at"]),
                        _md_escape(item["caveat"]),
                        _md_escape(item["source_ref"]),
                    ]
                )
                + " |"
            )
    return "\n".join(lines)


def export_facts(
    store: HwStorage,
    filters: dict[str, str | None] | None = None,
    fmt: str = "markdown",
) -> str:
    facts = query_facts(store, filters)
    if fmt == "json":
        return render_json(facts, export=True)
    if fmt == "markdown":
        return render_markdown(facts)
    raise ValueError("export format must be json or markdown")
