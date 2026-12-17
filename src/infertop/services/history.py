"""History query/ingest services for infertop."""

import json
import logging
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from infertop import runtime
from infertop.parsers import quantmeta
from infertop.sources import history_parse
from infertop.sources import timeline as events
from infertop.storage import (
    SCHEMA_VERSION,
    SQLiteStorage,
    Storage,
    encoded,
    open_storage,
    payload_hash,
    storage_from_spec,
)
from infertop.storage.sqlite import clear_db_cache
from infertop.storage.sqlite import db_path as sqlite_db_path

COMPULSORY = history_parse.FIELDS[:8]
SPEEDS = {"prefill": "prefill_tps", "decode": "decode_tps"}
_PARSE_CACHE: dict[Any, Any] = {}
logger = logging.getLogger(__name__)


def db_path(value=None):
    return sqlite_db_path(value)


def _storage_for(target) -> Storage:
    if hasattr(target, "read_runs") and hasattr(target, "upsert_run"):
        return target
    return SQLiteStorage(Path(target).expanduser())


def read_runs(db=None):
    if db is None:
        return open_storage(runtime.settings()).read_runs()
    return _storage_for(db).read_runs()


def clear_caches():
    _PARSE_CACHE.clear()
    clear_db_cache()


def _label(spec):
    text = str(spec)
    if text.startswith("postgres"):
        return "postgres"
    return text


def migrate_storage(from_spec, to_spec, settings=None):
    """Copy raw rows between storage backends and verify count plus payload hashes."""
    settings = settings or runtime.settings()
    source = storage_from_spec(from_spec, settings)
    target = storage_from_spec(to_spec, settings)
    if isinstance(source, SQLiteStorage) and not source.path.is_file():
        raise FileNotFoundError(f"source SQLite database not found: {source.path}")
    source_rows = source.raw_rows()
    migrated = target.migrate()
    updated = target.upsert_many(source_rows)
    target_rows = target.raw_rows()
    source_map = {run_id: (stamp, payload_hash(payload)) for run_id, stamp, payload in source_rows}
    target_map = {run_id: (stamp, payload_hash(payload)) for run_id, stamp, payload in target_rows}
    if len(source_rows) != len(target_rows) or source_map != target_map:
        raise ValueError(
            "migration verification failed: "
            f"source rows={len(source_rows)}, target rows={len(target_rows)}"
        )
    return dict(
        source=_label(from_spec),
        target=_label(to_spec),
        rows=len(source_rows),
        updated=updated,
        migrated=migrated,
        verified=True,
    )


def metadata(root):
    for folder in sorted(root.glob("*/meta.json")):
        if meta := events.metadata(folder.parent):
            yield meta


def ingest(root, db, run_id=None, force=False):
    """Refresh finished runs in one transaction. Replays overwrite one run."""
    store = _storage_for(db)
    migrated = store.migrate()
    gate_candidates = []
    saved = store.stamps()
    found = updated = 0
    pending = []
    for meta in metadata(root):
        name = meta["folder"].name
        if run_id and name != run_id or meta["status"] == "running":
            continue
        found += 1
        # mtime belongs to the exact metadata file that events.read opened.
        stamp = round(meta["updated"] * 1_000_000_000)
        changed = force or saved.get(name) != stamp
        if changed:
            try:
                record = history_parse.parse(meta)
            except Exception as error:
                logger.warning(
                    "skipping ingest for run %s after parse error: %s: %s", name, type(error).__name__, error
                )
                continue
            pending.append((name, stamp, encoded(record)))
            gate_candidates.append(name)
    imported: list[Any] = []
    if force and not run_id:
        try:
            for record in runtime.profile().legacy_records(root):
                try:
                    imported.append(
                        (record["run_id"], round(record["finished_at"] * 1_000_000_000), encoded(record))
                    )
                except Exception as error:
                    logger.warning(
                        "skipping malformed legacy record: %s: %s", type(error).__name__, error
                    )
        except Exception as error:
            logger.warning("skipping legacy archive import: %s: %s", type(error).__name__, error)
    updated = store.upsert_many(pending + imported)
    clear_caches()
    # Gate B accuracy JSONs live in a subdirectory of the finished run; keep
    # them in sync automatically once the timer archives the run.
    gate_updates = 0
    for name in gate_candidates:
        folder = root / name
        try:
            has_gateb = any(folder.rglob("gateb/*.json"))
        except OSError:
            has_gateb = False
        if has_gateb:
            try:
                gate_updates += ingest_gate_b(root, db, name).get("updated", 0)
            except Exception as error:
                logger.warning(
                    "skipping gate-b ingest for run %s: %s: %s", name, type(error).__name__, error
                )
    return dict(
        schema_version=SCHEMA_VERSION,
        finished=found,
        updated=updated,
        migrated=migrated,
        historical=len(imported),
        gate_b_updated=gate_updates,
    )


def ingest_manual(root, db, path):
    record = history_parse.documented(path)
    name = record["run_id"]
    raw_run = root / name
    if raw_run.exists() or raw_run.is_symlink():
        raise ValueError(f"{name} already belongs to a run directory")
    store = _storage_for(db)
    migrated = store.migrate()
    updated = store.upsert_run(name, -1, encoded(record), require_stamp=-1)
    if store.get_stamp(name) != -1:
        raise ValueError(f"{name} already belongs to an archived run")
    clear_caches()
    return dict(schema_version=SCHEMA_VERSION, updated=updated, migrated=migrated)


def run_signature(folder):
    """Cheap mtime/size stamp of a run's artifacts for the parse cache."""
    try:
        meta = (folder / "meta.json").stat()
    except OSError:
        return None
    parts = []
    try:
        for path in history_parse.artifacts(folder):
            # Engine stdout logs grow on every prompt but produce no history
            # measurements; excluding them keeps the cache stable at 10 s.
            if path.name.endswith(".engine.log"):
                continue
            try:
                info = path.stat()
            except OSError:
                continue
            parts.append((path.relative_to(folder).as_posix(), info.st_mtime_ns, info.st_size))
    except OSError:
        pass
    return meta.st_mtime_ns, meta.st_size, tuple(parts)


def available_runs(root, db):
    records = {r["run_id"]: r for r in read_runs(db) if r.get("kind") != "q4opt"}
    # Show selected and in-progress output immediately. The timer only writes
    # terminal metadata; this overlay is read-only and can also bridge its lag.
    for meta in metadata(root):
        name = meta["folder"].name
        saved = records.get(name)
        if saved is not None and saved["status"] == meta["status"] and saved["finished_at"] == meta["updated"]:
            continue
        signature = run_signature(meta["folder"])
        key = (signature, meta["status"], meta["updated"], meta["started"], meta.get("exit_code"))
        cached = _PARSE_CACHE.get(str(meta["folder"]))
        if cached and cached[0] == key:
            records[name] = cached[1]
        else:
            try:
                record = history_parse.parse(meta)
            except Exception as error:
                logger.warning(
                    "skipping run %s after parse error: %s: %s", name, type(error).__name__, error
                )
                continue
            _PARSE_CACHE[str(meta["folder"])] = (key, record)
            records[name] = record
    return sorted(records.values(), key=lambda r: (r["started"], r["run_id"]))


def matches(point, filters):
    return all(point.get(field, point["protocol"].get(field)) == value for field, value in filters.items())


def point_metrics(point):
    return {k: v for k, v in point["metrics"].items() if v is not None and (v > 0 or k not in SPEEDS.values())}


def result_stats(run, points):
    measurements = defaultdict(list)
    paths = set()
    for point, metrics in points:
        paths.add(point["source_path"])
        for metric, value in metrics.items():
            measurements[metric].append((value, point["source_path"]))
    stats = {}
    for metric, samples in measurements.items():
        values = [value for value, _ in samples]
        best = max(values)
        best_paths = sorted({path for value, path in samples if value == best})
        stats[metric] = dict(
            best=best,
            median=median(values),
            min=min(values),
            max=best,
            repeats=len(values),
            source_path=best_paths[0],
            source_paths=best_paths,
        )
    source_paths = sorted(paths)
    pack = {}
    for field in history_parse.PACK_FIELDS:
        sizes = {p[field] for p, _ in points if p.get(field)}
        if len(sizes) == 1:
            pack[field] = sizes.pop()
    return dict(
        run_id=run["run_id"],
        started_at=run["started_at"],
        status=run["status"],
        metrics=stats,
        source=run["source"],
        source_path=source_paths[0],
        source_paths=source_paths,
        **pack,
    )


def synthetic(point):
    return point["protocol"].get("prompt_source") == "synthetic" or point.get("decode_artifact") is True


def trend_rows(runs, run_id, compare, filters):
    groups: dict[Any, Any] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for point in run["measurements"]:
            diagnostic = point["kind"] == "gate" and point["phase"] == "diagnostic"
            manual = point["source"] == "manual"
            eligible = run["status"] in ("running", "done") and point["phase"] in ("measured", "manual")
            if not (diagnostic or eligible) or not matches(point, filters):
                continue
            metrics = point_metrics(point)
            if not any(metric in metrics for metric in SPEEDS.values()):
                continue
            p = point["protocol"]
            complete = bool(
                point["model"]
                and point["quant"]
                and p["temp"] == 0
                and p["flags"] is not None
                and all(p[k] is not None for k in COMPULSORY)
            )
            # Legacy gate log files can include different verify invocations.
            # Their maxima are diagnostic and scoped to the saved log.
            scope = None if complete and not (diagnostic or manual) else (run["run_id"], point["source_path"])
            key = (point["kind"], point["model"], point["quant"], encoded(p), scope, synthetic(point), diagnostic)
            groups[key][run["run_id"]].append((point, metrics))
    rows = []
    order = {run["run_id"]: n for n, run in enumerate(runs)}
    run_info = {run["run_id"]: run for run in runs}
    for key, by_run in sorted(groups.items(), key=lambda item: encoded(item[0])):
        kind, model, quant, p, scope, is_synthetic, diagnostic = key
        ordered = sorted(by_run, key=lambda rid: order[rid])
        if run_id and run_id not in by_run:
            continue
        current = run_id or ordered[-1]
        comparable = scope is None
        previous = [
            rid for rid in ordered if comparable and order[rid] < order[current] and run_info[rid]["status"] == "done"
        ]
        base = previous[0] if previous else current if comparable and run_info[current]["status"] == "done" else None
        series = {rid: result_stats(run_info[rid], by_run[rid]) for rid in previous + [current]}
        current_result = series[current]
        rows.append(
            dict(
                kind=kind,
                model=model,
                quant=quant,
                protocol=json.loads(p),
                comparable=comparable,
                source=current_result["source"],
                source_path=current_result["source_path"],
                synthetic=is_synthetic,
                diagnostic=diagnostic,
                current=current_result,
                prev=series.get(previous[-1]) if previous else None,
                base=series.get(base),
                comparison=series.get(compare) if compare in previous else None,
                series=list(series.values()),
            )
        )
    return rows


def project_member(point):
    return (
        point["model"]
        and point["quant"]
        and point["protocol"]["prompt_len"]
        and point["protocol"]["prompt_source"] == "real"
        and not synthetic(point)
        and point["source"] != "manual"
        and point["kind"] != "gate"
        and point["phase"] == "measured"
    )


def project_rank(result):
    return result["metrics"].get("decode_tps", {}).get("best", -1)


def _project_group_rows(model, length, quant, variants, run_info, order, run_id, compare):
    series = []
    eligible_by_run: dict[Any, Any] = {}
    for (rid, kind, packed), points in variants.items():
        p = json.loads(packed)
        result = dict(result_stats(run_info[rid], points), protocol=p, kind=kind)
        series.append(result)
        if run_info[rid]["status"] == "done" and p["temp"] == 0 and p["mode"] and p["kv"] and project_rank(result) >= 0:
            old = eligible_by_run.get(rid)
            if old is None or project_rank(result) > project_rank(old):
                eligible_by_run[rid] = result
    series.sort(key=lambda result: order[result["run_id"]])
    eligible = list(eligible_by_run.values())
    allowed = [r for r in eligible if run_id is None or r["run_id"] == run_id]
    visible = [r for r in series if run_id is None or r["run_id"] == run_id]
    if not visible:
        return None
    current = max(allowed or visible, key=lambda r: (project_rank(r), order[r["run_id"]]))
    comparable = bool(allowed) and current["status"] == "done"
    previous = [r for r in eligible if order[r["run_id"]] < order[current["run_id"]]] if comparable else []
    live = [r for r in series if r["status"] == "running" and r["run_id"] != current["run_id"]]
    return dict(
        kind=current["kind"],
        model=model,
        quant=quant,
        protocol=current["protocol"],
        source=current["source"],
        source_path=current["source_path"],
        current=current,
        synthetic=False,
        diagnostic=False,
        comparable=comparable,
        project=True,
        partial=current["status"] == "running",
        live=live,
        group_key=encoded((model, length, quant)),
        base=previous[0] if previous else current if comparable else None,
        prev=previous[-1] if previous else None,
        comparison=next((r for r in previous if r["run_id"] == compare), None),
        series=series,
    )


def project_rows(runs, run_id, compare):
    groups: dict[Any, Any] = defaultdict(lambda: defaultdict(list))
    run_info = {run["run_id"]: run for run in runs}
    order = {run["run_id"]: i for i, run in enumerate(runs)}
    rows = []
    for run in runs:
        if run["status"] not in ("done", "running"):
            continue
        for point in run["measurements"]:
            if not project_member(point) or not (metrics := point_metrics(point)):
                continue
            if not any(metric in metrics for metric in SPEEDS.values()):
                continue
            p = point["protocol"]
            key = (point["model"], p["prompt_len"], point["quant"])
            groups[key][(run["run_id"], point["kind"], encoded(p))].append((point, metrics))
    for (model, length, quant), variants in sorted(groups.items()):
        row = _project_group_rows(model, length, quant, variants, run_info, order, run_id, compare)
        if row is not None:
            rows.append(row)
    return rows


SUMMARY_MAX_NEW = 32
SUMMARY_MIN_PROMPT = 2000
SUMMARY_MODES = ("nospec", "dflash2")
SUMMARY_DEFAULT_PLE = "iq4_nl"
SUMMARY_PLES = ("iq4_nl", "bf16", "q8_0", "f16")
SUMMARY_PLE_ALL = "all"
SUMMARY_PLE_CHOICES = (*SUMMARY_PLES, SUMMARY_PLE_ALL)
SUMMARY_CONTROL_BUCKET = "2K"
SUMMARY_BUCKETS = ("2K", "4K", "32K")
SUMMARY_BUCKET_SIZES = (("2K", 2048), ("4K", 4096), ("32K", 32768))
SUMMARY_PANEL_BUCKET = "PANEL"
SUMMARY_PANEL_MAX_NEW = 128
SUMMARY_PLACEMENTS = ("1gpu", "1gpu+ram", "?")
SUMMARY_TOPOLOGIES = ("1gpu", "2gpu-pcie-nop2p", "2gpu-nvlink")
SUMMARY_TOPOLOGY_ORDER = {name: index for index, name in enumerate(SUMMARY_TOPOLOGIES)}
SUMMARY_ENGINES = ("llama.cpp", "Strata", "Maya")
PANEL_PROTOCOL = "panel-engine_rc5-v1"
LEGACY_PROTOCOL = "legacy"
SUMMARY_PLACEHOLDER_QUANTS = ("Q4_K_M", "Q8_0")


def _summary_protocol(protocol, *, q4opt_record=False):
    if q4opt_record:
        return PANEL_PROTOCOL
    return LEGACY_PROTOCOL


def _q4opt_qwen4_model(record):
    quant = record.get("quant")
    meta = quantmeta.classify(quant)
    model = meta["model"] if meta["model"] != quantmeta.UNKNOWN else record.get("model") or quantmeta.UNKNOWN
    return model, meta


def _q4opt_summary_records(q4opt_records, base_order=0):
    """Convert imported q4opt records into main Summary records per protocol."""
    records = []
    ordered = sorted(
        enumerate(record for record in (q4opt_records or []) if isinstance(record, dict)),
        key=lambda item: ((item[1].get("started") or 0), item[0]),
    )
    for index, record in ((index, record) for index, (_, record) in enumerate(ordered)):
        if not isinstance(record, dict):
            continue
        engine = record.get("engine")
        model, meta = _q4opt_qwen4_model(record)
        qwen4 = model in (quantmeta.BASE_MODEL, quantmeta.CYBER_MODEL)
        if qwen4 and not str(engine or "").startswith("engine_"):
            continue
        raw_mode = str(record.get("mode") or "").lower()
        mode = (
            raw_mode
            if raw_mode in SUMMARY_MODES
            else "dflash2"
            if raw_mode in ("spec", "mtp")
            else None
        )
        if mode is None:
            continue
        decode = record.get("decode_tps")
        prefill = record.get("prefill_tps")
        accept = record.get("avg_accept")
        decode = decode if isinstance(decode, (int, float)) and decode > 0 else None
        prefill = prefill if isinstance(prefill, (int, float)) and prefill > 0 else None
        accept = (
            accept
            if mode == "dflash2" and isinstance(accept, (int, float)) and accept > 0
            else None
        )
        if decode is None and prefill is None and accept is None:
            continue
        placement = _summary_placement({"placement": record.get("placement")})
        quant = record.get("quant")
        records.append(
            dict(
                order=base_order + index,
                run_id=str(record.get("run_id") or f"q4opt:{index}"),
                status="done",
                model=model,
                quant=quant,
                quant_key=_summary_quant_key(quant),
                recipe=meta["recipe"],
                author=meta["author"],
                ple="?",
                placement=placement,
                placement_group=_summary_placement_group(placement),
                topology=_summary_topology(record.get("topology")),
                overlap=_summary_overlap(record.get("overlap")),
                bucket=SUMMARY_PANEL_BUCKET,
                mode=mode,
                decode=decode,
                prefill=prefill,
                accept=accept,
                synthetic=False,
                protocol=PANEL_PROTOCOL,
                q4opt=True,
                engine=engine,
                pack=record.get("pack"),
                reduced=bool(record.get("reduced")),
                vram_gib=record.get("vram_gib"),
                ram_gib=record.get("ram_gib"),
                resident_pct=record.get("resident_pct"),
                raw_mode=raw_mode,
            )
        )
    return records


def _reference_quant():
    return getattr(runtime.profile(), "REFERENCE_QUANT", None)


def _reference_model():
    return getattr(runtime.profile(), "REFERENCE_MODEL", None)


def _reference_quant_key():
    quant = _reference_quant()
    return _summary_quant_key(quant) if quant else None


def _reference_readme():
    readme = getattr(runtime.profile(), "REFERENCE_README", {})
    return readme if isinstance(readme, dict) else {}


def summary_ple_choice(value):
    text = value.lower() if isinstance(value, str) else ""
    return text if text in SUMMARY_PLE_CHOICES else SUMMARY_DEFAULT_PLE


def _summary_quant_key(quant):
    return quantmeta.quant_key(quant)


def _summary_placement(protocol):
    value = protocol.get("placement")
    return value if value in ("1gpu", "1gpu+ram") else "?"


def _summary_placement_group(placement):
    return "1gpu+ram" if placement == "1gpu+ram" else "hot"


def _summary_topology(value):
    key = str(value or "").strip().lower()
    if key in SUMMARY_TOPOLOGIES:
        return key
    if key in ("2gpu-nop2p",):
        return "2gpu-pcie-nop2p"
    return SUMMARY_TOPOLOGIES[0]


def _summary_overlap(value):
    return value if value in ("on", "off") else None


def _summary_ple(protocol):
    value = protocol.get("ple")
    return value.lower() if isinstance(value, str) and value else "?"


def _summary_bucket(prompt_len):
    if not isinstance(prompt_len, (int, float)):
        return "?"
    return min(SUMMARY_BUCKET_SIZES, key=lambda item: (abs(prompt_len - item[1]), item[1]))[0]


def _summary_reference(point, *, strict=True, real_only=True):
    """Comparable control protocol: greedy, prompt >= 2000, 32 new tokens."""
    if point.get("phase") != "measured" or point.get("source") == "manual":
        return False
    if point.get("kind") not in ("bench", "ab"):
        return False
    if not point.get("model") or not point.get("quant"):
        return False
    p = point.get("protocol") or {}
    if p.get("temp") != 0 or p.get("flags") is None:
        return False
    prompt_len = p.get("prompt_len")
    if not isinstance(prompt_len, (int, float)) or prompt_len < SUMMARY_MIN_PROMPT:
        return False
    if p.get("max_new") != SUMMARY_MAX_NEW or p.get("mode") not in SUMMARY_MODES:
        return False
    allowed_sources = ("real",) if real_only else ("real", "synthetic")
    if p.get("prompt_source") not in allowed_sources:
        return False
    return not (strict and any(p.get(field) is None for field in ("kv", "max_seq", "embed_uva", "binary_sha")))


def _summary_llama(point):
    if not (_summary_reference(point, strict=False, real_only=True) or _summary_panel_reference(point)):
        return False
    flags = point["protocol"].get("flags") or {}
    return str(flags.get("engine") or "").lower() == "llama.cpp"


def _summary_grid_member(point):
    if point.get("phase") != "measured" or point.get("source") == "manual":
        return False
    if point.get("kind") not in ("bench", "ab") or synthetic(point):
        return False
    if not point.get("model") or not point.get("quant"):
        return False
    p = point.get("protocol") or {}
    if p.get("temp") != 0 or p.get("flags") is None or p.get("mode") not in SUMMARY_MODES:
        return False
    if p.get("prompt_source") != "real":
        return False
    if any(p.get(field) is None for field in ("kv", "max_seq", "embed_uva", "binary_sha")):
        return False
    flags = p.get("flags") or {}
    return str(flags.get("engine") or "").lower() != "llama.cpp"


def _summary_panel_reference(point):
    if point.get("phase") != "measured" or point.get("source") == "manual":
        return False
    if point.get("kind") not in ("bench", "ab"):
        return False
    if not point.get("model") or not point.get("quant"):
        return False
    p = point.get("protocol") or {}
    if p.get("temp") != 0 or p.get("flags") is None:
        return False
    if p.get("prompt_source") != "real" or p.get("max_new") != SUMMARY_PANEL_MAX_NEW:
        return False
    prompt_len = p.get("prompt_len")
    if not isinstance(prompt_len, (int, float)) or not 0 < prompt_len < SUMMARY_MIN_PROMPT:
        return False
    if p.get("mode") not in SUMMARY_MODES:
        return False
    if any(p.get(field) is None for field in ("kv", "max_seq", "embed_uva", "binary_sha")):
        return False
    flags = p.get("flags") or {}
    return str(flags.get("engine") or "").lower() != "llama.cpp"


def _positive(point, metric):
    value = (point.get("metrics") or {}).get(metric)
    return value if value is not None and value > 0 else None


def _median_values(values):
    return median(values) if values else None


def _running_config(running_configs, record):
    if record["status"] != "running":
        return
    group = record["placement_group"]
    key = (record["model"], record["quant_key"], group, record["bucket"], record["ple"])
    config = running_configs.setdefault(
        key,
        {
            "model": record["model"],
            "quant": record["quant"],
            "quant_key": record["quant_key"],
            "placement": record["placement"],
            "placement_group": group,
            "bucket": record["bucket"],
            "ples": set(),
            "modes": set(),
        },
    )
    config["ples"].add(record["ple"])
    config["modes"].add(record["mode"])


def _active_cell_record(run):
    cell = run.get("active_cell")
    if not cell or cell.get("set") != "panel":
        return None
    quant = cell.get("quant")
    if not isinstance(quant, str) or not quant:
        return None
    meta = quantmeta.classify(quant)
    placement = _summary_placement({"placement": cell.get("placement")})
    return dict(
        status="running",
        model=meta["model"],
        quant=quant,
        quant_key=_summary_quant_key(quant),
        placement=placement,
        placement_group=_summary_placement_group(placement),
        bucket=SUMMARY_PANEL_BUCKET,
        ple=_summary_ple({"ple": cell.get("ple")}),
        mode=cell.get("mode") if cell.get("mode") in SUMMARY_MODES else "nospec",
    )


def _summary_records(runs, q4opt_records=None):
    records = []
    running_configs: dict[Any, Any] = {}
    panel_groups: dict[Any, Any] = {}
    for order, run in enumerate(runs):
        status = run.get("status")
        if status not in ("done", "running"):
            continue
        for point in run.get("measurements", []):
            if _summary_llama(point):
                continue
            p = point["protocol"]
            if _summary_reference(point):
                quant_key = _summary_quant_key(point["quant"])
                meta = quantmeta.classify(point["quant"])
                placement = _summary_placement(p)
                protocol = _summary_protocol(p)
                record = dict(
                    order=order,
                    run_id=run["run_id"],
                    status=status,
                    model=meta["model"],
                    quant=point["quant"],
                    quant_key=quant_key,
                    recipe=meta["recipe"],
                    author=meta["author"],
                    ple=_summary_ple(p),
                    placement=placement,
                    placement_group=_summary_placement_group(placement),
                    topology=_summary_topology(p.get("topology") or (p.get("flags") or {}).get("topology")),
                    overlap=_summary_overlap(p.get("overlap")),
                    bucket=_summary_bucket(p.get("prompt_len")),
                    mode=p["mode"],
                    decode=_positive(point, "decode_tps"),
                    prefill=_positive(point, "prefill_tps"),
                    accept=_positive(point, "avg_accept") if p["mode"] == "dflash2" else None,
                    synthetic=synthetic(point),
                    protocol=protocol,
                    q4opt=False,
                    pack=None,
                    reduced=False,
                    vram_gib=None,
                    ram_gib=None,
                    resident_pct=None,
                    engine=str((p.get("flags") or {}).get("engine") or ""),
                )
                records.append(record)
                continue
            if not _summary_panel_reference(point):
                continue
            quant_key = _summary_quant_key(point["quant"])
            meta = quantmeta.classify(point["quant"])
            placement = _summary_placement(p)
            key = (
                order,
                run["run_id"],
                status,
                meta["model"],
                point["quant"],
                quant_key,
                meta["recipe"],
                meta["author"],
                _summary_ple(p),
                placement,
                p["mode"],
                point.get("repeat"),
                _summary_protocol(p),
                _summary_topology(p.get("topology") or (p.get("flags") or {}).get("topology")),
                _summary_overlap(p.get("overlap")),
            )
            group = panel_groups.setdefault(key, {"decode": [], "prefill": [], "accept": []})
            decode = _positive(point, "decode_tps")
            tokens = point.get("generated_tokens") or p.get("max_new") or 1
            if decode is not None and tokens:
                group["decode"].append((tokens, tokens / decode))
            prefill = _positive(point, "prefill_tps")
            prompt_len = p.get("prompt_len")
            if prefill is not None and isinstance(prompt_len, (int, float)) and prompt_len > 0:
                group["prefill"].append((prompt_len, prompt_len / prefill))
            accept = _positive(point, "avg_accept")
            if accept is not None and p["mode"] == "dflash2":
                group["accept"].append(accept)
    for key, values in panel_groups.items():
        (
            order,
            run_id,
            status,
            model,
            quant,
            quant_key,
            recipe,
            author,
            ple,
            placement,
            mode,
            _repeat,
            protocol,
            topology,
            overlap,
        ) = key
        decode = None
        if values["decode"]:
            total_time = sum(time for _, time in values["decode"])
            if total_time > 0:
                decode = sum(weight for weight, _ in values["decode"]) / total_time
        prefill = None
        if values["prefill"]:
            total_time = sum(time for _, time in values["prefill"])
            if total_time > 0:
                prefill = sum(weight for weight, _ in values["prefill"]) / total_time
        accept = _median_values(values["accept"])
        if decode is None and prefill is None and accept is None:
            continue
        record = dict(
            order=order,
            run_id=run_id,
            status=status,
            model=model,
            quant=quant,
            quant_key=quant_key,
            recipe=recipe,
            author=author,
            ple=ple,
            placement=placement,
            placement_group=_summary_placement_group(placement),
            topology=topology,
            overlap=overlap,
            bucket=SUMMARY_PANEL_BUCKET,
            mode=mode,
            decode=decode,
            prefill=prefill,
            accept=accept,
            synthetic=False,
            protocol=protocol,
            q4opt=False,
            pack=None,
            reduced=False,
            vram_gib=None,
            ram_gib=None,
            resident_pct=None,
            engine=None,
        )
        records.append(record)
    records.extend(_q4opt_summary_records(q4opt_records, base_order=len(runs) + 1))
    for order, run in enumerate(runs):
        if run.get("status") != "running":
            continue
        if run.get("matrix"):
            active = _active_cell_record(run)
            if active is not None:
                _running_config(running_configs, active)
        else:
            for record in records:
                if record["order"] == order and record["status"] == "running":
                    _running_config(running_configs, record)
    return records, running_configs


def _run_values(records):
    run_values: dict[Any, Any] = {}
    run_meta: dict[Any, Any] = {}
    for record in records:
        order = record["order"]
        meta = run_meta.setdefault(
            order,
            {
                "run_id": record["run_id"],
                "status": record["status"],
                "synthetic": False,
            },
        )
        meta["synthetic"] = meta["synthetic"] or record["synthetic"]
        mode_values = run_values.setdefault(order, {}).setdefault(
            record["mode"], {"decode_tps": [], "prefill_tps": [], "avg_accept": []}
        )
        for metric, field in (("decode_tps", "decode"), ("prefill_tps", "prefill"), ("avg_accept", "accept")):
            if record[field] is not None:
                mode_values[metric].append(record[field])
    normalized: dict[Any, Any] = {}
    for order, modes in run_values.items():
        out_modes = {}
        for mode, values in modes.items():
            medians = {metric: _median_values(samples) for metric, samples in values.items()}
            if any(value is not None for value in medians.values()):
                out_modes[mode] = medians
        if out_modes:
            normalized[order] = out_modes
    return normalized, run_meta


def _latest_metric_for_mode(run_values, run_meta, metric, mode, statuses=None):
    candidates = []
    for order, modes in run_values.items():
        if statuses is not None and run_meta[order]["status"] not in statuses:
            continue
        value = modes.get(mode, {}).get(metric)
        if value is not None:
            candidates.append((order, value))
    return max(candidates)[1] if candidates else None


def _mode_summary(run_values, run_meta, mode, pending):
    if pending:
        previous_candidates = [
            (order, value)
            for order, modes in run_values.items()
            if run_meta[order]["status"] != "running"
            for value in [modes.get(mode, {}).get("decode_tps")]
            if value is not None
        ]
        previous = max(previous_candidates)[1] if previous_candidates else None
        return dict(pending=True, previous=previous, single=False)
    values = []
    for order in sorted(run_values):
        value = run_values[order].get(mode, {}).get("decode_tps")
        if value is not None:
            values.append((order, value, run_meta[order]["run_id"]))
    if not values:
        return None
    if len(values) == 1:
        return dict(
            pending=False,
            start=values[0][1],
            now=values[0][1],
            delta=None,
            single=True,
            start_run=values[0][2],
            now_run=values[0][2],
        )
    start, now = values[0], values[-1]
    delta = (now[1] / start[1] - 1) * 100 if start[1] else None
    return dict(
        pending=False,
        start=start[1],
        now=now[1],
        delta=delta,
        single=False,
        start_run=start[2],
        now_run=now[2],
    )


def _summary_rows(runs, q4opt_records=None):
    records, running_configs = _summary_records(runs, q4opt_records)
    grouped: dict[Any, Any] = {}
    for record in records:
        key = (
            record.get("protocol", LEGACY_PROTOCOL),
            record["model"],
            record["quant_key"],
            record["ple"],
            record["placement_group"],
            record.get("topology", "1gpu"),
            record.get("overlap"),
            record["bucket"],
        )
        grouped.setdefault(key, []).append(record)
    bucket_order = (*SUMMARY_BUCKETS, SUMMARY_PANEL_BUCKET)
    rows = []
    for (
        protocol,
        model,
        quant_key,
        ple,
        placement_group,
        topology,
        overlap,
        bucket,
    ), bucket_records in grouped.items():
        run_values, run_meta = _run_values(bucket_records)
        if not run_values:
            continue
        placements = {record["placement"] for record in bucket_records}
        placement = next(iter(placements)) if len(placements) == 1 else "mixed"
        mixed = len(placements) > 1
        config = running_configs.get((model, quant_key, placement_group, bucket, ple))
        active = config is not None
        running_modes = {
            record["mode"]
            for record in bucket_records
            if record["status"] == "running" and record["decode"] is not None
        }
        pending_modes = (set(config["modes"]) if config else set()) - running_modes
        accept = {"dflash2": None}
        accept_pending = {"dflash2": False}
        accept_previous = {"dflash2": None}
        if mixed:
            modes = {mode: {"mixed": True} for mode in SUMMARY_MODES}
            prefill = dict.fromkeys(SUMMARY_MODES)
            prefill_pending = dict.fromkeys(SUMMARY_MODES, False)
            prefill_previous = dict.fromkeys(SUMMARY_MODES)
        else:
            modes = {mode: _mode_summary(run_values, run_meta, mode, mode in pending_modes) for mode in SUMMARY_MODES}
            if protocol == PANEL_PROTOCOL:
                for mode, stats in list(modes.items()):
                    if isinstance(stats, dict) and stats.get("single") and stats.get("now") is not None:
                        updated: dict[str, Any] = dict(stats)
                        updated["start"] = stats["now"]
                        updated["delta"] = 0.0
                        updated["single"] = False
                        modes[mode] = updated
            prefill, prefill_pending, prefill_previous = {}, {}, {}
            for mode in SUMMARY_MODES:
                prefill_pending[mode] = mode in pending_modes
                if prefill_pending[mode]:
                    prefill[mode] = None
                    prefill_previous[mode] = _latest_metric_for_mode(
                        run_values, run_meta, "prefill_tps", mode, {"done"}
                    )
                else:
                    prefill[mode] = _latest_metric_for_mode(run_values, run_meta, "prefill_tps", mode)
                    prefill_previous[mode] = None
            accept_pending["dflash2"] = "dflash2" in pending_modes
            if accept_pending["dflash2"]:
                accept_previous["dflash2"] = _latest_metric_for_mode(
                    run_values, run_meta, "avg_accept", "dflash2", {"done"}
                )
            else:
                accept["dflash2"] = _latest_metric_for_mode(run_values, run_meta, "avg_accept", "dflash2")
        latest_order = max(run_values)
        earliest = min(bucket_records, key=lambda record: record["order"])
        vrams = [record["vram_gib"] for record in bucket_records if record.get("vram_gib") is not None]
        pcts = [record["resident_pct"] for record in bucket_records if record.get("resident_pct") is not None]
        packs = sorted({record.get("pack") for record in bucket_records if record.get("pack")})
        engines = [record.get("engine") for record in bucket_records if record.get("engine")]
        rows.append(
            dict(
                model=model,
                quant=earliest["quant"],
                quant_key=quant_key,
                recipe=earliest["recipe"],
                author=earliest["author"],
                ple=ple,
                placement=placement,
                placement_group=placement_group,
                topology=topology,
                overlap=overlap,
                mixed=mixed,
                bucket=bucket,
                synthetic=bool(run_meta[latest_order]["synthetic"]),
                running=active,
                nospec=modes.get("nospec"),
                dflash2=modes.get("dflash2"),
                prefill=prefill,
                prefill_pending=prefill_pending,
                prefill_previous=prefill_previous,
                accept=accept,
                accept_pending=accept_pending,
                accept_previous=accept_previous,
                protocol=protocol,
                q4opt=any(record.get("q4opt") for record in bucket_records),
                reduced=any(record.get("reduced") for record in bucket_records),
                vram_gib=max(vrams) if vrams else None,
                resident_pct=max(pcts) if pcts else None,
                pack=" / ".join(packs) if packs else None,
                main_engine=engines[0] if engines else None,
            )
        )
    rows.sort(
        key=lambda row: (
            row["model"] != quantmeta.BASE_MODEL,
            row["model"] != quantmeta.CYBER_MODEL,
            val_casefold(row["model"]),
            val_casefold(row["quant"]),
            SUMMARY_PLES.index(row["ple"]) if row["ple"] in SUMMARY_PLES else len(SUMMARY_PLES),
            row["ple"],
            SUMMARY_PLACEMENTS.index(row["placement"]) if row["placement"] in SUMMARY_PLACEMENTS else 9,
            row["placement"],
            SUMMARY_TOPOLOGY_ORDER.get(str(row.get("topology") or "1gpu"), 9),
            row.get("topology", ""),
            row.get("overlap") or "",
            bucket_order.index(row["bucket"]) if row["bucket"] in bucket_order else 9,
            row["bucket"],
            row.get("protocol", ""),
        )
    )
    return rows, running_configs


def _summary_grid(runs, q4opt_records=None):
    entities: dict[Any, Any] = {}
    for order, run in enumerate(runs):
        if run.get("status") not in ("done", "running"):
            continue
        for point in run.get("measurements", []):
            if not _summary_grid_member(point):
                continue
            p = point["protocol"]
            protocol = _summary_protocol(p)
            quant_key = _summary_quant_key(point["quant"])
            meta = quantmeta.classify(point["quant"])
            placement = _summary_placement(p)
            group = _summary_placement_group(placement)
            topology = _summary_topology(p.get("topology") or (p.get("flags") or {}).get("topology"))
            overlap = _summary_overlap(p.get("overlap"))
            key = (protocol, meta["model"], quant_key, group, topology, overlap)
            entity = entities.setdefault(
                key,
                {
                    "protocol": protocol,
                    "model": meta["model"],
                    "quant": point["quant"],
                    "quant_key": quant_key,
                    "recipe": meta["recipe"],
                    "author": meta["author"],
                    "placement_group": group,
                    "placement": placement,
                    "topology": topology,
                    "overlap": overlap,
                    "placement_order": order,
                    "ples": set(),
                    "packs": set(),
                    "reduced": False,
                    "main_engine": None,
                    "placeholder": False,
                },
            )
            if order >= entity["placement_order"]:
                entity["placement"] = placement
                entity["placement_order"] = order
            ple = _summary_ple(p)
            if ple in SUMMARY_PLES:
                entity["ples"].add(ple)
    for record in _q4opt_summary_records(q4opt_records, base_order=len(runs) + 1):
        topology = record.get("topology", "1gpu")
        overlap = record.get("overlap")
        key = (
            record["protocol"],
            record["model"],
            record["quant_key"],
            record["placement_group"],
            topology,
            overlap,
        )
        entity = entities.setdefault(
            key,
            {
                "protocol": record["protocol"],
                "model": record["model"],
                "quant": record["quant"],
                "quant_key": record["quant_key"],
                "recipe": record["recipe"],
                "author": record["author"],
                "placement_group": record["placement_group"],
                "placement": record["placement"],
                "topology": topology,
                "overlap": overlap,
                "placement_order": record["order"],
                "ples": set(),
                "packs": set(),
                "reduced": False,
                "main_engine": record.get("engine"),
                "placeholder": False,
            },
        )
        if record["order"] >= entity["placement_order"]:
            entity["placement"] = record["placement"]
            entity["placement_order"] = record["order"]
        entity["reduced"] = entity["reduced"] or bool(record.get("reduced"))
        if record.get("pack"):
            entity["packs"].add(record["pack"])
        if record.get("engine") and not entity.get("main_engine"):
            entity["main_engine"] = record["engine"]
    if q4opt_records:
        for quant in SUMMARY_PLACEHOLDER_QUANTS:
            meta = quantmeta.classify(quant)
            key = (PANEL_PROTOCOL, meta["model"], meta["key"], "hot", "1gpu", None)
            if key in entities:
                continue
            entities[key] = {
                "protocol": PANEL_PROTOCOL,
                "model": meta["model"],
                "quant": quant,
                "quant_key": meta["key"],
                "recipe": meta["recipe"],
                "author": meta["author"],
                "placement_group": "hot",
                "placement": "?",
                "topology": "1gpu",
                "overlap": None,
                "placement_order": len(runs) + len(q4opt_records) + 1,
                "ples": set(),
                "packs": set(),
                "reduced": False,
                "main_engine": None,
                "placeholder": True,
            }
    result = [
        dict(
            protocol=entity["protocol"],
            model=entity["model"],
            quant=entity["quant"],
            quant_key=entity["quant_key"],
            recipe=entity["recipe"],
            author=entity["author"],
            placement=entity["placement"],
            placement_group=entity["placement_group"],
            topology=entity.get("topology", "1gpu"),
            overlap=entity.get("overlap"),
            ples=sorted(entity["ples"], key=lambda value: SUMMARY_PLES.index(value)),
            pack=" / ".join(sorted(entity.get("packs") or ())) or None,
            reduced=entity.get("reduced", False),
            main_engine=entity.get("main_engine"),
            placeholder=bool(entity.get("placeholder")),
        )
        for entity in entities.values()
    ]
    result.sort(
        key=lambda entity: (
            entity["model"] != quantmeta.BASE_MODEL,
            entity["model"] != quantmeta.CYBER_MODEL,
            val_casefold(entity["model"]),
            val_casefold(entity["quant"]),
            SUMMARY_PLACEMENTS.index(entity["placement"]) if entity["placement"] in SUMMARY_PLACEMENTS else 9,
            entity["placement"],
            SUMMARY_TOPOLOGY_ORDER.get(str(entity.get("topology") or "1gpu"), 9),
            entity.get("topology", ""),
            entity.get("overlap") or "",
            entity["protocol"],
        )
    )
    return result


def val_casefold(value):
    return value.casefold() if isinstance(value, str) else ""


def _empty_llama():
    return dict(prefill=None, decode=None, source="none")


def _choose_engine_mode(engine, modes):
    available = {mode: value for mode, value in modes.items() if value is not None}
    if not available:
        return None, None
    if engine in ("llama.cpp", "Maya"):
        for preferred in ("mtp", "spec", "nospec"):
            if preferred in available:
                return preferred, available[preferred]
    else:
        mode, value = max(available.items(), key=lambda item: item[1])
        return mode, value
    return None, None


def _llama_history(runs, q4opt_records=None):
    grouped: dict[str, dict[str, Any]] = {}
    for run in runs:
        if run.get("status") not in ("done", "running"):
            continue
        for point in run.get("measurements", []):
            if not _summary_llama(point) or point["quant"] is None:
                continue
            reference_key = _reference_quant_key()
            if reference_key is None or _summary_quant_key(point["quant"]) != reference_key:
                continue
            if _summary_placement(point["protocol"]) not in ("1gpu", "?"):
                continue
            flags = point["protocol"].get("flags") or {}
            if flags.get("gpu_count") not in (None, 1):
                continue
            bucket = (
                SUMMARY_PANEL_BUCKET
                if _summary_panel_reference(point)
                else _summary_bucket(point["protocol"].get("prompt_len"))
            )
            slot = grouped.setdefault(bucket, {"decode": [], "prefill": [], "source": "history"})
            if (value := _positive(point, "decode_tps")) is not None:
                slot["decode"].append(value)
            if (value := _positive(point, "prefill_tps")) is not None:
                slot["prefill"].append(value)
    reference_key = _reference_quant_key()
    q4opt_llama: dict[str, dict[str, Any]] = {}
    for record in q4opt_records or []:
        if not isinstance(record, dict) or record.get("engine") != "llama.cpp":
            continue
        model, _meta = _q4opt_qwen4_model(record)
        if model not in (quantmeta.BASE_MODEL, quantmeta.CYBER_MODEL):
            continue
        if reference_key is None or _summary_quant_key(record.get("quant")) != reference_key:
            continue
        if record.get("placement") not in ("1gpu", None):
            continue
        bucket = SUMMARY_PANEL_BUCKET
        slot = q4opt_llama.setdefault(bucket, {})
        raw_mode = str(record.get("mode") or "nospec")
        if (decode := _num_positive(record.get("decode_tps"))) is not None:
            slot.setdefault(raw_mode, {}).setdefault("decode", []).append(decode)
        if (prefill := _num_positive(record.get("prefill_tps"))) is not None:
            slot.setdefault(raw_mode, {}).setdefault("prefill", []).append(prefill)
    result = {}
    for bucket, values in grouped.items():
        result[bucket] = dict(
            prefill=_median_values(values["prefill"]),
            decode=_median_values(values["decode"]),
            source="history",
        )
    for bucket, modes in q4opt_llama.items():
        chosen_mode, decode = _choose_engine_mode(
            "llama.cpp", {mode: _median_values(slot.get("decode", [])) for mode, slot in modes.items()}
        )
        if decode is None:
            continue
        prefill_values = modes.get("nospec", {}).get("prefill", []) if "nospec" in modes else []
        if not prefill_values and chosen_mode:
            prefill_values = modes.get(chosen_mode, {}).get("prefill", [])
        result[bucket] = dict(
            prefill=_median_values(prefill_values),
            decode=decode,
            source="q4opt",
        )
    return {
        bucket: value
        for bucket, value in result.items()
        if value["decode"] is not None or value["prefill"] is not None
    }


def _num_positive(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _engine_rows(runs, q4opt_records=None):
    grouped: dict[Any, Any] = {}
    for order, run in enumerate(runs):
        if run.get("status") not in ("done", "running"):
            continue
        for point in run.get("measurements", []):
            if point.get("phase") != "measured" or point.get("source") == "manual":
                continue
            if point.get("kind") not in ("bench", "ab") or not point.get("model") or not point.get("quant"):
                continue
            p = point.get("protocol") or {}
            flags = p.get("flags")
            if not isinstance(flags, dict):
                continue
            if str(flags.get("engine") or "").lower() != "llama.cpp":
                # Strata/Maya columns stay empty until their own history is wired.
                continue
            if p.get("temp") != 0 or p.get("max_new") != SUMMARY_MAX_NEW:
                continue
            if p.get("prompt_source") != "real" or p.get("mode") not in SUMMARY_MODES:
                # Engine comparison follows the same real-measurements rule as our cells.
                continue
            prompt_len = p.get("prompt_len")
            if not isinstance(prompt_len, (int, float)) or prompt_len < SUMMARY_MIN_PROMPT:
                continue
            if flags.get("gpu_count") not in (None, 1):
                continue
            decode = _positive(point, "decode_tps")
            prefill = _positive(point, "prefill_tps")
            if decode is None and prefill is None:
                continue
            meta = quantmeta.classify(point["quant"])
            key = (
                "llama.cpp",
                _summary_protocol(p),
                meta["model"],
                quantmeta.quant_key(point["quant"]),
                _summary_bucket(prompt_len),
            )
            slot = grouped.setdefault(key, {}).setdefault(order, {"decode": [], "prefill": []})
            if decode is not None:
                slot["decode"].append(decode)
            if prefill is not None:
                slot["prefill"].append(prefill)
    rows = []
    for (engine, protocol, model, quant_key, bucket), by_order in grouped.items():
        latest = max(by_order)
        decode = _median_values(by_order[latest]["decode"])
        prefill = _median_values(by_order[latest]["prefill"])
        if decode is None and prefill is None:
            continue
        rows.append(
            dict(
                engine=engine,
                model=model,
                quant_key=quant_key,
                bucket=bucket,
                decode=decode,
                prefill=prefill,
                mode=None,
                prefill_mode="nospec" if prefill is not None else None,
                reduced=False,
                protocol=protocol,
                source="history",
            )
        )
    q4opt_grouped: dict[Any, Any] = {}
    for record in q4opt_records or []:
        if not isinstance(record, dict):
            continue
        engine = record.get("engine")
        if engine not in SUMMARY_ENGINES:
            continue
        model, _meta = _q4opt_qwen4_model(record)
        quant_key = _summary_quant_key(record.get("quant"))
        protocol = PANEL_PROTOCOL
        bucket = SUMMARY_PANEL_BUCKET
        key = (engine, protocol, model, quant_key, bucket)
        mode = str(record.get("mode") or "nospec")
        slot = q4opt_grouped.setdefault(key, {})
        entry = slot.setdefault(mode, {"decode": [], "prefill": [], "reduced": False})
        if (decode := _num_positive(record.get("decode_tps"))) is not None:
            entry["decode"].append(decode)
        if (prefill := _num_positive(record.get("prefill_tps"))) is not None:
            entry["prefill"].append(prefill)
        entry["reduced"] = entry["reduced"] or bool(record.get("reduced"))
    for (engine, protocol, model, quant_key, bucket), modes in q4opt_grouped.items():
        mode, decode = _choose_engine_mode(
            engine, {name: _median_values(slot["decode"]) for name, slot in modes.items()}
        )
        if decode is None or mode is None:
            continue
        prefill = _median_values(modes.get("nospec", {}).get("prefill", [])) if "nospec" in modes else None
        rows.append(
            dict(
                engine=engine,
                model=model,
                quant_key=quant_key,
                bucket=bucket,
                decode=decode,
                prefill=prefill,
                mode=mode,
                prefill_mode="nospec" if prefill is not None else None,
                reduced=bool(modes[mode].get("reduced")),
                protocol=protocol,
                source="q4opt",
            )
        )
    rows.sort(key=lambda row: (row["protocol"], row["engine"], row["model"], row["quant_key"], row["bucket"]))
    return rows
def _main_for_ple(rows, llama, ple, protocol=None):
    reference_key = _reference_quant_key()
    if reference_key is not None:
        candidate_rows = [row for row in rows if protocol is None or row.get("protocol") == protocol]
        buckets = (
            (SUMMARY_PANEL_BUCKET,)
            if protocol == PANEL_PROTOCOL
            else (SUMMARY_CONTROL_BUCKET, SUMMARY_PANEL_BUCKET, *SUMMARY_BUCKETS)
        )
        for placement in SUMMARY_PLACEMENTS:
            for bucket in buckets:
                main_row = next(
                    (
                        row
                        for row in candidate_rows
                        if row["quant_key"] == reference_key
                        and (
                            row["ple"] == ple
                            or (protocol == PANEL_PROTOCOL and row.get("ple") == "?")
                        )
                        and row["placement"] == placement
                        and row["bucket"] == bucket
                    ),
                    None,
                )
                if main_row is not None:
                    return _main_from_row(main_row, llama, ple)
    readme = _reference_readme()
    return dict(
        model=_reference_model() or quantmeta.BASE_MODEL,
        quant=_reference_quant(),
        ple=ple,
        bucket=SUMMARY_PANEL_BUCKET,
        llama=_empty_llama(),
        nospec=dict(readme.get("nospec", {"prefill": None, "decode": None}), source="README"),
        dflash2=dict(readme.get("dflash2", {"prefill": None, "decode": None}), accept=None, source="README"),
        fallback=True,
    )


def _main_from_row(main_row, llama, ple):

    def decode_value(stats):
        if not stats or stats.get("mixed"):
            return None
        if stats.get("pending"):
            return stats.get("previous")
        return stats.get("now")

    def prefill_value(mode):
        if (main_row.get("prefill_pending") or {}).get(mode):
            return (main_row.get("prefill_previous") or {}).get(mode)
        return (main_row.get("prefill") or {}).get(mode)

    def accept_value(mode):
        if (main_row.get("accept_pending") or {}).get(mode):
            return (main_row.get("accept_previous") or {}).get(mode)
        return (main_row.get("accept") or {}).get(mode)

    source = "q4opt" if main_row.get("q4opt") else "history"
    nospec = dict(
        prefill=prefill_value("nospec"),
        decode=decode_value(main_row.get("nospec")),
        source=source,
    )
    dflash2 = dict(
        prefill=prefill_value("dflash2"),
        decode=decode_value(main_row.get("dflash2")),
        accept=accept_value("dflash2"),
        source=source,
    )
    llama_entry = llama.get(main_row.get("bucket")) if main_row and main_row.get("bucket") else None
    return dict(
        model=main_row.get("model") or _reference_model() or quantmeta.BASE_MODEL,
        quant=_reference_quant(),
        ple=ple,
        bucket=main_row.get("bucket") or SUMMARY_PANEL_BUCKET,
        llama=dict(llama_entry) if llama_entry else _empty_llama(),
        nospec=nospec,
        dflash2=dflash2,
        fallback=False,
    )


def _summary_topology_comparisons(rows):
    grouped: dict[Any, Any] = {}
    for row in rows:
        topology = _summary_topology(row.get("topology"))
        overlap = row.get("overlap")
        for mode in SUMMARY_MODES:
            if mode == "nospec":
                stats = row.get("nospec") or {}
            elif mode == "dflash2":
                stats = row.get("dflash2") or {}
            else:
                stats = {}
            decode = stats.get("now") if isinstance(stats, dict) else None
            prefill = (row.get("prefill") or {}).get(mode)
            if decode is None and prefill is None:
                continue
            key = (row.get("model"), row.get("quant_key"), row.get("ple"), row.get("bucket"), overlap, mode)
            slot = grouped.setdefault(key, dict(model=row.get("model"), quant_key=row.get("quant_key"),
                                                ple=row.get("ple"), bucket=row.get("bucket"),
                                                overlap=overlap, mode=mode,
                                                decode={}, prefill={}))
            if decode is not None:
                slot["decode"][topology] = decode
            if prefill is not None:
                slot["prefill"][topology] = prefill
    comparisons = []
    for slot in grouped.values():
        present = [topo for topo in SUMMARY_TOPOLOGIES if topo in slot["decode"] or topo in slot["prefill"]]
        if len(present) < 2:
            continue
        deltas = {}
        for previous, current in zip(present, present[1:], strict=False):
            delta = {}
            for field in ("decode", "prefill"):
                base = slot[field].get(previous)
                value = slot[field].get(current)
                delta[field] = round((value / base - 1.0) * 100.0, 2) if base and value else None
            deltas[f"{current}_vs_{previous}"] = delta
        comparisons.append(dict(slot, topologies=present, deltas=deltas))
    return comparisons


def history_summary(runs, q4opt_records=None):
    rows, running_configs = _summary_rows(runs, q4opt_records)
    grid = _summary_grid(runs, q4opt_records)
    llama = _llama_history(runs, q4opt_records)
    engines = _engine_rows(runs, q4opt_records)
    protocols = {row.get("protocol") for row in rows}
    protocols.update(entity.get("protocol") for entity in grid)
    protocols.update(entry.get("protocol") for entry in engines)
    protocols.discard(None)
    ordered_protocols = (
        [PANEL_PROTOCOL, *sorted(protocol for protocol in protocols if protocol != PANEL_PROTOCOL)]
        if PANEL_PROTOCOL in protocols
        else sorted(protocols)
    )
    if not ordered_protocols:
        ordered_protocols = [LEGACY_PROTOCOL]
    default_protocol = PANEL_PROTOCOL if PANEL_PROTOCOL in ordered_protocols else ordered_protocols[0]
    ple_values = []
    for ple in (*SUMMARY_PLES, *sorted({row["ple"] for row in rows})):
        if ple not in ple_values and ple != "?":
            ple_values.append(ple)
    main_by_ple = {
        ple: _main_for_ple(rows, llama, ple, default_protocol) for ple in (*SUMMARY_PLES, *ple_values)
    }
    default_ple = SUMMARY_DEFAULT_PLE
    main = main_by_ple.get(default_ple) or _main_for_ple(rows, llama, default_ple, default_protocol)
    running_list = [
        dict(
            model=config["model"],
            quant=config["quant"],
            quant_key=config["quant_key"],
            placement=config["placement"],
            placement_group=config["placement_group"],
            bucket=config["bucket"],
            ples=sorted(config["ples"]),
            modes=sorted(config["modes"]),
        )
        for config in running_configs.values()
    ]
    return dict(
        rows=rows,
        grid=grid,
        running_configs=running_list,
        engines=engines,
        ples=ple_values,
        protocols=ordered_protocols,
        default_protocol=default_protocol,
        main=main,
        main_by_ple=main_by_ple,
        topologies=sorted(
            {_summary_topology(row.get("topology")) for row in rows}
            | {_summary_topology(entity.get("topology")) for entity in grid}
        ),
        topology_comparison=_summary_topology_comparisons(rows),
        reference=dict(
            min_prompt=SUMMARY_MIN_PROMPT,
            max_new=SUMMARY_MAX_NEW,
            default_ple=SUMMARY_DEFAULT_PLE,
            bucket=SUMMARY_CONTROL_BUCKET,
        ),
        synthetic_included=False,
    )


def speed_rows(rows, metric, run_id, compare):
    """Retain the per-metric JSON views for existing history callers."""

    def value(result):
        values = result["metrics"].get(metric) if result else None
        if not values:
            return None
        return dict(
            run_id=result["run_id"],
            source=result["source"],
            source_path=values["source_path"],
            source_paths=values["source_paths"],
            best_tps=values["best"],
            median_tps=values["median"],
            min_tps=values["min"],
            max_tps=values["max"],
            repeats=values["repeats"],
        )

    for row in rows:
        if row.get("project"):
            if not (current := value(row["current"])):
                continue
            prev, base, comparison = (value(row[key]) for key in ("prev", "base", "comparison"))
            yield dict(
                row,
                current=current,
                prev=prev,
                base=base,
                comparison=comparison,
                source_path=current["source_path"],
                last=comparison if compare else prev,
                series=[
                    dict(value(p), started_at=p["started_at"], protocol=p["protocol"], kind=p["kind"])
                    for p in row["series"]
                    if metric in p["metrics"]
                ],
            )
            continue
        series = [point for point in row["series"] if metric in point["metrics"]]
        if not series or (run_id and series[-1]["run_id"] != run_id):
            continue
        current = value(series[-1])
        previous = series[:-1]
        prev = value(previous[-1]) if previous else None
        base = (
            value(previous[0])
            if previous
            else current
            if row["comparable"] and series[-1]["status"] == "done"
            else None
        )
        comparison = next((value(p) for p in previous if p["run_id"] == compare), None)
        yield dict(
            row,
            current=current,
            prev=prev,
            base=base,
            comparison=comparison,
            source=current["source"],
            source_path=current["source_path"],
            last=comparison if compare else prev,
            series=[dict(value(p), started_at=p["started_at"]) for p in series],
        )


def snapshot(
    root, db, run_id=None, compare=None, filters=None, include_runs=True, *, view=None, include_synthetic=True
):
    runs = available_runs(root, db)
    q4opt_records: list[Any] = []
    try:
        from infertop.services import q4opt as q4opt_service

        q4opt_records = q4opt_service.load(db).get("records", []) if db is not None else []
    except (OSError, sqlite3.Error, ValueError, TypeError):
        q4opt_records = []
    # Quality rows use the unfiltered runs: bench bests live on synthetic
    # points that the project view filtering below strips out.
    quality = quality_rows(runs)
    filters = filters or {}
    artifact_count = sum(
        point["decode_artifact"] is True and point["phase"] == "measured"
        for run in runs
        if run_id in (None, run["run_id"])
        for point in run["measurements"]
        if matches(point, filters)
    )
    if view:

        def shown(run, point):
            if not matches(point, filters) or (point["kind"] == "gate" and filters.get("kind") != "gate"):
                return False
            if synthetic(point):
                return include_synthetic
            return (
                filters.get("kind") == "gate"
                or view == "protocol"
                or point["source"] == "manual"
                or point["protocol"]["prompt_source"] == "real"
            )

        runs = [dict(run, measurements=[p for p in run["measurements"] if shown(run, p)]) for run in runs]
        runs = [r for r in runs if r["measurements"] or (filters.get("kind") == r["kind"] == "gate")]
        if filters.get("kind") != "gate":
            runs = [
                dict(
                    r,
                    gate_stages=[],
                    verifications=[v for v in r["verifications"] if "gate" not in v["source_path"].lower()],
                )
                for r in runs
            ]
    if view == "project" and filters.get("kind") != "gate":
        rows = project_rows(runs, run_id, compare)
        supplemental = [dict(r, measurements=[p for p in r["measurements"] if not project_member(p)]) for r in runs]
        rows.extend(trend_rows(supplemental, run_id, compare, {}))
    else:
        rows = trend_rows(runs, run_id, compare, filters)
    summary = dict(
        schema_version=SCHEMA_VERSION,
        selected_run=run_id,
        compare_run=compare,
        runs=[
            r
            if include_runs
            else {k: v for k, v in r.items() if k in {"run_id", "kind", "status", "source", "source_path"}}
            for r in reversed(runs)
        ],
        rows=rows,
        summary=history_summary(runs, q4opt_records),
        synthetic_decode_artifact_samples=artifact_count,
        excluded_decode_samples=artifact_count if view and not include_synthetic else 0,
    )
    if include_runs:
        summary.update({phase: list(speed_rows(rows, metric, run_id, compare)) for phase, metric in SPEEDS.items()})
    summary["quality"] = quality
    if view:
        summary.update(view="protocol" if filters.get("kind") == "gate" else view, synthetic_included=include_synthetic)
    return summary


def _flagval(flags, name, default=None):
    if isinstance(flags, dict):
        return flags.get(name, default)
    if not isinstance(flags, list):
        return default
    try:
        index = flags.index(name)
    except ValueError:
        return default
    return flags[index + 1] if index + 1 < len(flags) else default


def _wilson_bounds(value_pct, n):
    if not n:
        return None, None
    p_, z = value_pct / 100.0, 1.96
    den = 1 + z * z / n
    centre = (p_ + z * z / (2 * n)) / den
    half = z * math.sqrt(p_ * (1 - p_) / n + z * z / (4 * n * n)) / den
    return (centre - half) * 100, (centre + half) * 100


def _gate_b_point(jf, root, placements):
    # Matrix layout: <suite>-<ple>__<pack>_<suffix>.json;
    # legacy Gate B layout: <suite>-<ple>_*.json.
    m = re.fullmatch(r"(gsm8k|humaneval)-(bf16|f16|iq4_nl|q8_0)__(.+)_(?:gsm8k200|humaneval164)\.json", jf.name)
    matrix_pack = None
    if m:
        suite, variant = m[1], m[2]
        matrix_pack = m.group(3)
    else:
        m = re.fullmatch(r"(gsm8k|humaneval)-([a-z0-9_]+)_(?:gsm8k200|humaneval164)\.json", jf.name)
        if not m:
            return None
        suite, variant = m[1], m[2]
    document = json.loads(jf.read_text())
    if not isinstance(document, dict):
        raise ValueError("Gate B JSON must be an object")
    cfg = document.get("CUSTOM") or {}
    if not isinstance(cfg, dict):
        raise ValueError("CUSTOM must be an object")
    if suite == "gsm8k":
        raw_name, value, total, correct = "accuracy", cfg.get("accuracy"), cfg.get("total"), cfg.get("correct")
    else:
        raw_name, value, total, correct = "pass@1", cfg.get("pass@1"), cfg.get("total"), cfg.get("passed")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if total is None or isinstance(total, bool):
        return None
    try:
        total_i = int(total)
    except (TypeError, ValueError):
        return None
    if total_i <= 0:
        return None
    prov = cfg.get("provenance") or {}
    if not isinstance(prov, dict):
        prov = {}
    flags = cfg.get("flags") or []
    model_flag = _flagval(flags, "--model")
    pack = (model_flag if isinstance(model_flag, str) else "").rsplit("/", 1)[-1]
    convert = getattr(runtime.profile(), "quant_from_model_file", lambda _name: None)
    quant = convert(pack) or pack.removesuffix(".q4iq") or None
    if matrix_pack:
        # Matrix filenames carry the authoritative pack label (the
        # orchestrator's PACK_DEFS name); the --model basename mapping
        # above cannot reproduce labels like gsq-iq3xxs/base-q8_0.
        quant = matrix_pack
    try:
        max_seq = int(_flagval(flags, "--max-seq", 4096))
    except (TypeError, ValueError):
        max_seq = 4096
    frac = value / 100.0
    se = math.sqrt(max(0.0, frac * (1 - frac)) / total_i) * 100
    values = dict(
        model=history_parse.label(getattr(runtime.profile(), "MAIN_MODEL", None)),
        quant=quant,
        kv=_flagval(flags, "--kv"),
        max_seq=max_seq,
        embed_uva=False,
        mode=cfg.get("mode") or "nospec",
        prompt_source="real",
        prompt_len=None,
        binary_sha=prov.get("binary_sha256"),
        commit=prov.get("git_commit"),
        max_new=512,
        ple=variant,
        temp=0,
        dataset=suite,
        ref="bf16",
        placement=placements.get(quant),
    )
    return dict(
        kind="eval",
        source="gate-b",
        source_path=str(jf.relative_to(root)),
        phase="measured",
        model=history_parse.label(getattr(runtime.profile(), "MAIN_MODEL", None)),
        quant=quant,
        protocol=history_parse.protocol(values),
        repeat=None,
        generated_tokens=None,
        decode_artifact=False,
        metrics={"accuracy": float(value)},
        metric_name="accuracy",
        source_metric=raw_name,
        n_items=total_i,
        correct=int(correct) if isinstance(correct, int) and not isinstance(correct, bool) else None,
        stderr=se,
        ci95=1.96 * se,
        ref="bf16",
        ci_lo=_wilson_bounds(float(value), total_i)[0],
        ci_hi=_wilson_bounds(float(value), total_i)[1],
    )


def ingest_gate_b(root, db, run_id):
    """Import Gate B accuracy JSONs (gateb/*.json) as one kind=eval record.

    Metric names are normalized to "accuracy" (percent) for both suites:
    GSM8K reports accuracy, HumanEval reports pass@1 -- conflating the two
    raw names is what broke the ad-hoc verdict reader. The raw key is kept
    in source_metric. REF for deltas is the BF16 PLE variant (there is no
    full-BF16 checkpoint in this setup).
    """
    src = root / run_id
    points = []
    # Optional pack manifest written by the matrix orchestrator
    # (gateb/matrix-packs.tsv: pack, placement, ...) -- carries the actual
    # residency mode per pack, which the eval JSONs do not record.
    placements = {}
    if src.is_dir():
        try:
            manifests = sorted(src.rglob("matrix-packs.tsv"))
        except OSError as error:
            logger.warning("skipping matrix-packs scan in %s: %s", src.name, error)
            manifests = []
        for mf in manifests:
            try:
                import csv as _csv

                with mf.open(newline="") as fh:
                    for row in _csv.DictReader(fh, delimiter="\t"):
                        if row.get("placement") in history_parse.PLACEMENTS and row.get("pack"):
                            placements[row["pack"]] = row["placement"]
            except (OSError, UnicodeError, ValueError) as error:
                logger.warning("skipping pack manifest %s: %s: %s", mf, type(error).__name__, error)
    try:
        files = sorted(src.rglob("gateb/*.json")) if src.is_dir() else []
    except OSError as error:
        logger.warning("skipping gate-b scan in %s: %s", src.name, error)
        files = []
    for jf in files:
        try:
            point = _gate_b_point(jf, root, placements)
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError) as error:
            logger.warning("skipping gate-b artifact %s: %s: %s", jf, type(error).__name__, error)
            continue
        if point is not None:
            points.append(point)
    # ARC-500 cells (fixed PLE iq4_nl): same eval record, dataset-tagged.
    # No BF16-PLE ARC cell exists, so quality_rows shows no delta for ARC.
    try:
        arc_files = sorted(src.rglob("gateb/arc-*_arc.json")) if src.is_dir() else []
    except OSError as error:
        logger.warning("skipping ARC gate-b scan in %s: %s", src.name, error)
        arc_files = []
    for jf in arc_files:
        ma = re.fullmatch(r"arc-(.+)_arc\.json", jf.name)
        if not ma:
            continue
        try:
            arc = json.loads(jf.read_text())
            if not isinstance(arc, dict):
                raise ValueError("ARC JSON must be an object")
            aval, atotal, acorrect = arc.get("accuracy"), arc.get("total"), arc.get("correct")
            if (
                isinstance(aval, bool)
                or not isinstance(aval, (int, float))
                or not math.isfinite(aval)
                or atotal is None
                or isinstance(atotal, bool)
            ):
                continue
            total_i = int(atotal)
            if total_i <= 0:
                continue
            aquant = ma.group(1)
            afrac = aval / 100.0
            ase = math.sqrt(max(0.0, afrac * (1 - afrac)) / total_i) * 100
            alo, ahi = _wilson_bounds(float(aval), total_i)
            avalues = dict(
                model=history_parse.label(getattr(runtime.profile(), "MAIN_MODEL", None)),
                quant=aquant,
                kv="bf16",
                max_seq=4096,
                embed_uva=False,
                mode="nospec",
                prompt_source="real",
                prompt_len=None,
                max_new=8,
                ple="iq4_nl",
                temp=0,
                dataset="arc_challenge",
                ref="bf16",
                placement=placements.get(aquant),
            )
            points.append(
                dict(
                    kind="eval",
                    source="gate-b",
                    source_path=str(jf.relative_to(root)),
                    phase="measured",
                    model=history_parse.label(getattr(runtime.profile(), "MAIN_MODEL", None)),
                    quant=aquant,
                    protocol=history_parse.protocol(avalues),
                    repeat=None,
                    generated_tokens=None,
                    decode_artifact=False,
                    metrics={"accuracy": float(aval)},
                    metric_name="accuracy",
                    source_metric="accuracy",
                    n_items=total_i,
                    correct=int(acorrect) if isinstance(acorrect, int) and not isinstance(acorrect, bool) else None,
                    stderr=ase,
                    ci95=1.96 * ase,
                    ref="bf16",
                    ci_lo=alo,
                    ci_hi=ahi,
                )
            )
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, AttributeError) as error:
            logger.warning("skipping gate-b arc artifact %s: %s: %s", jf, type(error).__name__, error)
            continue
    if not points:
        return dict(found=0, updated=0)
    meta = events.metadata(src)
    # Honest status from the source run meta -- never fabricate done/0
    # over a running or failed matrix run.
    record = dict(
        run_id=f"{run_id}-eval",
        kind="eval",
        status=meta["status"] if meta else "unknown",
        source="gate-b",
        source_path=f"{run_id}/gateb",
        started_at=meta.get("start_ts") if meta else None,
        started=meta["started"] if meta else 0,
        finished_at=meta["updated"] if meta else None,
        exit_code=meta.get("exit_code") if meta else None,
        protocol=points[0]["protocol"],
        gate_stages=[],
        verifications=[],
        measurements=points,
    )
    store = _storage_for(db)
    store.migrate()
    updated = store.upsert_run(record["run_id"], -1, encoded(record), require_stamp=-1)
    clear_caches()
    return dict(found=len(points), updated=updated)


def quality_rows(runs):
    """Eval points grouped by model+quant+ple, with per-dataset delta vs REF."""
    groups: dict[Any, Any] = {}
    quant_labels: dict[Any, str] = {}
    # Bench cohorts keyed by EXACT (model, quant_key, ple) -- plus a ple-less
    # bucket for legacy points that carry no PLE -- then by cohort
    # (run_id + prompt corpus sha + set + kv/max_seq/max_new). A QUALITY
    # row's speeds come from ONE cohort only (atomic join): decode ns/df2,
    # prefill and accept never mix runs or protocols, and a missing key
    # shows "-" instead of a neighbour pack's number.
    bench_cohorts: dict[Any, Any] = {}

    def mkey(model):
        return model.lower() if isinstance(model, str) else model

    for run in runs:
        for point in run["measurements"]:
            if point["kind"] == "eval":
                p_ = point["protocol"]
                group_key = (mkey(point["model"]), _summary_quant_key(point["quant"]), p_.get("ple"))
                groups.setdefault(group_key, {})[p_.get("dataset")] = point
                if isinstance(point["quant"], str):
                    quant_labels.setdefault(group_key, point["quant"])
            else:
                if point.get("phase", "measured") != "measured":
                    continue
                proto = point["protocol"]
                if point["kind"] == "bench":
                    src = "syn" if synthetic(point) else "bench"
                elif point["kind"] == "gate":
                    src = "syn"
                else:
                    src = None
                if src is None:
                    continue
                dmode = proto.get("mode") if proto.get("mode") in ("nospec", "dflash2") else "nospec"
                placement = proto.get("placement") if proto.get("placement") in history_parse.PLACEMENTS else None
                if proto.get("prompt_id") == "aggregate":
                    tier = "agg"
                elif proto.get("prompt_len") in (2048, 4096):
                    tier = "std"
                else:
                    tier = "any"
                cohort_key = (
                    run.get("run_id"),
                    proto.get("prompt_sha") or "",
                    proto.get("prompt_set") or "",
                    proto.get("kv"),
                    proto.get("max_seq"),
                    proto.get("max_new"),
                )
                exact_key = (mkey(point["model"]), _summary_quant_key(point["quant"]), proto.get("ple"))
                cohort = bench_cohorts.setdefault(exact_key, {}).setdefault(
                    cohort_key, {"entries": {}, "placement": placement, "srcs": set()}
                )
                cohort["srcs"].add(src)
                if cohort["placement"] is None:
                    cohort["placement"] = placement
                entry = cohort["entries"].setdefault((dmode, tier), {})
                for metric in ("decode_tps", "prefill_tps", "avg_accept"):
                    v = (point.get("metrics") or {}).get(metric)
                    if v and v > entry.get(metric, 0):
                        entry[metric] = v
                        entry[metric + "_src"] = src
    order = {n: i for i, n in enumerate(("gsm8k", "humaneval", "arc_challenge", "ifeval", "kld"))}
    datasets = sorted({ds for cells in groups.values() for ds in cells if ds}, key=lambda d: (order.get(d, 99), d))
    rows = []
    for (model, quant_key, ple), cells in sorted(groups.items(), key=lambda kv: str(kv[0])):
        quant = quant_labels.get((model, quant_key, ple), "")
        out = {}
        for ds, pt in cells.items():
            ref_pt = groups.get((model, quant_key, pt.get("ref") or "bf16"), {}).get(ds)
            value = pt["metrics"].get(pt.get("metric_name") or "accuracy")
            delta = within = None
            if ref_pt is not None and value is not None:
                ref_value = ref_pt["metrics"].get(ref_pt.get("metric_name") or "accuracy")
                if ref_value is not None:
                    delta = value - ref_value
                    ci, ref_ci = pt.get("ci95"), ref_pt.get("ci95")
                    if ci is not None and ref_ci is not None:
                        within = abs(delta) <= math.sqrt(ci * ci + ref_ci * ref_ci)
                    else:
                        within = delta == 0
            out[ds] = dict(
                value=value,
                ci95=pt.get("ci95"),
                ci_lo=pt.get("ci_lo"),
                ci_hi=pt.get("ci_hi"),
                delta=delta,
                within=within,
                metric=pt.get("metric_name") or "accuracy",
            )
        placement = next(
            (
                pt["protocol"].get("placement")
                for pt in cells.values()
                if pt["protocol"].get("placement") in history_parse.PLACEMENTS
            ),
            None,
        )

        def pick_cohort(model=model, quant_key=quant_key, ple=ple, placement=placement):
            tier_rank = {"agg": 0, "std": 1, "any": 2}
            best = None
            for exact_rank, ekey in ((0, (model, quant_key, ple)), (1, (model, quant_key, None))):
                for ckey, cohort in bench_cohorts.get(ekey, {}).items():
                    cpl = cohort["placement"]
                    if exact_rank == 1 and placement and cpl not in (placement, None):
                        continue  # ple-less legacy point of another residency: never borrow
                    pl_rank = 0 if (placement is not None and cpl == placement) else 1
                    src_rank = 0 if "bench" in cohort["srcs"] else 1
                    t_rank = min((tier_rank[ti] for (_m, ti) in cohort["entries"]), default=9)
                    completeness = len({m for (m, _ti) in cohort["entries"]})
                    rank = (exact_rank, src_rank, pl_rank, t_rank, -completeness, str(ckey))
                    if best is None or rank < best[0]:
                        best = (rank, cohort)
            return best[1] if best else None

        def cohort_entry(cohort, dmode):
            if cohort is None:
                return None
            for tier in ("agg", "std", "any"):
                entry = cohort["entries"].get((dmode, tier))
                if entry and entry.get("decode_tps"):
                    return entry
            return None

        bench = {}
        cohort = pick_cohort()
        entry_ns = cohort_entry(cohort, "nospec")
        entry_df = cohort_entry(cohort, "dflash2")
        if entry_ns:
            bench["decode_tps"] = entry_ns["decode_tps"]
            bench["decode_src"] = entry_ns.get("decode_tps_src", "bench")
            if entry_ns.get("prefill_tps"):
                bench["prefill_tps"] = entry_ns["prefill_tps"]
                bench["prefill_src"] = entry_ns.get("prefill_tps_src", "bench")
        if entry_df:
            bench["decode_dflash2_tps"] = entry_df["decode_tps"]
            bench["decode_dflash2_src"] = entry_df.get("decode_tps_src", "bench")
            if entry_df.get("avg_accept"):
                bench["avg_accept"] = entry_df["avg_accept"]
            if "prefill_tps" not in bench and entry_df.get("prefill_tps"):
                bench["prefill_tps"] = entry_df["prefill_tps"]
                bench["prefill_src"] = entry_df.get("prefill_tps_src", "bench")
        bench_placement = placement or (cohort["placement"] if cohort else None)
        rows.append(dict(model=model, quant=quant, ple=ple, placement=bench_placement, datasets=out, bench=bench))
    return dict(rows=rows, datasets=datasets)
