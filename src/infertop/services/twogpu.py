"""Import two-GPU research panel cells from archived run/log directories."""

import json
import re
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from infertop.services import q4opt
from infertop.sources.timeline import read
from infertop.storage.base import encoded

MODEL_QWEN4 = "Qwen4-35B-A3B"
EXPERIMENT_RE = re.compile(r"^(exp-0*(\d+)|task-0*(\d+))$", re.I)
SKIP_EXPERIMENTS = {"exp-004", "exp-005", "exp-006"}


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value != float("inf") and value != float("-inf") else None


def _read_json(path: Path):
    if not path.is_file():
        return None, None
    raw, mtime = read(path, 4 * 1024 * 1024)
    if not raw:
        return None, mtime
    try:
        value = json.loads(raw)
    except ValueError:
        return None, mtime
    return value if isinstance(value, dict) else None, mtime


def _experiment_name(folder: str) -> str | None:
    match = EXPERIMENT_RE.fullmatch(folder)
    if not match:
        return None
    if match[2]:
        number = int(match[2])
        if number < 7:
            return None
        return f"EXP-{number:03d}"
    number = int(match[3])
    if number < 7:
        return None
    return f"TASK-{number:03d}"


def _quant_label(manifest: dict[str, Any], model_path: str | None) -> str:
    explicit = manifest.get("quant")
    if isinstance(explicit, str) and explicit:
        return explicit
    name = Path(model_path or "").name.lower()
    if "q8_0" in name or "q8-0" in name:
        return "Q8_0"
    if "q6" in name:
        return "UD-Q6_K"
    if "q5_k_xl" in name or "q5" in name:
        return "UD-Q5_K_XL"
    if "q4_k_xl" in name or "q4-k-xl" in name:
        return "UD-Q4_K_XL"
    if "iq4_xs" in name or "iq4xs" in name:
        return "UD-IQ4_XS"
    return Path(model_path or "unknown").stem or "unknown"


def _ple_label(ple_path: str | None) -> str | None:
    name = (ple_path or "").lower()
    if "bf16" in name:
        return "bf16"
    if "iq4_nl" in name:
        return "iq4_nl"
    return None


def _dict(value) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value) -> list[Any]:
    return value if isinstance(value, list) else []


def _flag_value(command: list[str], flag: str) -> str | None:
    if flag in command:
        index = command.index(flag)
        if index + 1 < len(command):
            return command[index + 1]
    return None


def _cell_metadata(manifest: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    paths = _dict(manifest.get("paths"))
    inputs = _dict(manifest.get("inputs"))
    args = _dict(manifest.get("args"))
    command = [str(item) for item in _list(manifest.get("command"))]
    layout = manifest.get("layout") or args.get("layout") or "single"
    mode = manifest.get("mode") or args.get("mode") or summary.get("mode") or "nospec"

    def path_of(key):
        part = _dict(paths.get(key)) or _dict(inputs.get(key))
        return part.get("path") if isinstance(part.get("path"), str) else None

    engine_path = (
        manifest.get("engine_path")
        or args.get("engine")
        or path_of("engine")
    )
    model_path = (
        manifest.get("model_path")
        or args.get("model")
        or path_of("model")
        or _flag_value(command, "--model")
    )
    ple_path = (
        args.get("ple")
        or path_of("ple")
        or _flag_value(command, "--ple-gguf")
    )
    engine = manifest.get("engine")
    if not isinstance(engine, str) or not engine:
        engine = Path(engine_path).name if engine_path else "engine"
    topology_raw = manifest.get("topology") or summary.get("topology") or args.get("topology")
    topology = q4opt.normalize_topology(topology_raw, layout)
    overlap_raw = manifest.get("overlap", summary.get("overlap"))
    if isinstance(overlap_raw, bool):
        overlap = "on" if overlap_raw else "off"
    elif overlap_raw in ("on", "off"):
        overlap = overlap_raw
    elif args.get("pp2_overlap") is True or "--pp2-overlap" in command:
        overlap = "on"
    elif layout in ("pp2", "replicas"):
        overlap = "off"
    else:
        overlap = None
    return {
        "engine": engine,
        "engine_path": engine_path,
        "model": MODEL_QWEN4,
        "model_path": model_path,
        "quant": _quant_label(manifest, model_path),
        "ple": _ple_label(ple_path),
        "mode": mode,
        "layout": layout,
        "overlap": overlap,
        "topology": topology,
    }


def _median_prompts(per_prompt: list[Any], field: str):
    values = [
        _number(item.get(field))
        for item in per_prompt
        if isinstance(item, dict) and _number(item.get(field)) is not None
    ]
    return statistics.median(values) if values else None


def _metrics(summary: dict[str, Any], layout: str, mode: str) -> dict[str, Any] | None:
    metrics = _dict(summary.get("metrics"))
    aggregate = _dict(metrics.get("aggregate"))
    if aggregate:
        per_prompt = _list(metrics.get("per_prompt"))
        rounds = _list(metrics.get("measured_rounds"))
        requests = metrics.get("request_count")
        warmup_requests = metrics.get("warmup_round_requests")
        measured_requests = (
            int(requests) - int(warmup_requests)
            if isinstance(requests, int) and isinstance(warmup_requests, int)
            else None
        )
        return dict(
            decode_tps=_number(aggregate.get("decode_tps")),
            prefill_tps=_number(aggregate.get("prefill_tps")),
            avg_accept=_number(aggregate.get("avg_accept")),
            decode_median=_median_prompts(per_prompt, "decode_tps"),
            prefill_median=_median_prompts(per_prompt, "prefill_tps"),
            prompt_count=len(per_prompt) or None,
            requests=requests if isinstance(requests, int) else None,
            measured_requests=measured_requests,
            warmup_rounds=1 if warmup_requests else 0,
            measured_rounds=len(rounds) if rounds else None,
            wall_tps=None,
            soak=False,
        )
    rep = _dict(metrics.get("replicas"))
    if rep:
        if rep.get("mode") == "soak" or "elapsed_s" in rep:
            dispersion = _dict(rep.get("dispersion"))
            sum_active = _dict(dispersion.get("sum_active"))
            per_proc = _dict(dispersion.get("per_process"))
            gpu0 = _dict(per_proc.get("gpu0"))
            accept_stats = _dict(gpu0.get("avg_accept"))
            wall_stats = _dict(dispersion.get("wall_tps"))
            decode_sum = _dict(sum_active.get("decode_tps"))
            prefill_sum = _dict(sum_active.get("prefill_tps"))
            return dict(
                decode_tps=_number(decode_sum.get("median")),
                prefill_tps=_number(prefill_sum.get("median")),
                avg_accept=_number(accept_stats.get("median")) if mode == "dflash2" else None,
                decode_median=_number(decode_sum.get("median")),
                prefill_median=_number(prefill_sum.get("median")),
                prompt_count=14,
                requests=rep.get("requests_total"),
                measured_requests=rep.get("requests_measured"),
                warmup_rounds=1,
                measured_rounds=rep.get("measured_rounds"),
                wall_tps=_number(rep.get("wall_tps_soak")) or _number(wall_stats.get("median")),
                soak=True,
            )
        sum_active = _dict(rep.get("sum_active"))
        per_process = _dict(rep.get("per_process"))
        gpu0 = _dict(per_process.get("gpu0"))
        gpu0_agg = _dict(gpu0.get("aggregate"))
        rounds = _list(rep.get("sum_active_rounds"))
        return dict(
            decode_tps=_number(sum_active.get("decode_tps")),
            prefill_tps=_number(sum_active.get("prefill_tps")),
            avg_accept=_number(gpu0_agg.get("avg_accept")) if mode == "dflash2" else None,
            decode_median=None,
            prefill_median=None,
            prompt_count=14,
            requests=14 * 4 * 2,
            measured_requests=14 * 3 * 2,
            warmup_rounds=1,
            measured_rounds=len(rounds) or 3,
            wall_tps=_number(rep.get("wall_tps_median")),
            soak=False,
        )
    aggregate = _dict(summary.get("aggregate_protocol_from_prompt_medians"))
    if aggregate:
        round_stats = _dict(summary.get("round_stats"))
        per_prompt = _list(summary.get("per_prompt_median"))
        decode_stats = _dict(round_stats.get("decode_tps"))
        prefill_stats = _dict(round_stats.get("prefill_tps"))
        wall_stats = _dict(round_stats.get("wall_tps"))
        return dict(
            decode_tps=_number(aggregate.get("decode_tps")),
            prefill_tps=_number(aggregate.get("prefill_tps")),
            avg_accept=_number(aggregate.get("avg_accept")),
            decode_median=_number(decode_stats.get("median")) or _median_prompts(per_prompt, "decode_tps"),
            prefill_median=_number(prefill_stats.get("median")) or _median_prompts(per_prompt, "prefill_tps"),
            prompt_count=14,
            requests=summary.get("total_responses"),
            measured_requests=summary.get("measured_requests"),
            warmup_rounds=1,
            measured_rounds=summary.get("measured_rounds"),
            wall_tps=_number(wall_stats.get("median")),
            soak=True,
        )
    return None


def _cell_record(cell_dir: Path, summary_path: Path, summary: dict[str, Any]) -> tuple[dict[str, Any] | None, int]:
    manifest, _mtime = _read_json(cell_dir / "manifest.json")
    manifest = manifest if isinstance(manifest, dict) else {}
    meta = _cell_metadata(manifest, summary)
    metrics = _metrics(summary, meta["layout"], meta["mode"])
    mtime = summary_path.stat().st_mtime
    if metrics is None or metrics["decode_tps"] is None and metrics["prefill_tps"] is None:
        return None, round(mtime * 1_000_000_000)
    if summary.get("status") not in (None, "ok") or summary.get("errors"):
        return None, round(mtime * 1_000_000_000)
    measured_rounds = metrics["measured_rounds"]
    reduced = isinstance(measured_rounds, int) and 0 < measured_rounds < 3
    protocol_detail = summary.get("protocol") or manifest.get("protocol_name")
    if metrics["soak"]:
        base = protocol_detail if isinstance(protocol_detail, str) else "panel-engine_rc5-v1"
        protocol_detail = base + "-soak"
    started_utc = manifest.get("started_utc")
    ended_utc = manifest.get("ended_utc")
    started = _parse_time(started_utc) or mtime
    finished = _parse_time(ended_utc) or mtime
    experiment = _experiment_name(cell_dir.parent.name)
    cell = cell_dir.name
    record = q4opt._make_record(
        engine=meta["engine"],
        model=meta["model"],
        quant=meta["quant"],
        mode=meta["mode"],
        mode_raw=meta["mode"],
        source_group=experiment or "two-gpu",
        source_path=f"{cell_dir.parent.name}/{cell}/summary.json",
        mtime=mtime,
        prefill_tps=metrics["prefill_tps"],
        decode_tps=metrics["decode_tps"],
        prefill_tps_median=metrics["prefill_median"],
        decode_tps_median=metrics["decode_median"],
        avg_accept=metrics["avg_accept"],
        avg_accept_median=metrics["avg_accept"],
        placement="1gpu" if meta["layout"] == "single" else None,
        kv="int8",
        max_seq=summary.get("max_seq") or manifest.get("max_seq"),
        max_new=summary.get("max_new") or manifest.get("max_new") or 128,
        prompt_count=metrics["prompt_count"],
        requests=metrics["requests"],
        measured_requests=metrics["measured_requests"],
        reduced=reduced,
        protocol_detail=protocol_detail,
        elapsed_s=metrics["wall_tps"],
        topology=meta["topology"],
        overlap=meta["overlap"],
        ple=meta["ple"],
        experiment=experiment,
        cell=cell,
        variant="soak" if metrics["soak"] else "panel",
        warmup_rounds=metrics["warmup_rounds"],
        measured_rounds=measured_rounds,
        wall_tps=metrics["wall_tps"],
    )
    if record is None:
        return None, round(mtime * 1_000_000_000)
    record["run_id"] = f"twogpu:{experiment or 'two-gpu'}:{cell}"
    record["kind"] = "q4opt"
    record["source"] = "q4opt"
    record["source_group"] = experiment or "two-gpu"
    record["experiment"] = experiment
    record["cell"] = cell
    record["protocol"] = q4opt.PROTOCOL
    record["started_at"] = datetime.fromtimestamp(started, UTC).isoformat(timespec="seconds")
    record["started"] = started
    record["finished_at"] = finished
    return record, round(mtime * 1_000_000_000)


def _parse_time(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _candidates(logs_dir: Path | None, bg_dir: Path | None):
    paths: list[Path] = []
    if logs_dir is not None and logs_dir.is_dir():
        paths.extend(sorted(logs_dir.rglob("summary.json")))
    if bg_dir is not None and bg_dir.is_dir():
        for run_dir in sorted(bg_dir.glob("q4sm-2gpu-*")):
            paths.extend(sorted(run_dir.rglob("summary.json")))
    return paths


def parse_two_gpu(logs_dir=None, bg_dir=None):
    """Parse two-GPU research cells from logs and bg run directories."""
    logs = Path(logs_dir).expanduser() if logs_dir else None
    bg = Path(bg_dir).expanduser() if bg_dir else None
    if (logs is None or not logs.is_dir()) and (bg is None or not bg.is_dir()):
        raise FileNotFoundError("two-GPU research directories not found")
    chosen: dict[tuple[str, str], dict[str, Any]] = {}
    duplicates = []
    skipped = []
    for summary_path in _candidates(logs, bg):
        cell_dir = summary_path.parent
        experiment_dir = cell_dir.parent.name
        if experiment_dir.lower() in SKIP_EXPERIMENTS:
            continue
        experiment = _experiment_name(experiment_dir)
        if experiment is None:
            continue
        summary, _mtime = _read_json(summary_path)
        if summary is None:
            skipped.append(dict(source_path=str(summary_path), error="invalid JSON"))
            continue
        if not isinstance(summary.get("metrics"), dict) and "aggregate_protocol_from_prompt_medians" not in summary:
            continue
        record, stamp = _cell_record(cell_dir, summary_path, summary)
        if record is None:
            skipped.append(dict(source_path=str(summary_path), error="no usable panel metrics"))
            continue
        key = (experiment, record["cell"])
        existing = chosen.get(key)
        if existing is not None:
            duplicates.append(
                dict(key=list(key), kept=existing["record"]["source_path"], skipped=record["source_path"])
            )
            # Prefer the candidate that has a manifest next to the summary.
            if (cell_dir / "manifest.json").is_file() and not existing["has_manifest"]:
                chosen[key] = dict(record=record, stamp=stamp, has_manifest=True)
            continue
        chosen[key] = dict(record=record, stamp=stamp, has_manifest=(cell_dir / "manifest.json").is_file())
    items = sorted(chosen.values(), key=lambda item: (item["record"].get("started") or 0, item["record"]["run_id"]))
    records = [item["record"] for item in items]
    stamps = {item["record"]["run_id"]: item["stamp"] for item in items}
    counts = Counter(record.get("source_group") for record in records)
    experiments = Counter(record.get("experiment") for record in records)
    return dict(
        records=records,
        stamps=stamps,
        sources=dict(counts),
        experiments=dict(experiments),
        parsed_sources=dict(Counter(record.get("source_group") for record in records)),
        duplicates=duplicates,
        skipped=skipped,
    )


def import_dir(logs_dir, bg_dir, storage):
    """Import two-GPU research cells into storage idempotently."""
    parsed = parse_two_gpu(logs_dir, bg_dir)
    storage.migrate()
    entries = [
        (record["run_id"], parsed["stamps"][record["run_id"]], encoded(record)) for record in parsed["records"]
    ]
    updated = storage.upsert_many(entries)
    return dict(
        schema_version=2,
        found=len(entries),
        updated=updated,
        unchanged=len(entries) - updated,
        sources=parsed["sources"],
        experiments=parsed["experiments"],
        duplicates=parsed["duplicates"],
        skipped=parsed["skipped"],
    )
