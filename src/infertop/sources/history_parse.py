"""Read saved run artifacts. Protocol fields without evidence stay unknown."""

import csv
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from infertop import runtime
from infertop.parsers import runparse
from infertop.sources import matrix
from infertop.sources import timeline as events

KINDS = {"gate", "bench", "ab", "other", "eval"}
SOURCES = {"legacy", "recorded", "manual", "gate-b"}
FIELDS = (
    "kv",
    "max_seq",
    "embed_uva",
    "mode",
    "prompt_source",
    "prompt_len",
    "binary_sha",
    "commit",
    "max_new",
    "ple",
    "execution",
    "flags",
    "temp",
    "dataset",
    "ref",
    "placement",
    "task_type",
    "prompt_id",
    "expected_s",
    "backend",
    "prompt_set",
    "prompt_len_min",
    "prompt_len_max",
    "prompt_sha",
)
PLACEMENTS = ("1gpu", "1gpu+ram")
METRICS = ("prefill_tps", "decode_tps", "avg_accept", "ttft_s", "wall_s", "vram_peak_mib", "host_rss_kb")
PACK_FIELDS = ("bpw", "pack_bytes")
HASH = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{7,40}")
GATE_BLOCK = runparse.GATE_BLOCK


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n >= 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def integer(value):
    n = number(value)
    return int(n) if n is not None and n.is_integer() else None


def label(value):
    return value.lower() if isinstance(value, str) and events.LABEL.fullmatch(value) else None


def digest(value, pattern):
    return value.lower() if isinstance(value, str) and pattern.fullmatch(value.lower()) else None


def pack_size(values):
    result = {}
    for field in PACK_FIELDS:
        value = values.get(field)
        parse = number if field == "bpw" else integer
        if type(value) is not bool and (size := parse(value)):
            result[field] = size
    return result


def boolean(value):
    if isinstance(value, bool):
        return value
    return {"true": True, "false": False, "1": True, "0": False}.get(str(value).lower())


def protocol(values):
    flags = values.get("flags", {})
    try:
        if isinstance(flags, str):
            flags = json.loads(flags)
        if not isinstance(flags, dict):
            raise ValueError("flags must be an object")
        json.dumps(flags, allow_nan=False)
    except (ValueError, RecursionError):
        flags = None
    temperatures = [
        container[k]
        for container in (values, flags or {})
        for k in ("temp", "temperature")
        if k in container and container[k] not in (None, "")
    ]
    known = {number(value) if type(value) is not bool else None for value in temperatures}
    temp = next(iter(known)) if len(known) == 1 else None
    if flags is not None:
        flags = {k: v for k, v in flags.items() if k not in ("temp", "temperature")}
    parsed = {k: label(values.get(k)) for k in FIELDS}
    parsed["temp"] = temp
    for key in ("max_seq", "prompt_len", "max_new", "expected_s", "prompt_len_min", "prompt_len_max"):
        parsed[key] = integer(values.get(key))
    # Placement values contain "+", which the generic LABEL rejects; accept
    # exactly the two known residency modes (1gpu vs 1gpu+ram hybrid).
    parsed["placement"] = values.get("placement") if values.get("placement") in PLACEMENTS else None
    parsed.update(
        embed_uva=boolean(values.get("embed_uva")),
        flags=flags,
        binary_sha=digest(values.get("binary_sha"), HASH),
        prompt_sha=digest(values.get("prompt_sha"), HASH),
        commit=digest(values.get("commit"), COMMIT),
    )
    if parsed["prompt_source"] not in {"synthetic", "real"}:
        parsed["prompt_source"] = None
    return parsed


def text(path, limit=2**20, tail=False):
    return events.read(path, limit, tail=tail)[0]


def log_text(path):
    return "".join(line + "\n" for line in events.iter_lines(path))


def manifest(folder):
    return events.manifest(folder)


def artifacts(folder):
    for directory, dirs, names in os.walk(folder):
        current = Path(directory)
        if len(current.relative_to(folder).parts) >= 3:
            dirs.clear()
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if events.LABEL.fullmatch(name):
                yield current / name


def old_kind(folder, paths):
    profile = runtime.profile()
    special = {getattr(profile, "PLE_AB", None), getattr(profile, "CARVEOUT_AB", None)}
    if folder.name in special:
        return "ab"
    for kind in ("ab", "bench", "eval"):
        if kind in folder.name.split("-"):
            return kind
    step_folder = getattr(profile, "STEP_FOLDER", None)
    if (
        (step_folder is not None and step_folder.fullmatch(folder.name))
        or "gate" in folder.name.split("-")
        or any(re.match(r"gate-?a", p.name, re.I) for p in paths)
    ):
        return "gate"
    return "other"


def preflight(path):
    raw = text(path)
    commit = re.search(r"^([0-9a-f]{7,40}) [^ /].+", raw, re.M)
    sha = re.search(r"^([0-9a-f]{64})\s+\S*/qwen4_fast_iq[^/\s]*$", raw, re.M)
    return (commit[1] if commit else None, sha[1] if sha else None)


def archived_sha(path):
    # Only an engine archived inside the run directory can establish identity.
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 2**20:
            return None
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return None


def engine_rows(raw):
    prompt_len = ready = embed_uva = pending_uva = None
    lines = raw.splitlines() if isinstance(raw, str) else raw
    for line in lines:
        if line.startswith("GPU:"):
            prompt_len = ready = embed_uva = pending_uva = None
        if "embed_tokens" in line and "UVA pinned RAM" in line:
            pending_uva = True
        if startup := runparse.ready(line):
            ready, embed_uva = startup, pending_uva
            prompt_len = pending_uva = None
        if prompt := runparse.prompt(line):
            prompt_len = prompt[1]
        if metric := runparse.metric(line):
            yield dict(
                mode=metric["mode"],
                ntokens=metric["out_tok"],
                decode_tps=metric["decode_tps"],
                avg_accept=metric["accept"],
                prefill_tps=metric["prefill_tps"],
                ttft_s=metric["ttft_s"],
                prompt_len=prompt_len,
                max_seq=ready[0] if ready else None,
                kv=ready[1] if ready else None,
                embed_uva=embed_uva,
            )


def measurement(kind, source, source_path, defaults, row, phase, decode_artifact=False):
    values = {**defaults, **{k: v for k, v in row.items() if v not in (None, "")}}
    p = protocol(values)
    kind = values.get("kind", kind)
    kind = kind if isinstance(kind, str) and kind in KINDS else "other"
    return dict(
        kind=kind,
        source=source,
        source_path=source_path,
        phase=phase,
        model=label(values.get("model")),
        quant=label(values.get("quant")),
        **pack_size(values),
        protocol=p,
        repeat=label(str(values.get("repeat", ""))),
        generated_tokens=integer(values.get("ntokens")),
        decode_artifact=decode_artifact or boolean(values.get("decode_artifact")) is True,
        metrics={k: number(values.get(k)) for k in METRICS},
    )


def file_measurement(folder, path, kind, defaults, row, phase):
    source_path = path.relative_to(folder.parent).as_posix()
    return measurement(
        kind,
        defaults["source"],
        source_path,
        defaults,
        row,
        phase,
        decode_artifact=folder.name == getattr(runtime.profile(), "PLE_AB", None),
    )


def documented(source_file):
    document = json.loads(text(source_file))
    if not isinstance(document, dict):
        raise ValueError("manual import expects one JSON object")
    name = document.get("run_id")
    path = document.get("source_path")
    entries = document.get("measurements")
    if not isinstance(name, str) or not name.startswith("manual-") or not events.ID.fullmatch(name):
        raise ValueError("manual run_id must start with manual-")
    if not isinstance(path, str) or not path.strip() or len(path) > 512 or not path.isprintable():
        raise ValueError("manual source_path must name the source document")
    if not isinstance(entries, list) or not entries or not all(isinstance(e, dict) for e in entries):
        raise ValueError("manual measurements must be a non-empty list of objects")
    start = document.get("started_at")
    settings = document.get("protocol", {})
    kind = document.get("kind", "bench")
    if not isinstance(settings, dict) or not isinstance(kind, str) or kind not in KINDS:
        raise ValueError("invalid manual kind or protocol")
    date = events.timestamp(start) if isinstance(start, str) else 0
    defaults = {**settings, **pack_size(document), "model": document.get("model"), "quant": document.get("quant")}
    rows = [measurement(kind, "manual", path, defaults, entry, "manual") for entry in entries]
    if not all(any(row["metrics"][m] for m in ("prefill_tps", "decode_tps")) for row in rows):
        raise ValueError("manual measurements need a positive prefill_tps or decode_tps")
    return dict(
        run_id=name,
        kind=kind,
        status="done",
        source="manual",
        source_path=path,
        started_at=start if isinstance(start, str) else None,
        started=date,
        finished_at=None,
        exit_code=None,
        protocol=protocol(settings),
        gate_stages=[],
        verifications=[],
        measurements=rows,
    )


def ple_defaults(folder, preflight_path):
    profile = runtime.profile()
    commit, sha = preflight(preflight_path)
    archive = getattr(profile, "ple_archive", lambda _folder: None)(folder)
    if (
        sha
        and archive is not None
        and not archive.is_symlink()
        and not archive.parent.is_symlink()
        and sha == archived_sha(archive / "qwen4_fast_iq_sm75")
    ):
        commit, _ = preflight(archive / "preflight.log")
    return dict(
        model=getattr(profile, "MAIN_MODEL", None),
        kv="int8",
        max_seq=65536,
        embed_uva=True,
        mode="hybrid",
        prompt_source="synthetic",
        binary_sha=sha,
        commit=commit,
        max_new=256,
        execution="graphed",
        flags={"temp": 0, "stop_ids": -1, "prompt_recipe": "arith-198-31-8192"},
    )


def checkpoint_cells(raw):
    for line in raw.splitlines():
        match = re.search(r"\t(cell ok|FAIL: cell) ctx=(\w+) var=(\w+) cycle=(\w+)(.*)", line)
        if match:
            state, ctx, variant, cycle, rest = match.groups()
            data = dict(re.findall(r"(\w+)=([\d.]+)", rest))
            yield (
                state,
                (ctx, variant, cycle),
                dict(
                    context=ctx,
                    variant=variant,
                    cycle=cycle,
                    wall_s=data.get("wall"),
                    prefill_tps=data.get("prefill"),
                    decode_tps=data.get("decode"),
                    avg_accept=data.get("accept"),
                ),
            )


def tsv_rows(path):
    return csv.DictReader(io.StringIO(text(path)), delimiter="\t")


def ple_rows(folder, path, defaults, checkpoints, live):
    cells = list(checkpoint_cells(checkpoints))
    statuses = {key: state for state, key, _ in cells}
    rows = tsv_rows(path) if path.name == "results.tsv" else (row for state, _, row in cells if state == "cell ok")
    for row in rows:
        ctx, variant, cycle = (row.get(k) for k in ("context", "variant", "cycle"))
        if ctx not in ("2k", "32k") or not label(variant) or not label(cycle):
            continue
        row.update(quant=variant, ple=variant, prompt_len=int(ctx[:-1]) * 1024, repeat=cycle)
        state = statuses.get((ctx, variant, cycle))
        phase = (
            "failed"
            if state == "FAIL: cell"
            else "pending"
            if live and state is None
            else "warmup"
            if cycle == "warmup"
            else "measured"
        )
        yield file_measurement(folder, path, "ab", defaults, row, phase)


def log_rows(folder, path, kind, defaults, gate=False):
    for i, row in enumerate(engine_rows(events.iter_lines(path)), 1):
        row["repeat"] = i
        point = file_measurement(folder, path, kind, defaults, row, "diagnostic" if gate else "measured")
        yield point


def step_gate_rows(folder, path, defaults, step, ple):
    profile = runtime.profile()
    raw = log_text(path)
    preflight_log = text(path.parent / "preflight.log")
    pack = re.search(r"(?m)^-r\S*\s.*\s([^\s]+\.q4iq)$", preflight_log)
    pack_name = Path(pack[1]).name if pack else None
    model_files = getattr(profile, "MODEL_FILES", {})
    target = model_files.get(pack_name) if pack_name else None
    base = dict(defaults, kv="bf16", max_seq=4096, temp=0, ple={"iq4": "iq4_nl", "q8": "q8_0"}[ple])
    if target:
        base.update(model=getattr(profile, "MAIN_MODEL", None), quant=target)

    def point(row):
        return file_measurement(folder, path, "gate", base, row, "diagnostic")

    if step == "s3":
        for line in raw.splitlines():
            if match := re.fullmatch(r"(\d+),([\d.]+),([\d.]+),[\d.]+", line):
                yield point(
                    dict(
                        prompt_len=match[1],
                        prompt_source="synthetic",
                        mode="nospec",
                        prefill_tps=match[3],
                        execution="batched",
                    )
                )
        return

    # These archived verifiers print full ordered groups without PROMPT_IDX.
    # Only use the known fixture order when the entire group matches its size.
    board_lengths = getattr(profile, "BOARD_LENGTHS", ())
    lengths: tuple[int, ...] = (*board_lengths, 2049, 2052, 2116)
    if step == "s4tree":
        lengths += (48, 52, 2055, 2059, 4093)
    blocks = list(GATE_BLOCK.finditer(raw))
    for i, block in enumerate(blocks):
        end = blocks[i + 1].start() if i + 1 < len(blocks) else len(raw)
        rows = list(engine_rows(raw[block.end() : end]))
        for j, row in enumerate(rows):
            row["execution"] = block[2]
            if len(rows) == len(lengths):
                row.update(prompt_len=lengths[j], prompt_source="real" if j < len(board_lengths) else "synthetic")
            yield point(row)


def carveout_rows(folder, path, defaults):
    bench = re.fullmatch(r"bench-(2052|4096)-(nospec|dflash2)-(default|gdn|gqa|both)\.log", path.name)
    gate = re.fullmatch(r"gate-a-int8-(default|gdn|gqa|both)-(nospec|dflash2)\.log", path.name)
    if bench is not None:
        cap, mode, carveout = bench.groups()
    elif gate is not None:
        cap, mode, carveout = 4096, gate[2], gate[1]
    else:
        return
    # The old bench log omitted startup flags; an env override for max-seq
    # cannot be recovered from it. Engine output supplies max-seq for Gate A.
    cell = dict(
        defaults,
        model=getattr(runtime.profile(), "MAIN_MODEL", None),
        quant="ud-iq4_xs",
        ple="iq4_nl",
        prompt_source="synthetic",
        prompt_len=cap,
        embed_uva=True,
        kv="int8",
        max_new=32,
        execution="graphed",
        flags=dict(
            carveout=carveout,
            pf_chunk=64,
            matmul="s8tc",
            temp=0,
            stop_ids=-1,
            no_tree=mode == "dflash2",
            prompt_recipe="arith-198-31-8192",
        ),
    )
    yield from log_rows(folder, path, "gate" if gate else "ab", cell, gate=bool(gate))


def matrix_cell_points(folder, defaults, points):
    """Live matrix cells: read per-cell speed JSON files until results.tsv exists."""
    speed = matrix.speed_dir(folder)
    if speed is None or not speed.is_dir():
        return
    for path in sorted(speed.glob("*.json")):
        name = path.name
        if not events.LABEL.fullmatch(name):
            continue
        try:
            cell = json.loads(text(path))
        except (ValueError, TypeError):
            continue
        if not isinstance(cell, dict) or not isinstance(cell.get("prompts"), list):
            continue
        base = dict(
            defaults,
            model=getattr(runtime.profile(), "MAIN_MODEL", None),
            quant=cell.get("pack"),
            ple=cell.get("ple"),
            mode=cell.get("mode"),
            placement=cell.get("placement"),
            backend=cell.get("backend"),
            kv=cell.get("kv"),
            max_seq=cell.get("max_seq"),
            max_new=cell.get("max_new"),
            embed_uva=True,
            flags={},
            temp=0,
            binary_sha=cell.get("binary_sha256"),
            prompt_set=cell.get("set"),
            source=defaults["source"],
        )
        phase = "failed" if cell.get("errors") else "measured"
        rel = path.relative_to(folder.parent).as_posix()
        for pr in cell["prompts"]:
            if not isinstance(pr, dict) or pr.get("decode_tps") is None:
                continue
            row = dict(
                base,
                prompt_id=pr.get("prompt_id"),
                task_type=pr.get("task_type"),
                prompt_len=pr.get("prompt_len"),
                prompt_sha=pr.get("prompt_sha"),
                prompt_source=("synthetic" if cell.get("set") == "control" else "real"),
                decode_tps=pr.get("decode_tps"),
                prefill_tps=pr.get("prefill_tps"),
                avg_accept=pr.get("avg_accept"),
                ttft_s=pr.get("ttft_s"),
            )
            points.append(measurement("bench", defaults["source"], rel, base, row, phase))


def parse(meta):
    profile = runtime.profile()
    folder = meta["folder"]
    files = list(artifacts(folder))
    by_name = {p.name: p for p in files}
    spec = manifest(folder)
    source = "recorded" if spec else "legacy"
    kind = spec.get("kind")
    if not isinstance(kind, str) or kind not in KINDS:
        kind = old_kind(folder, files)
    settings = spec.get("protocol")
    settings = settings if isinstance(settings, dict) else {}
    commit, sha = preflight(by_name.get("preflight.log", folder / "preflight.log"))
    engine = by_name.get("qwen4_fast_iq_sm75")
    if not sha and engine:
        sha = archived_sha(engine)
    head = text(folder / "src-head.txt", 1024).strip()
    defaults = dict(commit=commit or digest(head, COMMIT), binary_sha=sha)
    defaults.update(settings, model=spec.get("model"), quant=spec.get("quant"), source=source)
    defaults.update(pack_size(spec))
    checkpoints = text(folder / "checkpoints.log")
    points = []
    tsv = [p for p in files if p.name == "results.tsv"]
    if folder.name == getattr(profile, "PLE_AB", None):
        defaults.update(ple_defaults(folder, by_name.get("preflight.log", folder / "preflight.log")))
        for path in tsv or [folder / "checkpoints.log"]:
            points.extend(ple_rows(folder, path, defaults, checkpoints, meta["status"] == "running"))
    elif folder.name == getattr(profile, "CARVEOUT_AB", None):
        for path in files:
            points.extend(carveout_rows(folder, path, defaults))
    else:
        for path in tsv:
            for row in tsv_rows(path):
                repeat = str(row.get("repeat") or row.get("cycle") or "")
                row["repeat"] = repeat
                phase = "warmup" if repeat.lower() == "warmup" else "measured"
                if str(row.get("status", "ok")).lower() not in ("ok", "done", "passed"):
                    phase = "failed"
                points.append(file_measurement(folder, path, kind, defaults, row, phase))
        if not tsv:
            matrix_cell_points(folder, defaults, points)
        logs = spec.get("logs")
        logs = logs if isinstance(logs, dict) else {}
        for path in files:
            name = path.relative_to(folder).as_posix()
            gate = bool(re.match(r"gate-?a.*\.log$", path.name, re.I))
            explicit = logs.get(name)
            step_folder = getattr(profile, "STEP_FOLDER", None)
            gate_step = getattr(profile, "GATE_STEP", None)
            if (
                step_folder is not None
                and gate_step is not None
                and step_folder.fullmatch(folder.name)
                and (match := gate_step.fullmatch(path.name))
            ):
                points.extend(step_gate_rows(folder, path, defaults, *match.groups()))
                continue
            if isinstance(explicit, dict):
                log_kind = explicit.get("kind", kind)
                gate = gate or log_kind == "gate"
                cell = {**defaults, **explicit, "kind": "gate" if gate else log_kind, "source": source}
            else:
                log_kind, cell = kind, defaults
            if gate or isinstance(explicit, dict) or (not tsv and path == folder / "run.log"):
                points.extend(log_rows(folder, path, "gate" if gate else log_kind, cell, gate))
    gate_stages = [
        {"stage": name, "status": state, "source": source, "source_path": f"{folder.name}/checkpoints.log"}
        for _, state, name in events.checkpoints(folder)
        if name.lower().startswith("gate")
    ]
    verifications: list[dict[str, Any]] = []
    for path in files:
        if path.name == "summary.txt" or re.match(r"gate-?a.*\.log$", path.name, re.I):
            matched = [
                line
                for line in events.iter_lines(path)
                if len(line) <= 200
                and re.search(
                    r"greedy (?:token )?mismatches|ERROR SUMMARY:|^int8 (?:ids match|ID MISMATCH):"
                    r"|\bfull_match=(?:True|False)$",
                    line,
                )
            ]
            verifications.extend(
                dict(source=source, source_path=path.relative_to(folder.parent).as_posix(), result=line)
                for line in matched
            )
    active_cell = None
    matrix_run = False
    if meta["status"] == "running":
        tl = events.timeline(meta)
        matrix_run = bool(tl["matrix"])
        if match := matrix.SPEED.fullmatch(tl["active"] or ""):
            speed_set, pack, ple, mode = match.groups()
            active_cell = dict(
                stage=tl["active"],
                set=speed_set,
                quant=pack,
                ple=ple,
                mode=mode,
                placement=matrix.pack_placement(folder, pack),
            )
    return dict(
        run_id=folder.name,
        kind=kind,
        status=meta["status"],
        source=source,
        source_path=f"{folder.name}/meta.json",
        started_at=meta["start_ts"],
        started=meta["started"],
        finished_at=meta["updated"] if meta["status"] != "running" else None,
        exit_code=meta.get("exit_code"),
        protocol=protocol(defaults),
        gate_stages=gate_stages,
        verifications=verifications,
        measurements=points,
        matrix=matrix_run if meta["status"] == "running" else False,
        active_cell=active_cell,
    )
