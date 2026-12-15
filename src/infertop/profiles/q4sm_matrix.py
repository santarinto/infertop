"""Read the q4sm65 matrix's declared packs and live cell artifacts."""

import contextlib
import json
import re
from collections import defaultdict
from statistics import mean, median
from typing import Any

from infertop.i18n import tr
from infertop.sources.timeline import LABEL, read

FOLDER = "q4sm65-matrix"
SPEED = re.compile(r"speed-(control|panel)-([\w.-]+)-(bf16|f16|iq4_nl|q8_0)-(nospec|dflash2)")
QUALITY = re.compile(r"gateB-(gsm8k|humaneval)-([\w.-]+)-(bf16|f16|iq4_nl|q8_0)")
LIMITS = {"speed": 16, "quality": 8}


def pack_of(stage):
    if m := SPEED.fullmatch(stage or ""):
        return m[2]
    if m := QUALITY.fullmatch(stage or ""):
        return m[2]
    if stage and (stage.startswith("arc-") or stage.startswith("kld-dump-")):
        return stage.split("-", 2)[-1] if stage.startswith("arc-") else stage.removeprefix("kld-dump-")
    return None


def speed_dir(folder):
    return folder / FOLDER / "speed"


def engine_log(folder, stage):
    if m := SPEED.fullmatch(stage or ""):
        panel, pack, ple, mode = m.groups()
        return folder / FOLDER / "speed" / f"{panel}-{pack}__{ple}__{mode}.engine.log"
    return None


def declared_placements(folder):
    raw, _ = read(folder / FOLDER / "packs-declared.tsv", 65536)
    placements = {}
    for line in raw.splitlines():
        cells = line.split("\t")
        if len(cells) == 4 and LABEL.fullmatch(cells[0]) and cells[3] in ("1gpu", "1gpu+ram"):
            placements[cells[0]] = cells[3]
    return placements


def pack_placement(folder, pack):
    return declared_placements(folder).get(pack, "?")


def pack_progress(folder, rows, active):
    declared = declared_placements(folder)
    packs: dict[str, dict[str, object]] = {}

    def pack(name):
        return packs.setdefault(name, dict(name=name, active=False, failures=0, speed=0, quality=0))

    for name, placement in declared.items():
        pack(name)["placement"] = placement
    for stage, row in rows.items():
        cell = _cell(stage)
        if cell:
            item = pack(cell["pack"])
            if row["state"] != "running":
                item[cell["kind"]] += 1
                item["failures"] += row["state"] in ("fail", "stopped")
            item["active"] |= stage == active
    return list(packs.values())


def _cell(stage):
    """Classify a matrix cell: kind, pack and a workload variant."""
    if m := SPEED.fullmatch(stage or ""):
        return dict(kind="speed", pack=m[2], subtype=f"{m[1]}:{m[4]}")
    if m := QUALITY.fullmatch(stage or ""):
        return dict(kind="quality", pack=m[2], subtype=m[1])
    return None


def _averages(items):
    """Duration averages from completed cells under progressively wider keys."""
    maps: dict[str, Any] = {"specific": {}, "pack": {}, "subtype": {}, "kind": {}}
    for _stage, c, duration in items:
        maps["specific"].setdefault((c["kind"], c["pack"], c["subtype"]), []).append(duration)
        maps["pack"].setdefault((c["kind"], c["pack"]), []).append(duration)
        maps["subtype"].setdefault((c["kind"], c["subtype"]), []).append(duration)
        maps["kind"].setdefault(c["kind"], []).append(duration)
    return maps


def _pick_average(maps, c):
    candidates = (
        (maps["specific"].get((c["kind"], c["pack"], c["subtype"])), "matrix-pack"),
        (maps["pack"].get((c["kind"], c["pack"])), "matrix-pack"),
        (maps["subtype"].get((c["kind"], c["subtype"])), "matrix-kind"),
        (maps["kind"].get(c["kind"]), "matrix-kind"),
    )
    for values, basis in candidates:
        if values:
            return mean(values), len(values), basis
    return None, 0, None


def _completed_cells(rows):
    done_counts: dict[tuple[str, str], int] = {}
    done_subtypes: dict[tuple[str, str, str], int] = {}
    completed = []
    for stage, row in rows.items():
        c = _cell(stage)
        if not c or row.get("state") == "running":
            continue
        key = (c["kind"], c["pack"])
        done_counts[key] = done_counts.get(key, 0) + 1
        subtype_key = (c["kind"], c["pack"], c["subtype"])
        done_subtypes[subtype_key] = done_subtypes.get(subtype_key, 0) + 1
        duration = row.get("duration")
        if isinstance(duration, (int, float)) and duration > 0:
            completed.append((stage, c, float(duration)))
    return done_counts, done_subtypes, completed


def _estimate_cell(c, maps, completed, speeds, placements):
    """Estimate one cell duration, scaling by pack speed when the pack has no own samples."""
    kind, pack, subtype = c["kind"], c["pack"], c["subtype"]
    specific = maps["specific"].get((kind, pack, subtype))
    if specific:
        return mean(specific), len(specific), "matrix-pack", f"pack avg n={len(specific)}"
    target_speed = speeds.get(pack)
    if target_speed:
        matching = [
            (duration * speeds[sc["pack"]], sc["pack"])
            for _stage, sc, duration in completed
            if sc["kind"] == kind
            and (subtype is None or sc["subtype"] == subtype)
            and speeds.get(sc["pack"])
        ]
        target_place = placements.get(pack)
        same_place = [units for units, source in matching if placements.get(source) == target_place and target_place]
        units = same_place or [units for units, _source in matching]
        if units:
            detail = f"{target_speed:.1f} tok/s, n={len(units)}"
            return median(units) / target_speed, len(units), "matrix-scaled", detail
    pack_values = maps["pack"].get((kind, pack))
    if pack_values:
        return mean(pack_values), len(pack_values), "matrix-pack", f"pack avg n={len(pack_values)}"
    subtype_values = maps["subtype"].get((kind, subtype)) if subtype else None
    if subtype_values:
        return mean(subtype_values), len(subtype_values), "matrix-kind", f"kind avg n={len(subtype_values)}"
    kind_values = maps["kind"].get(kind)
    if kind_values:
        return mean(kind_values), len(kind_values), "matrix-kind", f"kind avg n={len(kind_values)}"
    return None, 0, None, None


def _future_remaining(maps, completed, speeds, placements, packs, done_counts, done_subtypes, active_cell):
    remaining = 0.0
    known = True

    def add_estimate(pack, kind, subtype, count):
        nonlocal remaining, known
        if not count:
            return
        cell = dict(kind=kind, pack=pack, subtype=subtype)
        estimate, _samples, _basis, _detail = _estimate_cell(cell, maps, completed, speeds, placements)
        if estimate is None:
            known = False
        else:
            remaining += count * estimate

    for pack in packs:
        active_here = int(bool(active_cell and active_cell["pack"] == pack and active_cell["kind"] == "speed"))
        future = max(0, LIMITS["speed"] - done_counts.get(("speed", pack), 0) - active_here)
        add_estimate(pack, "speed", None, future)
        for suite in ("gsm8k", "humaneval"):
            active_here = int(
                bool(
                    active_cell
                    and active_cell["pack"] == pack
                    and active_cell["kind"] == "quality"
                    and active_cell["subtype"] == suite
                )
            )
            planned = LIMITS["quality"] // 2
            future = max(0, planned - done_subtypes.get(("quality", pack, suite), 0) - active_here)
            add_estimate(pack, "quality", suite, future)
    return remaining, known


def _extras_pending(packs, rows):
    extras = []
    for pack in packs:
        for name, kind in ((f"arc-{pack}", "arc"), (f"kld-dump-{pack}", "kld")):
            if name not in rows:
                extras.append(dict(name=name, kind=kind, estimate_s=None, basis="no estimate"))
    if "kld-compare" not in rows:
        extras.append(dict(name="kld-compare", kind="kld", estimate_s=None, basis="no estimate"))
    return extras


def plan_summary(folder, rows, active=None, elapsed_s=None):
    """Estimate remaining matrix cells, scaling unsampled packs by speed tok/s."""
    placements = declared_placements(folder)
    packs = list(placements)
    for stage in rows:
        if (c := _cell(stage)) and c["pack"] not in packs:
            packs.append(c["pack"])
    if not packs:
        return None
    done_counts, done_subtypes, completed = _completed_cells(rows)
    done_total = sum(done_counts.values())
    active_cell = _cell(active) if active else None
    if not active_cell and not done_total:
        return None
    maps = _averages(completed)
    speeds = pack_speeds(folder)
    current_estimate = current_basis = current_detail = None
    current_samples = 0
    if active_cell:
        current_estimate, current_samples, current_basis, current_detail = _estimate_cell(
            active_cell, maps, completed, speeds, placements
        )
    elif active and active.startswith(("arc-", "kld-dump-", "kld-compare")):
        current_basis = "matrix-extra"
        current_detail = "no estimate"
    remaining, known = _future_remaining(
        maps, completed, speeds, placements, packs, done_counts, done_subtypes, active_cell
    )
    current_remaining = None
    if active_cell:
        if current_estimate is None:
            known = False
        else:
            current_remaining = max(0.0, current_estimate - (elapsed_s or 0))
            remaining += current_remaining
    total_cells = len(packs) * (LIMITS["speed"] + LIMITS["quality"])
    extras = _extras_pending(packs, rows)
    return dict(
        current_estimate_s=round(current_estimate) if current_estimate is not None else None,
        current_basis=current_basis,
        current_basis_detail=current_detail,
        current_samples=current_samples,
        current_remaining_s=round(current_remaining) if current_remaining is not None else None,
        remaining_s=round(remaining) if known else None,
        cells_done=done_total,
        cells_total=total_cells,
        cells_percent=round(done_total * 100 / total_cells, 1) if total_cells else None,
        active_cell=bool(active_cell),
        extras_pending=extras,
    )


def dynamics(folder, rows, active=None, elapsed_s=None, limit=4):
    """Recent cell durations vs peers, plan pace and completed-cell speed."""
    summary = plan_summary(folder, rows, active, elapsed_s)
    if summary is None:
        return None
    completed = []
    for stage, row in rows.items():
        c = _cell(stage)
        if not c or row.get("state") == "running":
            continue
        duration = row.get("duration")
        if isinstance(duration, (int, float)) and duration > 0:
            completed.append((stage, c, float(duration), row))
    completed.sort(key=lambda item: (item[3].get("end") or 0, item[3].get("start") or 0, item[0]))
    maps = _averages([(stage, c, duration) for stage, c, duration, _row in completed])
    recent = []
    for stage, c, duration, row in completed[-limit:]:
        expected, samples, basis = _pick_average(maps, c)
        delta = round((duration / expected - 1) * 100, 1) if expected else None
        recent.append(
            dict(
                name=stage,
                pack=c["pack"],
                kind=c["kind"],
                state=row.get("state"),
                duration_s=duration,
                expected_s=round(expected) if expected else None,
                delta_pct=delta,
                samples=samples,
                basis=basis,
            )
        )
    recent.reverse()
    recent_rate = None
    if elapsed_s and summary["cells_done"]:
        recent_rate = round(summary["cells_done"] * 3600 / elapsed_s, 1)
    window = completed[-8:]
    if len(window) >= 2:
        ends = [item[3].get("end") for item in window]
        starts = [item[3].get("start") for item in window]
        if all(v is not None for v in ends + starts) and max(ends) > min(starts):
            span = max(ends) - min(starts)
            if span > 0:
                recent_rate = round(len(window) * 3600 / span, 1)
    return dict(
        cells_done=summary["cells_done"],
        cells_total=summary["cells_total"],
        cells_percent=summary["cells_percent"],
        cells_per_hour=recent_rate,
        recent=recent,
        recent_speed=recent_speed_cells(folder, 6),
    )


_SPEED_CACHE: dict[tuple[str, float], list[dict[str, object]]] = {}


def _field(values, index, *names):
    for name in names:
        if name in index:
            return values[index[name]]
    return ""


def _speed_row(values, index):
    if values[index["prompt_id"]] != "aggregate":
        return None
    if "status" in index and values[index["status"]] != "ok":
        return None
    try:
        decode = float(values[index["decode_tps"]])
    except (ValueError, IndexError):
        return None
    prefill = None
    if "prefill_tps" in index:
        with contextlib.suppress(ValueError, IndexError):
            prefill = float(values[index["prefill_tps"]])
    setname = _field(values, index, "prompt_set", "set")
    pack = _field(values, index, "quant", "pack")
    ple = _field(values, index, "ple")
    mode = _field(values, index, "mode")
    return dict(
        name=f"speed-{setname}-{pack}-{ple}-{mode}",
        pack=pack,
        decode_tps=decode,
        prefill_tps=prefill,
    )


def _speed_cells(folder):
    for name in ("results.tsv", "speed-results.tsv"):
        path = folder / FOLDER / name
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        key = (str(path), mtime)
        if key in _SPEED_CACHE:
            return _SPEED_CACHE[key]
        raw, _ = read(path, 524288, tail=True)
        lines = raw.splitlines()
        if not lines:
            return []
        header = lines[0].split("\t")
        if "decode_tps" not in header or "prompt_id" not in header:
            continue
        index = {field: i for i, field in enumerate(header)}
        cells = []
        for line in lines[1:]:
            values = line.split("\t")
            if len(values) == len(header) and (cell := _speed_row(values, index)):
                cells.append(cell)
        _SPEED_CACHE.clear()
        _SPEED_CACHE[key] = cells
        return cells
    return []


def pack_speeds(folder):
    """Median aggregate decode tok/s per pack from the speed-stage TSV."""
    by_pack: dict[str, list[float]] = defaultdict(list)
    for cell in _speed_cells(folder):
        if cell.get("pack") and cell.get("decode_tps") is not None:
            by_pack[str(cell["pack"])].append(float(cell["decode_tps"]))
    return {pack: median(values) for pack, values in by_pack.items() if values}


def recent_speed_cells(folder, limit=6):
    """Last aggregate speed cells from results.tsv (bounded read, mtime cached)."""
    return _speed_cells(folder)[-limit:]


def cell_progress(folder, stage, counts):
    """Best-effort per-task progress for the current cell from partial artifacts."""
    if m := QUALITY.fullmatch(stage or ""):
        suite, pack, ple = m.groups()
        total = 200 if suite == "gsm8k" else 164
        prompt = counts.get("prompt") if isinstance(counts, dict) else None
        if isinstance(prompt, int) and 0 <= prompt <= total:
            return dict(done=prompt, total=total, source="log")
        gateb = folder / FOLDER / "gateb"
        for path in sorted(gateb.glob(f"{suite}-{ple}__{pack}_*.jsonl")):
            raw, _ = read(path, 524288, tail=True)
            done = sum(1 for line in raw.splitlines() if line.strip())
            if 0 <= done <= total:
                return dict(done=done, total=total, source=path.name)
        for path in sorted(gateb.glob(f"{suite}-{ple}__{pack}_*.json")):
            raw, _ = read(path, 2 * 1024 * 1024, tail=True)
            try:
                doc = json.loads(raw)
                details = doc["CUSTOM"]["details"]
                if isinstance(details, list) and len(details) <= total:
                    return dict(done=len(details), total=total, source=path.name)
            except (ValueError, KeyError, TypeError):
                continue
        return dict(done=None, total=total, source=None)
    if stage and stage.startswith("arc-"):
        pack = stage.removeprefix("arc-")
        total = 500
        path = folder / FOLDER / "gateb" / f"arc-{pack}_arc_items.jsonl"
        raw, _ = read(path, 524288, tail=True)
        done = sum(1 for line in raw.splitlines() if line.strip())
        if 0 < done <= total:
            return dict(done=done, total=total, source=path.name)
        return dict(done=None, total=total, source=None)
    return None


def cell_label(stage):
    """Short cell label for the dynamics block."""
    if m := SPEED.fullmatch(stage or ""):
        panel, pack, ple, mode = m.groups()
        return f"{'c' if panel == 'control' else 'p'} {pack} {ple} {'ns' if mode == 'nospec' else 'df2'}"
    if m := QUALITY.fullmatch(stage or ""):
        suite, pack, ple = m.groups()
        return f"{'gsm' if suite == 'gsm8k' else 'he'} {pack} {ple}"
    return stage or "-"


def load_phase(raw):
    """Best-effort engine startup phase from the stage engine log."""
    if not raw:
        return None
    if "Ready!" in raw:
        return tr("engine ready, waiting for the first prompt")
    if "Experts resident" in raw:
        return tr("experts resident, preparing the first prompt")
    if "Loaded PLE" in raw:
        return tr("PLE loaded, laying out experts")
    if "Loaded dense weights" in raw:
        need = re.search(r"PLE table: need=([\d.]+) GiB", raw)
        size = f" ({need[1]} GiB)" if need else ""
        return tr("loading PLE table{size} into UVA RAM, this may take minutes", size=size)
    if "[memcheck] PLE table" in raw:
        return tr("checking and loading the PLE table")
    if "embed_tokens" in raw or "GPU:" in raw:
        return tr("loading dense weights")
    if "SPEED_ENV" in raw or "GPU_PRE" in raw:
        return tr("starting engine")
    return None


def cell_description(folder, stage, counts, raw=""):
    if m := SPEED.fullmatch(stage or ""):
        panel, pack, ple, mode = m.groups()
        mode = tr("no speculation") if mode == "nospec" else "DFlash2"
        title = tr("control") if panel == "control" else tr("panel")
        meta_raw, _ = read(folder / FOLDER / "speed" / f"{panel}-prompts.meta.json", 65536)
        try:
            meta = json.loads(meta_raw)
            n, warmup, reps, tokens = (meta[k] for k in ("n_prompts", "warmup", "reps", "max_new"))
            if not all(type(v) is int for v in (n, warmup, reps, tokens)) or min(n, reps, tokens) <= 0 or warmup < 0:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return tr(
                "Speed test · pack {pack} · PLE {ple} · {mode} · {title}",
                pack=pack,
                ple=ple,
                mode=mode,
                title=title,
            )
        prompt = counts.get("prompt")
        if prompt and prompt <= n * (warmup + reps):
            round_i, prompt_i = divmod(prompt - 1, n)
            label = (
                tr("warmup {index}/{warmup}", index=round_i + 1, warmup=warmup)
                if round_i < warmup
                else tr("repeat {index}/{reps}", index=round_i + 1 - warmup, reps=reps)
            )
            title = tr(
                "{title} {input_tokens}×{tokens} · prompt {prompt}/{n} · {label}",
                title=title,
                input_tokens=counts["prompt_tokens"],
                tokens=tokens,
                prompt=prompt_i + 1,
                n=n,
                label=label,
            )
        else:
            phase = load_phase(raw) or tr("waiting for engine output")
            title = tr(
                "{title} · {n} prompts × up to {tokens} new tokens · {phase}",
                title=title,
                n=n,
                tokens=tokens,
                phase=phase,
            )
        return tr(
            "Speed test · pack {pack} · PLE {ple} · {mode} · {title}",
            pack=pack,
            ple=ple,
            mode=mode,
            title=title,
        )
    if m := QUALITY.fullmatch(stage or ""):
        suite, pack, ple = m.groups()
        label, total = ("GSM8K", 200) if suite == "gsm8k" else ("HumanEval", 164)
        prompt = counts.get("prompt")
        progress = (
            tr("task {prompt}/{total}", prompt=prompt, total=total)
            if prompt and prompt <= total
            else tr("{total} tasks · batch progress is not logged", total=total)
        )
        return tr(
            "Quality check · {label} · pack {pack} · PLE {ple} · {progress}",
            label=label,
            pack=pack,
            ple=ple,
            progress=progress,
        )
    if stage and stage.startswith("arc-"):
        return tr(
            "ARC-Challenge check · pack {pack} · PLE IQ4_NL",
            pack=stage.removeprefix("arc-"),
        )
    if stage and stage.startswith("kld-dump-"):
        return tr(
            "Writing logits for KLD · pack {pack} · PLE IQ4_NL",
            pack=stage.removeprefix("kld-dump-"),
        )
    return {
        "build-engine": tr(
            "Building CUDA sm_75 engine · nvcc compiles, ptxas emits GPU code · measurements after build"
        ),
        "cpu-tests": tr("CPU tests for PLE GGUF loading and sm_75 validation · GPU waits for checks"),
        "gsm-convert": tr("Converting and validating 200 GSM8K tasks · GPU waits"),
        "freeze-datasets": tr("Freezing datasets and their checksums · GPU waits"),
        "speed-aggregate": tr("Aggregating speed medians from completed cells"),
        "kld-compare": tr("Comparing saved logits with the reference pack"),
        "summary-quality": tr("Checking completeness and building quality summary"),
        "summary-tsv": tr("Checking and saving the final table"),
    }.get(stage)
