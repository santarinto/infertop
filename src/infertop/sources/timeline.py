"""Read-only run timeline. Never execute commands or source run scripts."""

import json
import os
import re
import stat
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from infertop import runtime
from infertop.parsers import runparse

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
# Only public labels belong in the protocol.
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}")
KEYS = {"tokens", "mismatches", "errors", "done", "total", "prompts", "warnings", "rows"}


def read(path, limit=524288, tail=False):
    """Read a regular file safely. limit=None streams the whole file."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return "", None
            if limit is None:
                stream.seek(0)
                data = stream.read()
            else:
                if tail and info.st_size > limit:
                    stream.seek(-limit, 2)
                    stream.readline(limit)
                data = stream.read(limit)
            return data.decode(errors="replace"), info.st_mtime
    except OSError:
        return "", None


def iter_lines(path):
    """Stream all lines of a regular log file without an artificial size cap."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return
            for raw in stream:
                yield raw.decode(errors="replace").rstrip("\r\n")
    except OSError:
        return


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def metadata(folder):
    if not ID.fullmatch(folder.name) or folder.is_symlink():
        return None
    raw, updated = read(folder / "meta.json", 65536)
    try:
        meta = json.loads(raw)
        if meta["status"] not in ("running", "done", "failed", "stopped"):
            return None
        for name in ("pgid", "exit_code"):
            if type(meta.get(name)) is not int:
                meta[name] = None
        if not isinstance(meta.get("cmd"), list):
            meta["cmd"] = []
        return dict(meta, folder=folder, updated=updated, started=timestamp(meta["start_ts"]))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None


def script(meta):
    work = runtime.settings().work_dir
    if work is None:
        return ""
    work_path = work.resolve()
    for arg in reversed(meta.get("cmd") or []):
        if not isinstance(arg, str) or not re.fullmatch(r"[\w./~-]+\.sh", arg):
            continue
        path = Path(arg).expanduser() if not arg.startswith("~") or arg.startswith("~/") else None
        if path and path.is_absolute() and path.resolve().is_relative_to(work_path):
            return read(path, 131072)[0]
    return ""


def legacy_plan(text):
    return runtime.profile().legacy_plan(text)


def manifest(folder):
    """Read the first valid protocol manifest in the active profile."""
    for name in getattr(runtime.profile(), "MANIFESTS", ("infertop-protocol.json",)):
        raw, _ = read(folder / name, 65536)
        if not raw:
            continue
        try:
            value = json.loads(raw)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def checkpoint_messages(folder):
    """Stream checkpoints.log line by line (bounded per line, never a FIFO)."""
    path = folder / "checkpoints.log"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return
            while line := stream.readline(1 << 20):
                if not line.endswith(b"\n"):
                    # Finish a writer's partial line only if the file ends; a
                    # live writer may be halfway through one record.
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(1 << 20)
                    if not line:
                        return
                try:
                    when, msg = line.decode(errors="replace").rstrip("\r\n").split("\t", 1)
                    yield timestamp(when), msg
                except (ValueError, OverflowError):
                    continue
    except OSError:
        return


def checkpoint_events(folder):
    yield from parse_checkpoints(checkpoint_messages(folder))


def parse_checkpoints(messages):
    profile = runtime.profile()
    gate_b = getattr(profile, "GATE_B", ())
    ab = getattr(profile, "AB", {})
    for t, msg in messages:
        parsed = runparse.checkpoint_message(msg)
        if parsed:
            state, name, variant = parsed
            if not LABEL.fullmatch(name):
                continue
            if name not in gate_b:
                variant = None
            yield t, state, name, variant
        else:
            for marker, name in ab.items():
                if msg.startswith(marker) or name == "build" and msg.startswith(("build done", "build FAILED")):
                    state = (
                        "fail"
                        if "FAILED" in msg or re.search(r"fail=[1-9]", msg)
                        else "ok"
                        if " done" in msg
                        else "start"
                    )
                    yield t, state, name, None


def matrix_checkpoints(messages):
    """Use actual start/end pairs. The shell's loops expand at run time."""
    opened = set()
    for t, msg in messages:
        parsed = runparse.matrix_checkpoint(msg)
        if not parsed:
            continue
        if parsed[0] == "start":
            name = parsed[1]
            if LABEL.fullmatch(name):
                opened.add(name)
                yield t, "start", name
        elif parsed[0] == "cached":
            name = parsed[1]
            if LABEL.fullmatch(name):
                yield t, "cached", name
        else:
            state, name = parsed[1], parsed[2]
            if LABEL.fullmatch(name) and name in opened:
                opened.remove(name)
                yield t, state, name


def checkpoints(folder):
    for t, state, name, variant in checkpoint_events(folder):
        if variant is None:
            yield t, state, name


def valid_log(name):
    parts = name.split("/") if isinstance(name, str) else []
    return len(parts) in (1, 2) and name.endswith(".log") and all(LABEL.fullmatch(p) for p in parts)


def validate(e):
    if not isinstance(e, dict) or e.get("v") != 1 or type(e.get("ts")) is not int or not 0 <= e["ts"] <= 2**40:
        return False
    kind = e.get("event")
    if kind == "plan":
        p = e.get("stages")
        return (
            isinstance(p, dict)
            and 0 < len(p) <= 128
            and all(
                LABEL.fullmatch(k)
                and isinstance(v, list)
                and len(v) <= 128
                and all(isinstance(s, str) and LABEL.fullmatch(s) for s in v)
                and len(v) == len(set(v))
                for k, v in p.items()
            )
        )
    if kind in ("stage", "substep"):
        return isinstance(e.get("name"), str) and LABEL.fullmatch(e["name"]) and ("log" not in e or valid_log(e["log"]))
    if kind == "counter":
        c = e.get("values")
        return (
            isinstance(c, dict)
            and bool(c)
            and all(k in KEYS and type(v) is int and 0 <= v < 2**63 for k, v in c.items())
        )
    return kind == "end" and e.get("result") in ("ok", "fail", "skip")


def events(folder):
    # Stage boundaries may be arbitrarily far back. Stream complete lines,
    # even on long runs. Never consume a writer's partial last record.
    try:
        fd = os.open(folder / "progress.jsonl", os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return
            while line := stream.readline(1 << 20):
                if not line.endswith(b"\n"):
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(1 << 20)
                    continue
                try:
                    e = json.loads(line)
                    if validate(e):
                        yield e
                except (ValueError, RecursionError):
                    continue
    except OSError:
        return


def timeline(meta):
    folder = meta["folder"]
    plan: dict[str, list[Any]] = {}
    rows: dict[str, dict[str, Any]] = {}
    source, active, sub, log = "checkpoints", None, None, None
    sub_start = None
    counts: dict[str, Any] = {}

    def record(t, state, name):
        nonlocal active, sub, sub_start, counts, log
        plan.setdefault(name, [])
        if state == "start":
            rows[name] = dict(start=t, state="running", duration=None)
            active, sub, sub_start, counts, log = name, None, None, {}, None
        else:
            row = rows.setdefault(name, dict(start=None))
            duration = max(0, t - row["start"]) if row["start"] is not None else None
            row.update(state=state, duration=duration, end=t)
            if active == name:
                row["counters"] = counts
                active, sub, sub_start, counts = None, None, None, {}

    for e in events(folder):
        kind, t = e["event"], e["ts"]
        if kind == "plan" and not plan:
            plan = e["stages"]
            source = "progress"
        elif kind == "stage" and not active and e["name"] in plan and e["name"] not in rows:
            record(t, "start", e["name"])
            log = e.get("log")
        elif active and kind == "substep" and e["name"] in plan[active]:
            if sub is not None and t > sub_start:
                rows[active].setdefault("durations", {})[sub] = t - sub_start
            sub, sub_start, counts = e["name"], t, {}
        elif active and kind == "counter":
            counts.update(e["values"])
        elif active and kind == "end":
            if sub is not None and t > sub_start:
                rows[active].setdefault("durations", {})[sub] = t - sub_start
            record(t, e["result"], active)

    profile = runtime.profile()
    gate_b = getattr(profile, "GATE_B", ())
    gate_b_variants = getattr(profile, "GATE_B_VARIANTS", ())
    matrix_begin = getattr(profile, "MATRIX_BEGIN", None) or ""
    script_text = script(meta)
    messages = list(checkpoint_messages(folder))
    begin = next((msg for _, msg in messages if matrix_begin and msg.startswith(matrix_begin)), "")
    matrix = bool(begin or (matrix_begin and f'stage "{matrix_begin}' in script_text))
    if source != "progress" and matrix:
        for t, state, name in matrix_checkpoints(messages):
            record(t, state, name)
    elif source != "progress":
        plan = legacy_plan(script_text)
        source = "script" if plan else "checkpoints"
        previous_end = None
        for t, state, name, variant in parse_checkpoints(messages):
            if name in gate_b and state == "start" and variant is None:
                plan.setdefault(name, list(gate_b_variants))
                record(t, state, name)
                sub, sub_start = plan[name][0], t
                previous_end = None
                continue
            if variant is not None:
                if active != name or variant not in plan[name]:
                    continue
                if state == "start":
                    sub, sub_start = variant, t
                    continue
                row = rows[name]
                results = row.setdefault("variant_states", {})
                if variant in results:
                    continue
                results[variant] = state
                if sub == variant and sub_start is not None and state == "ok" and t > sub_start:
                    row.setdefault("durations", {})[variant] = t - sub_start
                sub = next((v for v in plan[name] if v not in results), None)
                sub_start = t if sub else None
                if not sub:
                    record(t, "fail" if "fail" in results.values() else "ok", name)
                    previous_end = t
                continue
            if name in ("gateA-iq4", "gateA-q8") and state in ("skip", "fail"):
                targets = [k for k in plan if k.startswith("gateA-") and k.endswith(name[5:])]
                if name == "gateA-q8" and "ple-q8" in plan and "ple-q8" not in rows:
                    record(t, "skip", "ple-q8")
                if targets:
                    for key in targets:
                        record(t, state, key)
                    continue
            if name == "ple-q8" and previous_end is not None:
                record(previous_end, "start", name)
            record(t, state, name)
            previous_end = t if state != "start" else None
        if (
            not active
            and meta["status"] == "running"
            and previous_end
            and "ple-q8" in plan
            and "ple-q8" not in rows
            and "gateA-s4tree-iq4" in rows
        ):
            record(previous_end, "start", "ple-q8")

    if active and meta["status"] != "running":
        record(meta["updated"], {"done": "ok", "failed": "fail", "stopped": "stopped"}[meta["status"]], active)
    checkpoint_eta = re.search(r"\beta~\d+h\(([1-9]\d{0,8})s\)", begin)
    script_eta = re.search(r"^[ \t]*EXPECTED_S=([1-9]\d{0,8})[ \t]*(?:#.*)?$", script_text, re.M)
    eta_match = checkpoint_eta or script_eta
    planned_s = int(eta_match[1]) if eta_match else None
    return dict(
        plan=plan,
        rows=rows,
        active=active,
        source=source,
        sub=sub,
        sub_start=sub_start,
        counts=counts,
        log=log,
        matrix=matrix,
        planned_s=planned_s,
        planned_source="checkpoint" if checkpoint_eta else "script" if script_eta else None,
    )


def samples(timelines):
    history: dict[object, list[Any]] = {}
    for tl in timelines:
        for name, row in tl["rows"].items():
            if row["state"] == "ok" and row["duration"]:
                history.setdefault(name, []).append(row["duration"])
                for step, duration in row.get("durations", {}).items():
                    history.setdefault((name, step), []).append(duration)
    return history


def estimate(name, history, rows):
    if history.get(name):
        return round(median(history[name])), "history", len(history[name])
    if name.startswith("gateA-") and name.endswith("-q8"):
        peer = name[:-2] + "iq4"
        row = rows.get(peer, {})
        if row.get("state") == "ok" and row.get("duration"):
            return round(row["duration"]), "analog-iq4", 1
        if history.get(peer):
            return round(median(history[peer])), "analog-iq4", len(history[peer])
    return None, None, 0
