"""One observation model for curses, plain text, progress.txt and agents."""

import os
import re
import shlex
import time
from collections import deque
from datetime import UTC, datetime
from statistics import median
from typing import Any

from infertop import runtime
from infertop.parsers import runparse
from infertop.sources import host as probe
from infertop.sources import matrix
from infertop.sources import timeline as events

REFRESH_SECONDS = 2


def age(now, t):
    return max(0, int(now - t)) if t is not None else None


def mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def percent(value, total):
    return min(100, round(value * 100 / total, 1)) if total else None


def time_percent(elapsed, remaining):
    if elapsed is None or remaining is None or remaining <= 0:
        return None
    return min(99.9, percent(elapsed, elapsed + remaining))


def declared_duration(path, timeline):
    spec = events.manifest(path)
    try:
        value = spec["protocol"]["expected_s"]
        if type(value) in (int, float) and 1 <= value <= 999999999:
            return int(value), "manifest"
    except (KeyError, TypeError):
        pass
    return timeline["planned_s"], timeline["planned_source"]


def gate_b_stages():
    return getattr(runtime.profile(), "GATE_B", ())


def step_estimate(history, active, steps, sub, expected, stage_age, sub_age):
    """Fixed deadlines, independent of buffered counters or prompt lengths."""
    if sub is None or sub_age is None:
        return None, None
    samples = history.get((active, sub))
    if samples:
        duration = round(median(samples))
        if expected is not None:
            # Anchor to the stage deadline once, including after an overrun.
            duration = min(duration, expected - max(0, stage_age - sub_age))
        return (duration if duration > 0 else None), "history"
    # The legacy S4 verifier has no timestamps per prompt. Split its remaining
    # budget at the start of this check, not on each new output line. Other
    # work also consumes this time, so this is an allocation, not a measurement.
    if expected and active.startswith("gateA-") and sub.endswith("memcheck"):
        checks = sum(k.endswith("memcheck") for k in steps[steps.index(sub) :])
        budget = (expected - max(0, stage_age - sub_age)) // checks
        if budget > 0:
            return budget, "memcheck-budget"
    return None, None


RAW_TAIL_RE = re.compile(
    r"^\[(?:merge|memcheck)\]|^GPU_PRE |^GPU: |^SPEED_ENV |^sm_75 |^Loaded dense |^Loaded PLE |"
    r"^Experts resident|^Ready! |^  embed_tokens |SUMMARY|passed|\bFAIL\b"
    r"|racecheck|synccheck|Suffix rollback|Sampled token"
)
ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.-])/(?:[A-Za-z0-9_.~-]+/)*([A-Za-z0-9_.-]+)")


def sanitize_tail_line(line, limit=200):
    """Make an arbitrary log line safe for the fallback tail view."""
    text = "".join(ch if ch.isprintable() else " " for ch in line).strip()
    text = ABS_PATH_RE.sub(r"\1", text)
    return text[:limit]


def quant_from_script(script_text):
    """Best-effort quant label from the run script's --model pack path."""
    m = re.search(r"([A-Za-z0-9_.-]+\.q4iq)", script_text or "")
    if not m:
        return "-"
    pack = m.group(1).rsplit("/", 1)[-1]
    convert = getattr(runtime.profile(), "quant_from_model_file", lambda _name: None)
    return convert(pack) or pack.removesuffix(".q4iq") or "-"


QUANT_TOKEN_RE = re.compile(
    r"(?i)(?:^|[-_.])((?:ud[-_])?(?:iq\d(?:_[a-z0-9]+)?|q\d(?:_[a-z0-9]+)*|bf16|f16|f32|fp16|fp8))(?=$|[-_.])"
)


def quant_from_name(name):
    """Best-effort quant label from a model filename."""
    if not name:
        return None
    convert = getattr(runtime.profile(), "quant_from_model_file", lambda _name: None)
    if label := convert(name):
        return label
    matches = list(QUANT_TOKEN_RE.finditer(name))
    if not matches:
        return None
    return matches[-1][1].upper().replace("UD_", "UD-")


def _arg_from_text(args, *names):
    for index, arg in enumerate(args):
        for name in names:
            if arg == name and index + 1 < len(args):
                return args[index + 1]
            if arg.startswith(name + "="):
                return arg.partition("=")[2]
    return None


def _basename(value):
    if not value:
        return None
    return (str(value).rstrip("/").rsplit("/", 1)[-1] or None)


def _io_read_bytes(process):
    value = process.get("io_read_bytes")
    if value is not None:
        return value
    reads = [process.get(key) for key in ("read_bytes", "rchar") if isinstance(process.get(key), (int, float))]
    return max(reads) if reads else None


def _command_from_text(text):
    try:
        args = shlex.split(text or "")
    except ValueError:
        return {}
    info = {}
    model = _arg_from_text(args, "--model")
    ple = _arg_from_text(args, "--ple-gguf")
    mode = _arg_from_text(args, "--mode")
    out_dir = _arg_from_text(args, "--out-dir", "--outdir", "--output-dir")
    if model:
        info["model_name"] = _basename(model)
    if ple:
        info["ple_name"] = _basename(ple)
    if mode:
        info["mode"] = mode[:40]
    if out_dir:
        info["out_dir"] = _basename(out_dir)
    if any(arg in ("--pp2", "--pp2-overlap") or arg.startswith("--pp2-") for arg in args):
        info["layout"] = "pp2"
    return info


class LiveScanner:
    """Stateful line scanner shared by tail rows and in-memory bests."""

    def __init__(self):
        self.prompt = self.in_tok = None
        self.seq = 0

    def reset(self):
        self.prompt = self.in_tok = None
        self.seq = 0

    def feed(self, line, rows, best, stage, quant="-", exclude=False):
        if p := runparse.prompt(line):
            self.prompt, self.in_tok = p
            return
        m = runparse.metric(line)
        if not m:
            return
        self.seq += 1
        rows.append(
            dict(
                prompt=self.prompt if self.prompt is not None else self.seq,
                in_tok=self.in_tok,
                mode=m["mode"],
                out_tok=m["out_tok"],
                decode_tps=m["decode_tps"],
                accept=m["accept"],
            )
        )
        if exclude:
            return
        cur = best.setdefault(quant, {})
        if "decode" not in cur or m["decode_tps"] > cur["decode"][0]:
            cur["decode"] = [m["decode_tps"], stage]
        if "prefill" not in cur or m["prefill_tps"] > cur["prefill"][0]:
            cur["prefill"] = [m["prefill_tps"], stage]


def scan_live_lines(lines, best, stage, exclude=False, quant="-"):
    """Parse engine metric lines from raw stage-log text.

    Returns structured tail rows (prompt/in/mode/out/decode/accept) for
    the TAIL table and updates ``best`` in place with the best prefill /
    decode rates for this run's quant seen so far (in-memory only; the
    two maxima may come from different steps/modes). Lines scanned
    while ``exclude`` is set (memcheck/compute-sanitizer substep or
    process present) still produce tail rows but never enter best-of.
    """
    rows: list[Any] = []
    scanner = LiveScanner()
    for line in lines:
        scanner.feed(line, rows, best, stage, quant=quant, exclude=exclude)
    return rows


def _legacy_index(stage, steps, text, procs):
    index = min(len(steps), max(1, text.count("[memcheck] PLE table:")))
    sanitizer = next((p for p in procs if p["name"] == "compute-sanitiz"), None)
    engine = next((p for p in procs if p["name"].startswith("qwen4_fast_iq")), None)
    if stage.startswith("gateA-s4tree-"):
        passed = len(re.findall(r"^(?:hybrid|dflash2) (?:eager|graphed):", text, re.M))
        index = max(index, 2 * passed + 2 if passed else 1)
        if "Suffix rollback," in text:
            index = max(index, 13)
        if "Sampled token" in text:
            index = 16 if "racecheck: passed" in text else 15
        elif sanitizer and passed < 4:
            index = 3 + 2 * passed
    elif sanitizer:
        index = len(steps)
    return min(index, len(steps)), sanitizer, engine


def _legacy_total(stage, index):
    if stage.startswith("gateA-s4linear-"):
        return 6 if index in (1, 2, 3, 7) else 1
    if stage.startswith("gateA-s4tree-") and index <= 9:
        return 11
    if stage.startswith("gateA-s3-") and index in (1, 3, 5):
        return 9 if index == 5 else 12
    return None


def legacy_step(stage, steps, text, procs, scratch, elapsed):
    # Every PLE memory check marks a new engine invocation. S4 tree has
    # a rollback fixture before the two stop checks. Log output is buffered.
    if not steps:
        return None, None, None
    index, sanitizer, engine = _legacy_index(stage, steps, text, procs)
    name = steps[index - 1]
    process = sanitizer or engine
    duration = min(elapsed, process["elapsed_s"]) if process else (elapsed if index == 1 else None)
    total = _legacy_total(stage, index)
    if total and ("prompt" in scratch or "prompts" in scratch):
        # PROMPT_IDX announces the input, not completion. Count output rows.
        scratch.pop("prompt", None)
        scratch.pop("prompt_tokens", None)
        scratch.update(done=scratch.pop("prompts", 0), total=total)
    return name, duration, total


def run_entries(root):
    try:
        return [meta for path in root.iterdir() if (meta := events.metadata(path))]
    except FileNotFoundError:
        return []


def choose(entries, current=None):
    """Prefer the newest verified running leader, otherwise describe the last run."""
    ordered = sorted(entries, key=lambda m: (m["started"], m["folder"].name), reverse=True)
    last_alive = None
    for i, meta in enumerate(ordered):
        if current and meta["started"] <= current[1] and (meta["folder"], meta["started"]) != current:
            continue
        if meta["status"] == "running":
            alive = probe.leader(meta)
            if alive is True:
                return meta, True
            if i == 0:
                last_alive = alive
    return (ordered[0], last_alive) if ordered else (None, None)


class Monitor:
    def __init__(self, root, run_id=None, gpu=True, *, follow_latest=True):
        self.root = root
        self.follow_latest = follow_latest and run_id is None
        self.devices = probe.Devices(gpu)
        self.path: Any = None
        self._watch_path: Any = None
        self._identity: Any = None
        self._scan_after = float("-inf")
        self.tail = []
        if not self.follow_latest:
            entries = run_entries(root)
            if run_id is not None:
                selected = events.metadata(root / run_id)
                if not selected:
                    raise ValueError("No matching run")
            else:
                selected = choose(entries)[0]
            if selected:
                self._attach(selected, entries)

    def _attach(self, meta, entries):
        self.path = meta["folder"]
        self._identity = (self.path, meta["started"])
        # Freeze the baseline at attach time; exclude this and later runs.
        self.history = events.samples(
            events.timeline(m) for m in entries if m["folder"] != self.path and m["started"] < meta["started"]
        )
        self.tail = []
        self._timeline_key = None
        self._live_best = {}
        self._live_log_key = None
        self._live_offset = 0
        self._live_scanner = LiveScanner()
        self._tail_scanner = LiveScanner()
        self._live_rows: deque[Any] = deque(maxlen=120)
        self._raw_tail: deque[str] = deque(maxlen=64)
        self._log_tail: deque[str] = deque(maxlen=64)
        self._log_reader = probe.IncrementalTail()
        self._log_projector = probe.Projector()
        self._live_pending = ""
        self._scratch_key: Any = None
        self._scratch_parsed: tuple[dict[str, Any], list[Any]] = ({}, [])
        self._sparks = {}  # gpu idx -> metric -> recent samples (~20 min at 2 s, 4 s poll)
        self._cpu = None
        self._process_active_at = None
        self._resource_sample = None
        self._proc_cpu_sample = None
        self._io_sample = None
        self._quant = quant_from_script(events.script(meta))

    def _selection(self, now):
        if not self.follow_latest:
            meta = events.metadata(self.path)
            if not meta:
                raise ValueError("Run metadata unavailable")
            return meta, probe.leader(meta) if meta["status"] == "running" else None
        if now >= self._scan_after:
            self._scan_after = now + REFRESH_SECONDS
            entries = run_entries(self.root)
            meta, alive = choose(entries, self._identity)
            self._watch_path = meta["folder"] if meta else None
            if alive and self._identity != (self._watch_path, meta["started"]):
                self._attach(meta, entries)
            return meta, alive
        meta = events.metadata(self._watch_path) if self._watch_path else None
        alive = probe.leader(meta) if meta and meta["status"] == "running" else None
        # Only attach a new run after a directory scan can supply its baseline.
        if meta and alive and self._identity != (meta["folder"], meta["started"]):
            return meta, None
        return meta, alive

    def _idle(self, meta, alive):
        self.tail = []
        last = None
        if meta:
            status = meta["status"]
            if status == "running":
                status = "unknown"
                if alive is False:
                    status = "stopped" if meta.get("kill_sent") else "failed"
            last = dict(run_id=meta["folder"].name, status=status, exit_code=meta.get("exit_code"))
        return dict(
            schema_version=1,
            state="idle",
            run_id=None,
            exit_code=None,
            last_run=last,
            observed_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )

    def _process_activity(self, procs, now):
        if not procs:
            return None
        cpu = {(p["pid"], p.get("start_ticks")): p.get("cpu_ticks") for p in procs}
        if self._cpu is None:
            self._process_active_at = (
                now if any(p["state"] == "R" for p in procs) else now - min(p["elapsed_s"] for p in procs)
            )
        elif cpu != self._cpu:
            # CPU ticks can advance without output, and a new process is activity too.
            self._process_active_at = now
        self._cpu = cpu
        return age(now, self._process_active_at)

    def _timeline(self, meta):
        # The plan is stable between checkpoints. In particular, do not replay
        # a long progress stream every two seconds during a quiet step.
        key = (
            meta["status"],
            meta["updated"],
            mtime(self.path / "checkpoints.log"),
            mtime(self.path / "progress.jsonl"),
        )
        if self._timeline_key != key:
            self._saved = events.timeline(meta)
            self._timeline_key = key
        return self._saved

    def _process_cpu(self, procs, now):
        sample = {(p["pid"], p.get("start_ticks")): p.get("cpu_ticks") for p in procs}
        previous = self._proc_cpu_sample
        self._proc_cpu_sample = (now, sample)
        result = [dict(p) for p in procs]
        if not previous or now <= previous[0]:
            return result
        then, prev = previous
        hz = os.sysconf("SC_CLK_TCK")
        interval = now - then
        for p in result:
            key = (p["pid"], p.get("start_ticks"))
            old, new = prev.get(key), p.get("cpu_ticks")
            if old is not None and new is not None and interval > 0:
                p["cpu_pct"] = round(max(0, new - old) * 100 / hz / interval, 1)
        return result

    def _loading_progress(self, procs, now):
        candidates = [
            p for p in procs if p.get("load_total_bytes") and _io_read_bytes(p) is not None
        ]
        sample = {(p["pid"], p.get("start_ticks")): _io_read_bytes(p) or 0 for p in candidates}
        previous = self._io_sample
        self._io_sample = (now, sample)
        if not candidates:
            return None
        total = sum(p["load_total_bytes"] for p in candidates)
        done = sum(min(_io_read_bytes(p) or 0, p["load_total_bytes"]) for p in candidates)
        active = any(
            p.get("state") == "D" or (_io_read_bytes(p) or 0) < p["load_total_bytes"] for p in candidates
        )
        if not active or total <= 0:
            return None
        rate = None
        if previous and now > previous[0]:
            delta = sum(max(0, sample[key] - previous[1].get(key, sample[key])) for key in sample)
            rate = delta / (now - previous[0])
        return dict(
            pid=candidates[0]["pid"],
            name=candidates[0].get("name") or "-",
            done_bytes=done,
            total_bytes=total,
            percent=round(min(100.0, done * 100 / total), 1),
            rate_bps=rate,
        )

    def _progress_command(self, procs):
        def rank(p):
            flags = any(p.get(k) for k in ("model_name", "ple_name", "out_dir", "mode", "layout"))
            engine = p.get("name") not in ("python3", "python", "bash", "sh")
            return flags, engine, p.get("out_dir") is not None, -p["pid"]

        candidates = [p for p in procs if p.get("name") not in ("bash", "sh")]
        if not candidates:
            return None
        chosen = max(candidates, key=rank)
        parsed = _command_from_text(chosen.get("cmdline"))

        def pick(key):
            return chosen.get(key) or parsed.get(key)

        if not any(pick(key) for key in ("model_name", "ple_name", "out_dir", "mode", "layout")):
            return None
        model = pick("model_name")
        quant = quant_from_name(model) or (self._quant if model and self._quant != "-" else None)
        return dict(
            name=chosen.get("name"),
            model=model,
            quant=quant,
            ple=pick("ple_name"),
            mode=pick("mode"),
            layout=pick("layout"),
            out_dir=pick("out_dir"),
        )

    def _progress_artifacts(self, procs, now):
        for p in procs:
            artifacts = p.get("artifacts")
            if isinstance(artifacts, dict):
                data = dict(artifacts)
                data["age_s"] = age(now, data.pop("mtime", None))
                if p.get("out_dir"):
                    data["out_dir"] = p["out_dir"]
                return data
        return None

    def _resources(self, procs, now):
        host = probe.host_resources()
        cpu = host.pop("cpu_ticks")
        members = {(p["pid"], p.get("start_ticks")): p for p in procs}
        previous = self._resource_sample
        self._resource_sample = now, cpu, members
        if not previous or now <= previous[0]:
            return host
        then, prev_cpu, prev_members = previous
        interval = now - then
        if cpu and prev_cpu and (ticks := cpu[0] - prev_cpu[0]) > 0:
            host["host_cpu_pct"] = round(100 * (ticks - (cpu[1] - prev_cpu[1])) / ticks, 1)
        for field, key in (
            ("cpu_ticks", "pgid_cpu_pct"),
            ("read_bytes", "pgid_read_bps"),
            ("write_bytes", "pgid_write_bps"),
        ):
            deltas = [
                max(0, p[field] - prev_members[pid][field])
                for pid, p in members.items()
                if field in p and pid in prev_members and field in prev_members[pid]
            ]
            if deltas:
                scale = 100 / os.sysconf("SC_CLK_TCK") if field == "cpu_ticks" else 1
                host[key] = round(scale * sum(deltas) / interval, 1)
        return host

    def _tail_scan(self, lines, exclude=False, quant="-"):
        for line in lines:
            self._tail_scanner.feed(line, self._live_rows, {}, None, quant=quant, exclude=exclude)

    def _scan_live(self, lines, exclude=False, quant="-"):
        discard: list[Any] = []
        for line in lines:
            self._live_scanner.feed(line, discard, self._live_best, None, quant=quant, exclude=exclude)

    def _new_complete_lines(self, chunk):
        if not chunk:
            return []
        self._live_pending += chunk
        if "\n" not in self._live_pending:
            return []
        parts = self._live_pending.split("\n")
        self._live_pending = parts.pop()
        return parts

    def _remember_raw_lines(self, lines):
        for line in lines:
            if RAW_TAIL_RE.search(line):
                self._raw_tail.append(line.split(" | first 16 ids:")[0].split(" first 16 ids:")[0][:200])

    def _sync_log_state(self, tl, rows, active, last, scratch, scratch_time):
        log_stage = f"{active.lower()}-{tl['sub']}" if active in gate_b_stages() and tl["sub"] else last
        speed_log = matrix.engine_log(self.path, active) if tl["matrix"] else None
        log_path = probe.stage_log_path(self.path, log_stage, tl["log"], speed_log)
        if log_path is not None:
            raw, log_time, new_text, reset = self._log_reader.update(log_path)
            log = log_path.name
        else:
            raw, log_time, new_text, reset = "", None, "", True
            log = None
        log_identity = (str(log_path), active)
        new_log = reset or log_identity != self._live_log_key
        if new_log:
            self._log_projector.reset()
            self._log_projector.feed(new_text or raw, reset=True, flush=True)
            self._log_tail = deque(raw.splitlines()[-64:], maxlen=64)
        elif new_text:
            self._log_projector.feed(new_text)
            self._log_tail = deque(raw.splitlines()[-64:], maxlen=64)
        stage_counts, lines = self._log_projector.snapshot()
        if tl["source"] == "progress" and last:
            stage_counts.update(rows[last].get("counters", {}))
        if scratch_time is None:
            current, detail = {}, []
        elif scratch_time != self._scratch_key:
            current, detail = probe.parsed(scratch)
            self._scratch_key, self._scratch_parsed = scratch_time, (current, detail)
        else:
            current, detail = self._scratch_parsed
        self.tail = (lines + (["--- engine stdout ---"] + detail if detail else []))[-60:]
        if not self.tail and log_path is not None:
            fallback = [sanitize_tail_line(line) for line in self._log_tail if line.strip()]
            self.tail = fallback[-20:]
        return raw, log_time, log, new_log, new_text, log_identity, stage_counts, lines, current, detail

    def _update_live_scan(self, raw, new_log, new_text, log_identity, exclude_live, quant):
        if new_log:
            self._live_scanner.reset()
            self._tail_scanner.reset()
            self._live_rows.clear()
            self._raw_tail.clear()
            self._live_pending = ""
            all_lines = raw.splitlines()
            self._tail_scan(all_lines, exclude=exclude_live, quant=quant)
            self._scan_live(all_lines, exclude=exclude_live, quant=quant)
            self._live_offset = len(all_lines)
            self._live_log_key = log_identity
            self._remember_raw_lines(all_lines)
        else:
            complete = self._new_complete_lines(new_text)
            if complete:
                self._tail_scan(complete, exclude=False, quant=quant)
                self._scan_live(complete, exclude=exclude_live, quant=quant)
                self._live_offset += len(complete)
                self._remember_raw_lines(complete)
        return list(self._live_rows)

    def _resolve_step(self, tl, plan, active, end, raw, procs, current, stage_elapsed):
        sub, sub_time = tl["sub"], age(end, tl["sub_start"])
        steps = plan.get(active, [])
        if active and tl["source"] != "progress" and active not in gate_b_stages():
            sub, sub_time, _ = legacy_step(active, steps, raw, procs, current, stage_elapsed)
        single_step = bool(active and not steps)
        if single_step:
            sub, sub_time = active, stage_elapsed
        if tl["source"] == "progress":
            current = tl["counts"]
        return sub, sub_time, steps, single_step, current

    def _collect_done_future(self, plan, rows, live, alive, meta, counts, stage_counts):
        done, future, errors = [], [], []
        for i, (name, children) in enumerate(plan.items(), 1):
            row = rows.get(name)
            if row and row["state"] != "running":
                done.append(
                    dict(
                        i=i,
                        name=name,
                        state=row["state"],
                        elapsed_s=None if row["duration"] is None else int(row["duration"]),
                        counters=row.get("counters", {}),
                    )
                )
                if row["state"] == "fail":
                    errors.append("failed:" + name)
            elif not row and live:
                seconds, basis, n = events.estimate(name, self.history, rows)
                future.append(dict(i=i, name=name, steps=children, estimate_s=seconds, basis=basis, samples=n))
        if alive is False:
            errors.append("leader-lost")
        if meta["status"] == "failed" and not errors:
            errors.append("run-failed")
        errors.extend(
            key for key in ("errors", "mismatches", "error_lines") if counts.get(key) or stage_counts.get(key)
        )
        return done, future, errors

    def _matrix_plan(self, tl, rows, active, stage_elapsed):
        return matrix.plan_summary(self.path, rows, active, stage_elapsed) if tl["matrix"] else None

    def _current_estimate(self, active, matrix_plan, rows):
        if matrix_plan and (
            matrix_plan.get("current_estimate_s") is not None or matrix_plan.get("current_basis")
        ):
            return (
                matrix_plan.get("current_estimate_s"),
                matrix_plan.get("current_basis"),
                matrix_plan["current_samples"],
            )
        return events.estimate(active, self.history, rows) if active else (None, None, 0)

    def _matrix_result(
        self,
        meta,
        live,
        tl,
        plan,
        active,
        preflight,
        elapsed,
        matrix_plan,
        matrix_remaining,
        base,
    ):
        eta = matrix_remaining if live and not preflight else None
        known = tl["source"] != "checkpoints" or not live
        total = len(plan) if known and plan else None
        stage_i = list(plan).index(active) + 1 if active else None
        planned_s, planned_source = declared_duration(self.path, tl)
        progress = None
        if eta is not None:
            progress = time_percent(elapsed, eta)
            if meta["status"] == "done":
                progress = 100
        elif meta["status"] == "done" or matrix_plan.get("cells_done") == matrix_plan.get("cells_total"):
            progress = 100
        return dict(
            **base,
            eta=eta,
            total=total,
            stage_i=stage_i,
            progress=progress,
            planned_s=planned_s,
            planned_source=planned_source,
            eta_source="matrix" if eta is not None else None,
            matrix_plan=matrix_plan,
        )

    def _estimate_state(
        self,
        meta,
        live,
        tl,
        plan,
        rows,
        active,
        alive,
        preflight,
        elapsed,
        stage_elapsed,
        sub,
        sub_time,
        steps,
        single_step,
        counts,
        future,
    ):
        sub_i = 1 if single_step else steps.index(sub) + 1 if sub in steps else None
        sub_pct = percent(counts["done"], counts.get("total")) if "done" in counts else None
        matrix_plan = self._matrix_plan(tl, rows, active, stage_elapsed)
        expected, basis, n = self._current_estimate(active, matrix_plan, rows)
        basis_detail = matrix_plan.get("current_basis_detail") if matrix_plan else None
        variant_budget = None
        if active in gate_b_stages() and sub_i:
            durations = rows[active].get("durations", {})
            samples = list(durations.values())
            for name in steps:
                samples.extend(self.history.get((active, name), []))
            if samples:
                fallback = median(samples)
                budgets = [round(median(self.history.get((active, step), [fallback]))) for step in steps[sub_i - 1 :]]
                variant_budget = budgets[0]
                expected = stage_elapsed + max(variant_budget - sub_time, 0) + sum(budgets[1:])
                basis, n = "gate-b-variants", len(samples)
        remaining = expected - stage_elapsed if expected and expected > stage_elapsed else None
        stage_pct = time_percent(stage_elapsed, remaining)
        sub_expected, sub_basis = (
            (expected, basis)
            if single_step
            else step_estimate(self.history, active, steps, sub, expected, stage_elapsed, sub_time)
        )
        if variant_budget is not None:
            sub_expected, sub_basis = variant_budget, "gate-b-variants"
        sub_eta = sub_expected - sub_time if sub_expected and sub_expected > sub_time else None
        if single_step or (sub_pct is None and not counts.get("total") and sub_basis in ("history", "gate-b-variants")):
            sub_pct = time_percent(sub_time, sub_eta)
        matrix_remaining = matrix_plan.get("remaining_s") if matrix_plan else None
        if matrix_remaining is not None:
            return self._matrix_result(
                meta,
                live,
                tl,
                plan,
                active,
                preflight,
                elapsed,
                matrix_plan,
                matrix_remaining,
                dict(
                    sub_i=sub_i,
                    sub_pct=sub_pct,
                    expected=expected,
                    basis=basis,
                    basis_detail=basis_detail,
                    samples=n,
                    stage_pct=stage_pct,
                    remaining=remaining,
                    sub_expected=sub_expected,
                    sub_basis=sub_basis,
                    sub_basis_detail=basis_detail,
                    sub_eta=sub_eta,
                ),
            )
        eta = remaining if active else 0
        if preflight or eta is None or any(f["estimate_s"] is None for f in future) or not live or not plan:
            eta = None
        else:
            eta += sum(f["estimate_s"] for f in future)
        known = tl["source"] != "checkpoints" or not live
        total = len(plan) if known and plan else None
        if not known:
            eta = None
        stage_i = list(plan).index(active) + 1 if active else None
        progress = 100 if meta["status"] == "done" else time_percent(elapsed, eta)
        planned_s, planned_source = declared_duration(self.path, tl)
        eta_source = "history" if eta is not None else None
        if live and planned_s:
            eta_source = planned_source
            eta = planned_s - elapsed if elapsed <= planned_s else None
            progress = percent(elapsed, planned_s) if eta is not None else None
        return dict(
            sub_i=sub_i,
            sub_pct=sub_pct,
            expected=expected,
            basis=basis,
            basis_detail=basis_detail,
            samples=n,
            stage_pct=stage_pct,
            remaining=remaining,
            sub_expected=sub_expected,
            sub_basis=sub_basis,
            sub_basis_detail=basis_detail,
            sub_eta=sub_eta,
            eta=eta,
            total=total,
            stage_i=stage_i,
            progress=progress,
            planned_s=planned_s,
            planned_source=planned_source,
            eta_source=eta_source,
            matrix_plan=matrix_plan,
        )

    def _stage_steps(self, rows, active, steps, sub_i, sub_time):
        if not active:
            return []
        stage_steps = []
        durations = rows[active].get("durations", {}) if rows.get(active) else {}
        cur_i = (sub_i - 1) if sub_i else -1
        for idx, nm in enumerate(steps):
            if nm in durations:
                stage_steps.append(dict(name=nm, duration_s=float(durations[nm]), state="done"))
            elif idx == cur_i:
                stage_steps.append(dict(name=nm, duration_s=None, state="current", elapsed_s=sub_time))
            elif idx < cur_i:
                stage_steps.append(dict(name=nm, duration_s=None, state="done"))
            else:
                stage_steps.append(dict(name=nm, duration_s=None, state="future"))
        return stage_steps

    def _update_sparks(self, cards):
        for g in cards:
            slot = self._sparks.setdefault(g["index"], {"util": [], "power": [], "temp": [], "vram": []})
            for key, field in (("util", "util_pct"), ("power", "power_w"), ("temp", "temp_c"), ("vram", "used_mib")):
                if g.get(field) is not None:
                    slot[key].append(g[field])
                    del slot[key][:-300]

    def snapshot(self):
        if not self.follow_latest and self.path is None:
            return self._idle(None, None)
        steady = time.monotonic()
        meta, alive = self._selection(steady)
        if self.follow_latest and not alive:
            return self._idle(meta, alive)
        live = meta["status"] == "running"
        if alive is False:
            meta["status"] = "stopped" if meta.get("kill_sent") else "failed"
            live = False
        tl = self._timeline(meta)
        plan, rows, active = tl["plan"], tl["rows"], tl["active"]
        raw_procs, scratch, scratch_time = probe.group(meta) if alive else ([], "", None)
        process_age = self._process_activity(raw_procs, steady)
        procs = self._process_cpu(raw_procs, steady)
        resources = self._resources(procs, steady) if live else {}
        preflight = bool(alive and not active and not any(row["start"] is not None for row in rows.values()))
        last = active or next(reversed(rows), None)
        raw, log_time, log, new_log, new_text, log_identity, stage_counts, lines, current, _detail = (
            self._sync_log_state(tl, rows, active, last, scratch, scratch_time)
        )
        now = time.time()
        end = now if live else meta["updated"]
        elapsed = age(int(end), int(meta["started"]))
        stage_elapsed = age(int(end), int(rows[active]["start"])) if active else None
        sub, sub_time, steps, single_step, current = self._resolve_step(
            tl, plan, active, end, raw, procs, current, stage_elapsed
        )
        exclude_live = bool(sub and ("memcheck" in sub or "sanit" in sub)) or any(
            p["name"].startswith("compute-sanitiz") for p in procs
        )
        quant = matrix.pack_of(active) or self._quant
        tail_rows = self._update_live_scan(raw, new_log, new_text, log_identity, exclude_live, quant)
        counts = current or (stage_counts if active and (not sub or single_step) and tl["source"] != "progress" else {})
        done, future, errors = self._collect_done_future(plan, rows, live, alive, meta, counts, stage_counts)
        est = self._estimate_state(
            meta,
            live,
            tl,
            plan,
            rows,
            active,
            alive,
            preflight,
            elapsed,
            stage_elapsed,
            sub,
            sub_time,
            steps,
            single_step,
            counts,
            future,
        )
        beat = mtime(self.path / "heartbeat")
        cp = mtime(self.path / "checkpoints.log")
        event = mtime(self.path / "progress.jsonl")
        latest = max((t for t in (log_time, cp, event, scratch_time) if t), default=None)
        cards = self.devices.poll()
        self._update_sparks(cards)
        stage_steps = self._stage_steps(rows, active, steps, est["sub_i"], sub_time)
        matrix_info = None
        if tl["matrix"]:
            matrix_info = dict(
                packs=matrix.pack_progress(self.path, rows, active),
                description=matrix.cell_description(
                    self.path, active, stage_counts if log != "run.log" else {}, raw=raw if log != "run.log" else ""
                ),
                estimate=est.get("matrix_plan"),
                dynamics=matrix.dynamics(self.path, rows, active, elapsed),
                progress=matrix.cell_progress(self.path, active, counts),
            )
        return dict(
            schema_version=1,
            run_id=self.path.name,
            planned_s=est["planned_s"],
            observed_at=datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds"),
            state=meta["status"],
            exit_code=meta.get("exit_code"),
            source=tl["source"],
            preflight=preflight,
            elapsed_s=elapsed,
            percent=est["progress"],
            eta_s=est["eta"],
            eta_source=est["eta_source"],
            stage=dict(
                i=0 if preflight else est["stage_i"],
                n=est["total"],
                name="preflight" if preflight else active,
                elapsed_s=elapsed if preflight else stage_elapsed,
                percent=est["stage_pct"],
                eta_s=est["remaining"],
                estimate_s=est["expected"],
                basis=est["basis"],
                basis_detail=est.get("basis_detail"),
                samples=est["samples"],
            ),
            substep=dict(
                i=est["sub_i"],
                n=len(steps) or (1 if single_step else None),
                name=sub if active else None,
                elapsed_s=sub_time if active else None,
                percent=est["sub_pct"] if active else None,
                eta_s=est["sub_eta"],
                estimate_s=est["sub_expected"],
                basis=est["sub_basis"],
                basis_detail=est.get("sub_basis_detail"),
                next=steps[est["sub_i"] or 0 :],
            ),
            completed=done,
            upcoming=future,
            counters=counts,
            stage_counters=stage_counts,
            resources=resources,
            matrix=matrix_info,
            progress=dict(
                loading=self._loading_progress(procs, steady),
                command=self._progress_command(procs),
                artifacts=self._progress_artifacts(procs, now),
            ),
            errors=errors,
            tail_rows=tail_rows,
            live_best={mode: {k: list(v) for k, v in vals.items()} for mode, vals in self._live_best.items()},
            sparks={str(i): {k: list(v) for k, v in slot.items()} for i, slot in self._sparks.items()},
            stage_steps=stage_steps,
            raw_tail=list(self._raw_tail)[-64:],
            liveness=dict(
                pgid=meta.get("pgid"),
                leader=alive,
                processes=procs,
                log=log,
                log_age_s=age(now, log_time),
                log_mtime=log_time,
                engine_mtime=scratch_time,
                heartbeat_mtime=beat,
                checkpoint_mtime=cp,
                progress_mtime=event,
                engine_age_s=age(now, scratch_time),
                activity_age_s=age(now, latest),
                process_activity_age_s=process_age,
                checkpoint_age_s=age(now, cp),
                heartbeat_age_s=age(now, beat),
                progress_age_s=age(now, event),
            ),
            gpu_status=self.devices.state,
            gpu=cards,
        )
