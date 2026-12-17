"""Offline regression tests. No SSH, real launcher, device or GPU lock."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from infertop import cli, runtime
from infertop.config import Settings
from infertop.parsers import runparse
from infertop.profiles import q4sm as q4sm_profile
from infertop.profiles import q4sm_matrix
from infertop.render import display
from infertop.services import history
from infertop.services.monitor import Monitor, legacy_step, scan_live_lines, step_estimate, time_percent
from infertop.sources import history_parse
from infertop.sources import host as probe
from infertop.sources import timeline as events
from infertop.writer import progress

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SRC = ROOT / "src"
DEPLOY = ROOT / "deploy" / "q4sm"
MATRIX_FIXTURE = BASE / "matrix_fixtures" / "q4sm65-eval-matrix"
MATRIX_NOW = "2026-12-15T00:20:00Z"
GOLDEN = BASE / "golden"


def cli_cmd(*args):
    return [sys.executable, "-m", "infertop", *args]


def cli_env(env=None, src=None):
    result = dict(os.environ if env is None else env)
    path = str(src or SRC)
    if result.get("PYTHONPATH"):
        path += os.pathsep + result["PYTHONPATH"]
    result["PYTHONPATH"] = path
    result.setdefault("INFERTOP_PROFILE", "q4sm")
    return result


def render_positions(rows, width):
    lines = []
    for row in rows:
        chars = [" "] * width
        for x, text, _color in row:
            for i, ch in enumerate(text):
                if 0 <= x + i < width:
                    chars[x + i] = ch
        lines.append("".join(chars).rstrip())
    return "\n".join(lines)


@contextmanager
def utc_timezone():
    old = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    time.tzset()
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()


def render_frame(rows, width):
    out = []
    for row in rows:
        line = [" "] * width
        for x, text, _color in row:
            for i, ch in enumerate(text):
                if 0 <= x + i < width:
                    line[x + i] = ch
        out.append("".join(line).rstrip())
    return "\n".join(out)


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=BASE)
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / "work/q4sm/bg"
        self.run = self.root / "trial"
        self.run.mkdir(parents=True)
        self.db = self.root.parent / "runmon.db"
        self.addCleanup(runtime.reset)
        runtime.configure(
            Settings(profile="q4sm", root=self.root, db=self.db, work_dir=self.home / "work", lang="en")
        )
        self.meta = {"status": "running", "start_ts": "2026-01-02T00:00:00+00:00"}
        self.write_meta()
        self.env = cli_env(dict(os.environ, HOME=str(self.home), INFERTOP_RUN_DIR=str(self.run)))

    def write_meta(self):
        (self.run / "meta.json").write_text(json.dumps(self.meta))

    def send(self, *args):
        progress.update(self.run, progress.event(*args))

    def snap(self):
        return Monitor(self.root, "trial", False).snapshot()

    def test_layout(self):
        self.assertTrue(display.wide_layout(42, 146))
        self.assertFalse(display.wide_layout(146, 42))
        self.assertFalse(display.wide_layout(22, 80))
        self.assertTrue(display.wide_layout(50, 190))

    def test_protocol(self):
        self.send("plan", "a=one,two", "b", "c")
        with self.assertRaises(ValueError):
            self.send("stage", "b")
        self.send("stage", "a", "train.log")
        with self.assertRaises(ValueError):
            self.send("substep", "two")
        self.send("substep", "one")
        self.send("counter", "tokens=30", "done=1", "total=2")
        s = self.snap()
        self.assertEqual((s["stage"]["percent"], s["substep"]["percent"]), (None, 50))
        self.assertEqual(s["counters"]["tokens"], 30)
        self.send("substep", "two")
        self.send("counter", "done=1", "total=1")
        self.send("end", "ok")
        self.assertIsNone(self.snap()["percent"])
        self.assertEqual(self.snap()["counters"], {})
        self.send("stage", "b")
        self.send("end", "fail")
        self.assertIn("failed:b", self.snap()["errors"])

    def test_stream(self):
        self.send("plan", "a")
        self.send("stage", "a")
        line = json.dumps(progress.event("counter", "tokens=45")) + "\n"
        with (self.run / "progress.jsonl").open("a") as out:
            out.write(line * (2100000 // len(line) + 1))
            out.write(json.dumps(progress.event("plan", "b")) + "\n")
        self.send("end", "ok")
        with (self.run / "progress.jsonl").open("a") as out:
            out.write('broken\n{"v":1')
        self.assertEqual(self.snap()["completed"][0]["name"], "a")

    def test_legacy_history(self):
        old = self.root / "old"
        old.mkdir()
        (old / "meta.json").write_text(json.dumps(dict(self.meta, status="done", start_ts="2026-01-01T00:00:00Z")))
        (old / "checkpoints.log").write_text(
            "2026-01-01T00:00:00Z\tstart: build\n"
            "2026-01-01T00:02:00Z\tok: build\n2026-01-01T00:02:00Z\tstart: check\n"
            "2026-01-01T00:02:03Z\tFAIL(2): check\n"
        )
        (self.run / "checkpoints.log").write_text("2026-01-02T00:00:00Z\tstart: build\n")
        (self.run / "progress.jsonl").write_text('{"event":"counter","values":{"tokens":4},"v":1,"ts":5}\n')
        with patch("infertop.services.monitor.time.time", return_value=events.timestamp(self.meta["start_ts"]) + 30):
            mon = Monitor(self.root, "trial", False)
            self.assertEqual(mon.history, {"build": [120]})
            self.assertEqual(mon.snapshot()["stage"]["eta_s"], 90)
        self.assertEqual(
            events.estimate("gateA-s3-q8", {}, {"gateA-s3-iq4": {"state": "ok", "duration": 88}}), (88, "analog-iq4", 1)
        )

    def test_gate_b_variants_advance_with_eta_and_close_at_last_result(self):
        checkpoint = self.run / "checkpoints.log"
        raw = "2026-01-02T00:00:00Z\tstart: gateB-gsm8k\n2026-01-02T00:01:00Z\tok: gateB-gsm8k variant=bf16\n"
        checkpoint.write_text(raw)
        (self.run / "gateb-gsm8k-iq4_nl.log").write_text("prompts=8\n")
        script = 'variants=(bf16 iq4_nl q8_0 f16)\n  stage "start: gateB-${suite}"\n'
        now = events.timestamp("2026-01-02T00:01:10Z")
        with (
            patch("infertop.sources.timeline.script", return_value=script),
            patch("infertop.services.monitor.time.time", return_value=now),
        ):
            s = self.snap()
        self.assertEqual(s["stage"]["name"], "gateB-gsm8k")
        self.assertEqual(s["substep"]["name"], "iq4_nl")
        self.assertEqual(s["substep"]["i"], 2)
        self.assertEqual(s["substep"]["n"], 4)
        self.assertEqual(s["substep"]["eta_s"], 50)
        self.assertEqual(s["stage"]["eta_s"], 170)
        self.assertEqual(s["liveness"]["log"], "gateb-gsm8k-iq4_nl.log")
        self.assertFalse(s["completed"])

        later = events.timestamp("2026-01-02T00:02:30Z")
        with (
            patch("infertop.sources.timeline.script", return_value=script),
            patch("infertop.services.monitor.time.time", return_value=later),
        ):
            s = self.snap()
        self.assertIsNone(s["substep"]["eta_s"])
        self.assertEqual(s["stage"]["eta_s"], 120)

        checkpoint.write_text(
            raw + "2026-01-02T00:02:00Z\tFAIL: gateB-gsm8k variant=iq4_nl\n"
            "2026-01-02T00:03:00Z\tok: gateB-gsm8k variant=q8_0\n"
            "2026-01-02T00:04:00Z\tok: gateB-gsm8k variant=f16\n"
            "2026-01-02T00:04:00Z\tFAIL: gateB-gsm8k incomplete\n"
            "2026-01-02T00:04:00Z\tstart: gateB-humaneval\n"
        )
        timeline = events.timeline(events.metadata(self.run))
        self.assertEqual(timeline["active"], "gateB-humaneval")
        self.assertEqual(timeline["sub"], "bf16")
        self.assertEqual(timeline["rows"]["gateB-gsm8k"]["state"], "fail")
        self.assertEqual(timeline["rows"]["gateB-gsm8k"]["duration"], 240)

    def test_sanitized(self):
        self.meta.update(pgid="PRIVATE", exit_code="PRIVATE", cmd=42)
        self.write_meta()
        (self.run / "run.log").write_text(
            "PRIVATE\\033[1m\n========= ERROR SUMMARY: 1 error\n"
            "=== PROMPT_IDX 3 (2049 tokens) ===\n[DFLASH2] 33 tokens | first 16 ids: PRIVATE\n"
        )
        mon = Monitor(self.root, "trial", False)
        s = mon.snapshot()
        self.assertNotIn("PRIVATE", json.dumps([s, mon.tail]))
        self.assertEqual(s["stage_counters"], dict(errors=1, prompt=4, prompt_tokens=2049, prompts=1, tokens=33))
        with self.assertRaises(ValueError):
            progress.event("stage", "a", "../bad.log")

    def test_auto_switch_resets_run_state_at_refresh(self):
        card = dict(index=0, util_pct=90, sm_mhz=1000, temp_c=60, used_mib=2, total_mib=8)
        clock = [0]
        log_line = "=== PROMPT_IDX 0 (2048 tokens) ===\n[NOSPEC] 32 tokens | {} tok/s | prefill=1100 tok/s\n"
        checkpoints = self.run / "checkpoints.log"
        checkpoints.write_text("2026-01-02T00:00:00Z\tstart: bench\n")
        (self.run / "bench.log").write_text(log_line.format(95) + log_line.format(105))
        with (
            patch("infertop.services.monitor.time.monotonic", side_effect=lambda: clock[0]),
            patch("infertop.sources.host.leader", return_value=True),
            patch("infertop.sources.host.group", return_value=([], "", None)),
            patch("infertop.sources.host.Devices.poll", return_value=[card]),
            patch("infertop.sources.timeline.script", side_effect=lambda m: f"--model {m['folder'].name}.q4iq"),
        ):
            mon = Monitor(self.root, gpu=False)
            first = mon.snapshot()
            self.assertEqual(first["run_id"], "trial")
            self.assertEqual(first["live_best"]["trial"]["decode"][0], 105)
            self.assertEqual(mon.history, {})
            later = self.root / "replacement"
            later.mkdir()
            (later / "meta.json").write_text(json.dumps(dict(self.meta, start_ts="2026-01-03T00:00:00Z")))
            (later / "checkpoints.log").write_text("2026-01-03T00:00:00Z\tstart: bench\n")
            (later / "bench.log").write_text(log_line.format(42))
            card["util_pct"] = 20
            clock[0] = 1
            self.assertEqual(mon.snapshot()["run_id"], "trial")
            self.assertEqual(mon._live_offset, 4)
            self.meta.update(status="done", exit_code=0)
            self.write_meta()
            checkpoints.write_text(checkpoints.read_text() + "2026-01-02T00:01:00Z\tok: bench\n")
            clock[0] = 2
            switched = mon.snapshot()
            self.assertEqual((switched["run_id"], switched["state"]), ("replacement", "running"))
            self.assertEqual(mon.history, {"bench": [60]})
            self.assertEqual(mon._live_offset, 2)
            self.assertEqual(mon.tail, ["prompt 1   input 2048 tokens", "NOSPEC   32 tokens"])
            self.assertEqual(set(switched["live_best"]), {"replacement"})
            self.assertEqual(switched["live_best"]["replacement"]["decode"][0], 42)
            self.assertEqual(switched["sparks"]["0"]["util"], [20])

    def test_auto_idle_shows_last_terminal_run_and_resumes(self):
        clock = [0]
        with (
            patch("infertop.services.monitor.time.monotonic", side_effect=lambda: clock[0]),
            patch("infertop.sources.host.leader", side_effect=lambda m: m["folder"].name != "stale"),
            patch("infertop.sources.host.group", return_value=([], "", None)),
        ):
            mon = Monitor(self.root, gpu=False)
            self.assertEqual(mon.snapshot()["state"], "running")
            for status, code in (("done", 0), ("failed", 2), ("stopped", 143)):
                self.meta.update(status=status, exit_code=code)
                self.write_meta()
                idle = mon.snapshot()
                self.assertEqual(idle["state"], "idle")
                self.assertEqual(idle["last_run"], dict(run_id="trial", status=status, exit_code=code))
                rows, _ = display.frame(idle, [], 0, 0, 20, 100)
                screen = " ".join(text for row in rows for _, text, _ in row)
                self.assertIn("No active run, waiting for a new one", screen)
                self.assertIn(f"last: trial {status} exit {code}", screen)
                self.assertNotIn("RUNNING", screen)
            for name, day in (("older", 1), ("stale", 3)):
                folder = self.root / name
                folder.mkdir()
                (folder / "meta.json").write_text(
                    json.dumps(dict(status="running", start_ts=f"2026-01-0{day}T00:00:00Z"))
                )
            clock[0] = 2
            self.assertEqual(mon.snapshot()["last_run"], dict(run_id="stale", status="failed", exit_code=None))
            new = self.root / "fresh"
            new.mkdir()
            (new / "meta.json").write_text(json.dumps(dict(status="running", start_ts="2026-01-04T00:00:00Z")))
            clock[0] = 4
            self.assertEqual(mon.snapshot()["run_id"], "fresh")

    def test_auto_can_start_with_no_run_and_explicit_never_switches(self):
        self.assertIsNone(Monitor(self.root / "not-created", gpu=False).snapshot()["last_run"])
        later = self.root / "replacement"
        later.mkdir()
        (later / "meta.json").write_text(json.dumps(dict(self.meta, start_ts="2026-01-03T00:00:00Z")))
        explicit = Monitor(self.root, "trial", gpu=False)
        self.meta.update(status="done", exit_code=0)
        self.write_meta()
        snap = explicit.snapshot()
        self.assertEqual((snap["run_id"], snap["state"]), ("trial", "done"))

    def test_preflight_reports_hashing_and_live_process_activity_without_output(self):
        p = dict(
            pid=43, name="sha256sum", target="qwen4_iq.q4iq", state="S", elapsed_s=22, start_ticks=99, cpu_ticks=100
        )
        self.meta["pgid"] = 42
        self.write_meta()
        (self.run / "run.log").touch()
        checkpoint = self.run / "checkpoints.log"
        sample_clock = [100]
        with (
            patch("infertop.services.monitor.time.monotonic", side_effect=lambda: sample_clock[0]),
            patch("infertop.sources.host.leader", return_value=True),
            patch("infertop.sources.host.group", return_value=([p], "", None)),
            patch("infertop.sources.timeline.script", return_value="run_stage bench true\n"),
        ):
            mon = Monitor(self.root, "trial", gpu=False)
            preflight = mon.snapshot()
            self.assertEqual((preflight["stage"]["i"], preflight["stage"]["name"]), (0, "preflight"))
            self.assertIsNone(preflight["eta_s"])
            self.assertEqual(preflight["liveness"]["process_activity_age_s"], 22)
            p["cpu_ticks"] += 12
            sample_clock[0] += 2
            active = mon.snapshot()
            self.assertEqual(active["liveness"]["process_activity_age_s"], 0)
            self.assertEqual(active["liveness"]["log_mtime"], preflight["liveness"]["log_mtime"])
            header = " ".join(text for text, _ in display.header(active, 140))
            self.assertIn("STATUS: RUNNING   active 0s ago", header)
            self.assertIn("Now   preflight  sha256sum qwen4_iq.q4iq, 0:22", header)
            sample_clock[0] += 2
            self.assertEqual(mon.snapshot()["liveness"]["process_activity_age_s"], 2)
            checkpoint.write_text("2026-01-02T00:00:30Z\tstart: bench\n")
            ongoing = mon.snapshot()
            self.assertFalse(ongoing["preflight"])
            self.assertEqual(ongoing["stage"]["name"], "bench")

    def test_hash_target_reports_only_recognized_model_basename(self):
        fds = self.run / "fd"
        fds.mkdir()
        (fds / "1").symlink_to("/private/Q6.q4iq")
        (fds / "3").symlink_to("/private/credentials")
        self.assertIsNone(probe.hash_target(self.run))
        (fds / "4").symlink_to("/private/qwen4_iq.q4iq")
        self.assertEqual(probe.hash_target(self.run), "qwen4_iq.q4iq")

    def test_steps(self):
        name = "gateA-s4tree-q8"
        plan = events.legacy_plan("run_stage " + name + " 1 bash test")
        counts = dict(prompts=4)
        sub, elapsed, total = legacy_step(
            name,
            plan[name],
            "dflash2 graphed: 0 greedy mismatches",
            [{"name": "compute-sanitiz", "elapsed_s": 12}],
            counts,
            99,
        )
        self.assertEqual((sub, elapsed, total), ("hybrid-graphed-memcheck", 12, 11))
        self.assertEqual(counts["done"], 4)

    def test_gpu_throttle(self):
        rows = "0,90,3,2000,1100,60.9,112.3\n1,N/A,3,2000,300,32,N/A"
        with patch("infertop.sources.host.subprocess.check_output", return_value=rows) as query:
            gpu = probe.Devices()
            self.assertEqual(gpu.poll()[0]["temp_c"], 60.9)
            self.assertEqual(gpu.poll()[0]["power_w"], 112.3)
            self.assertIsNone(gpu.poll()[1]["util_pct"])
            query.assert_called_once()
            self.assertIn("--query-gpu=", query.call_args.args[0][1])
        with patch("infertop.sources.host.subprocess.check_output", side_effect=OSError):
            self.assertEqual(probe.Devices().poll(), [])

    def test_time_weighting(self):
        # Reproduce 12 quick stages and one very long final stage.
        self.meta["start_ts"] = "2026-01-02T00:00:00.500000+00:00"
        self.write_meta()
        start = int(events.timestamp(self.meta["start_ts"]))
        steps = [f"short{i}" for i in range(11)] + ["gateA-s4tree-iq4", "gateA-s4tree-q8"]

        def add(offset, *args):
            e = progress.event(*args)
            e["ts"] = int(start + offset)
            with (self.run / "progress.jsonl").open("a") as out:
                out.write(json.dumps(e) + "\n")

        add(0, "plan", *steps)
        for i, stage in enumerate(steps[:11]):
            add(i * 440, "stage", stage)
            add((i + 1) * 440, "end", "ok")
        add(4870, "stage", steps[11])
        add(16907, "end", "ok")
        add(16907, "stage", steps[12])
        mon = Monitor(self.root, "trial", False)
        with patch("infertop.services.monitor.time.time", return_value=start + 17644):
            one = mon.snapshot()
        self.assertEqual(one["percent"], 61.0)
        self.assertEqual(one["stage"]["percent"], 6.1)
        self.assertEqual(one["eta_s"], 11300)
        with patch("infertop.services.monitor.time.time", return_value=start + 17654.8):
            two = mon.snapshot()
        self.assertEqual(two["eta_s"], one["eta_s"] - 10)
        self.assertEqual(two["elapsed_s"] + two["eta_s"], one["elapsed_s"] + one["eta_s"])
        self.assertGreaterEqual(two["percent"], one["percent"])
        self.assertIsNone(time_percent(17644, None))
        self.assertEqual(time_percent(17644, 11356), 60.8)
        with patch("infertop.services.monitor.time.time", return_value=start + 30000):
            late = mon.snapshot()
        self.assertIsNone(late["percent"])
        self.assertIsNone(late["eta_s"])

    def test_step_budget(self):
        stage = "gateA-s4tree-q8"
        steps = q4sm_profile.STEPS["s4tree"]
        for age in (100, 301, 1000):
            duration, basis = step_estimate({}, stage, steps, steps[2], 12037, age + 65, age)
            self.assertEqual((duration, basis), (2993, "memcheck-budget"))
        self.assertEqual(step_estimate({}, stage, steps, steps[1], 12037, 61, 30), (None, None))
        self.assertEqual(
            step_estimate({(stage, steps[2]): [2800, 2820, 4100]}, stage, steps, steps[2], 12037, 1065, 1000),
            (2820, "history"),
        )

    def test_overrun(self):
        start = events.timestamp(self.meta["start_ts"])
        with patch("infertop.writer.progress.time.time", return_value=start):
            self.send("plan", "a=one,two")
            self.send("stage", "a")
            self.send("substep", "one")
        with patch("infertop.writer.progress.time.time", return_value=start + 40):
            self.send("substep", "two")
        mon = Monitor(self.root, "trial", False)
        mon.history = {"a": [100], ("a", "two"): [90]}
        for t, eta in [(98, 2), (99, 1), (100, None), (101, None)]:
            with patch("infertop.services.monitor.time.time", return_value=start + t):
                snap = mon.snapshot()
            self.assertEqual(snap["substep"]["eta_s"], eta)
            self.assertEqual(snap["stage"]["eta_s"], eta)

    def test_step_history(self):
        with patch("infertop.writer.progress.time.time", return_value=100):
            self.send("plan", "stage=one,two")
            self.send("stage", "stage")
            self.send("substep", "one")
        with patch("infertop.writer.progress.time.time", return_value=141):
            self.send("substep", "two")
        with patch("infertop.writer.progress.time.time", return_value=160):
            self.send("end", "ok")
        history = events.samples([events.timeline(events.metadata(self.run))])
        self.assertEqual(history, {"stage": [60], ("stage", "one"): [41], ("stage", "two"): [19]})

    def test_counters(self):
        self.assertEqual(
            display.metrics(dict(prompt=4, prompts=4, done=4, total=11, tokens=132)), "prompts 4/11    tokens 132"
        )
        self.assertEqual(
            display.metrics(dict(done=2, total=10, prompts=24, tokens=792)), "done 2/10    prompts 24    tokens 792"
        )
        self.assertEqual(display.metrics(dict(done=2, total=10, tokens=12)), "done 2/10    tokens 12")
        missing = {}
        legacy_step("gateA-s4tree-q8", q4sm_profile.STEPS["s4tree"], "", [], missing, 1)
        self.assertEqual(missing, {})
        started = dict(prompt=1)
        legacy_step("gateA-s4tree-q8", q4sm_profile.STEPS["s4tree"], "", [], started, 1)
        self.assertEqual(started, {"done": 0, "total": 11})
        current = dict(prompt=5, prompts=4, prompt_tokens=2052, tokens=132)
        legacy_step("gateA-s4tree-q8", q4sm_profile.STEPS["s4tree"], "", [], current, 1)
        self.assertEqual(current, {"done": 4, "total": 11, "tokens": 132})

    def test_frames(self):
        s = self.snap()
        s["counters"] = dict(tokens=132, done=4, total=11)
        s["substep"].update(
            name="dflash2-graphed-memcheck", i=3, n=16, eta_s=2132, percent=36.4, next=q4sm_profile.STEPS["s4tree"][3:]
        )
        s["gpu"] = [
            dict(index=i, util_pct=100, sm_mhz=1620, temp_c=65, used_mib=15300, total_mib=23040) for i in range(2)
        ]
        s["completed"] = [dict(i=i, name="gateA-s4linear-iq4", state="ok", elapsed_s=1550) for i in range(1, 13)]
        s["liveness"]["processes"] = [dict(pid=1234567, name="compute-sanitiz", state="S", elapsed_s=3654)] * 6
        for h, w in ((42, 146), (50, 190), (32, 136), (24, 80), (18, 68), (12, 60), (9, 50), (4, 20)):
            for page in range(3):
                rows, _ = display.frame(s, ["tail"] * 60, page, 0, h, w)
                self.assertEqual(len(rows), h)
                for row in rows:
                    for x, text, _ in row:
                        self.assertLessEqual(x + len(text), w)
                if page == 0 and w >= 60 and h >= 18:
                    screen = " ".join(text for row in rows for _, text, _ in row)
                    self.assertIn("prompts 4/11", screen)
                    self.assertIn("tokens 132", screen)
                    self.assertIn("ETA 00:35:32", screen)
                    if w >= 146:
                        for label in ("GPU1", "compute-sanitiz", "LOG TAIL", "PROGRESS"):
                            self.assertIn(label, screen)

    def test_finished_fail_word_and_summary(self):
        s = self.snap()
        s["completed"] = [
            dict(i=1, name="build", state="ok", elapsed_s=3),
            dict(i=2, name="gateA-s3-iq4", state="fail", elapsed_s=9),
        ]
        (title, items), _n, _l = display.panels(s)
        self.assertEqual(item_text := display.item_text(title), "FINISHED  2/-  1 stages failed")
        self.assertEqual(title[1][1], display.ACCENT)
        fail_row = items[1]
        self.assertEqual(fail_row[1], ("fail", display.BAD))
        self.assertEqual(fail_row[0][1], display.NORMAL)
        self.assertEqual(fail_row[2][1], display.NORMAL)
        ok_text = display.item_text(items[0])
        fail_text = display.item_text(fail_row)
        self.assertEqual(ok_text.index("build"), fail_text.index("gateA-s3-iq4"))
        self.assertEqual(ok_text.rindex("00:00:03"), fail_text.rindex("00:00:09"))

    def test_header_flags_removed_and_stage_color_rules(self):
        s = self.snap()
        text = "\n".join(t for t, _ in display.header(s, 120))
        self.assertNotIn("Flags", text)
        self.assertNotIn("failed:", text)
        s["completed"] = [dict(i=1, name="past", state="fail", elapsed_s=1)]
        s["errors"] = ["failed:past"]
        stage_rows = [c for t, c in display.header(s, 120) if t.startswith("STAGE")]
        self.assertTrue(stage_rows and all(c != display.BAD for c in stage_rows))
        s["errors"] = ["mismatches"]
        stage_rows = [c for t, c in display.header(s, 120) if t.startswith("STAGE")]
        self.assertTrue(any(c == display.BAD for c in stage_rows))

    def test_gpu_line_fixed_width(self):
        s = self.snap()
        s["gpu"] = [dict(index=0, util_pct=100, sm_mhz=1620, temp_c=67, used_mib=16079, total_mib=23040)]
        info = display.panels(s)[2][1]
        lines = [display.item_text(i) for i in info if isinstance(i, tuple)]
        self.assertIn("GPU0 [██████████] 100% · 15.7/22.5 GiB · 1620 MHz · 67°C", lines)

    def test_tail_table_and_live_panel(self):
        s = self.snap()
        s["run_id"] = "q4sm41-gate-ab"
        s["tail_rows"] = [
            dict(prompt=3, in_tok=2048, mode="hybrid", out_tok=256, decode_tps=287.2, accept=4.554),
            dict(prompt=4, in_tok=4096, mode="nospec", out_tok=33, decode_tps=105.0, accept=None),
        ]
        s["live_best"] = {"ud-iq4_xs": {"prefill": [1254.0, "gateA-s4tree-iq4"], "decode": [501.6, "gateA-s4tree-iq4"]}}
        text = display.plain(s, [])
        self.assertIn("PROMPT | IN tok | MODE     | OUT tok |   tok/s | accept", text)
        self.assertIn("     3 |   2048 | hybrid   |     256 |   287.2 |  4.554", text)
        self.assertNotIn("gate tok/s", text)
        self.assertIn("ud-iq4_xs  prefill 1254.0  decode 501.6", text)
        self.assertIn("last: 105.0 tok/s accept -", text)

    def test_scan_live_lines_best_and_exclusion(self):
        lines = [
            "=== PROMPT_IDX 0 (2048 tokens) ===",
            "[HYBRID] 256 tokens | 287.2 tok/s | avg_accept=4.554 | prefill=1116.7 tok/s (ttft=1.8s)",
            "[NOSPEC]  33 tokens | 105.0 tok/s | prefill=900.0 tok/s (ttft=0.1s)",
        ]
        best = {}
        rows = scan_live_lines(lines, best, "gateA-s4tree-iq4", quant="ud-iq4_xs")
        self.assertEqual(best["ud-iq4_xs"]["decode"], [287.2, "gateA-s4tree-iq4"])
        self.assertEqual(best["ud-iq4_xs"]["prefill"], [1116.7, "gateA-s4tree-iq4"])
        self.assertEqual(rows[0]["accept"], 4.554)
        self.assertIsNone(rows[1]["accept"])
        rows2 = scan_live_lines(
            [
                "=== PROMPT_IDX 1 (2048 tokens) ===",
                "[HYBRID] 256 tokens | 999.0 tok/s | avg_accept=9.999 | prefill=9999.0 tok/s",
            ],
            best,
            "gateA-s4tree-iq4-memcheck",
            exclude=True,
            quant="ud-iq4_xs",
        )
        self.assertEqual(best["ud-iq4_xs"]["decode"], [287.2, "gateA-s4tree-iq4"])
        self.assertEqual(rows2[0]["decode_tps"], 999.0)
        # Verify-script stage logs have no PROMPT_IDX lines: sequential fallback.
        rows3 = scan_live_lines(
            ["[HYBRID] 10 tokens | 100.0 tok/s | avg_accept=2.000 | prefill=500.0 tok/s"], {}, "stageX"
        )
        self.assertEqual(rows3[0]["prompt"], 1)
        self.assertIsNone(rows3[0]["in_tok"])

    def test_speed_delta_names_base_mode_kv(self):
        def result(v, proto=None):
            d = {"metrics": {"decode_tps": {"best": v}}}
            if proto:
                d["protocol"] = proto
            return d

        row = {
            "kind": "bench",
            "model": "m",
            "synthetic": False,
            "comparable": True,
            "current": result(200.0),
            "prev": None,
            "base": result(100.0, {"mode": "hybrid", "kv": "int8"}),
            "protocol": {"mode": "nospec", "kv": "bf16"},
        }
        cells = display.speed_cells(row, "decode_tps", {})
        delta = cells[1]
        self.assertEqual(delta[0][0], "+100.0%")
        self.assertEqual(delta[1], (" hybrid/int8", display.DIM))

    def test_wide_overflow_more_row_renders(self):
        # Regression: the "+N more" overflow row used to be a plain tuple
        # among segment-list rows and crashed wide-layout rendering with
        # "too many values to unpack" whenever a box overflowed.
        s = self.snap()
        s["substep"]["next"] = [f"step{i}" for i in range(30)]
        s["upcoming"] = [dict(i=99, name="later", estimate_s=60, basis="history", steps=[f"s{i}" for i in range(20)])]
        rows, _ = display.frame(s, [], 0, 0, 42, 146)
        text = render_frame(rows, 146)
        self.assertIn("more stages", text)

    def test_paint_survives_encoding_and_curses_errors(self):
        class FakeWin:
            def __init__(self):
                self.calls = []

            def move(self, y, x):
                if y == 1:
                    raise display.curses.error("bad move")

            def clrtoeol(self):
                pass

            def noutrefresh(self):
                pass

            def addstr(self, y, x, text, attr=0):
                if isinstance(text, str) and any(ord(c) > 127 for c in text):
                    raise UnicodeEncodeError("utf-8", text, 0, 1, "fake C locale")
                self.calls.append((y, x, text))

        win = FakeWin()
        rows = [[(0, "2 faults — stage", 0)], [(0, "skipped row", 0)], [(3, "ok", 0)]]
        display.paint(win, list(range(11)), rows, None)  # must not raise
        encoded = [c for c in win.calls if isinstance(c[2], bytes)]
        self.assertTrue(any("—".encode() in c[2] for c in encoded))
        self.assertTrue(any(c[2] == "ok" for c in win.calls))

    def test_small_terminal_message(self):
        s = self.snap()
        rows, _ = display.frame(s, [], 0, 0, 10, 40)
        self.assertEqual(len(rows), 10)
        text = " ".join(t for row in rows for _, t, _ in row)
        self.assertIn("terminal too small", text)
        self.assertIn("40×10", text)

    def test_footer_size_at_wide_and_narrow_widths_keeps_quit(self):
        s = self.snap()
        for height, width, page, notice in (
            (58, 212, 0, ""),
            (18, 50, 3, ""),
            (8, 24, 0, ""),
            (8, 24, 0, "Waiting for data " * 4),
        ):
            with self.subTest(width=width, height=height, page=page, notice=notice):
                rows, _ = display.frame(s, [], page, 0, height, width, notice)
                footer = "".join(text for _, text, _ in rows[-1])[: width - 1].rstrip()
                self.assertIn("? Help" if page == 3 else "q quit", footer)
                self.assertTrue(footer.endswith(f"{width}x{height}"))
        self.assertIn("q quit", display.footer_text(0, 10, 4))

    def test_tui_key_resize_refreshes_footer_without_a_new_sample(self):
        class FakeWindow:
            size = (58, 212)

            def leaveok(self, flag):
                pass

            def timeout(self, ms):
                pass

            def getmaxyx(self):
                return self.size

            def getch(self):
                if self.size == (58, 212):
                    self.size = (18, 50)
                    return display.curses.KEY_RESIZE
                return ord("q")

        with (
            patch("infertop.render.display.curses.curs_set"),
            patch("infertop.render.display.palette"),
            patch("infertop.render.display.curses.update_lines_cols") as resize,
            patch("infertop.render.display.paint") as paint,
        ):
            display.tui(FakeWindow(), lambda stop: iter(()))
        resize.assert_called_once()
        footers = ["".join(text for _, text, _ in call.args[2][-1]) for call in paint.call_args_list]
        self.assertEqual(len(footers), 2)
        self.assertIn("q quit   212x58", footers[0])
        self.assertIn("q quit   50x18", footers[1])

    def test_samples_survives_storage_outage(self):
        class OperationalError(Exception):
            pass

        class Stop:
            def is_set(self):
                return False

        def broken_history(include_runs):
            raise OperationalError("connection failed: Connection refused\nmore detail")

        def broken_q4opt():
            raise RuntimeError("psycopg missing")

        sample, tail = next(cli.samples(None, broken_history, Stop(), broken_q4opt))
        self.assertEqual(tail, [])
        error = sample["history"]["error"]
        self.assertIn("History unavailable", error)
        self.assertIn("OperationalError", error)
        self.assertIn("Connection refused", error)
        self.assertNotIn("more detail", error)
        self.assertEqual(sample["history"]["q4opt"], {"records": [], "count": 0})

    def test_collect_converts_source_failure_to_disconnect(self):
        import queue
        import threading

        stop = threading.Event()
        updates = queue.Queue(maxsize=1)

        def source(_stop):
            raise RuntimeError("storage unavailable")
            yield

        display.collect(source, updates, stop)
        self.assertIsNone(updates.get_nowait())

    def test_error_reporting_logs_traceback(self):
        env = cli_env(dict(os.environ, HOME=str(self.home)))
        result = subprocess.run(
            cli_cmd("--local", "--plain", "no-such-run"),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ValueError", result.stderr)
        self.assertIn("No matching run", result.stderr)
        log = (self.home / ".local/share/infertop/logs/error.log").read_text()
        self.assertIn("Traceback", log)
        self.assertIn("ValueError", log)

    def test_header_now_log_columns_aligned(self):
        s = self.snap()
        s["source"] = "checkpoints"
        s["counters"] = dict(done=9, total=11, tokens=297)
        s["stage_counters"] = dict(prompts=22, tokens=666, errors=0, mismatches=0)
        lines = [display.item_text(row) if not isinstance(row, tuple) else row[0] for row in display.header(s, 140)]
        now = next(ln for ln in lines if ln.startswith("Now"))
        self.assertIn("tokens 297", now)
        joined = "\n".join(lines)
        self.assertNotIn("proc activity", joined)
        progress = "\n".join(display.item_text(row) for row in display.progress_lines(s, 140))
        self.assertIn("tokens 666", progress)

    def test_live_panel_memcheck_note(self):
        s = self.snap()
        s["substep"]["name"] = "dflash2-eager-memcheck"
        s["live_best"] = {"ud-iq4_xs": {"decode": [501.6, "st"], "prefill": [1254.0, "st"]}}
        _heading, items = display.live_panel(s)
        texts = [display.item_text(i) for i in items]
        self.assertTrue(any("memcheck" in x for x in texts))
        self.assertTrue(any(x.startswith("ud-iq4_xs") for x in texts))

    def test_tail_strip_header_wide(self):
        s = self.snap()
        s["tail_rows"] = [
            dict(prompt=i, in_tok=2048, mode="hybrid", out_tok=33, decode_tps=100.0 + i, accept=4.0) for i in range(30)
        ]
        rows, _ = display.frame(s, [], 0, 0, 42, 146)
        joined = render_frame(rows, 146)
        self.assertIn("LOG TAIL", joined)
        self.assertIn("PROMPT | IN tok", joined)

    def test_header_step_basis_without_samples(self):
        # Regression: substep snapshots carry no "samples" key; a truthy
        # step basis must not KeyError in header().
        s = self.snap()
        s["substep"].update(name="dflash2-eager-memcheck", basis="memcheck-budget", estimate_s=3000)
        self.assertNotIn("samples", s["substep"])
        text = "\n".join(t for t, _ in display.header(s, 120))
        self.assertIn("memcheck budget", text)

    def test_quality_lines_delta_colors(self):
        quality = {
            "datasets": ["gsm8k", "humaneval"],
            "rows": [
                dict(
                    model="Qwen4-35B-A3B",
                    quant="gsq-rco-iq3_xxs",
                    ple="bf16",
                    datasets={
                        "gsm8k": dict(value=97.0, ci95=2.4, delta=0.0, within=True, metric="accuracy"),
                        "humaneval": dict(value=92.07, ci95=4.2, delta=0.0, within=True, metric="accuracy"),
                    },
                    bench={},
                ),
                dict(
                    model="Qwen4-35B-A3B",
                    quant="gsq-rco-iq3_xxs",
                    ple="iq4_nl",
                    datasets={
                        "gsm8k": dict(value=96.5, ci95=2.5, delta=-0.5, within=True, metric="accuracy"),
                        "humaneval": dict(value=80.0, ci95=6.0, delta=-12.07, within=False, metric="accuracy"),
                    },
                    bench={"decode_tps": 350.0, "prefill_tps": 1200.0},
                ),
            ],
        }
        rows = display.quality_lines(quality, 160)
        segs = [seg for row in rows for seg in row]
        self.assertIn((" (-0.50)", display.DIM), segs)
        self.assertIn((" (-12.07)", display.BAD), segs)
        text = "\n".join("".join(t for t, _ in row) for row in rows)
        self.assertIn("QUALITY", text)
        self.assertIn("350.0", text)
        header_line = next(ln for ln in text.splitlines() if "PLE" in ln and "GSM8K" in ln)
        self.assertLess(header_line.index("PLE"), header_line.index("│"))
        self.assertLess(header_line.index("│"), header_line.index("GSM8K"))

    def test_quality_lines_placement_and_decode_modes(self):
        quality = {
            "datasets": ["gsm8k"],
            "rows": [
                dict(
                    model="Qwen4-35B-A3B",
                    quant="base-q8_0",
                    ple="bf16",
                    placement="1gpu+ram",
                    datasets={"gsm8k": dict(value=97.0, ci95=2.4, delta=0.0, within=True, metric="accuracy")},
                    bench={
                        "decode_tps": 28.0,
                        "decode_src": "bench",
                        "decode_dflash2_tps": 32.0,
                        "decode_dflash2_src": "bench",
                        "avg_accept": 2.5,
                        "prefill_tps": 215.0,
                        "prefill_src": "bench",
                    },
                ),
                dict(
                    model="Qwen4-35B-A3B",
                    quant="ud_iq4xs",
                    ple="bf16",
                    placement="1gpu",
                    datasets={"gsm8k": dict(value=97.5, ci95=2.1, delta=0.0, within=True, metric="accuracy")},
                    bench={
                        "decode_tps": 105.6,
                        "decode_src": "bench",
                        "decode_dflash2_tps": 138.4,
                        "decode_dflash2_src": "bench",
                        "avg_accept": 1.94,
                        "prefill_tps": 1802.7,
                        "prefill_src": "bench",
                    },
                ),
            ],
        }
        rows = display.quality_lines(quality, 200)
        text = "\n".join("".join(t for t, _ in row) for row in rows)
        self.assertIn("MODE", text)
        self.assertIn("1gpu+ram", text)
        self.assertIn("not comparable with hot", text)
        self.assertIn("138.4", text)
        self.assertIn("·a1.94", text)
        # ram-row bench values render DIM (grey), hot-row dflash2 stays WHITE
        segs = [seg for row in rows for seg in row]
        self.assertIn(("28.0", display.DIM), segs)
        self.assertIn(("138.4", display.WHITE), segs)
        header_line = next(ln for ln in text.splitlines() if "PLE" in ln and "MODE" in ln)
        self.assertLess(header_line.index("PLE"), header_line.index("│"))
        self.assertLess(header_line.index("│"), header_line.index("GSM8K"))

    def test_quality_lines_wilson_bracket(self):
        quality = {
            "datasets": ["gsm8k"],
            "rows": [
                dict(
                    model="Qwen4-35B-A3B",
                    quant="base-q8_0",
                    ple="bf16",
                    placement="1gpu+ram",
                    datasets={
                        "gsm8k": dict(
                            value=97.0, ci95=2.36, ci_lo=93.6, ci_hi=98.6, delta=0.0, within=True, metric="accuracy"
                        )
                    },
                    bench={},
                )
            ],
        }
        rows = display.quality_lines(quality, 160)
        text = "\n".join("".join(t for t, _ in row) for row in rows)
        self.assertIn("[93.6,98.6]", text)

    def test_summary_shows_planned_duration(self):
        s = self.snap()
        s["planned_s"] = 39600
        text = display.summary(s)
        self.assertIn("plan 11:00:00", text)

    def matrix_fixture(self):
        output = self.run / "q4sm65-matrix"
        output.mkdir()
        names = ["ud_iq2xs", "gsq-iq3xxs", "ud_iq4xs", "cyber-q4km", "base-q6", "base-q8_0"]
        (output / "packs-declared.tsv").write_text(
            "".join(
                f"{name}\t/path/{name}.q4iq\t0\t{('1gpu+ram' if name.startswith('base-') else '1gpu')}\n"
                for name in names
            )
        )
        checkpoint = self.run / "checkpoints.log"
        messages = [
            "q4sm65-matrix begin eta~11h(46800s) packs=6x4ple+speed",
            "ok: pack preflight",
            "ok: disk-check",
            "ok: runmon manifest expected_s=46800",
            "start: gsm-convert",
            "ok: gsm-convert",
            "start: freeze-datasets",
            "ok: freeze-datasets",
            "ok: speed prompt sets (control + panel)",
            "start: cpu-tests",
            "ok: cpu-tests",
            "start: build-engine",
        ]
        checkpoint.write_text("".join(f"2026-01-02T00:{i:02}:00Z\t{msg}\n" for i, msg in enumerate(messages)))
        return output, checkpoint

    def test_matrix_build_stage_has_real_number_and_run_eta(self):
        self.matrix_fixture()
        now = events.timestamp("2026-01-02T01:00:00Z")
        script = (
            "EXPECTED_S=39600\nrun_stage cpu-tests 1 bash\nrun_stage build-engine 1 bash\n"
            'run_stage "speed-${setname}-${pname}" 1 bash\n'
        )
        with (
            patch("infertop.sources.timeline.script", return_value=script),
            patch("infertop.services.monitor.time.time", return_value=now),
        ):
            s = self.snap()
        self.assertEqual((s["planned_s"], s["eta_s"], s["percent"], s["eta_source"]), (46800, 43200, 7.7, "checkpoint"))
        self.assertEqual((s["stage"]["i"], s["stage"]["n"], s["stage"]["name"]), (4, None, "build-engine"))
        self.assertEqual(
            [(r["i"], r["name"]) for r in s["completed"]],
            [(1, "gsm-convert"), (2, "freeze-datasets"), (3, "cpu-tests")],
        )
        self.assertEqual(s["substep"]["i"], 1)
        self.assertEqual(s["substep"]["elapsed_s"], 2940)
        lines = display.header(s, 200)
        self.assertTrue(any("finish ~" in text and "finish ~-" not in text for text, _ in lines))
        self.assertTrue(
            any(
                text.startswith("STEP")
                and "elapsed 00:49:00" in text
                and "ETA —" in text
                and color == display.ACCENT
                for text, color in lines
            )
        )
        first_pack = display.item_text(display.panels(s)[1][1][0])
        for part in ("1/6", "ud_iq2xs", "speed 0/16", "quality 0/8"):
            self.assertIn(part, first_pack)

    def test_declared_duration_priority_overrun_and_single_step_history(self):
        start = events.timestamp(self.meta["start_ts"])
        (self.run / "checkpoints.log").write_text("2026-01-02T00:00:00Z\tstart: build-engine\n")
        manifest = self.run / "runmon-protocol.json"
        mon = Monitor(self.root, "trial", False)
        mon.history = {"build-engine": [120]}
        with (
            patch("infertop.sources.timeline.script", return_value="EXPECTED_S=500\n"),
            patch("infertop.services.monitor.time.time", return_value=start + 60),
        ):
            s = mon.snapshot()
            self.assertEqual((s["eta_s"], s["eta_source"]), (440, "script"))
            self.assertEqual(
                (s["substep"]["percent"], s["substep"]["eta_s"], s["substep"]["basis"]), (50, 60, "history")
            )
            manifest.write_text('{"protocol":{"expected_s":59}}')
            s = mon.snapshot()
        self.assertIsNone(s["eta_s"])
        header = "\n".join(t for t, _ in display.header(s, 200))
        self.assertIn("planned finish", header)
        self.assertIn("overrun +00:00:01", header)

    def test_matrix_speed_log_rounds_and_grouped_completed_cells(self):
        output, checkpoint = self.matrix_fixture()
        with checkpoint.open("a") as out:
            out.write(
                "2026-01-02T00:22:00Z\tok: build-engine\n"
                "2026-01-02T00:22:00Z\tok: speed-control-ud_iq2xs-bf16-nospec cached (verified)\n"
                "2026-01-02T00:23:00Z\tstart: speed-panel-ud_iq2xs-bf16-dflash2\n"
            )
        (output / "speed").mkdir()
        (output / "speed/panel-prompts.meta.json").write_text('{"warmup":1,"reps":3,"n_prompts":14,"max_new":128}')
        (output / "speed/panel-ud_iq2xs__bf16__dflash2.engine.log").write_text(
            "=== PROMPT_IDX 29 (1024 tokens) ===\n"
            "[DFLASH2] 128 tokens | 166.0 tok/s | avg_accept=4.2 | prefill=1200.0 tok/s\n"
            "=== PROMPT_IDX 30 (1024 tokens) ===\n"
        )
        s = self.snap()
        self.assertIn("prompt 3/14 · repeat 2/3", display.current_metrics(s))
        self.assertEqual(s["completed"][-1]["state"], "cached")
        finished = [display.item_text(item) for item in display.panels(s)[0][1]]
        upcoming = [display.item_text(item) for item in display.panels(s)[1][1]]
        self.assertFalse(any("1/6" in item and "speed 1/16" in item for item in finished))
        self.assertTrue(any("1/6" in item and "speed 1/16" in item and "quality 0/8" in item for item in upcoming))
        self.assertTrue(all("speed-control" not in item for item in finished))
        dyn = "\n".join(display.item_text(item) for item in display.dynamics_lines(s))
        self.assertIn("log tail: 1 results / stage wall time", dyn)
        self.assertIn("per-prompt decode tok/s", dyn)

    def test_matrix_quality_explains_when_batch_progress_is_unavailable(self):
        output, checkpoint = self.matrix_fixture()
        with checkpoint.open("a") as out:
            out.write(
                "2026-01-02T00:22:00Z\tok: build-engine\n2026-01-02T00:23:00Z\tstart: gateB-humaneval-base-q8_0-q8_0\n"
            )
        log = output / "gateB-humaneval-base-q8_0-q8_0.log"
        log.write_text("[HumanEval-164] Running CUSTOM\n")
        self.assertIn(
            "Quality check · HumanEval · pack base-q8_0 · PLE q8_0 · 164 tasks · batch progress is not logged",
            display.current_metrics(self.snap()),
        )
        log.write_text("=== PROMPT_IDX 11 (900 tokens) ===\n")
        self.assertIn("task 12/164", display.current_metrics(self.snap()))

    def test_dynamics_cpu_and_disk_deltas_with_idle_gpu(self):
        self.matrix_fixture()
        self.meta["pgid"] = 42
        self.write_meta()
        p = dict(
            pid=43, start_ticks=99, cpu_ticks=100, name="nvcc", state="S", elapsed_s=10, read_bytes=0, write_bytes=0
        )
        ptxas = dict(p, pid=44, name="ptxas")
        card = dict(index=0, util_pct=0, used_mib=25, total_mib=24576, sm_mhz=300, temp_c=48, power_w=21)
        clock = [10]
        host = dict(
            cpu_ticks=(1000, 800),
            ram_total_kib=64 * 2**20,
            ram_avail_kib=30 * 2**20,
            swap_total_kib=8 * 2**20,
            swap_free_kib=6 * 2**20,
        )
        with (
            patch("infertop.sources.host.leader", return_value=True),
            patch("infertop.sources.host.group", side_effect=lambda _: ([dict(p), dict(ptxas)], "", None)),
            patch("infertop.sources.host.host_resources", side_effect=lambda: dict(host)),
            patch("infertop.sources.host.Devices.poll", return_value=[card]),
            patch("infertop.services.monitor.os.sysconf", return_value=100),
            patch("infertop.services.monitor.time.time", return_value=events.timestamp("2026-01-02T01:00:00Z")),
            patch("infertop.services.monitor.time.monotonic", side_effect=lambda: clock[0]),
        ):
            mon = Monitor(self.root, "trial", False)
            mon.snapshot()
            ptxas.update(cpu_ticks=250, read_bytes=32 * 2**20, write_bytes=2**20)
            host["cpu_ticks"] = (1800, 1400)
            clock[0] += 2
            s = mon.snapshot()
        frame, _ = display.frame(s, [], 0, 0, 55, 200)
        screen = render_frame(frame, 200)
        self.assertIn("Building CUDA sm_75 engine", screen)
        self.assertIn("PGID 42 (alive, 2 procs)", screen)
        self.assertIn("48°C", screen)
        self.assertIn("21 W", screen)
        self.assertIn("ptxas", screen)
        for removed in ("CPU host", "RAM ", "PGID 75.0%", "PGID disk"):
            self.assertNotIn(removed, screen)
        self.assertNotIn("▁", screen)
        self.assertNotIn("▄", screen)
        help_frame, _ = display.frame(s, [], 0, 0, 18, 60, help_open=True)
        self.assertIn("INFERTOP   HELP", "".join(t for row in help_frame for _, t, _ in row))

    def test_liveness_human_labels_compact_ages_and_colors(self):
        s = self.snap()
        lv = s["liveness"]
        lv.update(
            pgid=123,
            leader=True,
            processes=[dict(pid=1, name="python3", state="S", elapsed_s=10)],
            log_age_s=997,
            checkpoint_age_s=65,
            heartbeat_mtime=None,
            heartbeat_age_s=None,
            engine_mtime=None,
            engine_age_s=None,
            progress_mtime=None,
            progress_age_s=None,
        )
        info = display.panels(s)[2][1]
        lines = [
            "".join(text for text, _ in item) if isinstance(item, list) else display.item_text(item)
            for item in info
        ]
        text = "\n".join(lines)
        self.assertIn("PGID 123 (alive, 1 proc)", text)
        self.assertIn("last checkpoint 1m05s ago", text)
        self.assertIn("no log output 16m37s ago", text)
        log_item = next(
            item for item in info if isinstance(item, list) and any(t == "no log output " for t, _ in item)
        )
        age_segment = next((t, color) for t, color in log_item if "16m37s" in t)
        self.assertEqual(age_segment[1], display.BAD)
        lv["log_age_s"] = 400
        log_item = next(
            item
            for item in display.panels(s)[2][1]
            if isinstance(item, list) and any(t == "no log output " for t, _ in item)
        )
        self.assertEqual(next(color for text, color in log_item if "6m40s" in text), display.WARN)
        lv["log_age_s"] = 120
        log_item = next(
            item
            for item in display.panels(s)[2][1]
            if isinstance(item, list) and any(t == "no log output " for t, _ in item)
        )
        self.assertEqual(next(color for text, color in log_item if "2m00s" in text), display.NORMAL)
        lv["leader"] = False
        first = display.panels(s)[2][1][0]
        self.assertTrue(any(color == display.BAD and "lost" in text for text, color in first))

    def test_log_idle_thresholds_scale_with_expected_cell_duration(self):
        s = self.snap()
        s["state"] = "running"
        s["stage"]["estimate_s"] = 2000
        s["liveness"].update(heartbeat_mtime=None, heartbeat_age_s=None)

        def log_color(age):
            s["liveness"]["log_age_s"] = age
            item = next(
                entry
                for entry in display.panels(s)[2][1]
                if isinstance(entry, list) and any(text == "no log output " for text, _ in entry)
            )
            return next(color for text, color in item if text.startswith(display.compact_age(age)))

        self.assertEqual(log_color(2500), display.NORMAL)
        self.assertEqual(log_color(3500), display.WARN)
        self.assertEqual(log_color(5500), display.BAD)

    def test_tail_falls_back_to_raw_log_when_no_metrics(self):
        output, checkpoint = self.matrix_fixture()
        with checkpoint.open("a") as out:
            out.write(
                "2026-01-02T00:22:00Z\tok: build-engine\n"
                "2026-01-02T00:23:00Z\tstart: gateB-humaneval-base-q8_0-q8_0\n"
            )
        log = output / "gateB-humaneval-base-q8_0-q8_0.log"
        log.write_text(
            "Tokenizer loaded. Stop IDs: [1, 2]\n"
            "[HumanEval-164] Running CUSTOM (--model /private/models/qwen4_q6.q4iq --seed 42) ...\n"
        )
        mon = Monitor(self.root, "trial", False)
        s = mon.snapshot()
        self.assertEqual(s["tail_rows"], [])
        tail_text = "\n".join(mon.tail)
        self.assertIn("[HumanEval-164] Running CUSTOM", tail_text)
        self.assertIn("qwen4_q6.q4iq", tail_text)
        self.assertNotIn("/private/", tail_text)
        self.assertIn("[HumanEval-164] Running CUSTOM", display.plain(s, mon.tail))

    def test_matrix_dynamics_reports_cell_pace_and_durations(self):
        s = self._matrix_snapshot("dyn_root")
        text = "\n".join(display.item_text(item) for item in display.dynamics_lines(s))
        self.assertIn("cells 26/144", text)
        self.assertIn("cells/h", text)
        self.assertIn("recent cells", text)
        self.assertIn("active  speed-control-cyber-q4km-f16-nospec", text)
        self.assertNotIn("power ", text)
        self.assertNotIn("temp ", text)

    def test_matrix_eta_scales_missing_pack_by_speed_and_marks_extras(self):
        root = self.home / "scaled_root"
        output = root / "q4sm65-matrix"
        output.mkdir(parents=True)
        (output / "packs-declared.tsv").write_text(
            "fast\t/path/fast.q4iq\t0\t1gpu\nslow\t/path/slow.q4iq\t0\t1gpu\n"
        )
        (output / "results.tsv").write_text(
            "prompt_id\tdecode_tps\tprefill_tps\tquant\tple\tmode\tprompt_set\n"
            "aggregate\t100.0\t1000\tfast\tbf16\tnospec\tpanel\n"
            "aggregate\t50.0\t500\tslow\tbf16\tnospec\tpanel\n"
        )
        rows = {
            "speed-control-fast-bf16-nospec": dict(state="ok", duration=100),
            "speed-control-slow-bf16-nospec": dict(state="ok", duration=200),
            "gateB-gsm8k-fast-bf16": dict(state="ok", duration=600),
            "gateB-humaneval-fast-bf16": dict(state="ok", duration=300),
        }
        summary = q4sm_matrix.plan_summary(root, rows, active="gateB-gsm8k-slow-bf16", elapsed_s=100)
        self.assertEqual(summary["current_estimate_s"], 1200)
        self.assertEqual(summary["current_basis"], "matrix-scaled")
        self.assertEqual(summary["current_basis_detail"], "50.0 tok/s, n=1")
        self.assertEqual(summary["current_samples"], 1)
        self.assertEqual(summary["current_remaining_s"], 1100)
        self.assertEqual(summary["remaining_s"], 14300)
        names = [item["name"] for item in summary["extras_pending"]]
        for expected in ("arc-fast", "arc-slow", "kld-dump-fast", "kld-dump-slow", "kld-compare"):
            self.assertIn(expected, names)
        extra_active = q4sm_matrix.plan_summary(root, rows, active="arc-fast", elapsed_s=10)
        self.assertEqual(extra_active["current_basis"], "matrix-extra")
        self.assertIsNone(extra_active["current_estimate_s"])

    def test_pack_progress_counts_quality_per_pack(self):
        self.matrix_fixture()
        rows = {}
        for suite in ("gsm8k", "humaneval"):
            for ple in ("bf16", "f16", "iq4_nl"):
                rows[f"gateB-{suite}-base-q6-{ple}"] = dict(state="ok")
        rows["gateB-gsm8k-base-q6-q8_0"] = dict(state="ok")
        active = "gateB-gsm8k-base-q8_0-bf16"
        rows[active] = dict(state="running")
        packs = {pack["name"]: pack for pack in q4sm_matrix.pack_progress(self.run, rows, active)}
        self.assertEqual(packs["base-q6"]["quality"], 7)
        self.assertEqual(packs["base-q8_0"]["quality"], 0)
        self.assertTrue(packs["base-q8_0"]["active"])

    def test_finished_and_next_numbers_share_left_boundary(self):
        s = self._matrix_snapshot("align_root")
        s["completed"].append(dict(i=181, name="speed-aggregate", state="ok", elapsed_s=0))
        (_, finished), (_, upcoming), _ = display.panels(s)
        stage_rows = [display.item_text(item) for item in finished if item[0][1] == display.NORMAL]
        pack_rows = [display.item_text(item) for item in upcoming if "speed " in display.item_text(item)]
        self.assertTrue(any(row.startswith("181 ") for row in stage_rows))
        numeric_rows = [row for row in stage_rows + pack_rows if row and row[0].isdigit()]
        self.assertGreaterEqual(len(numeric_rows), 10)
        bounds = {len(row) - len(row.lstrip()) for row in numeric_rows}
        self.assertEqual(bounds, {0})
        self.assertTrue(all(row[:3] in ("1  ", "2  ", "3  ", "4  ", "181") or "/" in row[:3] for row in numeric_rows))
        stage_numbers = [row for row in stage_rows if row and row[0].isdigit()]
        self.assertEqual(len({row.index("ok") for row in stage_numbers}), 1)

    def test_header_clock_uses_system_offset_and_zone(self):
        moment = events.timestamp("2026-03-04T05:06:07Z")
        with utc_timezone():
            self.assertEqual(display.local_clock_text(moment), "[UTC+0] UTC 05:06:07")
        old_tz = os.environ.get("TZ")
        os.environ["TZ"] = "MSK-3"
        time.tzset()
        try:
            text = display.local_clock_text(moment)
        finally:
            if old_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = old_tz
            time.tzset()
        self.assertTrue(text.startswith("[UTC+3] "))
        self.assertTrue(text.endswith(" 08:06:07"))

    def test_process_cmdline_is_sanitized_and_dynamics_show_active_command(self):
        fake = self.home / "fake-proc-cmd"
        entry = fake / "77"
        entry.mkdir(parents=True)
        (entry / "cmdline").write_bytes(
            b"python3\0/srv/private/tools/eval_accuracy.py\0--model\0/data/models/qwen4_q8_0.q4iq\0--temp\x000\x00"
        )
        with patch.object(probe, "PROC", fake):
            command = probe.cmdline("77")
        self.assertIn("eval_accuracy.py", command)
        self.assertIn("qwen4_q8_0.q4iq", command)
        self.assertNotIn("/srv/", command)
        self.assertNotIn("/data/", command)
        self.assertIn("--temp 0", command)

        s = self._matrix_snapshot("dyn_detail")
        s["stage"].update(
            name="gateB-gsm8k-base-q8_0-bf16",
            elapsed_s=2400,
            estimate_s=3600,
            percent=66.7,
        )
        s["substep"].update(
            name="gateB-gsm8k-base-q8_0-bf16",
            elapsed_s=2400,
            estimate_s=3600,
            percent=66.7,
        )
        s["liveness"]["log_age_s"] = 2300
        s["liveness"]["processes"] = [
            dict(
                pid=100,
                name="python3",
                state="S",
                elapsed_s=2400,
                cmdline=(
                    "python3 eval_accuracy.py --suite gsm8k --model qwen4_q8_0.q4iq "
                    "--ple-gguf Qwen4-35B-A3B-engram-BF16.gguf_file --max-seq 4096 "
                    "--kv bf16 --temp 0 --seed 42"
                ),
            ),
            dict(
                pid=101,
                name="qwen4_fast_iq_s",
                state="R",
                elapsed_s=2399,
                cmdline=(
                    "qwen4_fast_iq_sm75 --mode nospec --model qwen4_q8_0.q4iq --max-new 512 --temp 0"
                ),
            ),
        ]
        s["matrix"]["progress"] = dict(done=12, total=200, source="test")
        lines = [display.item_text(item) for item in display.dynamics_lines(s, width=80)]
        text = "\n".join(lines)
        self.assertIn("active  gateB-gsm8k-base-q8_0-bf16", text)
        self.assertIn("elapsed 40m00s", text)
        self.assertIn("expected 1h00m00s (66.7%)", text)
        self.assertIn("last log 38m20s ago", text)
        self.assertIn("cell progress  12/200 tasks (6.0%)", text)
        self.assertIn("active cmd  python3 eval_accuracy.py --suite gsm8k", text)
        self.assertIn("--model qwen4_q8_0.q4iq", text)
        command_lines = [line for line in lines if line.startswith("active cmd") or line.startswith(" " * 12)]
        self.assertGreaterEqual(len(command_lines), 3)
        self.assertTrue(all(len(line) <= 80 for line in command_lines))
        for removed in ("CPU host", "PGID disk", "PGID 75.0%", "swap ", "power "):
            self.assertNotIn(removed, text)

    def test_cell_progress_reads_partial_files_and_log_counters(self):
        output, _checkpoint = self.matrix_fixture()
        gateb = output / "gateb"
        gateb.mkdir()
        (gateb / "arc-base-q8_0_arc_items.jsonl").write_text("{}\n{}\n{}\n")
        self.assertEqual(
            q4sm_matrix.cell_progress(self.run, "arc-base-q8_0", {}),
            dict(done=3, total=500, source="arc-base-q8_0_arc_items.jsonl"),
        )
        (gateb / "gsm8k-bf16__base-q8_0_gsm8k200.json").write_text(
            json.dumps({"CUSTOM": {"details": [{"idx": 0}, {"idx": 1}]}})
        )
        self.assertEqual(
            q4sm_matrix.cell_progress(self.run, "gateB-gsm8k-base-q8_0-bf16", {}),
            dict(done=2, total=200, source="gsm8k-bf16__base-q8_0_gsm8k200.json"),
        )
        self.assertEqual(
            q4sm_matrix.cell_progress(self.run, "gateB-gsm8k-base-q8_0-bf16", {"prompt": 7}),
            dict(done=7, total=200, source="log"),
        )

    def test_matrix_eta_uses_completed_cells_same_kind_pack(self):
        output, _checkpoint = self.matrix_fixture()
        rows = {
            "speed-control-ud_iq2xs-bf16-nospec": dict(state="ok", duration=100),
            "speed-control-ud_iq2xs-bf16-dflash2": dict(state="ok", duration=60),
            "gateB-gsm8k-ud_iq2xs-bf16": dict(state="ok", duration=500),
        }
        summary = q4sm_matrix.plan_summary(
            self.run, rows, active="speed-panel-ud_iq2xs-f16-nospec", elapsed_s=30
        )
        self.assertEqual(summary["current_estimate_s"], 80)
        self.assertEqual(summary["current_basis"], "matrix-pack")
        self.assertEqual(summary["current_samples"], 2)
        self.assertEqual(summary["current_remaining_s"], 50)
        self.assertEqual((summary["cells_done"], summary["cells_total"]), (3, 144))
        self.assertIsNotNone(summary["remaining_s"])
        self.assertGreater(summary["remaining_s"], summary["current_remaining_s"])
        quality = q4sm_matrix.plan_summary(
            self.run, rows, active="gateB-gsm8k-base-q6-bf16", elapsed_s=40
        )
        self.assertEqual(quality["current_estimate_s"], 500)
        self.assertEqual(quality["current_basis"], "matrix-kind")
        self.assertEqual(quality["current_samples"], 1)

    def test_header_unknown_finish_uses_fixed_time_placeholder(self):
        s = self.snap()
        s["state"] = "running"
        s["planned_s"] = None
        s["stage"].update(estimate_s=None, eta_s=None, basis=None)
        s["substep"].update(estimate_s=None, eta_s=None, basis=None)
        s["eta_s"] = None
        s["percent"] = None
        lines = display.header(s, 200)
        unknown = lines[0][0]
        self.assertIn("RUN: ", unknown)
        self.assertIn("STATUS: RUNNING", unknown)
        self.assertIn("ETA: —", unknown)
        self.assertNotIn("finish ~--:--:--", unknown)
        self.assertEqual(len(lines), 6)
        self.assertNotIn("ETA based on:", "\n".join(text for text, _ in lines))
        self.assertNotIn("no estimate", "\n".join(text for text, _ in lines))
        s["eta_s"] = 3600
        known = display.header(s, 200)
        self.assertEqual(len(known), 6)
        self.assertIn("finish ~", known[0][0])
        self.assertNotIn("--:--", known[0][0])

    def test_progress_overrun_full_bar(self):
        item = dict(percent=None, eta_s=None, elapsed_s=160, estimate_s=100)
        rows = display.progress("STAGE", "12/16", "gateA-s4tree-iq4", item, 120, display.GOOD)
        text = "".join(t for t, _ in rows)
        self.assertIn("overrun +00:01:00", text)
        self.assertIn("#" * 20, text)

    def test_wide_tail_pane_shows_latest_rows(self):
        self.send("plan", "bench")
        self.send("stage", "bench")
        s = self.snap()
        s["tail_rows"] = [
            dict(prompt=5000 + i, in_tok=2048, mode="nospec", out_tok=32, decode_tps=90.0, accept=None)
            for i in range(100)
        ]
        rows, _ = display.frame(s, [], 0, 0, 50, 223)
        screen = render_positions(rows, 223)
        self.assertIn("5099", screen)
        self.assertNotIn("5000", screen)
        tail_lines = [line for line in screen.splitlines() if "5099" in line]
        self.assertTrue(any("|" in line for line in tail_lines))

    def test_dynamics_block_visible_wide(self):
        s = self.snap()
        s["gpu"] = [dict(index=0, util_pct=100, sm_mhz=1620, temp_c=65, used_mib=15645, total_mib=23040)]
        s["sparks"] = {
            "0": {"util": [10, 50, 100], "clock": [300, 900, 1620], "temp": [40, 55, 65], "vram": [1000, 8000, 15645]}
        }
        s["stage_steps"] = [
            dict(name="serial", duration_s=212.0, state="done"),
            dict(name="serial-logits", duration_s=None, state="current", elapsed_s=44.0),
            dict(name="batched", duration_s=None, state="future"),
        ]
        s["stage"] = dict(s["stage"], name="gateA-s3-iq4", elapsed_s=300)
        s["raw_tail"] = [
            "[merge] windows=3 slices=12 merge_slices=4 pf_chunk=64",
            "racecheck: passed with matching token IDs",
        ]
        s["tail_rows"] = [dict(prompt=1, in_tok=2048, mode="hybrid", out_tok=33, decode_tps=290.0, accept=5.3)]
        s["completed"] = [dict(i=i, name=f"stage{i}", state="ok", elapsed_s=60) for i in range(1, 21)]
        s["upcoming"] = [dict(i=21, name="later", estimate_s=60, basis="history", steps=[f"x{j}" for j in range(10)])]
        for h, w in ((42, 146), (50, 200)):
            rows, _ = display.frame(s, [], 0, 0, h, w)
            text = render_frame(rows, w)
            self.assertIn("PROGRESS", text)
            self.assertIn("GPU0", text)
            self.assertIn("LOG TAIL", text)
            self.assertIn("racecheck: passed", text)

    def _matrix_snapshot(self, root_name="matrix_root", truncate_engine=False):
        root = self.home / root_name
        dest = root / "q4sm65-eval-matrix"
        shutil.copytree(MATRIX_FIXTURE, dest)
        if truncate_engine:
            log = dest / "q4sm65-matrix/speed/control-cyber-q4km__f16__nospec.engine.log"
            lines = log.read_text().splitlines()
            cut = next(i for i, line in enumerate(lines) if line.startswith("Loaded dense weights")) + 1
            log.write_text("\n".join(lines[:cut]) + "\n")
        card = dict(index=0, util_pct=0, used_mib=2867, total_mib=23040, sm_mhz=1275, temp_c=53, power_w=63.0)
        now = events.timestamp(MATRIX_NOW)
        with (
            patch("infertop.sources.host.leader", return_value=True),
            patch("infertop.sources.host.group", return_value=([], "", None)),
            patch("infertop.services.monitor.time.time", return_value=now),
            patch("infertop.sources.host.Devices.poll", return_value=[card]),
        ):
            return Monitor(root, "q4sm65-eval-matrix", True).snapshot()

    def test_matrix_live_plain_frame_and_loading_phase(self):
        s = self._matrix_snapshot()
        self.assertEqual(display.item_text(display.panels(s)[0][0]), "FINISHED  4 stages + 26/96 cells")
        plain = display.plain(s, [], 200)
        self.assertIn("RUN: q4sm65-eval-matrix", plain)
        self.assertIn("STATUS: RUNNING", plain)
        self.assertIn("STAGES", plain)
        self.assertIn("4 stages done", plain)
        self.assertIn("speed 16 = control+panel × 4 PLE × 2 modes", plain)
        self.assertEqual(s["stage"]["basis"], "matrix-pack")
        self.assertIsNotNone(s["stage"]["percent"])
        self.assertIsNotNone(s["stage"]["eta_s"])
        self.assertIsNotNone(s["substep"]["percent"])
        self.assertIn("cyber-q4km  prefill 1080.2  decode 90.5", plain)
        self.assertIn("then: ARC ×6 · KLD ×7", plain)
        for missing in (
            "31/?",
            "ETA --:--:--",
            "heartbeat -",
            "stdout -",
            "events -",
            "RAW LOG",
            "CPU host —",
            "PGID —",
            "R/W —/—",
            "no estimate",
        ):
            self.assertNotIn(missing, plain)
        rows, _ = display.frame(s, s["raw_tail"], 0, 0, 55, 200)
        wide = render_frame(rows, 200)
        self.assertIn("GPU & PROCESSES", wide)
        self.assertIn("LOG TAIL", wide)
        self.assertIn("PROGRESS", wide)
        self.assertIn("matrix pack", wide)
        self.assertIn("GPU_PRE 1620 MHz", wide)
        self.assertIn("checkpoint", wide)
        for channel in ("heartbeat", "stdout", "events"):
            self.assertNotIn(channel, wide)
        narrow, _ = display.frame(s, s["raw_tail"], 0, 0, 18, 50)
        narrow_text = render_frame(narrow, 50)
        self.assertIn("STAGE 31", narrow_text)
        self.assertNotIn("31/?", narrow_text)
        self.assertEqual(len(narrow), 18)

        loading = self._matrix_snapshot("loading_root", truncate_engine=True)
        now_text = display.current_metrics(loading)
        self.assertIn("loading PLE table (38.148 GiB)", now_text)
        self.assertNotIn("waiting for engine output", now_text)

    def test_wide_223x85_plan_and_overview_fixes(self):
        s = self._matrix_snapshot("wide_root")
        (finished_title, finished), (_, upcoming), _ = display.panels(s)
        self.assertEqual(display.item_text(finished_title), "FINISHED  4 stages + 26/96 cells")
        finished_text = [display.item_text(item) for item in finished]
        upcoming_text = [display.item_text(item) for item in upcoming]
        self.assertFalse(any(item.startswith("pack ") for item in finished_text))
        pack_lines = [item for item in upcoming_text if "speed " in item and "/16" in item]
        self.assertEqual(len(pack_lines), 6)
        self.assertTrue(all("quality 0/8" in item for item in pack_lines))
        self.assertEqual(len({item.index("speed ") for item in pack_lines}), 1)
        self.assertEqual(len({item.index("quality ") for item in pack_lines}), 1)

        rows, _ = display.frame(s, s.get("raw_tail"), 0, 0, 85, 223)
        text = render_frame(rows, 223)
        self.assertEqual(text.count("[1] OVERVIEW"), 1)
        heading = next(line for line in text.splitlines() if "STAGES" in line and "GPU & PROCESSES" in line)
        self.assertIn("LOG TAIL", text)
        self.assertIn("PROGRESS", text)
        self.assertNotIn("FINISHED", text)
        self.assertNotIn("NEXT", text)
        self.assertNotIn("LIVENESS / GPU", text)
        self.assertNotIn("DYNAMICS", text)
        self.assertIn("GPU_PRE 1620 MHz", text)
        self.assertIn("Plan cells  26/144", text)
        self.assertIn("PGID 3147505 (alive,", text)
        self.assertIn("active ", text)
        self.assertNotIn("proc activity", text)
        self.assertNotIn("checkpoints", text)
        self.assertGreaterEqual(text.count("│"), 70)
        self.assertGreaterEqual(len([line for line in text.splitlines() if line]), 70)
        for bad_start in ("INISHED", "IVENESS", "PU0", "GID", "ak 1/6"):
            self.assertFalse(any(line.startswith(bad_start) for line in text.splitlines()))

        rows, _ = display.frame(s, s.get("raw_tail"), 1, 0, 85, 223)
        plan = render_frame(rows, 223)
        self.assertEqual(plan.count("[2] PLAN"), 1)
        self.assertTrue(any(line.lstrip().startswith("FINISHED") for line in plan.splitlines()))
        self.assertFalse(any(line.lstrip().startswith("INISHED") for line in plan.splitlines()))
        self.assertIn("NEXT", plan)
        self.assertIn("PLAN CELLS 26/144", plan)
        self.assertGreaterEqual(len([line for line in plan.splitlines() if line]), 75)

    def test_shared_parser_real_log_and_strict_fallback(self):
        raw = (MATRIX_FIXTURE / "q4sm65-matrix/speed/control-cyber-q4km__f16__nospec.engine.log").read_text()
        metrics = [runparse.metric(line) for line in raw.splitlines() if runparse.metric(line)]
        prompts = [runparse.prompt(line) for line in raw.splitlines() if runparse.prompt(line)]
        self.assertEqual(len(metrics), 4)
        self.assertEqual(prompts[0], (0, 2048))
        self.assertEqual(
            (metrics[0]["mode"], metrics[0]["out_tok"], metrics[0]["decode_tps"], metrics[0]["prefill_tps"]),
            ("nospec", 32, 90.5, 1062.2),
        )
        rows = list(history_parse.engine_rows(raw))
        self.assertEqual(len(rows), 4)
        self.assertEqual((rows[0]["prompt_len"], rows[0]["kv"]), (2048, "INT8"))
        counts, _lines = probe.parsed(raw)
        self.assertEqual((counts["prompts"], counts["tokens"], counts["prompt"]), (4, 128, 4))
        self.assertEqual(probe.parsed("warnings=99 prompts=42 tokens=7 errors=3\n")[0], {})
        self.assertEqual(runparse.checkpoint_message("ok: gateB-gsm8k variant=bf16")[:2], ("ok", "gateB-gsm8k"))
        self.assertEqual(runparse.matrix_checkpoint("skip: speed-x")[1:], ("skip", "speed-x"))
        self.assertEqual(runparse.matrix_checkpoint("ok: speed-x cached (verified)"), ("cached", "speed-x"))
        messages = [(1, "start: a"), (2, "skip: a"), (3, "ok: b cached (x)")]
        self.assertEqual(
            list(events.matrix_checkpoints(messages)), [(1, "start", "a"), (2, "skip", "a"), (3, "cached", "b")]
        )

    def test_new_log_respects_exclude_live_during_memcheck(self):
        events_lines = [
            progress.event("plan", "bench=memcheck,second"),
            progress.event("stage", "bench", "bench.log"),
            progress.event("substep", "memcheck"),
        ]
        (self.run / "progress.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events_lines))
        (self.run / "bench.log").write_text(
            "=== PROMPT_IDX 0 (2048 tokens) ===\n"
            "[NOSPEC] 32 tokens | 95.0 tok/s | prefill=1100.0 tok/s\n"
        )
        with (
            patch("infertop.sources.host.leader", return_value=True),
            patch("infertop.sources.host.group", return_value=([], "", None)),
        ):
            s = Monitor(self.root, "trial", False).snapshot()
        self.assertEqual(s["substep"]["name"], "memcheck")
        self.assertEqual(len(s["tail_rows"]), 1)
        self.assertEqual(s["live_best"], {})

    def test_incremental_tail_and_monitor_log_append(self):
        path = self.run / "tail.log"
        tail = probe.IncrementalTail(limit=64)
        path.write_text("one\ntwo\n")
        text, _mtime, new, reset = tail.update(path)
        self.assertTrue(reset)
        self.assertEqual(new, "one\ntwo\n")
        text2, _mtime, new2, reset2 = tail.update(path)
        self.assertFalse(reset2)
        self.assertEqual((text2, new2), (text, ""))
        with path.open("a") as out:
            out.write("three\n")
        _text, _mtime, new3, reset3 = tail.update(path)
        self.assertEqual((reset3, new3), (False, "three\n"))
        path.write_text("ONE\nTWO\n")
        _text, _mtime, _new, reset4 = tail.update(path)
        self.assertTrue(reset4)

        (self.run / "checkpoints.log").write_text("2026-01-02T00:00:00Z\tstart: bench\n")
        log = self.run / "bench.log"
        log.write_text("=== PROMPT_IDX 0 (2048 tokens) ===\n[NOSPEC] 32 tokens | 95.0 tok/s | prefill=1100.0 tok/s\n")
        now = events.timestamp("2026-01-02T00:00:30Z")
        with (
            patch("infertop.sources.host.leader", return_value=True),
            patch("infertop.sources.host.group", return_value=([], "", None)),
            patch("infertop.services.monitor.time.time", return_value=now),
        ):
            mon = Monitor(self.root, "trial", False)
            first = mon.snapshot()
            self.assertEqual(len(first["tail_rows"]), 1)
            self.assertEqual(first["live_best"]["-"]["decode"][0], 95.0)
            with log.open("a") as out:
                out.write(
                    "=== PROMPT_IDX 1 (4096 tokens) ===\n[NOSPEC] 32 tokens | 101.0 tok/s | prefill=1200.0 tok/s\n"
                )
            second = mon.snapshot()
        self.assertEqual(len(second["tail_rows"]), 2)
        self.assertEqual(second["tail_rows"][-1]["in_tok"], 4096)
        self.assertEqual(second["live_best"]["-"]["decode"][0], 101.0)
        self.assertEqual(mon._live_offset, 4)

    def test_unbounded_log_reader_and_proc_group_throttle(self):
        path = self.run / "big-tail.log"
        payload = "a" * (600 * 1024)
        path.write_text(payload + "\n")
        tail = probe.IncrementalTail()
        text, _mtime, new, reset = tail.update(path)
        self.assertTrue(reset)
        self.assertEqual(new, payload + "\n")
        self.assertEqual(len(text), len(payload) + 1)

        fake = self.home / "fake-proc"
        entry = fake / "123"
        entry.mkdir(parents=True)
        rest = ["0"] * 20
        rest[0], rest[2], rest[3], rest[19] = "S", "42", "42", "12345"
        (entry / "stat").write_text(f"123 (python3) {' '.join(rest)}\n")
        meta = {"pgid": 42, "start_ticks": 12345, "boot_id": "b"}
        probe._GROUP_CACHE.clear()
        try:
            with (
                patch.object(probe, "PROC", fake),
                patch.object(probe.os, "getpgid", return_value=42),
                patch.object(probe.time, "monotonic", side_effect=[100.0, 101.0, 110.0]),
            ):
                first = probe.group(meta)
                second = probe.group(meta)
                third = probe.group(meta)
        finally:
            probe._GROUP_CACHE.clear()
        self.assertIs(first, second)
        self.assertIsNot(third, first)

    def test_overview_header_fields_and_aligned_bars(self):
        s = self._matrix_snapshot("header_root")
        with utc_timezone():
            lines = display.header(s, 223)
        self.assertEqual(len(lines), 6)
        text = "\n".join(item for item, _ in lines)
        self.assertIn("RUN: q4sm65-eval-matrix", text)
        self.assertIn("STATUS: RUNNING", text)
        self.assertIn("active ", text)
        self.assertIn(" ago", text)
        self.assertIn("[UTC+0] UTC 00:20:00", text)
        self.assertIn("ETA: 11:57:55", text)
        self.assertNotIn("proc activity", text)
        self.assertNotIn("checkpoints", text)
        self.assertNotIn("no estimate", text)
        self.assertIn("elapsed 01:02:05", text)
        self.assertIn("elapsed 00:02:20", text)
        run_line = next(item for item, _ in lines if item.startswith("RUN"))
        stage_line = next(item for item, _ in lines if item.startswith("STAGE"))
        self.assertEqual(run_line.index("["), stage_line.index("["))
        self.assertEqual(run_line.index("elapsed"), stage_line.index("elapsed"))

    def test_overview_no_plan_compacts_stages(self):
        s = self.snap()
        s["stage"] = dict(s["stage"], name="preflight", i=0, n=None)
        s["substep"] = dict(s["substep"], name=None, i=None, n=None)
        s["completed"] = []
        s["upcoming"] = []
        s["stage_steps"] = []
        s["matrix"] = None
        rows, _ = display.frame(s, [], 0, 0, 42, 146)
        text = render_frame(rows, 146)
        self.assertIn("No stage plan yet", text)
        lines = text.splitlines()
        top = next(i for i, line in enumerate(lines) if "STAGES" in line and "GPU & PROCESSES" in line)
        split = next(i for i, line in enumerate(lines) if "LOG TAIL" in line)
        self.assertLessEqual(split - top, 4)

    def test_overview_gpu_bars_and_process_columns(self):
        s = self.snap()
        s["gpu"] = [
            dict(index=0, util_pct=46, used_mib=11571, total_mib=23040, sm_mhz=1620, temp_c=64, power_w=63.0)
        ]
        s["liveness"].update(
            pgid=10,
            leader=True,
            processes=[
                dict(pid=10, name="engine_pp2_df", state="D", elapsed_s=12, cpu_pct=42.5, rss_kib=512 * 1024)
            ],
            checkpoint_age_s=7,
            log_age_s=3,
        )
        rows, _ = display.frame(s, [], 0, 0, 45, 180)
        text = render_frame(rows, 180)
        self.assertIn("PGID 10 (alive, 1 proc)", text)
        self.assertIn("last checkpoint 7s ago", text)
        self.assertIn("no log output 3s ago", text)
        self.assertIn("GPU0 [█████░░░░░] 46% · 11.3/22.5 GiB · 1620 MHz · 64°C · 63 W", text)
        self.assertIn("PROCESS", text)
        self.assertIn("%CPU", text)
        self.assertIn("RSS", text)
        self.assertIn("engine_pp2_df", text)
        self.assertIn("42.5%", text)
        self.assertIn("512.0M", text)
        self.assertNotIn("other", text)

    def test_overview_log_tail_localizes_utc_prefix(self):
        s = self.snap()
        with utc_timezone():
            rows, _ = display.frame(s, ["2026-12-17T20:12:52Z\tready"], 0, 0, 42, 146)
            text = render_frame(rows, 146)
        self.assertIn("2026-12-17 20:12:52", text)
        self.assertNotIn("2026-12-17T20:12:52Z", text)

    def test_process_args_and_out_dir_progress(self):
        model = self.home / "models/qwen4_q8_0.q4iq"
        ple = self.home / "models/engram.gguf"
        out = self.home / "result-cell"
        model.parent.mkdir(parents=True)
        out.mkdir()
        model.write_bytes(b"x" * 1000)
        ple.write_bytes(b"y" * 2000)
        (out / "progress.jsonl").write_text(
            "\n".join(json.dumps({"step": i, "tokens": 100}) for i in range(1, 5)) + "\n"
        )
        info = probe.process_args(
            os.getpid(),
            [
                "engine_pp2_df",
                "--pp2",
                "--model",
                str(model),
                "--ple-gguf",
                str(ple),
                "--mode",
                "dflash2",
                "--out-dir",
                str(out),
            ],
        )
        self.assertEqual(info["model_name"], "qwen4_q8_0.q4iq")
        self.assertEqual(info["ple_name"], "engram.gguf")
        self.assertEqual((info["mode"], info["layout"], info["out_dir"]), ("dflash2", "pp2", "result-cell"))
        self.assertEqual(info["load_total_bytes"], 3000)
        self.assertEqual(info["artifacts"]["records"], 4)
        self.assertEqual(info["artifacts"]["tokens"], 400)
        self.assertEqual(info["artifacts"]["step"], 4)
        self.assertEqual(info["artifacts"]["latest"], "progress.jsonl")

    def test_group_member_uses_real_process_name_and_metrics(self):
        model = self.home / "qwen4_q8_0.q4iq"
        ple = self.home / "engram.gguf"
        out = self.home / "result-cell"
        out.mkdir()
        model.write_bytes(b"x" * 1000)
        ple.write_bytes(b"y" * 2000)
        (out / "progress.jsonl").write_text(json.dumps({"step": 1, "tokens": 50}) + "\n")
        fake = self.home / "fake-proc"
        entry = fake / "77"
        entry.mkdir(parents=True)
        rest = ["0"] * 20
        rest[0], rest[1], rest[2], rest[3], rest[19] = "D", "1", "42", "42", "12345"
        (entry / "stat").write_text(f"77 (engine_pp2_df) {' '.join(rest)}\n")
        (entry / "cmdline").write_bytes(
            b"engine_pp2_df\0--pp2\0--mode\0dflash2\0--model\0"
            + str(model).encode()
            + b"\0--ple-gguf\0"
            + str(ple).encode()
            + b"\0--out-dir\0"
            + str(out).encode()
            + b"\0"
        )
        (entry / "io").write_text("read_bytes: 100\nrchar: 200\nwrite_bytes: 0\n")
        (entry / "statm").write_text("100 50 0 0 0 0 0\n")
        with (
            patch.object(probe, "PROC", fake),
            patch.object(probe.os, "getpgid", return_value=42),
        ):
            process, output, modified = probe._group_member(entry, 42, 100, 1000)
        self.assertEqual(process["name"], "engine_pp2_df")
        self.assertEqual(process["rss_kib"], 50 * os.sysconf("SC_PAGE_SIZE") // 1024)
        self.assertEqual(process["io_read_bytes"], 200)
        self.assertEqual((process["model_name"], process["mode"], process["out_dir"]), (
            "qwen4_q8_0.q4iq",
            "dflash2",
            "result-cell",
        ))
        self.assertEqual(process["load_total_bytes"], 3000)
        self.assertEqual(process["artifacts"]["tokens"], 50)
        self.assertEqual((output, modified), ("", None))

    def test_monitor_loading_rate_and_progress_snapshot(self):
        mon = Monitor(self.root, "trial", False)
        now = events.timestamp("2026-01-02T00:00:10Z")
        base = dict(
            pid=9,
            name="engine_pp2_df",
            state="D",
            elapsed_s=10,
            start_ticks=1,
            cpu_ticks=100,
            load_total_bytes=3_840_000_000,
            model_name="qwen4_q8_0.q4iq",
            ple_name="engram.gguf",
            mode="dflash2",
            layout="pp2",
            out_dir="result-cell",
            artifacts=dict(
                files=1,
                records=4,
                tokens=400,
                step=4,
                latest="progress.jsonl",
                mtime=events.timestamp("2026-01-02T00:00:08Z"),
            ),
        )
        samples = [dict(base, io_read_bytes=1_000_000_000), dict(base, io_read_bytes=1_370_000_000)]
        calls = {"n": 0}

        def group_side(_meta):
            sample = samples[min(calls["n"], 1)]
            calls["n"] += 1
            return [sample], "", None

        with (
            patch("infertop.sources.host.leader", return_value=True),
            patch("infertop.sources.host.group", side_effect=group_side),
            patch("infertop.services.monitor.time.monotonic", side_effect=[100.0, 102.0]),
            patch("infertop.services.monitor.time.time", return_value=now),
        ):
            mon.snapshot()
            snap = mon.snapshot()
        loading = snap["progress"]["loading"]
        self.assertEqual(loading["done_bytes"], 1_370_000_000)
        self.assertEqual(loading["percent"], 35.7)
        self.assertEqual(round(loading["rate_bps"] / 1e6), 185)
        self.assertEqual(snap["progress"]["command"]["quant"], "Q8_0")
        self.assertEqual(snap["progress"]["command"]["out_dir"], "result-cell")
        self.assertEqual(snap["progress"]["artifacts"]["age_s"], 2)
        rows, _ = display.frame(snap, [], 0, 0, 45, 180)
        text = render_frame(rows, 180)
        self.assertIn("Loading: 1.3 GiB / 3.6 GiB (35.7%) · 185 MB/s", text)
        self.assertIn("Command: engine_pp2_df", text)
        self.assertIn("quant Q8_0", text)
        self.assertIn("mode dflash2", text)
        self.assertIn("out-dir result-cell", text)
        self.assertIn("Artifacts:", text)
        self.assertIn("step 4", text)
        self.assertNotIn("--model", text)

    def test_plain_cli_without_runs_shows_idle(self):
        empty = self.home / "empty-home"
        empty.mkdir()
        env = cli_env(dict(os.environ, HOME=str(empty)))
        command = cli_cmd("--local", "--plain", "--no-gpu")
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("IDLE", result.stdout)
        self.assertIn("No active run", result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("infertop:", result.stderr)
        as_json = subprocess.run(
            cli_cmd("--local", "--json", "--no-gpu"),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(as_json.returncode, 0, as_json.stderr)
        self.assertEqual(json.loads(as_json.stdout)["state"], "idle")
        with self.assertRaises(ValueError):
            Monitor(self.root, "missing-run", False)

    def test_plain_cli_single_shot_and_width_validation(self):
        env = cli_env(dict(os.environ, HOME=str(self.home)))
        command = [*cli_cmd("--local", "--plain", "--no-gpu", "--width", "160", "trial")]
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        for empty in ("CPU host —", "PGID —", "R/W —/—", "heartbeat -", "stdout -", "events -", "RAW LOG"):
            self.assertNotIn(empty, result.stdout)
        bad = subprocess.run(
            command[:-3] + ["--width", "10", "trial"], env=env, capture_output=True, text=True, timeout=15
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("--width", bad.stderr)

    def test_adapter(self):
        # A local stub only. It never imports or executes the real scheduler.
        tools = self.home / "work/q4sm"
        dest = tools / "runmon"
        dest.mkdir()
        for name in ("gpu_run.sh", "progress.sh"):
            shutil.copy2(DEPLOY / name, dest / name)
        shutil.copytree(SRC, dest / "src")
        env = cli_env(self.env, src=dest / "src")
        stub = tools / "gpu_run.sh"
        stub.write_text('#!/bin/bash\nshift 2\nexec "$@"\n')
        stub.chmod(0o700)
        env["Q4SM_GPU_RUNNER"] = str(stub)
        job = (
            "set -e; q4sm_progress plan demo=check; q4sm_progress stage demo; "
            "q4sm_progress substep check; q4sm_progress counter done=1 total=2; "
            "q4sm_progress end fail; exit 7"
        )
        p = subprocess.run(
            [dest / "gpu_run.sh", "start", "trial", "bash", "-c", job], env=env, capture_output=True, timeout=10
        )
        self.assertEqual(p.returncode, 7, p.stderr)
        self.assertTrue((self.run / "heartbeat").exists())
        self.assertIn("command-exit=7", (self.run / "progress.txt").read_text())
        self.meta.update(status="failed", exit_code=7)
        self.write_meta()
        result = subprocess.check_output(
            [*cli_cmd("--local", "--no-gpu", "--follow", "--jsonl")], env=env, timeout=5
        )
        self.assertEqual(json.loads(result)["errors"], ["failed:demo"])


class GoldenTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(history.clear_caches)
        self.addCleanup(runtime.reset)
        self.tmp = tempfile.TemporaryDirectory(dir=BASE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "bg"
        self.root.mkdir()
        runtime.configure(
            Settings(
                profile="q4sm",
                root=self.root,
                db=self.root.parent / "runmon.db",
                work_dir=Path(self.tmp.name),
                lang="en",
            )
        )
        dest = self.root / "q4sm65-eval-matrix"
        shutil.copytree(MATRIX_FIXTURE, dest)
        fixed = events.timestamp("2026-12-15T00:19:55Z")
        for path in dest.rglob("*"):
            if path.is_file():
                os.utime(path, (fixed, fixed))
        now = events.timestamp(MATRIX_NOW)
        card = dict(index=0, util_pct=0, used_mib=2867, total_mib=23040, sm_mhz=1275, temp_c=53, power_w=63.0)
        procs = [
            dict(pid=3147505, name="python3", state="S", elapsed_s=3725, start_ticks=1, cpu_ticks=100),
            dict(pid=3177875, name="qwen4_fast_iq_s", state="D", elapsed_s=140, start_ticks=2, cpu_ticks=200),
        ]
        host = dict(
            cpu_ticks=(1000, 800),
            ram_total_kib=64 * 2**20,
            ram_avail_kib=30 * 2**20,
            swap_total_kib=8 * 2**20,
            swap_free_kib=6 * 2**20,
        )
        with (
            patch("infertop.sources.host.leader", return_value=True),
            patch("infertop.sources.host.group", return_value=(procs, "", None)),
            patch("infertop.sources.host.host_resources", return_value=host),
            patch("infertop.sources.host.Devices.poll", return_value=[card]),
            patch("infertop.services.monitor.time.time", return_value=now),
            patch("infertop.services.monitor.time.monotonic", return_value=100.0),
        ):
            self.snap = Monitor(self.root, "q4sm65-eval-matrix", True).snapshot()
        speed = dest / "q4sm65-matrix" / "speed"
        panel = json.loads((speed / "panel-cyber-q4km__f16__nospec.json").read_text())
        panel.update(pack="cyber-q4km", ple="iq4_nl")
        (speed / "panel-cyber-q4km__iq4_nl__nospec.json").write_text(json.dumps(panel))
        self.history_data = history.snapshot(self.root, self.root.parent / "runmon.db", view="project")

    def check_golden(self, name, actual):
        path = GOLDEN / name
        if os.getenv("INFERTOP_UPDATE_GOLDEN"):
            GOLDEN.mkdir(exist_ok=True)
            path.write_text(actual + ("\n" if actual and not actual.endswith("\n") else ""))
        expected = path.read_text().rstrip("\n")
        self.assertEqual(actual, expected, name)

    def test_golden_overview_plain_200(self):
        with utc_timezone():
            actual = display.plain(self.snap, [], 200)
        self.check_golden("overview_plain_200.txt", actual)

    def test_golden_overview_plan_wide_223x85(self):
        with utc_timezone():
            overview, _ = display.frame(self.snap, self.snap.get("raw_tail"), 0, 0, 85, 223)
            plan, _ = display.frame(self.snap, self.snap.get("raw_tail"), 1, 0, 85, 223)
        self.check_golden("overview_223x85.txt", render_positions(overview, 223))
        self.check_golden("plan_223x85.txt", render_positions(plan, 223))

    def test_golden_history_plain_and_wide_narrow(self):
        with utc_timezone():
            plain = "\n".join("".join(t for t, _ in row) for row in display.history_lines(self.history_data, 200))
            wide_rows, _ = display.frame({"history": self.history_data}, [], 3, 0, 85, 223)
            medium_rows, _ = display.frame({"history": self.history_data}, [], 3, 0, 24, 100)
            narrow_rows, _ = display.frame({"history": self.history_data}, [], 3, 0, 18, 50)
        self.check_golden("history_plain_200.txt", plain)
        self.check_golden("history_223x85.txt", render_positions(wide_rows, 223))
        self.check_golden("history_100x24.txt", render_positions(medium_rows, 100))
        self.check_golden("history_50x18.txt", render_positions(narrow_rows, 50))

    def test_golden_overview_narrow_50x18(self):
        with utc_timezone():
            rows, _ = display.frame(self.snap, self.snap.get("raw_tail"), 0, 0, 18, 50)
        self.check_golden("overview_50x18.txt", render_positions(rows, 50))


if __name__ == "__main__":
    unittest.main()
