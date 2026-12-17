import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from infertop import i18n, runtime
from infertop.config import Settings
from infertop.locales.ru import CATALOG as RU_CATALOG
from infertop.parsers import quantfilter, quantmeta
from infertop.profiles import q4sm as q4sm_profile
from infertop.profiles import q4sm_legacy as legacy_bench
from infertop.render import display, theme
from infertop.services import history
from infertop.sources import history_parse
from infertop.sources import timeline as events

HERE = Path(__file__).parent
ROOT = HERE.parent
SRC = ROOT / "src"
MATRIX_FIXTURE = HERE / "matrix_fixtures" / "q4sm65-eval-matrix"


def cli_cmd(*args):
    return [sys.executable, "-m", "infertop", *args]


def cli_env(env=None):
    result = dict(os.environ if env is None else env)
    path = str(SRC)
    if result.get("PYTHONPATH"):
        path += os.pathsep + result["PYTHONPATH"]
    result["PYTHONPATH"] = path
    result.setdefault("INFERTOP_PROFILE", "q4sm")
    return result


def theme_style(role):
    return theme.ROLE_STYLES[role]


def summary_line(lines, quant, bucket):
    """Return the rendered summary row for one bucket in a quant's tree group."""
    start = next(
        index
        for index, line in enumerate(lines)
        if re.match(rf"{re.escape(quant)}\s", line) and "│" in line
    )
    for line in lines[start : start + 5]:
        if re.search(rf"(?<!\S){re.escape(bucket)}(?!\S)", line):
            return line
    raise AssertionError(f"{quant} / {bucket} not found")


class HistoryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.root = self.home / "work/q4sm/bg"
        shutil.copytree(HERE / "fixtures", self.root)
        self.db = self.root.parent / "runmon.db"
        self.addCleanup(runtime.reset)
        runtime.configure(
            Settings(profile="q4sm", root=self.root, db=self.db, work_dir=self.home / "work", lang="en")
        )

    def run_at(self, name, second, speeds, *, state="done", kind="bench", **changes):
        path = self.root / name
        path.mkdir()
        (path / "meta.json").write_text(json.dumps(dict(start_ts=f"2026-12-15T00:00:{second:02d}+00:00", status=state)))
        p = dict(
            kv="int8",
            max_seq=4096,
            embed_uva=False,
            mode="nospec",
            prompt_source="real",
            prompt_len=2052,
            binary_sha="a" * 64,
            commit="b" * 40,
            max_new=32,
            ple="iq4_nl",
            execution="graphed",
            flags={"seed": 1},
            temp=0,
        )
        p.update(changes)
        (path / "runmon-protocol.json").write_text(
            json.dumps(dict(kind=kind, model="Qwen4-35B-A3B", quant="IQ4_XS", protocol=p))
        )
        with (path / "results.tsv").open("w") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("repeat", "prefill_tps", "decode_tps", "status"))
            for repeat, prefill, decode, status in speeds:
                writer.writerow((repeat, prefill, decode, status))
        return path

    def test_actual_ple_backfill_and_artifact(self):
        first = history.ingest(self.root, self.db)
        self.assertEqual((first["finished"], first["updated"]), (2, 2))
        self.assertEqual(history.ingest(self.root, self.db)["updated"], 0)
        self.assertEqual(history.ingest(self.root, self.db, force=True)["updated"], 0)
        data = history.snapshot(self.root, self.db, "q4sm41-ab-ple")
        self.assertEqual(len(data["decode"]), 6)
        self.assertTrue(all(r["synthetic"] for r in data["decode"]))
        self.assertEqual(data["synthetic_decode_artifact_samples"], 18)
        self.assertEqual(data["excluded_decode_samples"], 0)
        self.assertTrue(any(r["current"]["best_tps"] == 452.9 for r in data["decode"]))
        self.assertEqual(len(data["prefill"]), 6)
        row = next(r for r in data["prefill"] if r["quant"] == "bf16" and r["protocol"]["prompt_len"] == 2048)
        self.assertEqual(row["current"]["best_tps"], 1145.8)
        self.assertEqual(row["current"]["repeats"], 3)
        self.assertEqual(row["current"]["median_tps"], 1142.9)
        self.assertIsNone(row["base"])
        self.assertEqual(row["source"], "legacy")
        self.assertEqual(row["source_path"], "q4sm41-ab-ple/q4sm41-ab/results.tsv")
        self.assertIsNone(row["last"])
        run = next(r for r in data["runs"] if r["run_id"] == "q4sm41-ab-ple")
        self.assertEqual(len(run["measurements"]), 24)
        self.assertEqual(run["measurements"][5]["metrics"]["host_rss_kb"], 42195636)
        self.assertTrue(run["verifications"])

    def test_gate_b_backfill_and_quality_rows(self):
        gateb = self.root / "q4sm41-gate-ab" / "q4sm41-gate-ab" / "gateb"
        gateb.mkdir(parents=True)
        base = dict(
            provenance={"git_commit": "a" * 40, "binary_sha256": "b" * 64},
            flags=["--model", "/x/qwen4_iq.q4iq", "--kv", "bf16", "--max-seq", "4096", "--temp", "0"],
            mode="nospec",
        )
        for name, cfg in (
            ("gsm8k-bf16__ud_iq4xs_gsm8k200.json", dict(correct=194, total=200, accuracy=97.0)),
            ("gsm8k-iq4_nl__gsq-iq3xxs_gsm8k200.json", dict(correct=193, total=200, accuracy=96.5)),
            ("humaneval-bf16_humaneval164.json", dict(passed=151, total=164, **{"pass@1": 92.07})),
            ("humaneval-q8_0_humaneval164.json", dict(passed=131, total=164, **{"pass@1": 79.88})),
        ):
            (gateb / name).write_text(json.dumps({"CUSTOM": {**base, **cfg}}))
        result = history.ingest_gate_b(self.root, self.db, "q4sm41-gate-ab")
        (gateb / "gsm8k-iq4_nl__ud_iq4xs_gsm8k200.json").write_text(
            json.dumps({"CUSTOM": {**base, "correct": 190, "total": 200, "accuracy": 95.0}})
        )
        (gateb / "arc-ud_iq4xs_arc.json").write_text(
            json.dumps({"accuracy": 91.0, "correct": 455, "total": 500, "parse_failures": 2})
        )
        (gateb / "matrix-packs.tsv").write_text(
            "pack\tplacement\texperts_gib\nbase-q8_0\t1gpu+ram\t31.88\nud_iq4xs\t1gpu\t16.25\n"
        )
        result = history.ingest_gate_b(self.root, self.db, "q4sm41-gate-ab")
        self.assertEqual(result["found"], 6)
        self.assertEqual(result["updated"], 1)
        self.assertEqual(history.ingest_gate_b(self.root, self.db, "q4sm41-gate-ab")["updated"], 0)
        rec = next(r for r in history.read_runs(self.db) if r["run_id"] == "q4sm41-gate-ab-eval")
        self.assertEqual(rec["kind"], "eval")
        self.assertEqual(rec["source"], "gate-b")
        self.assertEqual(len(rec["measurements"]), 6)
        arc_pt = next(pt for pt in rec["measurements"] if pt["protocol"].get("dataset") == "arc_challenge")
        self.assertEqual(arc_pt["quant"], "ud_iq4xs")
        self.assertEqual(arc_pt["protocol"]["placement"], "1gpu")
        self.assertEqual(arc_pt["n_items"], 500)
        mx = next(
            pt
            for pt in rec["measurements"]
            if pt["protocol"]["ple"] == "iq4_nl"
            and pt["protocol"]["dataset"] == "gsm8k"
            and pt["metrics"]["accuracy"] == 95.0
        )
        # Matrix filenames carry the authoritative pack label (previous
        # flag-derived label gsq-rco-iq3_xxs cannot name ud_iq4xs cells).
        self.assertEqual(mx["quant"], "ud_iq4xs")
        self.assertEqual(mx["protocol"]["placement"], "1gpu")
        by_key = {(pt["protocol"]["dataset"], pt["protocol"]["ple"]): pt for pt in rec["measurements"]}
        self.assertEqual(by_key[("gsm8k", "bf16")]["metrics"]["accuracy"], 97.0)
        self.assertEqual(by_key[("humaneval", "q8_0")]["source_metric"], "pass@1")
        self.assertEqual(by_key[("humaneval", "q8_0")]["metrics"]["accuracy"], 79.88)
        self.assertTrue(all(pt["ci95"] > 0 for pt in rec["measurements"]))
        self.assertTrue(all(pt["ref"] == "bf16" for pt in rec["measurements"]))
        self.assertEqual(rec["measurements"][0]["quant"], "ud_iq4xs")
        q = history.quality_rows([rec])
        self.assertEqual(q["datasets"], ["gsm8k", "humaneval", "arc_challenge"])
        rows = {(r["ple"]): r for r in q["rows"]}
        self.assertEqual(rows["bf16"]["datasets"]["gsm8k"]["delta"], 0.0)
        self.assertTrue(rows["iq4_nl"]["datasets"]["gsm8k"]["within"])
        self.assertFalse(rows["q8_0"]["datasets"]["humaneval"]["within"])
        # Bench bests keyed by PLE variant (PLE_AB points) attach per-ple.
        bench_run = dict(
            measurements=[
                dict(
                    kind="bench",
                    model="Qwen4-35B-A3B",
                    quant="gsq-iq3xxs",
                    protocol={"ple": "iq4_nl", "prompt_len": 2048},
                    metrics={"decode_tps": 321.0, "prefill_tps": 1158.0},
                ),
                dict(
                    kind="gate",
                    model="Qwen4-35B-A3B",
                    quant="gsq-iq3xxs",
                    protocol={"ple": "iq4_nl"},
                    metrics={"decode_tps": 287.0, "prefill_tps": 900.0},
                ),
                dict(
                    kind="gate",
                    model="Qwen4-35B-A3B",
                    quant="gsq-rco-iq3_xxs",
                    protocol={"ple": "q8_0"},
                    metrics={"decode_tps": 310.0, "prefill_tps": 950.0},
                ),
            ]
        )
        q2 = history.quality_rows([rec, bench_run])
        iq4_row = next(r for r in q2["rows"] if r["ple"] == "iq4_nl")
        self.assertEqual(iq4_row["bench"]["decode_tps"], 321.0)
        self.assertEqual(iq4_row["bench"]["decode_src"], "bench")
        q8_row = next(r for r in q2["rows"] if r["ple"] == "q8_0")
        self.assertEqual(q8_row["bench"]["decode_src"], "syn")
        self.assertEqual(q8_row["bench"]["decode_tps"], 310.0)

    def test_broken_run_parse_is_logged_and_skipped(self):
        bad = self.root / "bad-run"
        bad.mkdir()
        (bad / "meta.json").write_text(
            json.dumps(dict(status="done", exit_code=0, start_ts="2026-12-15T00:00:09+00:00"))
        )
        original = history_parse.parse

        def fake(meta):
            if meta["folder"].name == "bad-run":
                raise ValueError("broken artifact")
            return original(meta)

        with patch.object(history_parse, "parse", side_effect=fake):
            with self.assertLogs("infertop", level="WARNING") as logs:
                result = history.ingest(self.root, self.db)
            self.assertEqual(result["finished"], 3)
            self.assertEqual(result["updated"], 2)
            self.assertTrue(
                any("bad-run" in msg and "ValueError" in msg for msg in logs.output), logs.output
            )
            self.assertNotIn("bad-run", [r["run_id"] for r in history.read_runs(self.db)])
            with self.assertLogs("infertop", level="WARNING") as snap_logs:
                data = history.snapshot(self.root, self.db)
            self.assertNotIn("bad-run", [r["run_id"] for r in data["runs"]])
            self.assertTrue(any("bad-run" in msg for msg in snap_logs.output))

    def test_protocol_placement_and_expected_fields(self):
        parsed = history_parse.protocol(
            {
                "placement": "1gpu+ram",
                "expected_s": "39600",
                "task_type": "rag",
                "prompt_id": "spec-rag-01",
                "mode": "dflash2",
            }
        )
        self.assertEqual(parsed["placement"], "1gpu+ram")
        self.assertEqual(parsed["expected_s"], 39600)
        self.assertEqual(parsed["task_type"], "rag")
        self.assertEqual(parsed["prompt_id"], "spec-rag-01")
        bad = history_parse.protocol({"placement": "2gpu", "expected_s": "soon"})
        self.assertIsNone(bad["placement"])
        self.assertIsNone(bad["expected_s"])

    def test_quality_normalizes_quant_aliases(self):
        def ev(quant, ple, accuracy):
            return dict(
                kind="eval",
                model="Qwen4-35B-A3B",
                quant=quant,
                protocol={"ple": ple, "dataset": "gsm8k", "placement": "1gpu"},
                metrics={"accuracy": accuracy},
                metric_name="accuracy",
                ci95=2.0,
                ref="bf16",
            )

        def bench(quant, ple, decode):
            return dict(
                kind="bench",
                source="recorded",
                model="Qwen4-35B-A3B",
                quant=quant,
                protocol={
                    "ple": ple,
                    "prompt_len": 2048,
                    "prompt_source": "real",
                    "mode": "nospec",
                    "placement": "1gpu",
                    "prompt_id": "aggregate",
                },
                metrics={"decode_tps": decode, "prefill_tps": 1000.0},
            )

        eval_run = dict(
            run_id="eval",
            measurements=[
                ev("gsq-rco-iq3_xxs", "iq4_nl", 97.0),
                ev("gsq-iq3xxs", "iq4_nl", 98.0),
                ev("ud-iq4_xs", "bf16", 96.0),
                ev("ud_iq4xs", "bf16", 96.5),
                ev("cyber-q4_k_m", "bf16", 95.0),
            ],
        )
        bench_run = dict(
            run_id="bench",
            measurements=[
                bench("gsq-iq3xxs", "iq4_nl", 150.0),
                bench("ud_iq4xs", "bf16", 100.0),
            ],
        )
        q = history.quality_rows([eval_run, bench_run])
        rows = q["rows"]
        self.assertEqual(len(rows), 3)
        gsq = next(r for r in rows if r["quant"] in ("gsq-rco-iq3_xxs", "gsq-iq3xxs"))
        self.assertEqual(gsq["datasets"]["gsm8k"]["value"], 98.0)
        self.assertEqual(gsq["bench"]["decode_tps"], 150.0)
        ud = next(r for r in rows if r["quant"] in ("ud-iq4_xs", "ud_iq4xs"))
        self.assertEqual(ud["datasets"]["gsm8k"]["value"], 96.5)
        self.assertEqual(ud["bench"]["decode_tps"], 100.0)
        cyber = next(r for r in rows if r["quant"] in ("cyber-q4_k_m", "cyber-q4km"))
        self.assertEqual(cyber["datasets"]["gsm8k"]["value"], 95.0)
        rendered = "\n".join("".join(t for t, _ in line) for line in display.quality_lines(q, 200))
        for canonical in ("GSQ-RCO-IQ3_XXS", "UD-IQ4_XS", "CYBER-Q4_K_M"):
            self.assertIn(canonical, rendered)
        for raw in ("gsq-iq3xxs", "ud_iq4xs", "cyber-q4km"):
            self.assertNotIn(raw, rendered)

    def test_quality_rows_placement_and_decode_modes(self):
        def ev(ple, placement):
            return dict(
                kind="eval",
                model="Qwen4-35B-A3B",
                quant="base-q8_0",
                protocol={"ple": ple, "dataset": "gsm8k", "placement": placement},
                metrics={"accuracy": 97.0},
                metric_name="accuracy",
                ci95=2.0,
                ref="bf16",
            )

        def bench(mode, decode, prefill, accept=None, prompt_id="aggregate"):
            metrics = dict(decode_tps=decode, prefill_tps=prefill)
            if accept is not None:
                metrics["avg_accept"] = accept
            return dict(
                kind="bench",
                model="Qwen4-35B-A3B",
                quant="base-q8_0",
                protocol={
                    "ple": "bf16",
                    "prompt_len": 2048,
                    "mode": mode,
                    "placement": "1gpu+ram",
                    "prompt_id": prompt_id,
                    "task_type": "synthetic",
                },
                metrics=metrics,
            )

        run = dict(
            measurements=[
                ev("bf16", "1gpu+ram"),
                bench("nospec", 28.0, 215.0),
                bench("dflash2", 32.0, 210.0, accept=2.5),
                # a hotter per-prompt row must not shadow the aggregate row
                bench("nospec", 99.0, 999.0, prompt_id="spec-dialogue-01"),
            ]
        )
        q = history.quality_rows([run])
        (row,) = q["rows"]
        self.assertEqual(row["placement"], "1gpu+ram")
        self.assertEqual(row["bench"]["decode_tps"], 28.0)
        self.assertEqual(row["bench"]["decode_src"], "bench")
        self.assertEqual(row["bench"]["decode_dflash2_tps"], 32.0)
        self.assertEqual(row["bench"]["avg_accept"], 2.5)
        self.assertEqual(row["bench"]["prefill_tps"], 215.0)

    def test_quality_bench_exact_join_no_cross_pack(self):
        def ev(quant):
            return dict(
                kind="eval",
                model="Qwen4-35B-A3B",
                quant=quant,
                protocol={"ple": "bf16", "dataset": "gsm8k", "placement": "1gpu+ram"},
                metrics={"accuracy": 97.0},
                metric_name="accuracy",
                ci95=2.0,
                ref="bf16",
            )

        def bench(quant, mode, decode, run_id, phase="measured"):
            return (
                dict(run_id=run_id),
                dict(
                    kind="bench",
                    model="Qwen4-35B-A3B",
                    quant=quant,
                    protocol={
                        "ple": "bf16",
                        "prompt_len": 2048,
                        "mode": mode,
                        "placement": "1gpu+ram",
                        "prompt_id": "aggregate",
                    },
                    metrics={"decode_tps": decode, "prefill_tps": 215.0},
                    phase=phase,
                ),
            )

        q6_run = dict(run_id="q6", measurements=[ev("base-q6")])
        q8_pt = bench("base-q8_0", "nospec", 28.0, "q8run")[1]
        (q,) = [history.quality_rows([q6_run, dict(run_id="q8run", measurements=[q8_pt])])]
        (row,) = q["rows"]
        self.assertEqual(row["bench"], {})  # Q8 speed must NOT leak into the Q6 row

        # cohort atomicity: ns from run A, df2 only in run B -> A only
        a_ns = bench("base-q6", "nospec", 28.0, "runA")[1]
        b_df = bench("base-q6", "dflash2", 32.0, "runB")[1]
        q2 = history.quality_rows(
            [q6_run, dict(run_id="runA", measurements=[a_ns]), dict(run_id="runB", measurements=[b_df])]
        )
        (brow,) = q2["rows"]
        self.assertEqual(brow["bench"]["decode_tps"], 28.0)
        self.assertNotIn("decode_dflash2_tps", brow["bench"])

        # failed-phase bench points never enter QUALITY
        failed_pt = bench("base-q6", "nospec", 99.0, "runA", phase="failed")[1]
        q3 = history.quality_rows([q6_run, dict(run_id="runA", measurements=[failed_pt])])
        (row3,) = q3["rows"]
        self.assertEqual(row3["bench"], {})

    def test_broken_gate_b_artifact_is_logged_and_skipped(self):
        folder = self.root / "gate-bad"
        gateb = folder / "gateb"
        gateb.mkdir(parents=True)
        (folder / "meta.json").write_text(
            json.dumps(dict(status="done", exit_code=0, start_ts="2026-12-15T00:00:09+00:00"))
        )
        valid = dict(
            provenance={"git_commit": "a" * 40, "binary_sha256": "b" * 64},
            flags=["--model", "/x/qwen4_ud_iq4xs.q4iq", "--kv", "q8_0", "--max-seq", "4096"],
            mode="nospec",
            accuracy=95.0,
            total=200,
            correct=190,
        )
        (gateb / "gsm8k-bf16__ud_iq4xs_gsm8k200.json").write_text(json.dumps({"CUSTOM": valid}))
        (gateb / "gsm8k-q8_0__ud_iq4xs_gsm8k200.json").write_text("[1, 2, 3]")
        (gateb / "arc-ud_iq4xs_arc.json").write_text("{broken json")
        with self.assertLogs("infertop", level="WARNING") as logs:
            result = history.ingest(self.root, self.db)
        self.assertEqual(result["gate_b_updated"], 1)
        rec = next(r for r in history.read_runs(self.db) if r["run_id"] == "gate-bad-eval")
        self.assertEqual(len(rec["measurements"]), 1)
        self.assertEqual(rec["measurements"][0]["metrics"]["accuracy"], 95.0)
        text = "\n".join(logs.output)
        self.assertIn("gsm8k-q8_0__ud_iq4xs_gsm8k200.json", text)
        self.assertIn("arc-ud_iq4xs_arc.json", text)

    def test_quality_marks_synthetic_and_decode_artifact_as_syn(self):
        def ev():
            return dict(
                kind="eval",
                model="Qwen4-35B-A3B",
                quant="base-q6",
                protocol={"ple": "iq4_nl", "dataset": "gsm8k", "placement": "1gpu"},
                metrics={"accuracy": 96.0},
                metric_name="accuracy",
                ci95=2.0,
                ref="bf16",
            )

        def bench(source, prompt_source, decode, decode_artifact=False):
            return dict(
                kind="bench",
                source=source,
                model="Qwen4-35B-A3B",
                quant="base-q6",
                decode_artifact=decode_artifact,
                protocol={
                    "ple": "iq4_nl",
                    "prompt_len": 2048,
                    "prompt_source": prompt_source,
                    "mode": "nospec",
                    "placement": "1gpu",
                    "prompt_id": "aggregate",
                },
                metrics={"decode_tps": decode, "prefill_tps": 1000.0},
            )

        synthetic_legacy = bench("legacy", "synthetic", 50.0)
        artifact = bench("legacy", "real", 55.0, decode_artifact=True)
        synthetic_matrix = bench("recorded", "synthetic", 60.0)
        run = dict(run_id="r", measurements=[ev(), synthetic_legacy, artifact, synthetic_matrix])
        q = history.quality_rows([run])
        (row,) = q["rows"]
        self.assertEqual(row["bench"]["decode_tps"], 60.0)
        self.assertEqual(row["bench"]["decode_src"], "syn")
        self.assertEqual(row["bench"]["prefill_src"], "syn")
        text = "\n".join(
            "".join(t for t, _ in line) for line in display.quality_lines(q, 200)
        )
        self.assertIn("syn", text)
        self.assertIn("DECODE ns syn", text)
        self.assertIn("synthetic", text)
        spans = [seg for line in display.quality_lines(q, 200) for seg in line]
        self.assertIn(("60.0", display.DIM), spans)
        self.assertNotIn(("60.0", display.WHITE), spans)

        # A real benchmark cohort wins over synthetic when both exist for the same pack.
        real_point = bench("recorded", "real", 28.0)
        q_real = history.quality_rows([dict(run_id="real", measurements=[ev(), real_point])])
        self.assertEqual(q_real["rows"][0]["bench"]["decode_src"], "bench")
        self.assertEqual(q_real["rows"][0]["bench"]["decode_tps"], 28.0)
        # A decode_artifact point alone is still synthetic, never "bench".
        q_art = history.quality_rows([dict(run_id="art", measurements=[ev(), artifact])])
        self.assertEqual(q_art["rows"][0]["bench"]["decode_src"], "syn")

    def test_checkpoint_fallback_has_maximum(self):
        fixture = self.root / "q4sm41-ab-ple/q4sm41-ab/results.tsv"
        fixture.unlink()
        data = history.snapshot(self.root, self.db, "q4sm41-ab-ple")
        self.assertEqual(max(r["current"]["best_tps"] for r in data["prefill"]), 1145.8)
        self.assertEqual(len(data["decode"]), 6)

    def test_mixed_directory_separates_gate_logs_from_ab(self):
        run = history_parse.parse(events.metadata(self.root / "q4sm47-ab"))
        self.assertEqual(run["kind"], "ab")
        self.assertEqual([p["kind"] for p in run["measurements"]], ["ab"] * 4 + ["gate"])
        gate = run["measurements"][-1]
        self.assertEqual(gate["protocol"]["max_seq"], 65536)
        self.assertEqual(gate["phase"], "diagnostic")
        self.assertIn(
            {"stage": "gate-a-int8", "status": "ok", "source": "legacy", "source_path": "q4sm47-ab/checkpoints.log"},
            run["gate_stages"],
        )
        data = history.snapshot(self.root, self.db, "q4sm47-ab")
        (row,) = (r for r in data["prefill"] if r["kind"] == "ab")
        (check,) = (r for r in data["decode"] if r["kind"] == "gate")
        self.assertEqual(check["current"]["best_tps"], 105.6)
        self.assertIsNone(check["prev"])
        self.assertTrue(check["diagnostic"])
        self.assertEqual(row["current"]["best_tps"], 1812.9)
        self.assertIsNone(row["protocol"]["commit"])
        self.assertFalse(row["comparable"])

    def test_protocol_isolation_current_last_and_base(self):
        seq = [
            ("1", 10, 4, "ok"),
            ("2", 12, 3, "ok"),
            ("warmup", 100, 100, "ok"),
            ("3", 90, 90, "failed"),
            ("4", "nan", "inf", "ok"),
        ]
        self.run_at("first", 1, seq)
        self.run_at("second", 2, [("1", 11, 5, "ok")])
        self.run_at("gate", 3, seq, kind="gate")
        self.run_at("changed-flags", 4, seq, flags={"seed": 2})
        self.run_at("changed-binary", 5, seq, binary_sha="c" * 64)
        self.run_at("changed-commit", 6, seq, commit="d" * 40)
        self.run_at("unknown", 7, seq, binary_sha=None)
        self.run_at("unknown-2", 8, seq, binary_sha=None)
        self.run_at("failed", 9, seq, state="failed")
        self.run_at("synthetic", 0, seq, prompt_source="synthetic")
        live = self.run_at("live", 10, [("1", 9, 6, "ok")], state="running")
        history.ingest(self.root, self.db)
        self.assertNotIn("live", [run["run_id"] for run in history.read_runs(self.db)])
        data = history.snapshot(self.root, self.db, "live")
        (row,) = data["prefill"]
        self.assertEqual([row[k]["best_tps"] for k in ("current", "prev", "base")], [9, 11, 12])
        self.assertEqual([point["run_id"] for point in row["series"]], ["first", "second", "live"])
        self.assertEqual(data["decode"][0]["current"]["best_tps"], 6)
        compare = history.snapshot(self.root, self.db, "live", "first")["prefill"][0]
        self.assertEqual(compare["prev"]["run_id"], "second")
        self.assertEqual(compare["comparison"]["run_id"], "first")
        self.assertIsNone(history.snapshot(self.root, self.db, "live", "gate")["prefill"][0]["comparison"])
        self.assertIsNone(history.snapshot(self.root, self.db, "unknown-2")["prefill"][0]["last"])
        (live / "meta.json").write_text(json.dumps(dict(start_ts="2026-12-15T00:00:10+00:00", status="done")))
        self.assertEqual(history.ingest(self.root, self.db)["updated"], 1)
        self.assertIn("live", [run["run_id"] for run in history.read_runs(self.db)])

    def test_partial_run_keeps_latest_available_decode_in_agent_view(self):
        self.run_at("first", 1, [("1", 10, 4, "ok")])
        self.run_at("second", 2, [("1", 12, "", "ok")])
        data = history.snapshot(self.root, self.db)
        (joint,) = (r for r in data["rows"] if r["kind"] == "bench")
        (decode,) = (r for r in data["decode"] if r["kind"] == "bench")
        self.assertEqual(joint["current"]["run_id"], "second")
        self.assertEqual(decode["current"]["run_id"], "first")
        self.assertIsNone(decode["prev"])

    def test_multiple_startups_and_structured_flags(self):
        startup = """GPU: card
 embed_tokens -> zero-copy UVA pinned RAM
Ready! max_seq=4096 (INT8 KV)
=== PROMPT_IDX 0 (2052 tokens) ===
[NOSPEC] 32 tokens | 10.1 tok/s | prefill=120.0 tok/s (ttft=1.1s)
GPU: card
Ready! max_seq=8192 (BF16 KV)
=== PROMPT_IDX 0 (7000 tokens) ===
[NOSPEC] 32 tokens | 5.1 tok/s | prefill=100.0 tok/s (ttft=1.4s)"""
        first, second = list(history_parse.engine_rows(startup))
        self.assertEqual((first["kv"], first["max_seq"], first["embed_uva"]), ("INT8", "4096", True))
        self.assertEqual((second["kv"], second["max_seq"], second["embed_uva"]), ("BF16", "8192", None))
        self.assertEqual(second["prompt_len"], 7000)
        for i, temp in enumerate((0.1, 0.9), 1):
            flags = {"temp": temp, "stop_ids": [1, 2], "other": {"key": "value"}}
            self.run_at(f"temp-{i}", i, [("1", 10 * i, 5, "ok")], temp=None, flags=flags)
        (trend,) = history.snapshot(self.root, self.db, "temp-2")["prefill"]
        self.assertIsNone(trend["last"])
        self.assertEqual(trend["protocol"]["flags"]["stop_ids"], [1, 2])

    def test_archive_survives_artifact_cleanup_and_live_checkpoint(self):
        path = self.root / "q4sm41-ab-ple"
        checkpoint = path / "checkpoints.log"
        self.assertEqual(history.ingest(self.root, self.db)["updated"], 2)
        (path / "q4sm41-ab/results.tsv").unlink()
        checkpoint.unlink()
        self.assertEqual(len(history.snapshot(self.root, self.db, path.name)["prefill"]), 6)
        fixture = HERE / "fixtures" / path.name / "q4sm41-ab/results.tsv"
        shutil.copy2(fixture, path / "q4sm41-ab/results.tsv")
        meta = path / "meta.json"
        value = json.loads(meta.read_text())
        value["status"] = "running"
        meta.write_text(json.dumps(value))
        live = history.snapshot(self.root, self.db, path.name)
        self.assertFalse(live["prefill"])
        run = next(r for r in live["runs"] if r["run_id"] == path.name)
        self.assertEqual({p["phase"] for p in run["measurements"]}, {"pending"})

    def test_cli_and_long_history_frame(self):
        command = cli_cmd()
        env = cli_env(dict(os.environ, HOME=str(self.home)))
        subprocess.run(
            [*cli_cmd("ingest", "--local", "--backfill")], env=env, check=True, capture_output=True, timeout=5
        )
        raw = subprocess.check_output(
            [*cli_cmd("--history", "--json", "--include-synthetic", "--local", "q4sm41-ab-ple")],
            env=env,
            timeout=5,
        )
        data = json.loads(raw)
        self.assertEqual(data["schema_version"], 2)
        for width, height in ((100, 24), (60, 12), (28, 4)):
            rows, scroll = display.frame({"history": data}, [], 3, 1000, height, width)
            self.assertLess(scroll, 1000)
            self.assertEqual(len(rows), height)
            for x, text, _ in (cell for row in rows for cell in row):
                self.assertLessEqual(x + len(text), width)
        rows = display.history_lines(data, 120, summary=False, show_legacy=True)
        text = ["".join(item for item, _ in row) for row in rows]
        self.assertTrue(any("DECODE" in row and "PREFILL" in row for row in text))
        self.assertTrue(any(row.count("PREV") == 2 for row in text))
        self.assertTrue(any("1145.8" in row and "238.5" in row for row in text))
        self.assertTrue(any("SYN" in row for row in text))
        header = next(row for row in text if row.startswith("PROMPT SIZE"))
        self.assertNotIn("QUANT", header)
        self.assertNotIn("MODEL", header)
        extra = [
            "".join(item for item, _ in row)
            for row in display.history_lines(data, 120, extra=True, summary=False, show_legacy=True)
        ]
        self.assertTrue(any("ACCEPT" in row and "TTFT" in row and "RSS" in row for row in extra))
        hidden = json.loads(
            subprocess.check_output(
                [*command, "--history", "--json", "--hide-synthetic", "q4sm41-ab-ple"], env=env, timeout=5
            )
        )
        self.assertFalse(hidden["synthetic_included"])
        self.assertFalse(any(row["synthetic"] for row in hidden["rows"]))

    def test_prev_base_and_percentages_from_two_archived_runs(self):
        for name, time, decode, prefill in (("saved-one", 1, 100, 200), ("saved-two", 2, 110.2, 193.8)):
            self.run_at(name, time, [("1", prefill, decode, "ok")])
        history.ingest(self.root, self.db)
        # Read through SQLite alone, without the original run directories.
        data = history.snapshot(self.home / "missing", self.db, "saved-two")
        (row,) = data["rows"]
        self.assertEqual(row["prev"]["run_id"], "saved-one")
        self.assertEqual(row["prev"], row["base"])
        self.assertEqual(row["current"]["run_id"], "saved-two")
        spans = [segment for line in display.history_lines(data, 140, summary=False) for segment in line]
        self.assertIn(("+10.2%", display.GOOD), spans)
        self.assertIn(("-3.1%", display.DOWN), spans)
        lines = ["".join(txt for txt, _ in line) for line in display.history_lines(data, 140, summary=False)]
        header = next(line for line in lines if line.startswith("PROMPT SIZE"))
        result = next(line for line in lines if "+10.2%" in line)
        self.assertEqual(header.count("Δ BASE"), 2)
        first_delta = header.index("Δ BASE") + len("Δ BASE")
        second_delta = header.index("Δ BASE", first_delta) + len("Δ BASE")
        self.assertEqual(result.index("+10.2%") + len("+10.2% nospec/int8"), first_delta)
        self.assertEqual(result.index("-3.1%") + len("-3.1% nospec/int8"), second_delta)
        first = history.snapshot(self.home / "missing", self.db, "saved-one")
        first_spans = [segment for line in display.history_lines(first, 140, summary=False) for segment in line]
        self.assertEqual(first_spans.count(("0.0%", display.DIM)), 2)

    def test_wide_table_and_best_speeds_exclude_bf16(self):
        for i, quant, ple, decode, prefill in (
            (1, "b", "bf16", 200, 200),
            (2, "q", "q8_0", 120, 110),
            (3, "i", "iq4_nl", 110, 150),
        ):
            path = self.run_at(f"variant-{i}", i, [("1", prefill, decode, "ok")], prompt_source="synthetic", ple=ple)
            meta = path / "runmon-protocol.json"
            data = json.loads(meta.read_text())
            data.update(model="qwen4-35b-a3b-engram", quant=quant)
            meta.write_text(json.dumps(data))
        data = history.snapshot(self.root, self.db, filters={"kind": "bench"})
        rows = display.history_lines(data, 152, summary=False)
        table = [[(txt, color) for txt, color in row if txt.strip()] for row in rows]
        bf16, q8, iq4 = [next(row for row in table if any(f"variant-{i}" in txt for txt, _ in row)) for i in (1, 2, 3)]
        self.assertIn(("200.0", display.WHITE), bf16)
        self.assertNotIn(("200.0", display.GOOD), bf16)
        self.assertIn(("150.0", display.GOOD), iq4)
        self.assertIn(("120.0", display.GOOD), q8)
        model = next(row for row in table if ("-engram", display.MODIFIER) in row)
        self.assertIn(("35", display.GOOD), model)
        self.assertIn(("3", display.GOOD), model)
        self.assertIn(("b", display.BLUE), model)
        self.assertTrue(any(text == "SYN" and color == display.DIM for text, color in q8))
        header = next(row for row in rows if any("PROMPT SIZE" == txt for txt, _ in row))
        self.assertEqual(display.segment_width(header), 152)

    def test_incomplete_maxima_respect_source_and_narrow_identity(self):
        path = self.run_at("isolated", 1, [("1", 10, 4, "ok")], binary_sha=None)
        meta = path / "runmon-protocol.json"
        value = json.loads(meta.read_text())
        model = "qwen4-35b-a3b-some-long-modification"
        value["model"] = model
        meta.write_text(json.dumps(value))
        another = path / "subdirectory"
        another.mkdir()
        (another / "results.tsv").write_text("prefill_tps\tdecode_tps\n20\t5\n")
        data = history.snapshot(self.root, self.db, "isolated")
        self.assertEqual(len(data["rows"]), 2)
        self.assertFalse(display.history_peaks(data["rows"]))
        self.assertTrue(all(row["base"] is None for row in data["rows"]))
        text = [
            "".join(txt for txt, _ in row)
            for row in display.history_lines(data, 28, summary=False, show_legacy=True)
        ]
        self.assertTrue(any("PROMPT SIZE 2052" in row for row in text))
        self.assertEqual(sum(row.startswith("  IQ4_XS") for row in text), 1)

    def test_sort_current_speed_and_context_with_missing_values(self):
        for i, (name, prefill, decode, prompt) in enumerate(
            (
                ("fast-decode", 30, 50, 2048),
                ("fast-prefill", 60, 10, 1024),
                ("long-prompt", 10, "", 4096),
            ),
            1,
        ):
            self.run_at(name, i, [("1", prefill, decode, "ok")], prompt_len=prompt)
        data = history.snapshot(self.root, self.db, filters={"kind": "bench"})
        expected = {
            "decode": ("fast-decode", "fast-prefill", "long-prompt"),
            "prefill": ("fast-prefill", "fast-decode", "long-prompt"),
            "prompt": ("long-prompt", "fast-decode", "fast-prefill"),
        }
        for sort, run_ids in expected.items():
            lines = display.history_lines(data, 140, sort=sort, summary=False, prompt_min=0)
            heading = "PROMPT SIZE" if sort == "prompt" else sort.upper()
            self.assertTrue(any(f"{heading} ▼" in txt for row in lines for txt, _ in row))
            self.assertEqual(
                [
                    run_id
                    for row in lines
                    for txt, color in row
                    if color == display.DIM
                    for run_id in run_ids
                    if txt.startswith("bench / nospec / " + run_id)
                ],
                list(run_ids),
            )
        default = display.history_lines(data, 140, summary=False, prompt_min=0)
        self.assertEqual(
            default, display.history_lines(data, 140, sort="decode", summary=False, prompt_min=0)
        )

    def test_relative_sort_is_numeric_and_independent_for_each_metric(self):
        for i, (name, decode, prefill, current_decode, current_prefill) in enumerate(
            (
                ("fast", 300, 200, 330, 193.8),
                ("improved", 100, 100, 125, 100),
                ("regressed", 500, 300, 400, 375),
            ),
            1,
        ):
            self.run_at(f"{name}-base", i, [("1", prefill, decode, "ok")], prompt_len=1024 * i)
            self.run_at(name, i + 10, [("1", current_prefill, current_decode, "ok")], prompt_len=1024 * i)
        self.run_at("live", 20, [("1", 500, 1000, "ok")], state="running", prompt_len=4096)
        data = history.snapshot(self.root, self.db, filters={"kind": "bench"})
        expected = {
            "decode": ("live", "regressed", "fast", "improved"),
            "delta_decode": ("improved", "fast", "regressed", "live"),
            "delta_prefill": ("regressed", "improved", "fast", "live"),
        }
        for sort, run_ids in expected.items():
            displayed = display.sort_history(data["rows"], sort)
            self.assertEqual([row["current"]["run_id"] for row in displayed], list(run_ids))
        for sort, expected_index in (("delta_decode", 0), ("delta_prefill", 1)):
            for width in (160, 45):
                lines = display.history_lines(data, width, sort=sort, summary=False)
                self.assertTrue(any("Δ BASE ▼" in txt for line in lines for txt, _ in line))
                if width == 160:
                    headings = next(line for line in lines if ("PROMPT SIZE", display.HEADER) in line)
                    delta_headers = [
                        txt for txt, color in headings if color == display.HEADER and txt.startswith("Δ BASE")
                    ]
                    self.assertEqual(delta_headers[expected_index], "Δ BASE ▼")
                    self.assertEqual(delta_headers[1 - expected_index], "Δ BASE")

    def test_history_groups_use_archived_size_and_sort_only_inside_each_quant(self):
        specs = [
            ("model-a", "Z-small", {"bpw": 2.4}, (20, 10)),
            ("model-a", "A-large", {"bpw": 4.7}, (120, 110)),
            ("model-a", "unknown", {}, (220, 210)),
            ("model-b", "Z-small", {"bpw": 3.2, "pack_bytes": 14_000_000_000}, (30, 40)),
            ("model-b", "A-large", {"pack_bytes": 23_000_000_000}, (130, 140)),
        ]
        for i, (model, quant, size, speeds) in enumerate(specs):
            for j, speed in enumerate(speeds, 1):
                path = self.run_at(f"hierarchy-{i}-{j}", i * 2 + j, [("1", 400, speed, "ok")], prompt_len=j * 2048)
                manifest = path / "runmon-protocol.json"
                doc = json.loads(manifest.read_text())
                manifest.write_text(json.dumps(dict(doc, model=model, quant=quant, **size)))
        history.ingest(self.root, self.db)
        data = history.snapshot(self.home / "missing", self.db, view="project", include_synthetic=False)
        for sort, model_a_ids in (
            ("decode", ("hierarchy-0-1", "hierarchy-0-2")),
            ("prompt", ("hierarchy-0-2", "hierarchy-0-1")),
        ):
            with self.subTest(sort=sort):
                groups = list(display.history_groups(data["rows"], sort))
                self.assertEqual(
                    [(m, q, known) for m, q, known, _ in groups],
                    [
                        ("model-a", "z-small", True),
                        ("model-a", "a-large", True),
                        ("model-a", "unknown", False),
                        ("model-b", "z-small", True),
                        ("model-b", "a-large", True),
                    ],
                )
                anchors = {}
                rendered = [
                    "".join(txt for txt, _ in row)
                    for row in display.history_lines(data, 152, sort=sort, anchors=anchors, summary=False)
                ]
                self.assertEqual([line for line in rendered if line.startswith("model-")], ["model-a", "model-b"])
                self.assertEqual(
                    [line.strip() for line in rendered if line.startswith(("  Z-", "  A-", "  UNKNOWN"))],
                    ["Z-SMALL", "A-LARGE", "UNKNOWN  (size unknown)", "Z-SMALL", "A-LARGE"],
                )
                self.assertEqual(tuple(row["current"]["run_id"] for row in groups[0][3]), model_a_ids)
                for row in data["rows"]:
                    self.assertIn(row["current"]["run_id"], rendered[anchors[row["group_key"]]])

    def test_delta_sort_distinguishes_values_displayed_as_zero(self):
        for i, (name, value) in enumerate((("lower", 100.02), ("higher", 100.04)), 1):
            self.run_at(f"{name}-base", i, [("1", 100, 100, "ok")], prompt_len=1024 * i)
            self.run_at(name, i + 10, [("1", 100, value, "ok")], prompt_len=1024 * i)
        data = history.snapshot(self.root, self.db, filters={"kind": "bench"})
        rows = display.sort_history(data["rows"], "delta_decode")
        self.assertEqual([row["current"]["run_id"] for row in rows], ["higher", "lower"])
        for row in rows:
            self.assertEqual(
                display.speed_cells(row, "decode_tps", {})[1], [("0.0%", display.DIM), (" nospec/int8", display.DIM)]
            )

    def test_run_label_stays_on_one_line_and_details_restore_it(self):
        data = history.snapshot(self.root, self.db, "q4sm47-ab", filters={"kind": "gate"})
        (row,) = data["rows"]
        frame, _ = display.frame({"history": data}, [], 3, 0, 20, 50)
        self.assertIn("? Help", "".join(text for _, text, _ in frame[-1]))
        label = display.history_label(row)
        for width in (50, 120):
            table = display.history_lines(data, width, summary=False, show_legacy=True)
            labels = [
                txt
                for line in table
                for txt, color in line
                if color == display.DIM and "gate /" in txt and txt.startswith(("gate /", "SYN  gate /"))
            ]
            self.assertEqual(len(labels), 1)
            shown = labels[0][5:] if labels[0].startswith("SYN  ") else labels[0]
            self.assertTrue(shown.endswith("…"))
            self.assertTrue(label.startswith(shown[:-1]))
            detailed = display.history_lines(
                data, width, details=True, summary=False, show_legacy=True
            )
            full_text = "\n".join(txt for line in detailed for txt, _ in line)
        self.assertIn("gate-a-int8-both-nospec.log", full_text.replace("\n", ""))

    def test_current_without_baseline_uses_unavailable_delta(self):
        self.run_at("live", 1, [("1", 10, 5, "ok")], state="running")
        data = history.snapshot(self.root, self.db, "live")
        spans = [cell for row in display.history_lines(data, 100, summary=False) for cell in row]
        self.assertEqual(spans.count(("n/a", display.DIM)), 2)

    def test_upgrades_archived_json_without_touching_or_requiring_originals(self):
        original = self.root / "q4sm41-ab-ple/q4sm41-ab/results.tsv"
        before = original.read_bytes(), original.stat().st_mtime_ns
        v1 = history_parse.parse(events.metadata(original.parent.parent))
        for record in [v1, *v1["measurements"]]:
            p = record["protocol"]
            p["flags"]["temp"] = p.pop("temp")
        v1.pop("source")
        v1.pop("source_path")
        for record in v1["measurements"] + v1["verifications"]:
            record["source"] = record.pop("source_path").split("/", 1)[1]
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("CREATE TABLE runs(run_id TEXT PRIMARY KEY, meta_mtime_ns INTEGER, payload TEXT)")
            db.execute("INSERT INTO runs VALUES (?, ?, ?)", (v1["run_id"], 42, json.dumps(v1)))
            db.execute("PRAGMA user_version=1")
        missing = self.home / "missing"
        self.assertEqual(history.available_runs(missing, self.db)[0]["source"], "legacy")
        self.assertEqual(history.ingest(missing, self.db)["migrated"], 1)
        self.assertEqual(history.ingest(missing, self.db)["migrated"], 0)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 2)
            payload = json.loads(db.execute("SELECT payload FROM runs").fetchone()[0])
        point = payload["measurements"][5]
        self.assertEqual(point["metrics"]["host_rss_kb"], 42195636)
        self.assertEqual(point["protocol"]["temp"], 0)
        self.assertEqual(point["source_path"], "q4sm41-ab-ple/q4sm41-ab/results.tsv")
        self.assertEqual(before, (original.read_bytes(), original.stat().st_mtime_ns))

    def test_legacy_only_compares_exact_greedy_protocols(self):
        compatible = self.run_at("older-compatible", 1, [("1", 10, 4, "ok")])
        (compatible / "runmon-protocol.json").unlink()
        template = self.run_at("current", 10, [("1", 20, 7, "ok")])
        manifest = json.loads((template / "runmon-protocol.json").read_text())
        defaults = manifest.pop("protocol")
        defaults.update(manifest)
        for i, (name, override) in enumerate(
            (
                ("older-compatible", {}),
                ("different-prompt", {"prompt_len": 2048}),
                ("sampled", {"temp": 0.1}),
                ("missing-temp", {"temp": ""}),
                ("different-mode", {"mode": "hybrid"}),
                ("different-kv", {"kv": "bf16"}),
            ),
            1,
        ):
            if name != "older-compatible":
                path = self.run_at(name, i, [("1", 90, 90, "ok")])
                (path / "runmon-protocol.json").unlink()
            else:
                path = compatible
            row = {**defaults, **override, "prefill_tps": 10, "decode_tps": 4, "flags": json.dumps(defaults["flags"])}
            with (path / "results.tsv").open("w") as stream:
                writer = csv.DictWriter(stream, row.keys(), delimiter="\t")
                writer.writeheader()
                writer.writerow(row)
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, "current")
        (series,) = data["rows"]
        self.assertEqual(series["base"]["run_id"], "older-compatible")
        self.assertEqual(series["prev"]["run_id"], "older-compatible")
        self.assertEqual(series["prev"]["source"], "legacy")
        self.assertEqual(series["current"]["source"], "recorded")
        for name in ("sampled", "missing-temp"):
            snap = history.snapshot(self.root, self.db, name)
            (row,) = snap["rows"]
            self.assertIsNone(row["base"])
            self.assertIsNone(snap["decode"][0]["base"])
            self.assertEqual(row["source"], "legacy")
            self.assertFalse(display.history_peaks([row]))

    def test_manual_cli_keeps_reference_visible_outside_trends(self):
        ref = self.run_at("first", 1, [("1", 10, 5, "ok")])
        self.run_at("current", 4, [("1", 11, 6, "ok")])
        entry = json.loads((ref / "runmon-protocol.json").read_text())
        entry.update(
            run_id="manual-readme",
            source_path="README.md:27",
            started_at="2026-12-15T00:00:02Z",
            measurements=[dict(prefill_tps=1000, decode_tps=100)],
        )
        document = self.home / "reference.json"
        document.write_text(json.dumps(entry))
        env = cli_env(dict(os.environ, HOME=str(self.home)))
        ingest = [*cli_cmd("ingest", "--local", "--manual", document)]
        self.assertEqual(json.loads(subprocess.check_output(ingest, env=env))["updated"], 1)
        self.assertEqual(json.loads(subprocess.check_output(ingest, env=env))["updated"], 0)
        history.ingest(self.root, self.db)
        (row,) = history.snapshot(self.root, self.db, "current")["rows"]
        self.assertEqual(row["prev"]["run_id"], "first")
        manual = history.snapshot(self.root, self.db, filters={"source": "manual"})
        (row,) = manual["rows"]
        self.assertIsNone(row["base"])
        self.assertEqual(row["source_path"], "README.md:27")
        self.assertFalse(display.history_peaks([row]))
        rows = display.history_lines(manual, 115, summary=False)
        self.assertTrue(any(txt.startswith("*manual ") for line in rows for txt, _ in line))

    def test_metric_source_follows_best_file_and_current_run(self):
        older = self.run_at("older", 1, [("1", 20, 7, "ok")])
        (older / "z-decode").mkdir()
        (older / "z-decode/results.tsv").write_text("repeat\tprefill_tps\tdecode_tps\tstatus\n1\t10\t11\tok\n")
        self.run_at("prefill-only", 2, [("1", 22, "", "ok")])
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db)
        (decode,) = [row for row in data["decode"] if row["model"] == "qwen4-35b-a3b" and row["kind"] == "bench"]
        (prefill,) = [row for row in data["prefill"] if row["model"] == "qwen4-35b-a3b" and row["kind"] == "bench"]
        self.assertEqual(decode["current"]["run_id"], "older")
        self.assertEqual(decode["current"]["best_tps"], 11)
        self.assertEqual(decode["source_path"], "older/z-decode/results.tsv")
        self.assertEqual(decode["source_path"], decode["current"]["source_path"])
        self.assertEqual(prefill["source_path"], "prefill-only/results.tsv")
        self.assertEqual(prefill["prev"]["source_path"], "older/results.tsv")

    def test_manual_ids_cannot_shadow_run_directories(self):
        raw = self.run_at("manual-collision", 1, [("1", 10, 5, "ok")])
        entry = json.loads((raw / "runmon-protocol.json").read_text())
        entry.update(run_id=raw.name, source_path="README.md:27", measurements=[dict(decode_tps=100)])
        document = self.home / "reference.json"
        document.write_text(json.dumps(entry))
        with self.assertRaisesRegex(ValueError, "already belongs to a run directory"):
            history.ingest_manual(self.root, self.db, document)

        # A run created after a manual import takes precedence in both views.
        parked = self.home / raw.name
        raw.rename(parked)
        self.assertEqual(history.ingest_manual(self.root, self.db, document)["updated"], 1)
        parked.rename(raw)
        current = next(run for run in history.available_runs(self.root, self.db) if run["run_id"] == raw.name)
        self.assertEqual(current["source"], "recorded")
        history.ingest(self.root, self.db)
        archived = next(run for run in history.read_runs(self.db) if run["run_id"] == raw.name)
        self.assertEqual(archived["measurements"][0]["metrics"]["decode_tps"], 5)

    def test_project_winner_and_chronological_references(self):
        self.run_at("base-real", 1, [("1", 100, 40, "ok")], kv="bf16")
        self.run_at("previous-real", 2, [("1", 160, 60, "ok")], mode="hybrid")
        self.run_at("winner", 3, [("1", 180, 90, "ok"), ("warmup", 8000, 8000, "ok")], mode="dflash2")
        self.run_at("latest-real", 4, [("1", 190, 70, "ok")], mode="hybrid")
        self.run_at("synthetic-fast", 5, [("1", 200, 999, "ok")], prompt_source="synthetic")
        self.run_at("gate-fast", 6, [("1", 199, 1000, "ok")], kind="gate")
        self.run_at("unknown-temp", 7, [("1", 209, 1001, "ok")], temp=None)
        self.run_at("running-fast", 8, [("1", 300, 9000, "ok")], state="running")
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        row = next(r for r in data["rows"] if r.get("project"))
        self.assertEqual(row["current"]["run_id"], "winner")
        self.assertEqual(row["protocol"]["mode"], "dflash2")
        self.assertEqual(row["base"]["run_id"], "base-real")
        self.assertEqual(row["prev"]["run_id"], "previous-real")
        self.assertEqual(
            next(
                r
                for r in history.snapshot(self.root, self.db, "winner", "base-real", view="project")["rows"]
                if r.get("project")
            )["comparison"]["run_id"],
            "base-real",
        )
        self.assertIsNone(
            next(
                r
                for r in history.snapshot(self.root, self.db, "winner", "latest-real", view="project")["rows"]
                if r.get("project")
            )["comparison"]
        )
        project_decode = next(r for r in data["decode"] if r.get("project"))
        project_prefill = next(r for r in data["prefill"] if r.get("project"))
        self.assertEqual(project_decode["current"]["best_tps"], 90)
        self.assertEqual(project_prefill["current"]["best_tps"], 180)
        self.assertAlmostEqual(display.speed_delta(row, "decode_tps"), 125.0)
        key = row["group_key"]
        for width in (72, 143):
            lines = display.history_lines(data, width, selected=key, expanded={key}, summary=False)
            rendered = "\n".join("".join(cell[0] for cell in line) for line in lines)
            self.assertIn("▾ dflash2 / winner", rendered)
            self.assertIn("hybrid/int8  latest-real", rendered)
        self.assertNotIn("gate-fast", [r["run_id"] for r in data["runs"]])
        self.assertIn("synthetic-fast", [r["run_id"] for r in data["runs"]])
        self.assertTrue(any(r["synthetic"] for r in data["rows"]))
        gate = history.snapshot(self.root, self.db, filters={"kind": "gate"}, view="project")
        self.assertTrue(all(r["kind"] == "gate" for r in gate["rows"]))
        all_rows = history.snapshot(self.root, self.db, view="project", include_synthetic=True)["rows"]
        self.assertTrue(any(r["synthetic"] for r in all_rows))
        self.assertEqual(next(r for r in all_rows if r.get("project"))["current"]["run_id"], "winner")
        strict = history.snapshot(self.root, self.db, "winner", view="protocol")["rows"][0]
        self.assertEqual(strict["base"]["run_id"], "winner")

    def test_import_s1_receipt_and_paired_engine_log(self):
        stand = self.root.parent
        s1 = stand / legacy_bench.S1
        s1.parent.mkdir(parents=True)
        s1.write_text(
            json.dumps(
                {
                    "utc": "2026-12-10T00:00:00Z",
                    "source_sha": "b" * 40,
                    "engine_sha256": "a" * 64,
                    "parameters": {"mode": "nospec", "kv": "bf16", "max_seq": 4096, "temperature": 0},
                    "runs": [
                        {
                            "name": name,
                            "prompt_tokens": length,
                            "process": 0,
                            "repeat": 0,
                            "generated_tokens": 32,
                            "decode_tok_s": 104.2,
                            "prefill_tok_s": 112.6,
                            "observed_ttft_s": 0.089,
                        }
                        for name, length in (("hello", 10), ("boundary_2050", 2050))
                    ],
                }
            )
        )
        raw = stand / legacy_bench.PAIRED
        raw.mkdir(parents=True)
        (raw.parent / "bench1-driver.log").write_text("cur-nospec-1 rc=0 wall_s=1\ncur-nospec-2 rc=1 wall_s=2\n")
        log = "Ready! max_seq=4096 (BF16 KV\n=== PROMPT_IDX 0 (10 tokens) ===\n"
        log += "[NOSPEC] 33 tokens | 103.4 tok/s | prefill=507.8 tok/s (ttft=0.020s)\n"
        (raw / "cur-nospec-1.log").write_text(log)
        (raw / "cur-nospec-2.log").write_text(log.replace("103.4", "900"))
        self.assertEqual(history.ingest(self.root, self.db, force=True)["historical"], 2)
        self.assertEqual(history.ingest(self.root, self.db, force=True)["updated"], 0)
        (row,) = history.snapshot(self.root, self.db, view="project", include_synthetic=False)["rows"]
        self.assertEqual(row["current"]["run_id"], "archive-s1-4553ca0")
        self.assertEqual(row["source_path"], "../" + legacy_bench.S1)
        self.assertEqual(row["current"]["metrics"]["decode_tps"]["best"], 104.2)
        self.assertEqual(len(row["series"]), 2)
        self.assertEqual(row["series"][-1]["metrics"]["decode_tps"]["best"], 103.4)

    def test_broken_legacy_receipt_is_logged_and_skipped(self):
        receipts = self.root.parent / "runmon-receipts"
        receipts.mkdir(parents=True)
        receipt = receipts / "q4sm38-llamacpp-baseline.json"
        receipt.write_text("{broken json")
        with self.assertLogs("infertop", level="WARNING") as logs:
            self.assertEqual(list(legacy_bench.records(self.root)), [])
        self.assertTrue(any(receipt.name in msg for msg in logs.output), logs.output)
        with self.assertLogs("infertop", level="WARNING") as ingest_logs:
            result = history.ingest(self.root, self.db, force=True)
        self.assertEqual((result["finished"], result["historical"]), (2, 0))
        self.assertTrue(any(receipt.name in msg for msg in ingest_logs.output), ingest_logs.output)

    def test_step_gate_infers_pack_and_prompt_length_from_old_log(self):
        run = self.run_at("q4sm41-step1-test", 4, [], kind="gate")
        folder = run / "q4sm41-step1"
        folder.mkdir()
        (folder / "preflight.log").write_text("-rw-r--r-- 1 local local 15G Dec 11 03:47 /a/qwen4_iq.q4iq\n")
        log = "graphed: 0 greedy token mismatches\n"
        log += "[DFLASH2] 33 tokens | 200.0 tok/s | avg_accept=3.0 | prefill=500.0 tok/s (ttft=0.02s)\n" * 6
        (folder / "gateA-s4linear-iq4.log").write_text(log)
        (folder / "gateA-s3-iq4.log").write_text(
            "prompt_tokens,serial_tok_s,batched_tok_s,speedup\n8,127.7,552.1,4.323\n"
        )
        history.ingest(self.root, self.db, force=True)
        self.assertFalse(history.snapshot(self.root, self.db, view="project", include_synthetic=False)["rows"])
        real_gate = history.snapshot(
            self.root, self.db, run.name, filters={"kind": "gate"}, view="project", include_synthetic=False
        )
        self.assertEqual({row["protocol"]["prompt_len"] for row in real_gate["rows"]}, {10, 16, 17})
        rows = history.snapshot(
            self.root, self.db, run.name, filters={"kind": "gate"}, view="project", include_synthetic=True
        )["rows"]
        self.assertEqual({row["quant"] for row in rows}, {q4sm_profile.IQ3_PACK})
        self.assertEqual({row["model"] for row in rows}, {q4sm_profile.MAIN_MODEL.lower()})
        self.assertEqual({row["protocol"]["prompt_len"] for row in rows}, {8, 10, 16, 17, 2049, 2052, 2116})

    def test_receipt_keeps_qwen_only_and_paired_build_ids_are_distinct(self):
        stand = self.root.parent
        receipt = stand / "runmon-receipts/q4sm38-llamacpp-baseline.json"
        receipt.parent.mkdir()
        cell = dict(
            engine="llama.cpp",
            status="ok",
            engine_build="commit 4066b9d",
            gpu_count=1,
            quant="UD-IQ4_XS",
            prompt=2048,
            gen=32,
            runs=[{"decode_tps": 55}],
        )
        receipt.write_text(
            json.dumps(
                {
                    "created": "2026-12-10T00:00:00Z",
                    "protocol": {"context": 65536},
                    "cells": [dict(cell, model=name) for name in ("Qwen4-35B-A3B-UD-IQ4_XS", "GLM-Flash")],
                }
            )
        )
        rows = list(legacy_bench.llama_cpp(stand))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["measurements"][0]["protocol"]["prompt_source"], "synthetic")
        path = stand / "runs/q4sm45/paired-bench.log"
        path.parent.mkdir(parents=True)
        block = "--- cap=2052 mode=nospec ---\n" + (
            "[NOSPEC] 32 tokens | 105.5 tok/s | prefill=1683.8 tok/s (ttft=1.219s)\n" * 4
        )
        path.write_text(
            "".join(
                f"### ENGINE=/models/{engine} MERGE=0 GU=16 DN=16\n{block}"
                for engine in ("engine_base45", "engine_exact")
            )
        )
        merged = list(legacy_bench.merged(stand))
        self.assertEqual(len({record["run_id"] for record in merged}), 2)
        self.assertTrue(all(len(record["measurements"]) == 4 for record in merged))

    def test_project_view_live_running_and_parse_cache(self):
        self.addCleanup(history.clear_caches)
        self.run_at("base", 1, [("1", 100, 40, "ok")])
        self.run_at("running", 2, [("1", 120, 50, "ok")], state="running")
        self.run_at("only-live", 3, [("1", 200, 60, "ok")], state="running", prompt_len=4096)
        history.clear_caches()
        with patch.object(history.history_parse, "parse", wraps=history.history_parse.parse) as parse:
            first = history.snapshot(self.root, self.db, view="project")
            calls = parse.call_count
            history.snapshot(self.root, self.db, view="project")
            self.assertEqual(parse.call_count, calls)
            target = self.root / "running" / "results.tsv"
            target.write_text(target.read_text() + "2\t130\t55\tok\n")
            history.snapshot(self.root, self.db, view="project")
            self.assertEqual(parse.call_count, calls + 1)
        joint = next(row for row in first["rows"] if row["protocol"]["prompt_len"] == 2052)
        self.assertEqual(joint["current"]["run_id"], "base")
        self.assertEqual([r["run_id"] for r in joint["live"]], ["running"])
        live = next(row for row in first["rows"] if row["protocol"]["prompt_len"] == 4096)
        self.assertTrue(live["partial"])
        self.assertEqual(live["current"]["run_id"], "only-live")
        lines = [
            "".join(t for t, _ in row)
            for row in display.history_lines(first, 160, expanded={joint["group_key"]}, summary=False)
        ]
        text = "\n".join(lines)
        self.assertIn("running  running", text)
        self.assertIn("running · partial data", text)

    def test_eval_only_rows_stay_out_of_speed_history(self):
        folder = self.root / "eval-only"
        folder.mkdir()
        (folder / "meta.json").write_text(
            json.dumps(dict(status="done", exit_code=0, start_ts="2026-12-15T00:00:01+00:00"))
        )
        gateb = folder / "gateb"
        gateb.mkdir()
        base = dict(
            provenance={"git_commit": "a" * 40, "binary_sha256": "b" * 64},
            flags=["--model", "/x/qwen4_iq.q4iq", "--kv", "bf16", "--max-seq", "4096", "--temp", "0"],
            mode="nospec",
        )
        (gateb / "gsm8k-bf16__ud_iq4xs_gsm8k200.json").write_text(
            json.dumps({"CUSTOM": {**base, "correct": 194, "total": 200, "accuracy": 97.0}})
        )
        history.ingest_gate_b(self.root, self.db, "eval-only")
        data = history.snapshot(self.root, self.db, view="project")
        self.assertTrue(data["quality"]["rows"])
        self.assertNotIn("eval", [row["kind"] for row in data["rows"]])
        text = "\n".join("".join(t for t, _ in row) for row in display.history_lines(data, 140, summary=False))
        self.assertNotIn("eval /", text)

    def test_size_unknown_silent_without_any_known_size_and_legend(self):
        self.run_at("unsized", 1, [("1", 100, 10, "ok")])
        data = history.snapshot(self.root, self.db, view="project")
        text = "\n".join("".join(t for t, _ in row) for row in display.history_lines(data, 160, summary=False))
        self.assertNotIn("(size unknown)", text)
        self.assertIn("Legend: PROMPT SIZE = input prompt tokens", text)
        self.assertIn("mode/KV after Δ BASE belongs to BASE", text)

    def test_auto_gate_b_after_finish_and_live_matrix_cells(self):
        folder = self.root / "eval-auto"
        folder.mkdir()
        meta = dict(status="running", exit_code=None, start_ts="2026-12-15T00:00:05+00:00")
        (folder / "meta.json").write_text(json.dumps(meta))
        (folder / "runmon-protocol.json").write_text(
            json.dumps(dict(kind="eval", model="Qwen4-35B-A3B", protocol={"expected_s": 100}))
        )
        gateb = folder / "q4sm65-matrix" / "gateb"
        gateb.mkdir(parents=True)
        base = dict(
            provenance={"git_commit": "a" * 40, "binary_sha256": "b" * 64},
            flags=["--model", "/x/qwen4_iq.q4iq", "--kv", "bf16", "--max-seq", "4096", "--temp", "0"],
            mode="nospec",
        )
        (gateb / "gsm8k-bf16__cyber-q4km_gsm8k200.json").write_text(
            json.dumps({"CUSTOM": {**base, "correct": 194, "total": 200, "accuracy": 97.0}})
        )
        history.ingest(self.root, self.db)
        self.assertNotIn("eval-auto", [r["run_id"] for r in history.read_runs(self.db)])
        meta.update(status="done", exit_code=0)
        (folder / "meta.json").write_text(json.dumps(meta))
        result = history.ingest(self.root, self.db)
        self.assertEqual(result["gate_b_updated"], 1)
        ids = {r["run_id"] for r in history.read_runs(self.db)}
        self.assertIn("eval-auto", ids)
        self.assertIn("eval-auto-eval", ids)
        quality = history.snapshot(self.root, self.db, view="project")["quality"]
        row = next(r for r in quality["rows"] if r["quant"] == "cyber-q4km")
        self.assertEqual(row["datasets"]["gsm8k"]["value"], 97.0)
        again = history.ingest(self.root, self.db)
        self.assertEqual((again["updated"], again["gate_b_updated"]), (0, 0))

        matrix_root = self.home / "matrix_root"
        dest = matrix_root / "q4sm65-eval-matrix"
        shutil.copytree(MATRIX_FIXTURE, dest)
        history.clear_caches()
        live = history.snapshot(matrix_root, self.home / "matrix.db", view="project")
        self.assertTrue(len(live["rows"]) >= 3)
        self.assertTrue(
            all(
                row["current"]["run_id"] == "q4sm65-eval-matrix" and row["current"]["status"] == "running"
                for row in live["rows"]
            )
        )
        row = next(r for r in live["rows"] if r["protocol"]["prompt_len"] == 62)
        self.assertTrue(row["partial"])
        rendered = "\n".join(
            "".join(t for t, _ in line)
            for line in display.history_lines(live, 180, summary=False, prompt_min=0)
        )
        self.assertIn("running · partial data", rendered)
        self.assertIn("SYN", rendered)
        self.assertIn("88.0", rendered)

    def test_large_log_is_read_from_tail(self):
        folder = self.root / "biglog"
        folder.mkdir()
        (folder / "meta.json").write_text(
            json.dumps(dict(status="done", exit_code=0, start_ts="2026-12-15T00:00:06+00:00"))
        )
        spec = dict(
            kind="bench",
            model="Qwen4-35B-A3B",
            quant="IQ4_XS",
            protocol=dict(
                kv="int8",
                max_seq=4096,
                embed_uva=False,
                mode="nospec",
                prompt_source="real",
                prompt_len=2048,
                binary_sha="a" * 64,
                commit="b" * 40,
                max_new=32,
                ple="iq4_nl",
                execution="graphed",
                flags={"seed": 1},
                temp=0,
            ),
        )
        (folder / "runmon-protocol.json").write_text(json.dumps(spec))
        early = (
            "=== PROMPT_IDX 0 (2048 tokens) ===\n[NOSPEC] 32 tokens | 10.0 tok/s | prefill=100.0 tok/s (ttft=1.0s)\n"
        )
        late = "=== PROMPT_IDX 1 (2048 tokens) ===\n[NOSPEC] 32 tokens | 99.0 tok/s | prefill=900.0 tok/s (ttft=0.5s)\n"
        (folder / "run.log").write_text(early + ("x" * 1_100_000) + "\n" + late)
        history.ingest(self.root, self.db)
        saved = next(r for r in history.read_runs(self.db) if r["run_id"] == "biglog")
        bests = [p["metrics"]["decode_tps"] for p in saved["measurements"] if p["metrics"]["decode_tps"] is not None]
        self.assertEqual(bests, [10.0, 99.0])

    def test_wide_history_syn_column_default_and_hide_synthetic(self):
        self.run_at("real-run", 1, [("1", 100, 50, "ok")])
        self.run_at("syn-run", 2, [("1", 120, 60, "ok")], prompt_source="synthetic")
        data = history.snapshot(self.root, self.db, view="project")
        self.assertTrue(any(row["synthetic"] for row in data["rows"]))
        self.assertTrue(any(not row["synthetic"] for row in data["rows"]))
        lines = ["".join(t for t, _ in row) for row in display.history_lines(data, 223, summary=False)]
        header_idx = next(i for i, line in enumerate(lines) if line.startswith("PROMPT SIZE"))
        header = lines[header_idx]
        groups = lines[header_idx - 2]
        underline = lines[header_idx - 1]
        for column in ("SYN", "ACCEPT", "TTFT s"):
            self.assertIn(column, header)
        for column in ("DECODE ▼ tok/s", "PREFILL tok/s", "METRICS"):
            self.assertIn(column, groups)
        self.assertIn("─", underline)
        self.assertIn("│", header)
        self.assertIn("│", underline)
        syn_row = next(line for line in lines if "syn-run" in line)
        self.assertIn("SYN", syn_row)
        hidden = history.snapshot(self.root, self.db, view="project", include_synthetic=False)
        self.assertFalse(hidden["synthetic_included"])
        self.assertFalse(any(row["synthetic"] for row in hidden["rows"]))
        hidden_text = "\n".join("".join(t for t, _ in row) for row in display.history_lines(hidden, 223, summary=False))
        self.assertNotIn("syn-run", hidden_text)

    def test_wide_223_matrix_history_columns(self):
        root = self.home / "matrix_root"
        shutil.copytree(MATRIX_FIXTURE, root / "q4sm65-eval-matrix")
        data = history.snapshot(root, self.home / "matrix.db", view="project")
        lines = ["".join(t for t, _ in row) for row in display.history_lines(data, 223, summary=False)]
        header = next(line for line in lines if line.startswith("PROMPT SIZE"))
        self.assertIn("SYN", header)
        self.assertIn("ACCEPT", header)
        self.assertIn("TTFT s", header)
        self.assertTrue(any("running · partial data" in line for line in lines))

    def test_quant_filter_classification_and_base_only_toggle(self):
        for quant, expected in (
            ("base-q6", True),
            ("BASE-Q8_0", True),
            ("bf16", True),
            ("f16", True),
            ("iq4_nl", True),
            ("iq4_xs", True),
            ("ud-iq2_xs", True),
            ("UD-IQ4_XS", True),
            ("ud_q4_k_xl", True),
            ("q8_0", True),
            ("cyber-q4km", False),
            ("CYBER-Q4_K_M", False),
            ("gsq-iq3xxs", True),
            ("GSQ-RCO-IQ3_XXS", True),
            ("uncensored-q8_0", False),
            ("mystery-q9", False),
            ("", False),
        ):
            self.assertEqual(quantfilter.is_base_quant(quant), expected, quant)
        self.assertTrue(quantfilter.is_base_model("Qwen4-35B-A3B"))
        self.assertFalse(quantfilter.is_base_model("Qwen4-35B-A3B-Engram"))
        self.assertFalse(quantfilter.is_base_model("OtherModel"))
        self.assertTrue(quantfilter.BASE_FILTER_LEGEND.startswith("BASE QUANTS"))

        for name, second, speed, quant, model in (
            ("base-run", 1, 60, "IQ4_XS", "Qwen4-35B-A3B"),
            ("cyber-run", 2, 70, "CYBER-Q4KM", "Qwen4-35B-A3B"),
            ("gsq-run", 3, 80, "GSQ-RCO-IQ3_XXS", "Qwen4-35B-A3B"),
            ("uncensored-run", 4, 90, "UNCENSORED-Q8_0", "Qwen4-35B-A3B"),
            ("engram-run", 5, 100, "BASE-Q6", "Qwen4-35B-A3B-Engram"),
        ):
            path = self.run_at(name, second, [("1", speed + 60, speed, "ok")])
            manifest = json.loads((path / "runmon-protocol.json").read_text())
            manifest.update(quant=quant, model=model)
            (path / "runmon-protocol.json").write_text(json.dumps(manifest))

        data = history.snapshot(self.root, self.db, view="project")
        all_text = "\n".join("".join(t for t, _ in row) for row in display.history_lines(data, 223, summary=False))
        header_idx = next(i for i, line in enumerate(all_text.splitlines()) if line.startswith("PROMPT SIZE"))
        groups = all_text.splitlines()[header_idx - 2]
        underline = all_text.splitlines()[header_idx - 1]
        self.assertIn("DECODE ▼ tok/s", groups)
        self.assertIn("PREFILL tok/s", groups)
        self.assertIn("METRICS", groups)
        self.assertIn("│", groups)
        self.assertIn("─", underline)
        row = next(line for line in all_text.splitlines() if "base-run" in line)
        self.assertGreaterEqual(row.count("│"), 3)
        self.assertIn("CYBER-Q4KM", all_text)
        self.assertIn("GSQ-RCO-IQ3_XXS", all_text)

        base = history.snapshot(self.root, self.db, view="project")
        filtered_lines = display.history_lines(base, 223, base_only=True, summary=False)
        filtered = "\n".join("".join(t for t, _ in row) for row in filtered_lines)
        self.assertIn("Filter: BASE ONLY", filtered)
        self.assertIn("BASE QUANTS = generic quants", filtered)
        self.assertIn("base-run", filtered)
        self.assertIn("gsq-run", filtered)
        for hidden in ("CYBER-Q4KM", "UNCENSORED-Q8_0", "engram-run"):
            self.assertNotIn(hidden, filtered)
        # Group titles/underlines use distinct muted colors.
        colors = {}
        for row in filtered_lines:
            for txt, color in row:
                if "DECODE" in txt:
                    colors["decode"] = color
                if "PREFILL" in txt:
                    colors["prefill"] = color
                if "METRICS" in txt:
                    colors["metrics"] = color
        self.assertEqual(len(set(colors.values())), 3)
        self.assertEqual(set(colors.values()), {display.BLUE, display.MODIFIER, display.ACCENT})

        narrow = "\n".join("".join(t for t, _ in row) for row in display.history_lines(data, 50, summary=False))
        self.assertIn("DECODE ▼ tok/s", narrow)
        self.assertIn("PREFILL tok/s", narrow)
        self.assertIn("PROMPT SIZE", narrow)
        self.assertNotIn("…│", [line for line in narrow.splitlines() if len(line) > 50])

    def test_tui_b_toggles_base_filter_header_and_footer(self):
        for name, second, speed, quant in (
            ("base-run", 1, 60, "IQ4_XS"),
            ("cyber-run", 2, 70, "CYBER-Q4KM"),
        ):
            path = self.run_at(name, second, [("1", speed + 60, speed, "ok")])
            manifest = json.loads((path / "runmon-protocol.json").read_text())
            manifest["quant"] = quant
            (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        data = history.snapshot(self.root, self.db, view="project")
        snap = {"history": data, "state": "running", "run_id": "base-run"}

        class FakeWindow:
            def __init__(self):
                self.keys = [ord("b"), ord("q")]

            def leaveok(self, flag):
                pass

            def timeout(self, ms):
                pass

            def getmaxyx(self):
                return (85, 223)

            def getch(self):
                return self.keys.pop(0) if self.keys else ord("q")

        def render(rows, width):
            out = []
            for row in rows:
                chars = [" "] * width
                for x, text, _color in row:
                    for i, ch in enumerate(text):
                        if 0 <= x + i < width:
                            chars[x + i] = ch
                out.append("".join(chars).rstrip())
            return "\n".join(out)

        paints = []
        with (
            patch("infertop.render.display.curses.curs_set"),
            patch("infertop.render.display.palette"),
            patch("infertop.render.display.paint", side_effect=lambda w, c, rows, p: paints.append(rows)),
        ):
            display.tui(FakeWindow(), lambda stop: iter([(snap, [])]), history_only=True)
        self.assertGreaterEqual(len(paints), 2)
        first = render(paints[0], 223)
        second = render(paints[-1], 223)
        self.assertIn("Filter: all quants", first)
        self.assertIn("? Help", first)
        self.assertIn("b Base", first)
        self.assertIn("Filter: BASE ONLY", second)
        self.assertNotIn("CYBER-Q4KM", second)
        self.assertIn("IQ4_XS", second)

    def test_detailed_narrow_lines_respect_width_with_syn_prefix(self):
        matrix = history.snapshot(HERE / "matrix_fixtures", self.home / "matrix.db", view="project")
        for width in (50, 80):
            lines = display.history_lines(matrix, width, summary=False, prompt_min=0, show_legacy=True)
            rendered = ["".join(t for t, _ in row) for row in lines]
            self.assertTrue(any(line.startswith("SYN  ") for line in rendered))
            self.assertTrue(all(display.segment_width(row) <= width for row in lines), width)

    def test_cli_plain_history_details_and_width(self):
        self.run_at("plain-run", 1, [("1", 120, 60, "ok")])
        history.ingest(self.root, self.db)
        env = cli_env(dict(os.environ, HOME=str(self.home)))
        out = subprocess.check_output(
            [*cli_cmd("--history", "--plain", "--details", "--width", "200", "--local")],
            env=env,
            text=True,
            timeout=5,
        )
        self.assertIn("Legend: PROMPT SIZE", out)
        self.assertIn("plain-run/results.tsv", out)
        self.assertTrue(all(len(line) <= 200 for line in out.splitlines()))
        summary_out = subprocess.check_output(
            [*cli_cmd("--history", "--plain", "--summary", "--width", "200", "--local")],
            env=env,
            text=True,
            timeout=5,
        )
        self.assertIn("infertop · History · Summary", summary_out)
        self.assertIn("PLE: IQ4_NL", summary_out)
        self.assertNotIn("? — help", summary_out)
        self.assertNotIn("GLOSSARY:", summary_out)
        self.assertNotIn("RECIPE/AUTHOR", summary_out)
        self.assertTrue(all(len(line) <= 200 for line in summary_out.splitlines()))
        no_glossary = subprocess.check_output(
            [*cli_cmd("--history", "--plain", "--no-glossary", "--width", "200", "--local")],
            env=env,
            text=True,
            timeout=5,
        )
        self.assertNotIn("GLOSSARY:", no_glossary)
        self.assertNotIn("? — help", no_glossary)
        help_legend = subprocess.check_output(
            [*cli_cmd("--history", "--plain", "--help-legend", "--width", "200", "--local")],
            env=env,
            text=True,
            timeout=5,
        )
        self.assertIn("QUANT NOTATION", help_legend)
        self.assertIn("KEY BINDINGS", help_legend)
        self.assertIn("Qn = average bits per weight", help_legend)
        self.assertNotIn("PROMPT SIZE", help_legend)
        bf16_out = subprocess.check_output(
            [*cli_cmd("--history", "--plain", "--summary-ple", "bf16", "--width", "200", "--local")],
            env=env,
            text=True,
            timeout=5,
        )
        self.assertIn("PLE: BF16", bf16_out)
        self.assertNotIn("60.0", bf16_out)
        alias_out = subprocess.check_output(
            [*cli_cmd("--history", "--plain", "--ple", "all", "--width", "200", "--local")],
            env=env,
            text=True,
            timeout=5,
        )
        self.assertIn("PLE: ALL", alias_out)
        detailed_out = subprocess.check_output(
            [*cli_cmd("--history", "--plain", "--detailed", "--width", "200", "--local")],
            env=env,
            text=True,
            timeout=5,
        )
        self.assertIn("infertop · History · Detailed", detailed_out)
        self.assertIn("prompt≥2000", detailed_out)
        base = subprocess.check_output(
            [*cli_cmd("--history", "--plain", "--detailed", "--base-only", "--width", "200", "--local")],
            env=env,
            text=True,
            timeout=5,
        )
        self.assertIn("Filter: BASE ONLY", base)
        self.assertIn("plain-run", base)


    def test_tui_view_filter_keys_and_enter_expands_repeats(self):
        self.run_at("first", 1, [("1", 100, 100, "ok")])
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        target = next(row for row in data["rows"] if row.get("project"))
        duplicate = json.loads(json.dumps(target))
        duplicate["current"]["run_id"] = "second"
        data["rows"] = [target, duplicate]
        snap = {"history": data, "state": "running", "run_id": "first"}

        class FakeWindow:
            def __init__(self, keys, size=(85, 223)):
                self.keys = keys
                self.size = size

            def leaveok(self, flag):
                pass

            def timeout(self, ms):
                pass

            def getmaxyx(self):
                return self.size

            def getch(self):
                return self.keys.pop(0) if self.keys else ord("q")

        def render(rows, width):
            out = []
            for row in rows:
                chars = [" "] * width
                for x, text, _color in row:
                    for i, ch in enumerate(text):
                        if 0 <= x + i < width:
                            chars[x + i] = ch
                out.append("".join(chars).rstrip())
            return "\n".join(out)

        def run_tui(keys, width=223):
            paints = []
            with (
                patch("infertop.render.display.curses.curs_set"),
                patch("infertop.render.display.palette"),
                patch("infertop.render.display.paint", side_effect=lambda w, c, rows, p: paints.append(rows)),
            ):
                display.tui(FakeWindow(keys, (85, width)), lambda stop: iter([(snap, [])]), history_only=True)
            return [render(paint, width) for paint in paints]

        ple_frames = run_tui([ord("e"), ord("q")])
        self.assertIn("PLE: BF16", ple_frames[-1])
        self.assertIn("e PLE", ple_frames[-1])
        base_frames = run_tui([ord("q")])
        self.assertNotIn("GLOSSARY:", base_frames[0])
        self.assertIn("? Help", base_frames[0])
        self.assertNotIn("? — help", base_frames[0])
        help_frames = run_tui([ord("?"), ord("q"), ord("q")], width=223)
        self.assertIn("INFERTOP   HELP", help_frames[1])
        self.assertIn("QUANT NOTATION", help_frames[1])
        self.assertIn("COLUMNS AND SYMBOLS", help_frames[1])
        self.assertIn("KEY BINDINGS", help_frames[1])
        self.assertIn("Qn = average bits", help_frames[1])
        self.assertNotIn("INFERTOP   HELP", help_frames[-1])
        h_frames = run_tui([ord("h"), 27, ord("q")], width=223)
        self.assertIn("INFERTOP   HELP", h_frames[1])
        self.assertNotIn("INFERTOP   HELP", h_frames[-1])

        frames = run_tui([ord("v"), ord("p"), ord("c"), ord("l"), ord("q")])
        self.assertIn("infertop · History · Summary", frames[0])
        self.assertIn("infertop · History · Detailed", frames[-1])
        self.assertIn("prompt≥4096", frames[-1])
        self.assertIn("changes: only", frames[-1])
        self.assertIn("legacy/incompatible: shown", frames[-1])
        self.assertIn("v View", frames[-1])
        self.assertIn("p Prompt", frames[-1])
        self.assertIn("c Changes", frames[-1])
        self.assertIn("l Legacy", frames[-1])

        frames = run_tui([ord("v"), 10, ord("q")], width=200)
        self.assertIn("×2", frames[1])
        self.assertNotIn("×2", frames[-1])
        self.assertIn("nospec / first", frames[-1])
        self.assertIn("nospec / second", frames[-1])

    def test_detailed_filters_prompt_changes_legacy_and_collapse(self):
        self.run_at("short", 1, [("1", 20, 20, "ok")], prompt_len=1024)
        self.run_at("mid-a", 2, [("1", 100, 100, "ok")], prompt_len=2052)
        self.run_at("mid-b", 3, [("1", 200, 150, "ok")], prompt_len=2052)
        self.run_at("long", 4, [("1", 40, 40, "ok")], prompt_len=4096)
        self.run_at(
            "incompat",
            5,
            [("1", 30, 30, "ok")],
            prompt_len=2053,
            prompt_source="synthetic",
            binary_sha=None,
        )
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")

        def render(**kwargs):
            return "\n".join(
                "".join(t for t, _ in row)
                for row in display.history_lines(data, 200, summary=False, **kwargs)
            )

        default = render()
        self.assertIn("infertop · History · Detailed", default)
        self.assertIn("FILTERS: prompt≥2000 · changes: all · legacy/incompatible: hidden · repeats: collapsed", default)
        self.assertIn("nospec / mid-b", default)
        self.assertIn("nospec / long", default)
        self.assertNotIn("nospec / short", default)
        self.assertNotIn("bench / nospec / incompat", default)
        self.assertNotIn("q4sm47-ab", default)
        everything = render(prompt_min=0)
        self.assertIn("FILTERS: prompt≥0", everything)
        self.assertIn("nospec / short", everything)
        only_long = render(prompt_min=4096)
        self.assertIn("nospec / long", only_long)
        self.assertNotIn("nospec / mid-b", only_long)
        self.assertNotIn("nospec / short", only_long)
        changed = render(prompt_min=0, changed_only=True)
        self.assertIn("changes: only", changed)
        self.assertIn("nospec / mid-b", changed)
        self.assertNotIn("nospec / long", changed)
        self.assertNotIn("nospec / short", changed)
        legacy = render(prompt_min=0, show_legacy=True)
        self.assertIn("legacy/incompatible: shown", legacy)
        self.assertIn("bench / nospec / incompat", legacy)
        self.assertIn("q4sm47-ab", legacy)

        # Two identical protocol rows collapse into ×N; Enter (expanded key) restores both.
        target = next(row for row in data["rows"] if row.get("project") and "mid-b" in str(row["current"]["run_id"]))
        duplicate = json.loads(json.dumps(target))
        duplicate["current"]["run_id"] = "mid-copy"
        data["rows"].append(duplicate)
        keys = display.detailed_row_keys(data)
        repeat_key = next(key for key in keys if key.startswith("repeat:"))
        anchors = {}
        collapsed_rows = display.history_lines(
            data, 200, summary=False, selected=repeat_key, anchors=anchors
        )
        collapsed = "\n".join("".join(t for t, _ in row) for row in collapsed_rows)
        self.assertIn("×2", collapsed)
        self.assertIn(repeat_key, anchors)
        expanded = "\n".join(
            "".join(t for t, _ in row)
            for row in display.history_lines(
                data,
                200,
                summary=False,
                selected=repeat_key,
                expanded={repeat_key},
                anchors=anchors,
            )
        )
        self.assertNotIn("×2", expanded)
        self.assertIn("mid-b", expanded)
        self.assertIn("mid-copy", expanded)

    def test_summary_russian_help_hint(self):
        self.run_at("ru-run", 1, [("1", 120, 60, "ok")])
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        runtime.configure(
            Settings(profile="q4sm", root=self.root, db=self.db, work_dir=self.home / "work", lang="ru")
        )
        try:
            text = "\n".join(
                "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")
            )
        finally:
            runtime.configure(
                Settings(profile="q4sm", root=self.root, db=self.db, work_dir=self.home / "work", lang="en")
            )
        self.assertEqual(i18n.get_lang(), "en")
        self.assertIn(RU_CATALOG["Summary"], text)
        self.assertIn("PLE: IQ4_NL", text)
        self.assertNotIn("GLOSSARY:", text)

    def test_summary_model_inline_description_color_and_truncation(self):
        path = self.run_at("cyber-run", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "CYBER-Q4_K_M"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")

        rows = display.history_lines(data, 223, summary_ple="iq4_nl")
        model_row = next(
            row
            for row in rows
            if "".join(t for t, _ in row).startswith("Qwen4-35B-A3B-Cyber · sergiogmn fine-tune")
        )
        flat_model = "".join(t for t, _ in model_row)
        self.assertIn("arch qwen4_moe/qwen4exp", flat_model)
        name_segment = next(seg for seg in model_row if seg[0] == "Qwen4-35B-A3B-Cyber")
        desc_segment = next(seg for seg in model_row if "sergiogmn" in seg[0])
        self.assertEqual(name_segment[1], display.MODEL)
        self.assertEqual(desc_segment[1], display.DIM)
        self.assertNotEqual(name_segment[1], desc_segment[1])
        self.assertFalse(
            any(
                "".join(t for t, _ in row).strip()
                == "sergiogmn fine-tune on top of Qwen4-35B-A3B (LoRA/abliterated), arch qwen4_moe/qwen4exp"
                for row in rows
            )
        )
        # At narrow width the model name stays intact and the description is ellipsized.
        narrow_rows = display.history_lines(data, 100, summary_ple="iq4_nl")
        narrow_lines = ["".join(t for t, _ in row) for row in narrow_rows]
        max_width = max(len(line) for line in narrow_lines)
        self.assertLessEqual(max_width, 100)
        narrow_model = next(line for line in narrow_lines if line.startswith("Qwen4-35B-A3B-Cyber · "))
        self.assertTrue(narrow_model.startswith("Qwen4-35B-A3B-Cyber"))
        self.assertIn("…", narrow_model)
        self.assertNotIn("? — help", narrow_lines)
        self.assertTrue(any("├─" in line or "└─" in line for line in narrow_lines))

    def test_summary_no_data_row_aligned_grid_and_no_author_column(self):
        path = self.run_at("data-run", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-IQ4_XS"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        history.ingest(self.root, self.db)
        summary = history.snapshot(self.root, self.db, view="project")["summary"]
        summary["grid"].append(
            dict(
                model="Qwen4-35B-A3B",
                quant="BASE-Q6",
                quant_key="baseq6",
                recipe="base",
                author="Unsloth",
                placement="1gpu+ram",
                placement_group="hot",
                ples=["iq4_nl"],
            )
        )
        rows = display.history_lines({"summary": summary}, 223, summary_ple="iq4_nl")
        lines = ["".join(t for t, _ in row) for row in rows]
        header = next(line for line in lines if "QUANT" in line and "BUCKET" in line)
        self.assertNotIn("RECIPE/AUTHOR", header)
        text = "\n".join(lines)
        self.assertNotIn("RECIPE/AUTHOR", text)
        self.assertNotIn("UD/Unsloth", text)
        self.assertNotIn("base/Unsloth", text)
        self.assertNotIn("no real measurements", text)
        data_line = summary_line(lines, "UD-IQ4_XS", "2K")
        placeholder_line = next(line for line in lines if line.strip().startswith("BASE-Q6"))
        self.assertIn("1gpu+ram", placeholder_line)
        self.assertIn("·", placeholder_line)
        self.assertEqual(
            [i for i, char in enumerate(placeholder_line) if char == "│"],
            [i for i, char in enumerate(data_line) if char == "│"],
        )
        # Numeric cells are placeholders, not free text.
        cells = [cell.strip() for cell in placeholder_line.split("│")]
        self.assertEqual(len(cells), len(data_line.split("│")))
        self.assertTrue(all(set(cell) <= {"·", " "} for cell in cells[1:]))
        # The row is dimmed except for the colored quant prefix/body segments.
        placeholder_row = next(row for row in rows if "".join(t for t, _ in row) == placeholder_line)
        numeric_segments = [seg for seg in placeholder_row if seg[0] == "·"]
        self.assertTrue(numeric_segments)
        self.assertTrue(all(color == display.DIM for _, color in numeric_segments))

    def test_quant_tokens_grammar_and_unknown_tail(self):
        cases = {
            "IQ4_XS": [
                ("IQ", "family_iq"),
                ("4", "bits_4"),
                ("_", "underscore"),
                ("XS", "mod1"),
            ],
            "IQ3_XXS": [
                ("IQ", "family_iq"),
                ("3", "bits_3"),
                ("_", "underscore"),
                ("XXS", "mod1"),
            ],
            "Q4_K_M": [
                ("Q", "family_q"),
                ("4", "bits_4"),
                ("_", "underscore"),
                ("K", "mod1"),
                ("_", "underscore"),
                ("M", "mod2"),
            ],
            "Q4_K_XL": [
                ("Q", "family_q"),
                ("4", "bits_4"),
                ("_", "underscore"),
                ("K", "mod1"),
                ("_", "underscore"),
                ("XL", "mod2"),
            ],
            "Q8_0": [
                ("Q", "family_q"),
                ("8", "bits_8"),
                ("_", "underscore"),
                ("0", "mod1"),
            ],
            "Q6": [("Q", "family_q"), ("6", "bits_6")],
            "UD-Q4_K_XL": [
                ("UD-", "recipe"),
                ("Q", "family_q"),
                ("4", "bits_4"),
                ("_", "underscore"),
                ("K", "mod1"),
                ("_", "underscore"),
                ("XL", "mod2"),
            ],
            "gsq-iq3xxs": [
                ("GSQ-RCO-", "recipe"),
                ("IQ", "family_iq"),
                ("3", "bits_3"),
                ("_", "underscore"),
                ("XXS", "mod1"),
            ],
            "cyber-q4km": [
                ("CYBER-", "recipe"),
                ("Q", "family_q"),
                ("4", "bits_4"),
                ("_", "underscore"),
                ("K", "mod1"),
                ("_", "underscore"),
                ("M", "mod2"),
            ],
            "BASE-Q6": [
                ("BASE-", "recipe"),
                ("Q", "family_q"),
                ("6", "bits_6"),
            ],
            "Q4_K_M_WEIRD": [
                ("Q", "family_q"),
                ("4", "bits_4"),
                ("_", "underscore"),
                ("K", "mod1"),
                ("_", "underscore"),
                ("M", "mod2"),
                ("_", "underscore"),
                ("WEIRD", "neutral"),
            ],
            "Q4_K_M-future": [
                ("Q", "family_q"),
                ("4", "bits_4"),
                ("_", "underscore"),
                ("K", "mod1"),
                ("_", "underscore"),
                ("M", "mod2"),
                ("-FUTURE", "neutral"),
            ],
            "BW16": [("BW16", "neutral")],
            "": [],
        }
        for quant, expected in cases.items():
            with self.subTest(quant=quant):
                tokens = quantmeta.quant_tokens(quant)
                self.assertEqual(tokens, expected)
                if quant:
                    self.assertEqual("".join(text for text, _ in tokens), quantmeta.canonical_name(quant))
        self.assertIs(quantmeta.parse_quant_name, quantmeta.quant_tokens)

    def test_quant_role_styles_colors_and_palette(self):
        self.assertNotEqual(display.ROLE_STYLES["family_q"], display.ROLE_STYLES["family_iq"])
        self.assertNotEqual(display.ROLE_STYLES["bits_2"], display.ROLE_STYLES["bits_8"])
        self.assertNotEqual(display.ROLE_STYLES["mod1"], display.ROLE_STYLES["mod2"])
        self.assertNotEqual(display.ROLE_STYLES["bits_1"], display.ROLE_STYLES["bits_2"])
        self.assertEqual(display.role_style("unknown"), display.QUANT_NEUTRAL)
        fg256 = display.style_fg_colors(256)
        fg16 = display.style_fg_colors(16)
        fg8 = display.style_fg_colors(8)
        for colors in (fg256, fg16, fg8):
            self.assertNotEqual(colors[display.QUANT_BIT_2], colors[display.QUANT_BIT_8])
            self.assertNotEqual(colors[display.QUANT_FAMILY_Q], colors[display.QUANT_FAMILY_IQ])
            self.assertNotEqual(colors[display.QUANT_MOD1], colors[display.QUANT_MOD2])
        self.assertTrue(all(0 <= colors[display.QUANT_BIT_8] < 8 for colors in (fg8,)))
        self.assertTrue(all(0 <= value < 16 for value in fg16.values()))
        self.assertTrue(all(0 <= value < 8 for value in fg8.values()))
        self.assertEqual(fg256[display.QUANT_BIT_2], 111)
        self.assertEqual(fg256[display.QUANT_BIT_8], 216)
        self.assertGreater(fg256[display.QUANT_FAMILY_Q], 15)
        self.assertEqual(theme_style("bucket_digits"), display.BUCKET_DIGIT)
        self.assertEqual(theme_style("branch"), display.BRANCH)

        recorded = {}
        with (
            patch.object(display.curses, "has_colors", return_value=True),
            patch.object(display.curses, "COLORS", 256, create=True),
            patch.object(display.curses, "use_default_colors"),
            patch.object(
                display.curses,
                "init_pair",
                side_effect=lambda pair, fg, _bg: recorded.__setitem__(pair, fg),
            ),
            patch.object(display.curses, "color_pair", side_effect=lambda pair: 1 << 20),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("NO_COLOR", None)
            palette = display.palette()
        self.assertEqual(recorded[display.QUANT_BIT_2], 111)
        self.assertEqual(recorded[display.QUANT_BIT_8], 216)
        self.assertEqual(recorded[display.QUANT_UNDERSCORE], 240)
        self.assertEqual(len(palette), display.STYLE_TOTAL)

        self.assertEqual(
            display.quant_segments("Q4_K_M"),
            [
                ("Q", display.QUANT_FAMILY_Q),
                ("4", display.QUANT_BIT_4),
                ("_", display.QUANT_UNDERSCORE),
                ("K", display.QUANT_MOD1),
                ("_", display.QUANT_UNDERSCORE),
                ("M", display.QUANT_MOD2),
            ],
        )
        iq_parts = display.quant_segments("IQ4_XS")
        self.assertEqual(iq_parts[0], ("IQ", display.QUANT_FAMILY_IQ))
        self.assertEqual(iq_parts[1], ("4", display.QUANT_BIT_4))
        self.assertNotEqual(iq_parts[0][1], display.quant_segments("Q4")[0][1])
        self.assertEqual(display.bucket_segments("32K"), [("32", display.BUCKET_DIGIT), ("K", display.BUCKET_K)])
        self.assertEqual(display.bucket_segments("PANEL"), [("PANEL", display.BUCKET_DIGIT)])

        path = self.run_at("seg-run", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-IQ4_XS"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        rows = display.history_lines(data, 223, summary_ple="iq4_nl")
        quant_row = next(row for row in rows if "".join(t for t, _ in row).startswith("UD-IQ4_XS"))
        for segment in (
            ("UD-", display.MODIFIER),
            ("IQ", display.QUANT_FAMILY_IQ),
            ("4", display.QUANT_BIT_4),
            ("_", display.QUANT_UNDERSCORE),
            ("XS", display.QUANT_MOD1),
        ):
            self.assertIn(segment, quant_row)
        bucket_row = next(
            row
            for row in rows
            if "".join(t for t, _ in row).strip().startswith("└─") and "32K" in "".join(t for t, _ in row)
        )
        self.assertIn(("32", display.BUCKET_DIGIT), bucket_row)
        self.assertIn(("K", display.BUCKET_K), bucket_row)
        self.assertIn(("└─", display.BRANCH), bucket_row)
        panel_row = next(
            row
            for row in rows
            if "".join(t for t, _ in row).strip().startswith("UD-IQ4_XS")
            and "PANEL" in "".join(t for t, _ in row)
        )
        self.assertIn(("PANEL", display.BUCKET_DIGIT), panel_row)
        branch_row = next(
            row
            for row in rows
            if "".join(t for t, _ in row).strip().startswith("├─") and "2K" in "".join(t for t, _ in row)
        )
        self.assertIn(("├─", display.BRANCH), branch_row)

        env = cli_env(dict(os.environ, HOME=str(self.home)))
        command = [*cli_cmd("--history", "--plain", "--width", "200", "--local")]
        plain = subprocess.check_output(command, env=env, text=True, timeout=5)
        plain_no_color = subprocess.check_output(command, env=dict(env, NO_COLOR="1"), text=True, timeout=5)
        self.assertEqual(plain, plain_no_color)
        self.assertNotIn("\x1b[", plain)

    def test_summary_wide_223x85_and_narrow_100_frames(self):
        path = self.run_at("frame-run", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-IQ4_XS"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        for height, width in ((85, 223), (24, 100), (10, 100)):
            rows, _scroll = display.frame({"history": data}, [], 3, 0, height, width)
            self.assertEqual(len(rows), height)
            for row in rows:
                for x, text, _color in row:
                    self.assertLessEqual(x + len(text), width)

    def test_quantmeta_classification_table_and_unknown_fallback(self):
        expected = {
            "ud-iq2_xs": ("Qwen4-35B-A3B", "UD", "Unsloth"),
            "ud-iq4_xs": ("Qwen4-35B-A3B", "UD", "Unsloth"),
            "ud-q4_k_xl": ("Qwen4-35B-A3B", "UD", "Unsloth"),
            "ud-q5_k_xl": ("Qwen4-35B-A3B", "UD", "Unsloth"),
            "ud-q6_k": ("Qwen4-35B-A3B", "UD", "Unsloth"),
            "base-q6": ("Qwen4-35B-A3B", "base", "Unsloth"),
            "base-q8_0": ("Qwen4-35B-A3B", "base", "Unsloth"),
            "gsq-rco-iq3_xxs": ("Qwen4-35B-A3B", "GSQ", "ISTA-DASLab"),
            "cyber-q4_k_m": ("Qwen4-35B-A3B-Cyber", "CYBER", "sergiogmn"),
        }
        for quant, (model, recipe, author) in expected.items():
            with self.subTest(quant=quant):
                meta = quantmeta.classify(quant)
                self.assertEqual((meta["model"], meta["recipe"], meta["author"]), (model, recipe, author))
                self.assertTrue(meta["evidence"])
        self.assertEqual(quantmeta.classify("cyber-q4km")["model"], "Qwen4-35B-A3B-Cyber")
        self.assertEqual(quantmeta.classify("gsq-iq3xxs")["recipe"], "GSQ")
        self.assertEqual(quantmeta.classify("ud_iq2xs")["recipe"], "UD")
        unknown = quantmeta.classify("mystery-q9")
        self.assertEqual((unknown["model"], unknown["recipe"], unknown["author"]), ("?", "?", "?"))
        self.assertEqual(quantmeta.recipe_author(unknown), "?")
        self.assertEqual(quantmeta.recipe_author(quantmeta.classify("ud-iq4_xs")), "UD/Unsloth")
        base_info = quantmeta.model_info("Qwen4-35B-A3B")
        self.assertIn("MoE 35B/3B", base_info["description"])
        self.assertIn("Qwen/Qwen4-35B-A3B", base_info["source"])
        cyber_info = quantmeta.model_info("Qwen4-35B-A3B-Cyber")
        self.assertIn("sergiogmn fine-tune on top of Qwen4-35B-A3B", cyber_info["description"])
        self.assertIn("relation=finetune", cyber_info["source"])
        self.assertEqual(quantmeta.model_info("?")["description"], "? — model not identified from metadata")
        self.assertEqual(quantmeta.canonical_name("UD_IQ2XS"), "UD-IQ2_XS")
        self.assertEqual(quantmeta.canonical_name("GSQ-IQ3XXS"), "GSQ-RCO-IQ3_XXS")
        self.assertEqual(quantmeta.canonical_name("CYBER-Q4KM"), "CYBER-Q4_K_M")
        self.assertEqual(quantmeta.canonical_name("mystery-q9"), "MYSTERY-Q9")

    def test_summary_recipe_blocks_with_gsq_separate(self):
        def add(name, quant, second, placement="1gpu"):
            path = self.run_at(
                name,
                second,
                [("1", 100 + second, 50 + second, "ok")],
                ple="iq4_nl",
                prompt_len=2048,
                placement=placement,
            )
            manifest = json.loads((path / "runmon-protocol.json").read_text())
            manifest["quant"] = quant
            (path / "runmon-protocol.json").write_text(json.dumps(manifest))

        add("base-pack", "BASE-Q6", 1, "1gpu+ram")
        add("ud-pack", "UD-IQ4_XS", 2)
        add("gsq-pack", "GSQ-RCO-IQ3_XXS", 3)
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        lines = [
            "".join(t for t, _ in row)
            for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        ]
        headings = [line.strip() for line in lines if line.strip() in (
            "base · Unsloth",
            "UD · Unsloth Dynamic",
            "GSQ-RCO · ISTA-DASLab",
        )]
        self.assertEqual(headings, ["base · Unsloth", "UD · Unsloth Dynamic", "GSQ-RCO · ISTA-DASLab"])
        idx = {line.strip(): i for i, line in enumerate(lines)}
        base_heading = next(i for i, line in enumerate(lines) if line.strip() == "base · Unsloth")
        ud_heading = next(i for i, line in enumerate(lines) if line.strip() == "UD · Unsloth Dynamic")
        gsq_heading = next(i for i, line in enumerate(lines) if line.strip() == "GSQ-RCO · ISTA-DASLab")
        base_row = next(
            i for i, line in enumerate(lines) if line.strip().startswith("BASE-Q6") and "│" in line
        )
        ud_row = next(
            i for i, line in enumerate(lines) if line.strip().startswith("UD-IQ4_XS") and "│" in line
        )
        gsq_row = next(
            i for i, line in enumerate(lines) if line.strip().startswith("GSQ-RCO-IQ3_XXS") and "│" in line
        )
        self.assertLess(base_heading, base_row)
        self.assertLess(base_row, ud_heading)
        self.assertLess(ud_heading, ud_row)
        self.assertLess(ud_row, gsq_heading)
        self.assertLess(gsq_heading, gsq_row)
        self.assertIn("Qwen base model (Alibaba), MoE 35B/3B active", "\n".join(lines))
        self.assertIn("  base · Unsloth", "\n".join(lines))
        self.assertIn("  UD · Unsloth Dynamic", "\n".join(lines))
        self.assertIn("  GSQ-RCO · ISTA-DASLab", "\n".join(lines))
        self.assertTrue(idx)

    def test_summary_glossary_is_dynamic_and_toggleable(self):
        runs = [
            ("Q8_0", "1gpu"),
            ("Q4_K_M", "1gpu+ram"),
            ("UD-Q4_K_XL", "1gpu"),
            ("UD-IQ2_XS", "1gpu"),
            ("GSQ-RCO-IQ3_XXS", "1gpu"),
            ("BF16", "1gpu"),
        ]
        for index, (quant, placement) in enumerate(runs, 1):
            path = self.run_at(
                f"gloss-{index}",
                index,
                [("1", 100 + index, 50 + index, "ok")],
                ple="iq4_nl",
                prompt_len=2048,
                placement=placement,
            )
            manifest = json.loads((path / "runmon-protocol.json").read_text())
            manifest["quant"] = quant
            (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        )
        self.assertTrue(
            text.startswith("infertop · History · Summary   Protocol: legacy · PLE: IQ4_NL · Filter: all quants")
        )
        self.assertNotIn("? — help", text)
        self.assertNotIn("GLOSSARY:", text)
        hidden = "\n".join(
            "".join(t for t, _ in row)
            for row in display.history_lines(data, 223, summary_ple="iq4_nl", glossary=False)
        )
        self.assertEqual(hidden, text)
        self.assertNotIn("GLOSSARY:", hidden)
        help_text = "\n".join("".join(t for t, _ in row) for row in display.help_lines(200))
        for fragment in (
            "Qn = average bits per weight",
            "_0 = plain legacy",
            "_1 = scale + bias",
            "K = k-quant",
            "S/M/L/XL = small/medium/large/extra-large",
            "IQ = i-quant",
            "XXS/XS = extra-extra-small/extra-small",
            "UD = Unsloth Dynamic",
            "GSQ-RCO = base Qwen4-35B-A3B quant",
            "CYBER = sergiogmn fine-tune",
            "base = base Qwen4-35B-A3B quants",
            "BF16/F16 = no quantization",
            "PLE = per-layer embeddings",
            "DECODE = generation speed",
            "PREFILL = prompt processing speed",
            "ACCEPT = average accepted tokens",
            "PLACE = 1gpu",
            "BUCKET = PANEL",
            "START / NOW / Δ%",
            "llama.cpp / Strata / Maya",
            "★ (ASCII *) = reference row (profile reference quant, 1gpu, PANEL, current PLE)",
            "+5%/−12% = relative to that reference for the same bucket and mode, hidden when narrow",
            "PANEL = Spec-Bench panel (14 prompts, up to 128 new tokens, median over repeats, ratio-of-sums)",
            "≈ = different quant, approximate comparison",
            "? / h — help",
            "Esc / ? / h / q — close help",
        ):
            self.assertIn(fragment, help_text)
        # The compact legend is gone everywhere; the full decoding stays in help.
        matrix = history.snapshot(HERE / "matrix_fixtures", self.home / "matrix.db", view="project")
        fixture_text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(matrix, 223, summary_ple="all")
        )
        self.assertNotIn("? — help", fixture_text)
        self.assertNotIn("GLOSSARY:", fixture_text)

    def test_summary_model_grouping_and_recipe_column(self):
        base = self.run_at("base-real", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        manifest = json.loads((base / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-IQ4_XS"
        (base / "runmon-protocol.json").write_text(json.dumps(manifest))
        root2 = self.home / "group"
        root2.mkdir()
        shutil.move(str(base), str(root2 / "base-real"))
        shutil.copytree(
            HERE / "matrix_fixtures" / "q4sm65-eval-matrix", root2 / "q4sm65-eval-matrix"
        )
        history.clear_caches()
        matrix = history.snapshot(root2, self.home / "group.db", view="project")
        text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(matrix, 223, summary_ple="all")
        )
        self.assertIn("Qwen4-35B-A3B-Cyber", text)
        self.assertIn("Qwen4-35B-A3B", text)
        self.assertNotIn("CYBER/sergiogmn", text)
        self.assertNotIn("UD/Unsloth", text)
        self.assertNotIn("RECIPE/AUTHOR", text)
        self.assertIn("Qwen4-35B-A3B · Qwen base model (Alibaba), MoE 35B/3B active", text)
        self.assertIn(
            "Qwen4-35B-A3B-Cyber · sergiogmn fine-tune on top of Qwen4-35B-A3B",
            text,
        )
        # Base model heading appears before the Cyber fine-tune heading.
        self.assertLess(text.index("Qwen4-35B-A3B · Qwen base model"), text.index("Qwen4-35B-A3B-Cyber ·"))

    def test_summary_ple_isolation_columns_and_header(self):
        self.run_at("old-iq4", 1, [("1", 1010, 120.4, "ok")], ple="iq4_nl", prompt_len=2048)
        self.run_at("new-iq4", 2, [("1", 1020, 120.8, "ok")], ple="iq4_nl", prompt_len=2048)
        self.run_at("new-bf16", 3, [("1", 1500, 180.1, "ok")], ple="bf16", prompt_len=2048)
        self.run_at(
            "synthetic-only",
            4,
            [("1", 9999, 9999, "ok")],
            ple="iq4_nl",
            prompt_len=2048,
            prompt_source="synthetic",
        )
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        summary = data["summary"]
        iq4 = next(
            row for row in summary["rows"] if row["ple"] == "iq4_nl" and row["bucket"] == "2K"
        )
        self.assertEqual((iq4["nospec"]["start"], iq4["nospec"]["now"]), (120.4, 120.8))
        self.assertAlmostEqual(iq4["nospec"]["delta"], (120.8 / 120.4 - 1) * 100)
        bf16 = next(row for row in summary["rows"] if row["ple"] == "bf16" and row["bucket"] == "2K")
        self.assertEqual(bf16["nospec"]["now"], 180.1)
        self.assertTrue(bf16["nospec"]["single"])
        self.assertIsNone(bf16["nospec"]["delta"])
        self.assertFalse(any(row["synthetic"] for row in summary["rows"]))

        def render(ple):
            return "\n".join(
                "".join(t for t, _ in row)
                for row in display.history_lines(data, 223, summary_ple=ple)
            )

        default_text = render("iq4_nl")
        self.assertIn("PLE: IQ4_NL", default_text)
        self.assertIn("Qwen4-35B-A3B", default_text)
        self.assertNotIn("GLOSSARY:", default_text)
        self.assertNotIn("? — help", default_text)
        self.assertIn("START", default_text)
        self.assertIn("NOW", default_text)
        help_text = "\n".join("".join(t for t, _ in row) for row in display.help_lines(223))
        self.assertIn("DECODE = generation speed tok/s", help_text)
        self.assertIn("PREFILL = prompt processing speed tok/s", help_text)
        self.assertIn("ACCEPT = average accepted tokens per speculation step", help_text)
        detailed_text = "\n".join(
            "".join(t for t, _ in row)
            for row in display.history_lines(data, 223, summary=False, prompt_min=0)
        )
        self.assertIn("9999", detailed_text)
        self.assertIn("120.4", default_text)
        self.assertIn("120.8", default_text)
        self.assertNotIn("180.1", default_text)
        self.assertNotIn("9999", default_text)
        table_lines = [line for line in default_text.splitlines() if "2K" in line or "BUCKET" in line]
        self.assertTrue(any("START" in line and "NOW" in line and "Δ%" in line for line in table_lines))
        self.assertFalse(any("→" in line for line in table_lines if "BUCKET" in line))
        self.assertNotIn(" SYN ", default_text)
        bf16_text = render("bf16")
        self.assertIn("PLE: BF16", bf16_text)
        self.assertIn("180.1", bf16_text)
        self.assertNotIn("120.4", bf16_text)
        all_text = render("all")
        self.assertIn("PLE: ALL", all_text)
        self.assertIn("IQ4_NL", all_text)
        self.assertIn("BF16", all_text)
        self.assertIn("120.4", all_text)
        self.assertIn("180.1", all_text)

    def test_summary_all_does_not_substitute_default_main(self):
        path = self.run_at("main-run", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-IQ4_XS"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        all_text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="all")
        )
        self.assertIn("PLE: ALL", all_text)
        self.assertNotIn("Baseline ", all_text)
        self.assertFalse(any(line.startswith("Baseline ") for line in all_text.splitlines()))
        iq4_text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        )
        self.assertNotIn("Baseline ", iq4_text)
        self.assertIn("UD-IQ4_XS", iq4_text)

    def test_summary_fixed_buckets_single_run_placement_and_prompt_split(self):
        self.run_at("old2k-unknown", 1, [("1", 200, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        self.run_at(
            "new2k-1gpu", 2, [("1", 220, 120, "ok")], ple="iq4_nl", prompt_len=2052, placement="1gpu"
        )
        self.run_at("ram2k", 3, [("1", 250, 50, "ok")], ple="iq4_nl", prompt_len=2048, placement="1gpu+ram")
        self.run_at("only4k", 4, [("1", 300, 140, "ok")], ple="iq4_nl", prompt_len=4096, placement="1gpu")
        self.run_at("only32k", 5, [("1", 400, 10, "ok")], ple="iq4_nl", prompt_len=32768, placement="1gpu")
        path = self.run_at("q5-unknown", 6, [("1", 250, 30, "ok")], ple="iq4_nl", prompt_len=2048)
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-Q5_K_XL"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")

        text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        )
        lines = text.splitlines()
        for bucket in ("PANEL", "2K", "4K", "32K"):
            self.assertTrue(any(bucket in line for line in lines), bucket)
        mixed_line = next(line for line in lines if "2K" in line and "mixed" in line)
        self.assertNotIn("%", mixed_line)
        ram_line = next(line for line in lines if "1gpu+ram" in line and "2K" in line)
        self.assertIn("50.0", ram_line)
        self.assertNotIn("%", ram_line)
        line4k = next(line for line in lines if "4K" in line and "140.0" in line)
        self.assertNotIn("%", line4k)
        line32k = next(line for line in lines if "32K" in line and "10.0" in line)
        q5_line = summary_line(lines, "UD-Q5_K_XL", "2K")
        self.assertIn("?", q5_line)
        self.assertIn("30.0", q5_line)
        self.assertNotIn("1gpu", q5_line)
        self.assertNotIn("+20.0%", text)

    def test_summary_panel_ratio_of_sums_and_running_pending(self):
        def panel_run(run_id, status, points):
            measurements = []
            for prompt_len, decode, prefill, accept in points:
                measurements.append(
                    dict(
                        kind="bench",
                        source="recorded",
                        source_path=f"{run_id}/speed/panel.json",
                        phase="measured",
                        model="qwen4-35b-a3b",
                        quant="ud-iq4_xs",
                        repeat=None,
                        generated_tokens=None,
                        decode_artifact=False,
                        protocol={
                            "kv": "int8",
                            "max_seq": 65536,
                            "embed_uva": True,
                            "mode": "nospec",
                            "prompt_source": "real",
                            "prompt_len": prompt_len,
                            "binary_sha": "a" * 64,
                            "commit": None,
                            "max_new": 128,
                            "ple": "iq4_nl",
                            "execution": "graphed",
                            "flags": {},
                            "temp": 0,
                            "placement": "1gpu",
                        },
                        metrics={
                            "decode_tps": decode,
                            "prefill_tps": prefill,
                            "avg_accept": accept,
                            "ttft_s": None,
                        },
                    )
                )
            return dict(run_id=run_id, status=status, measurements=measurements)

        first = panel_run("panel-1", "done", [(100, 100, 100, 1.5), (300, 200, 200, 2.5)])
        summary = history.history_summary([first])
        (row,) = summary["rows"]
        self.assertEqual(row["bucket"], "PANEL")
        self.assertAlmostEqual(row["nospec"]["now"], 133.3333333333, places=5)
        self.assertAlmostEqual(row["prefill"]["nospec"], 160.0)
        self.assertIsNone(row["prefill"]["dflash2"])
        self.assertNotIn("nospec", row["accept"])
        self.assertIsNone(row["accept"]["dflash2"])
        self.assertTrue(row["nospec"]["single"])
        self.assertIsNone(row["nospec"]["delta"])
        second = panel_run("panel-2", "done", [(100, 200, 150, 2.0), (300, 400, 250, 3.0)])
        summary = history.history_summary([first, second])
        row = summary["rows"][0]
        self.assertAlmostEqual(row["nospec"]["start"], 133.3333333333, places=5)
        self.assertAlmostEqual(row["nospec"]["now"], 266.6666666667, places=5)
        self.assertAlmostEqual(row["nospec"]["delta"], 100.0)
        self.assertIsNone(row["accept"]["dflash2"])

        # Running run without iq4_nl: selected PLE cell is pending, not another PLE's value.
        self.run_at("old-ns", 1, [("1", 1000, 100, "ok")], ple="iq4_nl", prompt_len=2048, placement="1gpu")
        self.run_at(
            "old-df",
            2,
            [("1", 1200, 150, "ok")],
            ple="iq4_nl",
            prompt_len=2048,
            placement="1gpu",
            mode="dflash2",
        )
        self.run_at(
            "run-bf16",
            3,
            [("1", 1800, 180, "ok")],
            ple="bf16",
            prompt_len=2048,
            placement="1gpu",
            state="running",
        )
        path = self.run_at(
            "run-iq2-bf16",
            4,
            [("1", 1600, 170, "ok")],
            ple="bf16",
            prompt_len=2048,
            placement="1gpu",
            state="running",
        )
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-IQ2_XS"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        self.run_at(
            "run-iq4-ns",
            5,
            [("1", 1300, 120, "ok")],
            ple="iq4_nl",
            prompt_len=2048,
            placement="1gpu",
            state="running",
        )
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        default_text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        )
        iq4_line = summary_line(default_text.splitlines(), "IQ4_XS", "2K")
        self.assertIn("100.0", iq4_line)
        self.assertIn("120.0", iq4_line)
        self.assertIn("+20.0%", iq4_line)
        self.assertIn("150.0", iq4_line)
        self.assertNotIn("…", iq4_line)
        self.assertNotIn("180.0", default_text)
        iq2_lines = [line for line in default_text.splitlines() if "UD-IQ2_XS" in line]
        self.assertTrue(iq2_lines)
        self.assertNotIn("no real measurements", default_text)
        self.assertTrue(all("│" in line for line in iq2_lines))
        self.assertNotIn("170.0", default_text)
        self.assertNotIn("…", "\n".join(iq2_lines))
        bf16_text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="bf16")
        )
        self.assertIn("180.0", bf16_text)
        self.assertNotIn("120.0", bf16_text)

    def test_summary_running_is_ple_scoped_and_only_active_cell(self):
        def panel_point(ple, mode, decode, prefill, accept=None):
            protocol = history.history_parse.protocol(
                dict(
                    kv="int8",
                    max_seq=65536,
                    embed_uva=True,
                    mode=mode,
                    prompt_source="real",
                    prompt_len=62,
                    binary_sha="a" * 64,
                    commit="b" * 7,
                    max_new=128,
                    ple=ple,
                    execution="graphed",
                    flags={},
                    temp=0,
                    placement="1gpu",
                )
            )
            return dict(
                kind="bench",
                source="recorded",
                source_path="speed/panel.json",
                phase="measured",
                model="qwen4-35b-a3b",
                quant="UD-IQ4_XS",
                protocol=protocol,
                repeat=None,
                generated_tokens=None,
                decode_artifact=False,
                metrics={"decode_tps": decode, "prefill_tps": prefill, "avg_accept": accept},
            )

        def run(run_id, status, measurements, **extra):
            return dict(
                run_id=run_id,
                kind="bench",
                status=status,
                source="recorded",
                source_path=run_id,
                started_at="2026-01-01T00:00:00+00:00",
                started=1,
                finished_at=2,
                exit_code=0,
                protocol={},
                gate_stages=[],
                verifications=[],
                measurements=measurements,
                **extra,
            )

        old = run(
            "old",
            "done",
            [
                panel_point("iq4_nl", "nospec", 100.0, 1000.0),
                panel_point("iq4_nl", "dflash2", 150.0, 1200.0, 2.5),
                panel_point("bf16", "nospec", 90.0, 900.0),
                panel_point("bf16", "dflash2", 140.0, 1100.0, 2.4),
            ],
        )
        active = dict(
            stage="speed-panel-ud_iq4xs-bf16-nospec",
            set="panel",
            quant="UD-IQ4_XS",
            ple="bf16",
            mode="nospec",
            placement="1gpu",
        )
        running = run(
            "matrix",
            "running",
            [panel_point("iq4_nl", "nospec", 111.0, 1655.8)],
            matrix=True,
            active_cell=active,
        )
        summary = history.history_summary([old, running])
        row_ns = next(r for r in summary["rows"] if r["ple"] == "iq4_nl" and r["bucket"] == "PANEL")
        self.assertFalse(row_ns["running"])
        self.assertFalse(row_ns["nospec"]["pending"])
        self.assertEqual(row_ns["nospec"]["now"], 111.0)
        self.assertFalse(row_ns["dflash2"]["pending"])
        self.assertEqual(row_ns["dflash2"]["now"], 150.0)
        row_bf = next(r for r in summary["rows"] if r["ple"] == "bf16" and r["bucket"] == "PANEL")
        self.assertTrue(row_bf["running"])
        self.assertTrue(row_bf["nospec"]["pending"])
        self.assertEqual(row_bf["nospec"]["previous"], 90.0)
        self.assertFalse(row_bf["dflash2"]["pending"])
        self.assertEqual(row_bf["dflash2"]["now"], 140.0)
        self.assertTrue(row_bf["prefill_pending"]["nospec"])
        self.assertEqual(row_bf["prefill_previous"]["nospec"], 900.0)
        self.assertFalse(row_bf["prefill_pending"]["dflash2"])
        self.assertEqual(row_bf["prefill"]["dflash2"], 1100.0)
        self.assertNotIn("nospec", row_bf["accept_pending"])
        self.assertNotIn("nospec", row_bf["accept"])
        self.assertFalse(row_bf["accept_pending"]["dflash2"])
        self.assertEqual(len(summary["running_configs"]), 1)
        config = summary["running_configs"][0]
        self.assertEqual((config["ples"], config["modes"], config["bucket"]), (["bf16"], ["nospec"], "PANEL"))

        iq4_text = "\n".join(
            "".join(t for t, _ in line)
            for line in display.history_lines({"summary": summary}, 223, summary_ple="iq4_nl")
        )
        self.assertNotIn(
            "…",
            next(
                line
                for line in iq4_text.splitlines()
                if line.strip().startswith("UD-IQ4_XS") and "PANEL" in line
            ),
        )
        bf_text = "\n".join(
            "".join(t for t, _ in line)
            for line in display.history_lines({"summary": summary}, 223, summary_ple="bf16")
        )
        bf_line = next(
            line
            for line in bf_text.splitlines()
            if line.strip().startswith("UD-IQ4_XS") and "PANEL" in line
        )
        self.assertIn("90.0", bf_line)
        self.assertIn("140.0", bf_line)
        self.assertIn("…", bf_line)

        # A control (synthetic) active cell must not mark real PANEL rows running.
        control_active = dict(active, set="control", stage="speed-control-ud_iq4xs-bf16-nospec")
        control_run = run("matrix-control", "running", [], matrix=True, active_cell=control_active)
        only_done = history.history_summary([old, control_run])
        self.assertEqual(only_done["running_configs"], [])
        self.assertFalse(any(row["running"] for row in only_done["rows"]))

        # history_parse records the active matrix cell from checkpoints.
        folder = self.root / "matrix-active"
        (folder / "q4sm65-matrix").mkdir(parents=True)
        (folder / "meta.json").write_text(
            json.dumps(dict(status="running", start_ts="2026-12-15T00:00:00+00:00"))
        )
        (folder / "checkpoints.log").write_text(
            "2026-12-15T00:00:00Z\tq4sm65-matrix begin eta~1h(3600s) packs=x\n"
            "2026-12-15T00:00:01Z\tstart: speed-control-ud_iq4xs-bf16-nospec\n"
            "2026-12-15T00:00:02Z\tok: speed-control-ud_iq4xs-bf16-nospec\n"
            "2026-12-15T00:00:03Z\tstart: speed-panel-ud_iq4xs-bf16-nospec\n"
        )
        (folder / "q4sm65-matrix" / "packs-declared.tsv").write_text("ud_iq4xs\t/x\t0\t1gpu\n")
        record = history_parse.parse(events.metadata(folder))
        self.assertTrue(record["matrix"])
        self.assertEqual(
            record["active_cell"],
            dict(
                stage="speed-panel-ud_iq4xs-bf16-nospec",
                set="panel",
                quant="ud_iq4xs",
                ple="bf16",
                mode="nospec",
                placement="1gpu",
            ),
        )

    def test_summary_prefill_and_accept_are_per_mode(self):
        def panel_point(mode, decode, prefill, accept):
            protocol = history.history_parse.protocol(
                dict(
                    kv="int8",
                    max_seq=65536,
                    embed_uva=True,
                    mode=mode,
                    prompt_source="real",
                    prompt_len=62,
                    binary_sha="a" * 64,
                    commit="b" * 7,
                    max_new=128,
                    ple="iq4_nl",
                    execution="graphed",
                    flags={},
                    temp=0,
                    placement="1gpu",
                )
            )
            return dict(
                kind="bench",
                source="recorded",
                source_path="speed/panel.json",
                phase="measured",
                model="qwen4-35b-a3b",
                quant="UD-IQ4_XS",
                protocol=protocol,
                repeat=None,
                generated_tokens=None,
                decode_artifact=False,
                metrics={"decode_tps": decode, "prefill_tps": prefill, "avg_accept": accept},
            )

        def panel_run(points):
            return dict(
                run_id="panel",
                kind="bench",
                status="done",
                source="recorded",
                source_path="panel",
                started_at="2026-01-01T00:00:00+00:00",
                started=1,
                finished_at=2,
                exit_code=0,
                protocol={},
                gate_stages=[],
                verifications=[],
                measurements=points,
            )

        both = history.history_summary(
            [panel_run([panel_point("nospec", 111.0, 1655.8, 5.0), panel_point("dflash2", 164.0, 1642.0, 2.47)])]
        )
        row = both["rows"][0]
        self.assertEqual(row["prefill"], {"nospec": 1655.8, "dflash2": 1642.0})
        self.assertEqual(row["accept"], {"dflash2": 2.47})
        summary_text = "\n".join(
            "".join(t for t, _ in line)
            for line in display.history_lines({"summary": both}, 223, summary_ple="iq4_nl")
        )
        self.assertNotIn("acc ns", summary_text)
        self.assertNotIn("Baseline ", summary_text)
        self.assertIn("PANEL ★", summary_text)
        for value in ("111.0", "164.0", "1655.8", "1642.0"):
            self.assertIn(value, summary_text)
        self.assertEqual(
            (both["main"]["nospec"]["prefill"], both["main"]["nospec"]["decode"]),
            (1655.8, 111.0),
        )
        self.assertEqual(
            (both["main"]["dflash2"]["prefill"], both["main"]["dflash2"]["decode"], both["main"]["dflash2"]["accept"]),
            (1642.0, 164.0, 2.47),
        )
        self.assertNotIn("accept", both["main"]["nospec"])

        only_nospec = history.history_summary([panel_run([panel_point("nospec", 111.0, 1655.8, None)])])
        row = only_nospec["rows"][0]
        self.assertEqual(row["prefill"], {"nospec": 1655.8, "dflash2": None})
        self.assertEqual(row["accept"], {"dflash2": None})
        self.assertIsNone(only_nospec["main"]["dflash2"]["prefill"])
        self.assertIsNone(only_nospec["main"]["dflash2"]["decode"])
        text = "\n".join(
            "".join(t for t, _ in line)
            for line in display.history_lines({"summary": only_nospec}, 223, summary_ple="iq4_nl")
        )
        self.assertNotIn("Baseline", text)
        self.assertIn("111.0", text)
        self.assertIn("1655.8", text)
        self.assertNotIn("1642.0", text)

        only_dflash2 = history.history_summary([panel_run([panel_point("dflash2", 164.0, 1642.0, 2.47)])])
        self.assertEqual(only_dflash2["rows"][0]["prefill"], {"nospec": None, "dflash2": 1642.0})
        self.assertIsNone(only_dflash2["main"]["nospec"]["prefill"])
        self.assertEqual(only_dflash2["main"]["dflash2"]["prefill"], 1642.0)
        dflash_text = "\n".join(
            "".join(t for t, _ in line)
            for line in display.history_lines({"summary": only_dflash2}, 223, summary_ple="iq4_nl")
        )
        self.assertNotIn("Baseline", dflash_text)
        self.assertIn("164.0", dflash_text)
        self.assertIn("1642.0", dflash_text)
        self.assertNotIn("111.0", dflash_text)

    def test_summary_excludes_synthetic_control_cells(self):
        matrix = history.snapshot(HERE / "matrix_fixtures", self.home / "matrix.db", view="project")
        self.assertEqual({entity["quant"] for entity in matrix["summary"]["grid"]}, {"cyber-q4km"})
        text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(matrix, 223, summary_ple="f16")
        )
        self.assertNotIn("UD_IQ2XS", text)
        self.assertNotIn("no real measurements", text)
        self.assertIn("CYBER-Q4_K_M", text)
        self.assertIn("88.0", text)
        # Control 2048x32 matrix points are synthetic and never enter the 2K bucket.
        control = dict(
            kind="bench",
            source="recorded",
            source_path="speed/control-ud_iq4xs__bf16__nospec.json",
            phase="measured",
            model="qwen4-35b-a3b",
            quant="ud_iq4xs",
            protocol=history.history_parse.protocol(
                dict(
                    kv="int8",
                    max_seq=65536,
                    embed_uva=True,
                    mode="nospec",
                    prompt_source="synthetic",
                    prompt_len=2048,
                    binary_sha="a" * 64,
                    commit="b" * 7,
                    max_new=32,
                    ple="bf16",
                    execution="graphed",
                    flags={},
                    temp=0,
                    placement="1gpu",
                )
            ),
            repeat=None,
            generated_tokens=32,
            decode_artifact=False,
            metrics={"decode_tps": 90.0, "prefill_tps": 1000.0, "avg_accept": None},
        )
        summary = history.history_summary(
            [
                dict(
                    run_id="matrix-running",
                    status="running",
                    measurements=[control],
                    matrix=True,
                    active_cell=dict(
                        stage="speed-control-ud_iq4xs-bf16-nospec",
                        set="control",
                        quant="ud_iq4xs",
                        ple="bf16",
                        mode="nospec",
                        placement="1gpu",
                    ),
                )
            ]
        )
        self.assertEqual(summary["grid"], [])
        self.assertEqual(summary["rows"], [])
        self.assertEqual(summary["running_configs"], [])
        rendered = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines({"summary": summary}, 223, summary_ple="bf16")
        )
        self.assertIn("No measurements match these filters.", rendered)
        self.assertNotIn("2K", rendered)
        # A real 2K point (future long-prompt protocol) still enters the 2K bucket.
        real = dict(control, protocol=dict(control["protocol"], prompt_source="real"))
        real_summary = history.history_summary([dict(run_id="real-2k", status="done", measurements=[real])])
        self.assertEqual(real_summary["rows"][0]["bucket"], "2K")
        self.assertEqual(real_summary["rows"][0]["nospec"]["now"], 90.0)
        help_text = "\n".join("".join(t for t, _ in row) for row in display.help_lines(223))
        self.assertIn("control 2048×32", help_text)
        self.assertIn("synthetic", help_text)
        self.assertIn("detailed", help_text)
        # A quant with at least one real bucket keeps the full PANEL/2K/4K/32K grid.
        self.run_at("real-quant", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        path = self.root / "real-quant"
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-IQ4_XS"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        rendered = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        )
        rendered_lines = rendered.splitlines()
        start = next(
            index for index, line in enumerate(rendered_lines) if line.strip().startswith("UD-IQ4_XS")
        )
        real_lines = rendered_lines[start : start + 4]
        self.assertEqual(len(real_lines), 4)
        self.assertTrue(all("│" in line for line in real_lines))
        self.assertTrue(real_lines[1].strip().startswith("├─"))
        self.assertTrue(real_lines[3].strip().startswith("└─"))
        self.assertTrue(all(bucket in " ".join(real_lines) for bucket in ("PANEL", "2K", "4K", "32K")))

    def test_summary_engine_columns_and_main_source_tags(self):
        def make_quant(path, quant):
            manifest = json.loads((path / "runmon-protocol.json").read_text())
            manifest["quant"] = quant
            (path / "runmon-protocol.json").write_text(json.dumps(manifest))

        make_quant(
            self.run_at("ours", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048),
            "UD-IQ4_XS",
        )
        make_quant(
            self.run_at(
                "llama-2k",
                2,
                [("1", 2200, 70, "ok"), ("1", 2210, 74, "ok"), ("1", 2205, 73, "ok")],
                ple="iq4_nl",
                prompt_len=2048,
                prompt_source="real",
                kv="q8_0",
                flags={"engine": "llama.cpp", "gpu_count": 1},
            ),
            "UD-IQ4_XS",
        )
        make_quant(
            self.run_at(
                "llama-4k",
                3,
                [("1", 2250, 71, "ok")],
                ple="iq4_nl",
                prompt_len=4096,
                prompt_source="real",
                kv="q8_0",
                flags={"engine": "llama.cpp", "gpu_count": 1},
            ),
            "UD-IQ4_XS",
        )
        # Synthetic engine history follows the same real-only rule and is hidden.
        make_quant(
            self.run_at(
                "llama-synthetic",
                3,
                [("1", 9999, 999, "ok")],
                ple="iq4_nl",
                prompt_len=2048,
                prompt_source="synthetic",
                kv="q8_0",
                flags={"engine": "llama.cpp", "gpu_count": 1},
            ),
            "UD-Q6_K",
        )
        # A different engine quant on the base model is shown with ≈.
        make_quant(
            self.run_at(
                "llama-own",
                4,
                [("1", 2300, 68, "ok")],
                ple="iq4_nl",
                prompt_len=32768,
                prompt_source="real",
                kv="q8_0",
                flags={"engine": "llama.cpp", "gpu_count": 1},
            ),
            "UD-Q6_K",
        )
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        engines = data["summary"]["engines"]
        self.assertTrue(all(entry["engine"] == "llama.cpp" for entry in engines))
        text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        )
        lines = text.splitlines()
        self.assertIn("COMPARISON", text)
        self.assertIn("llama.cpp", text)
        self.assertIn("Strata", text)
        self.assertIn("Maya", text)
        help_text = "\n".join("".join(t for t, _ in row) for row in display.help_lines(223))
        self.assertIn("≈ = different quant, approximate comparison", help_text)
        row2k = summary_line(lines, "UD-IQ4_XS", "2K")
        self.assertIn("73.0", row2k)
        self.assertNotIn("999", row2k)
        self.assertGreaterEqual(row2k.count("·"), 1)
        row4k = summary_line(lines, "UD-IQ4_XS", "4K")
        self.assertIn("71.0", row4k)
        row32k = summary_line(lines, "UD-IQ4_XS", "32K")
        self.assertIn("≈68.0", row32k)
        self.assertNotIn("Baseline ", text)
        self.assertFalse(any(line.startswith("Baseline ") for line in lines))
        self.assertEqual(data["summary"]["main"]["nospec"]["source"], "history")
        self.assertEqual(data["summary"]["main"]["llama"]["source"], "history")

        # If our main row is absent but llama.cpp is in history, only our README values are tagged.
        self.root2 = self.home / "llama_only"
        self.root2.mkdir()
        path = self.run_at("llama-only", 5, [("1", 2210, 72, "ok")], quant="UD-IQ4_XS", prompt_len=2048)
        (path / "runmon-protocol.json").write_text(
            json.dumps(
                {
                    "kind": "bench",
                    "model": "Qwen4-35B-A3B",
                    "quant": "UD-IQ4_XS",
                    "protocol": {
                        "kv": "q8_0",
                        "max_seq": 65536,
                        "embed_uva": None,
                        "mode": "nospec",
                        "prompt_source": "synthetic",
                        "prompt_len": 2048,
                        "binary_sha": None,
                        "commit": "4066b9d",
                        "max_new": 32,
                        "ple": None,
                        "execution": None,
                        "flags": {"engine": "llama.cpp", "gpu_count": 1},
                        "temp": 0,
                    },
                }
            )
        )
        shutil.move(str(path), str(self.root2 / path.name))
        history.clear_caches()
        ll_only = history.snapshot(self.root2, self.home / "llama-only.db", view="project")
        ll_rows = [
            "".join(t for t, _ in row) for row in display.history_lines(ll_only, 223, summary_ple="iq4_nl")
        ]
        ll_text = "\n".join(ll_rows)
        self.assertNotIn("Baseline ", ll_text)
        self.assertNotIn("README, not in summary", ll_text)
        self.assertNotIn("2210.0", ll_text)
        self.assertNotIn("72.0", ll_text)

    def test_summary_main_llama_requires_real_same_bucket(self):
        def make_quant(path, quant):
            manifest = json.loads((path / "runmon-protocol.json").read_text())
            manifest["quant"] = quant
            (path / "runmon-protocol.json").write_text(json.dumps(manifest))

        ours = self.run_at("ours", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048)
        make_quant(ours, "UD-IQ4_XS")
        synthetic = self.run_at(
            "llama-synthetic",
            2,
            [("1", 2213.3, 72.1, "ok")],
            ple="iq4_nl",
            prompt_len=2048,
            prompt_source="synthetic",
            kv="q8_0",
            flags={"engine": "llama.cpp", "gpu_count": 1},
        )
        make_quant(synthetic, "UD-IQ4_XS")
        panel = self.run_at(
            "llama-panel",
            3,
            [("1", 900.0, 50.0, "ok")],
            ple="iq4_nl",
            prompt_len=62,
            max_new=128,
            prompt_source="real",
            kv="q8_0",
            flags={"engine": "llama.cpp", "gpu_count": 1},
        )
        make_quant(panel, "UD-IQ4_XS")
        four_k = self.run_at(
            "llama-4k",
            4,
            [("1", 2300.0, 60.0, "ok")],
            ple="iq4_nl",
            prompt_len=4096,
            prompt_source="real",
            kv="q8_0",
            flags={"engine": "llama.cpp", "gpu_count": 1},
        )
        make_quant(four_k, "UD-IQ4_XS")
        history.ingest(self.root, self.db)
        summary = history.snapshot(self.root, self.db, view="project")["summary"]
        self.assertEqual(summary["main"]["llama"]["source"], "none")
        self.assertIsNone(summary["main"]["llama"]["prefill"])
        self.assertIsNone(summary["main"]["llama"]["decode"])
        text = "\n".join(
            "".join(t for t, _ in line)
            for line in display.history_lines({"summary": summary}, 223, summary_ple="iq4_nl")
        )
        self.assertNotIn("Baseline ", text)
        self.assertNotIn("2213.3", text)
        self.assertIn("100.0", text)
        self.assertIn("1800.0", text)

        real_2k = self.run_at(
            "llama-2k",
            5,
            [("1", 2200.0, 70.0, "ok"), ("1", 2210.0, 74.0, "ok")],
            ple="iq4_nl",
            prompt_len=2048,
            prompt_source="real",
            kv="q8_0",
            flags={"engine": "llama.cpp", "gpu_count": 1},
        )
        make_quant(real_2k, "UD-IQ4_XS")
        history.clear_caches()
        history.ingest(self.root, self.db)
        summary = history.snapshot(self.root, self.db, view="project")["summary"]
        self.assertEqual(summary["main"]["llama"]["source"], "history")
        self.assertEqual(summary["main"]["llama"]["prefill"], 2205.0)
        self.assertEqual(summary["main"]["llama"]["decode"], 72.0)

    def test_summary_engine_own_quant_marked_approximate(self):
        def make_quant(path, quant):
            manifest = json.loads((path / "runmon-protocol.json").read_text())
            manifest["quant"] = quant
            (path / "runmon-protocol.json").write_text(json.dumps(manifest))

        make_quant(
            self.run_at("ours", 1, [("1", 1800, 100, "ok")], ple="iq4_nl", prompt_len=2048),
            "UD-IQ4_XS",
        )
        make_quant(
            self.run_at(
                "llama-own",
                2,
                [("1", 2200, 70, "ok")],
                ple="iq4_nl",
                prompt_len=2048,
                prompt_source="real",
                kv="q8_0",
                flags={"engine": "llama.cpp", "gpu_count": 1},
            ),
            "UD-Q6_K",
        )
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        text = "\n".join(
            "".join(t for t, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        )
        row2k = summary_line(text.splitlines(), "UD-IQ4_XS", "2K")
        self.assertIn("≈70.0", row2k)
        help_text = "\n".join("".join(t for t, _ in row) for row in display.help_lines(223))
        self.assertIn("≈ = different quant, approximate comparison", help_text)

    def test_summary_main_uses_history_llama_and_skips_incompatible(self):
        path = self.run_at("ours", 2, [("1", 1802.7, 105.6, "ok")], quant="UD-IQ4_XS", ple="iq4_nl")
        manifest = json.loads((path / "runmon-protocol.json").read_text())
        manifest["quant"] = "UD-IQ4_XS"
        (path / "runmon-protocol.json").write_text(json.dumps(manifest))
        for i, (decode, prefill) in enumerate(((70.0, 2200.0), (74.0, 2220.0)), 3):
            llama = self.run_at(
                f"llama-{i}", i, [("1", prefill, decode, "ok")], quant="ud-iq4_xs", prompt_len=2048
            )
            entry = json.loads((llama / "runmon-protocol.json").read_text())
            entry["quant"] = "ud-iq4_xs"
            entry["protocol"].update(flags={"engine": "llama.cpp", "gpu_count": 1}, kv="q8_0", ple=None)
            (llama / "runmon-protocol.json").write_text(json.dumps(entry))
        # Incompatible legacy record (missing max_seq/binary): not in summary rows.
        self.run_at("bad-legacy", 5, [("1", 900, 900, "ok")], quant="UD-Q4_K_XL")
        (self.root / "bad-legacy" / "runmon-protocol.json").unlink()
        history.ingest(self.root, self.db)
        summary = history.snapshot(self.root, self.db, view="project", include_synthetic=False)["summary"]
        self.assertFalse(summary["main"]["fallback"])
        self.assertEqual(summary["main"]["llama"]["source"], "history")
        self.assertEqual(summary["main"]["llama"]["decode"], 72.0)
        self.assertEqual(summary["main"]["llama"]["prefill"], 2210.0)
        self.assertEqual(summary["main"]["nospec"]["decode"], 105.6)
        self.assertNotIn("UD-Q4_K_XL", [row["quant"].upper() for row in summary["rows"]])
        # Fixture matrix has real panel data only for cyber f16; main UD-IQ4_XS stays README.
        matrix = history.snapshot(HERE / "matrix_fixtures", self.home / "matrix.db", view="project")
        main = matrix["summary"]["main"]
        self.assertTrue(main["fallback"])
        self.assertEqual(main["llama"]["source"], "none")
        self.assertEqual((main["llama"]["prefill"], main["llama"]["decode"]), (None, None))
        self.assertEqual((main["nospec"]["prefill"], main["nospec"]["decode"]), (1802.7, 105.6))
        self.assertEqual((main["dflash2"]["prefill"], main["dflash2"]["decode"]), (1793.4, 138.4))
        self.assertEqual({row["quant"] for row in matrix["summary"]["rows"]}, {"cyber-q4km"})
        self.assertEqual({entity["quant"] for entity in matrix["summary"]["grid"]}, {"cyber-q4km"})
        self.assertFalse(matrix["summary"]["synthetic_included"])


class HistoryPolishTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.root = self.home / "work/q4sm/bg"
        shutil.copytree(HERE / "fixtures", self.root)
        self.db = self.root.parent / "runmon.db"
        self.addCleanup(runtime.reset)
        runtime.configure(
            Settings(profile="q4sm", root=self.root, db=self.db, work_dir=self.home / "work", lang="en")
        )

    def run_at(self, name, second, speeds, **changes):
        path = self.root / name
        path.mkdir()
        meta = dict(start_ts=f"2026-12-15T00:00:{second:02d}+00:00", status="done")
        (path / "meta.json").write_text(json.dumps(meta))
        p = dict(
            kv="int8",
            max_seq=4096,
            embed_uva=False,
            mode="nospec",
            prompt_source="real",
            prompt_len=2048,
            binary_sha="a" * 64,
            commit="b" * 40,
            max_new=32,
            ple="iq4_nl",
            execution="graphed",
            flags={"seed": 1},
            temp=0,
        )
        p.update(changes)
        (path / "runmon-protocol.json").write_text(
            json.dumps(dict(kind="bench", model="Qwen4-35B-A3B", quant="UD-IQ4_XS", protocol=p))
        )
        with (path / "results.tsv").open("w") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("repeat", "prefill_tps", "decode_tps", "status"))
            for repeat, prefill, decode, status in speeds:
                writer.writerow((repeat, prefill, decode, status))
        return path

    def test_tree_branches_utf_and_ascii_fallback(self):
        self.run_at("tree-run", 1, [("1", 1800, 100, "ok")])
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        lines = ["".join(text for text, _ in row) for row in display.history_lines(data, 223, summary_ple="iq4_nl")]
        start = next(index for index, line in enumerate(lines) if line.startswith("UD-IQ4_XS"))
        self.assertEqual(lines[start + 1].strip()[0], "├")
        self.assertEqual(lines[start + 3].strip()[0], "└")
        self.assertEqual(sum(line.startswith("UD-IQ4_XS") for line in lines), 1)
        with patch.dict(os.environ, {"INFERTOP_ASCII": "1"}):
            ascii_lines = [
                "".join(text for text, _ in row)
                for row in display.history_lines(data, 223, summary_ple="iq4_nl")
            ]
        start = next(index for index, line in enumerate(ascii_lines) if line.startswith("UD-IQ4_XS"))
        self.assertTrue(ascii_lines[start + 1].startswith("|-"))
        self.assertTrue(ascii_lines[start + 3].startswith("`-"))
        self.assertFalse(any("├─" in line or "└─" in line for line in ascii_lines))

    def test_status_bar_keys_highlighted_and_truncated_keeps_help(self):
        self.run_at("status-run", 1, [("1", 1800, 100, "ok")])
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        wide_rows, _ = display.frame({"history": data}, [], 3, 0, 24, 223)
        wide_footer = wide_rows[-1]
        wide_text = "".join(text for _, text, _ in wide_footer)
        for hint in ("? Help", "v View", "t Protocol", "e PLE", "b Base", "q Quit", "1..6 Pages"):
            self.assertIn(hint, wide_text)
        for inactive in ("Tab Metrics", "p Prompt", "c Changes", "l Legacy", "i Details"):
            self.assertNotIn(inactive, wide_text)
        self.assertTrue(any(text == "?" and color == display.KEY for _, text, color in wide_footer))
        self.assertTrue(any(color == display.STATUS_BAR for _, _, color in wide_footer))
        narrow_rows, _ = display.frame({"history": data}, [], 3, 0, 24, 50)
        narrow_text = "".join(text for _, text, _ in narrow_rows[-1])[:49].rstrip()
        self.assertIn("? Help", narrow_text)
        self.assertNotIn("q Quit", narrow_text)
        self.assertNotIn("Tab Metrics", narrow_text)
        self.assertLessEqual(max(len("".join(text for _, text, _ in row)) for row in narrow_rows), 50)

    def test_status_bar_hints_are_contextual_per_view_and_mode(self):
        self.run_at("status-run", 1, [("1", 1800, 100, "ok")])
        history.ingest(self.root, self.db)
        data = history.snapshot(self.root, self.db, view="project")
        detailed_rows, _ = display.frame({"history": data}, [], 3, 0, 24, 223, summary=False)
        detailed_text = "".join(text for _, text, _ in detailed_rows[-1])
        for hint in ("? Help", "v View", "b Base", "p Prompt", "c Changes", "l Legacy", "s Sort",
                     "Tab Metrics", "i Details", "j/k Select", "Enter Expand", "q Quit"):
            self.assertIn(hint, detailed_text)
        self.assertNotIn("e PLE", detailed_text)
        summary_rows, _ = display.frame({"history": data}, [], 3, 0, 24, 223, summary=True)
        summary_text = "".join(text for _, text, _ in summary_rows[-1])
        self.assertNotIn("p Prompt", summary_text)
        self.assertNotIn("s Sort", summary_text)
        self.assertNotIn("e PLE", detailed_text)
        history_only_rows, _ = display.frame({"history": data}, [], 3, 0, 24, 223, history_only=True)
        history_only_text = "".join(text for _, text, _ in history_only_rows[-1])
        self.assertNotIn("1..6 Pages", history_only_text)

    def test_theme_roles_fallbacks_and_no_color(self):
        self.assertEqual(theme.normalize_theme("tokyo-night"), "tokyo-night")
        self.assertEqual(theme.normalize_theme("unknown"), "catppuccin-mocha")
        mocha = theme.style_fg_colors(256, "catppuccin-mocha")
        tokyo = theme.style_fg_colors(256, "tokyo-night")
        self.assertNotEqual(mocha[display.ACCENT], tokyo[display.ACCENT])
        self.assertEqual(theme.ROLE_STYLES["reference"], display.REFERENCE)
        self.assertEqual(theme.ROLE_STYLES["reference_bg"], theme.REFERENCE_BG)
        self.assertEqual(theme.reference_bg_color(256, "catppuccin-mocha"), 236)
        self.assertEqual(theme.reference_bg_color(256, "tokyo-night"), 235)
        self.assertIsNone(theme.reference_bg_color(16, "catppuccin-mocha"))
        self.assertEqual(theme.reference_bg_style(display.REFERENCE), theme.REFERENCE_BG + display.REFERENCE)
        for colors in (theme.style_fg_colors(256), theme.style_fg_colors(16), theme.style_fg_colors(8)):
            self.assertEqual(set(colors), set(range(1, display.STYLE_COUNT)))
        self.assertTrue(all(0 <= value < 16 for value in theme.style_fg_colors(16).values()))
        self.assertTrue(all(0 <= value < 8 for value in theme.style_fg_colors(8).values()))
        with (
            patch.object(display.curses, "has_colors", return_value=True),
            patch.object(display.curses, "init_pair") as init_pair,
            patch.dict(os.environ, {"NO_COLOR": "1"}),
        ):
            palette = display.palette()
        init_pair.assert_not_called()
        self.assertEqual(len(palette), display.STYLE_TOTAL)
        self.assertNotEqual(palette[display.BRANCH], 0)
        self.assertTrue(palette[theme.reference_bg_style(display.REFERENCE)] & display.curses.A_BOLD)
        with (
            patch.object(display.curses, "has_colors", return_value=True) as has_colors,
            patch.dict(os.environ, {"NO_COLOR": "1"}),
        ):
            display.palette()
        has_colors.assert_not_called()

    def test_reference_star_relative_diffs_and_narrow_hiding(self):
        def point(
            quant,
            mode,
            decode,
            prefill,
            *,
            prompt_len=62,
            max_new=128,
            ple="iq4_nl",
            prompt_source="real",
            placement="1gpu",
        ):
            protocol = history.history_parse.protocol(
                dict(
                    kv="int8",
                    max_seq=65536,
                    embed_uva=True,
                    mode=mode,
                    prompt_source=prompt_source,
                    prompt_len=prompt_len,
                    binary_sha="a" * 64,
                    commit="b" * 7,
                    max_new=max_new,
                    ple=ple,
                    execution="graphed",
                    flags={},
                    temp=0,
                    placement=placement,
                )
            )
            return dict(
                kind="bench",
                source="recorded",
                source_path="speed/panel.json",
                phase="measured",
                model="qwen4-35b-a3b",
                quant=quant,
                protocol=protocol,
                repeat=None,
                generated_tokens=None,
                decode_artifact=False,
                metrics={"decode_tps": decode, "prefill_tps": prefill, "avg_accept": None},
            )

        def run(run_id, points):
            return dict(
                run_id=run_id,
                kind="bench",
                status="done",
                source="recorded",
                source_path=run_id,
                started_at="2026-01-01T00:00:00+00:00",
                started=1,
                finished_at=2,
                exit_code=0,
                protocol={},
                gate_stages=[],
                verifications=[],
                measurements=points,
            )

        summary = history.history_summary(
            [
                run(
                    "ref",
                    [
                        point("UD-IQ4_XS", "nospec", 100.0, 1000.0),
                        point("UD-IQ4_XS", "dflash2", 200.0, 2000.0),
                        point("UD-IQ4_XS", "nospec", 80.0, 800.0, prompt_len=2048, max_new=32),
                    ],
                ),
                run(
                    "other",
                    [
                        point("UD-IQ2_XS", "nospec", 110.0, 900.0),
                        point("UD-IQ2_XS", "dflash2", 180.0, 2200.0),
                        point("UD-IQ2_XS", "nospec", 100.0, 800.0, prompt_len=2048, max_new=32),
                        point("UD-IQ2_XS", "dflash2", 180.0, 1800.0, prompt_len=2048, max_new=32),
                        point("UD-IQ2_XS", "nospec", 100.0, 1000.0, prompt_len=4096, max_new=32),
                    ],
                ),
                run(
                    "syn",
                    [
                        point(
                            "Q4_K_M",
                            "nospec",
                            999.0,
                            9999.0,
                            prompt_source="synthetic",
                        )
                    ],
                ),
            ]
        )
        rows = display.history_lines({"summary": summary}, 223, summary_ple="iq4_nl")
        lines = ["".join(text for text, _ in row) for row in rows]
        text = "\n".join(lines)
        golden = HERE / "golden" / "history_reference_223x85.txt"
        if os.getenv("INFERTOP_UPDATE_GOLDEN"):
            golden.write_text(text)
        self.assertEqual(text, golden.read_text())
        self.assertNotIn("Baseline ", text)
        ref_line = summary_line(lines, "UD-IQ4_XS", "PANEL")
        self.assertIn("PANEL ★", ref_line)
        ref_row = next(row for row in rows if "".join(text for text, _ in row) == ref_line)
        self.assertIn((" ★", theme.reference_bg_style(display.REFERENCE)), ref_row)
        self.assertNotIn("%", ref_line)
        self.assertEqual(display.segment_width(ref_row), 223)
        self.assertTrue(all(color >= display.STYLE_COUNT for _, color in ref_row))
        for token in ("UD-", "IQ", "4", "_", "XS"):
            self.assertIn((token, theme.reference_bg_style(display.REFERENCE)), ref_row)

        other_panel = summary_line(lines, "UD-IQ2_XS", "PANEL")
        self.assertGreaterEqual(other_panel.count("+10%"), 2)
        self.assertGreaterEqual(other_panel.count("−10%"), 2)
        for left, right in (("100.0", "110.0"), ("200.0", "180.0"), ("1000.0", "900.0"), ("2000.0", "2200.0")):
            self.assertEqual(
                ref_line.index(left) + len(left), other_panel.index(right) + len(right)
            )
        other_row = next(row for row in rows if "".join(text for text, _ in row) == other_panel)
        relative_segments = [
            segment for segment in other_row if segment[0].strip() in ("+10%", "−10%")
        ]
        self.assertTrue(relative_segments)
        self.assertTrue(all(color == display.DIM for _, color in relative_segments))

        other_2k = summary_line(lines, "UD-IQ2_XS", "2K")
        row_2k = next(row for row in rows if "".join(text for text, _ in row) == other_2k)
        relative_2k = [
            text.strip()
            for text, _ in row_2k
            if text.startswith(" ") and text.strip().endswith("%")
        ]
        self.assertEqual(sorted(relative_2k), ["+25%", "0%"])
        self.assertNotIn("%", summary_line(lines, "UD-IQ2_XS", "4K"))
        self.assertNotIn("Q4_K_M", text)

        with patch.dict(os.environ, {"INFERTOP_ASCII": "1"}):
            ascii_rows = display.history_lines({"summary": summary}, 223, summary_ple="iq4_nl")
        ascii_lines = ["".join(text for text, _ in row) for row in ascii_rows]
        ascii_text = "\n".join(ascii_lines)
        self.assertIn("PANEL *", summary_line(ascii_lines, "UD-IQ4_XS", "PANEL"))
        self.assertNotIn("★", ascii_text)
        self.assertIn("-10%", summary_line(ascii_lines, "UD-IQ2_XS", "PANEL"))
        self.assertNotIn("−10%", ascii_text)

        narrow_rows = display.history_lines({"summary": summary}, 100, summary_ple="iq4_nl")
        narrow_text = "\n".join("".join(text for text, _ in row) for row in narrow_rows)
        for hidden in ("+10%", "−10%", "+25%"):
            self.assertNotIn(hidden, narrow_text)
        self.assertIn("PANEL ★", narrow_text)

        help_text = "\n".join("".join(text for text, _ in row) for row in display.help_lines(223))
        self.assertIn("★ (ASCII *) = reference row", help_text)
        self.assertIn("+5%/−12% = relative to that reference", help_text)

    def test_reference_palette_background_pairs_and_fallbacks(self):
        calls = {}
        with (
            patch.object(display.curses, "has_colors", return_value=True),
            patch.object(display.curses, "COLORS", 256, create=True),
            patch.object(display.curses, "use_default_colors"),
            patch.object(
                display.curses,
                "init_pair",
                side_effect=lambda pair, fg, bg: calls.__setitem__(pair, (fg, bg)),
            ),
            patch.object(display.curses, "color_pair", side_effect=lambda pair: 1 << 20),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("NO_COLOR", None)
            colors = display.palette()
        variant = theme.reference_bg_style(display.REFERENCE)
        self.assertEqual(calls[variant][1], 236)
        self.assertEqual(calls[variant][0], theme.style_fg_colors(256)[display.REFERENCE])
        self.assertTrue(colors[variant] & (1 << 20))
        with (
            patch.object(display.curses, "has_colors", return_value=True),
            patch.object(display.curses, "COLORS", 16, create=True),
            patch.object(display.curses, "use_default_colors"),
            patch.object(
                display.curses,
                "init_pair",
                side_effect=lambda pair, fg, bg: calls.__setitem__(pair, (fg, bg)),
            ),
            patch.object(display.curses, "color_pair", side_effect=lambda pair: 1 << 20),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("NO_COLOR", None)
            calls.clear()
            colors16 = display.palette()
        self.assertNotIn(variant, calls)
        self.assertTrue(colors16[variant] & display.curses.A_BOLD)
        self.assertFalse(colors16[variant] & (1 << 20))


if __name__ == "__main__":
    unittest.main()
