"""Offline q4opt parser, importer and table tests."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from infertop.render import display
from infertop.services import history, q4opt
from infertop.storage.sqlite import SQLiteStorage

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SRC = ROOT / "src"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def summary_doc(label, *, decode, prefill, accept=None, mode=None, **extra):
    doc = {
        "label": label,
        "requests": 56,
        "measured_requests": 42,
        "prompt_count": 14,
        "max_new": 128,
        "decode_tps_ratio_of_sums": decode,
        "prefill_tps_ratio_of_sums": prefill,
        "avg_accept_meanlen_mean": accept,
        "decode_tps_prompt_median": round(decode - 0.1, 3),
        "prefill_tps_prompt_median": round(prefill - 1.0, 3),
        "per_prompt": [
            {
                "prompt_id": "p1",
                "task_type": "qa",
                "prompt_len": 10,
                "decode_tps_median": round(decode - 0.1, 3),
                "prefill_tps_median": round(prefill - 1.0, 3),
                "avg_accept_meanlen_median": accept,
            }
        ],
        "errors": [],
    }
    if mode is not None:
        doc["mode"] = mode
    doc.update(extra)
    return doc


def raw_cell(pack, mode, *, decode, prefill, accept=None):
    prompts = []
    for index, task_type in enumerate(("dialogue", "qa")):
        prompts.append(
            {
                "prompt_id": f"p{index}",
                "task_type": task_type,
                "prompt_len": 100,
                "decode_tps": decode,
                "prefill_tps": prefill,
                "decode_s": 127 / decode,
                "prefill_s": 100 / prefill,
                "ttft_s": 0.1,
                "avg_accept": accept,
            }
        )
    return {
        "set": "panel",
        "pack": pack,
        "ple": "bf16",
        "mode": mode,
        "placement": "1gpu",
        "placement_declared": "1gpu",
        "backend": "vram",
        "resident_count": 10240,
        "total_experts": 10240,
        "resident_pct": 100.0,
        "vram_gib": 16.25,
        "ram_gib": 0.0,
        "kv": "int8",
        "max_seq": 65536,
        "max_new": 128,
        "prompts": prompts,
        "errors": [],
    }


def build_tree(root):
    base = root
    write_json(
        base / "llama-quants/results/llama_quants_summary.json",
        {
            "protocol": "panel-engine_rc5-v1 (same 14 prompts x 4 rounds, max_new=128)",
            "llama": {
                "ud_iq2_xs": {
                    "nomtp": {
                        "placement": {
                            "placement_interpret": {"cpu_experts": 0},
                            "mem_cuda": {"self": 12790},
                            "mem_host": {"self": 11300},
                        }
                    },
                    "mtp": {
                        "placement": {
                            "placement_interpret": {"cpu_experts": 0},
                            "mem_cuda": {"self": 13100},
                            "mem_host": {"self": 11300},
                        }
                    },
                }
            },
        },
    )
    write_json(
        base / "llama-quants/results/ud_iq2_xs_nomtp.json",
        summary_doc("ud_iq2_xs_nomtp", decode=72.669, prefill=1082.336),
    )
    write_json(
        base / "llama-quants/results/ud_iq2_xs_mtp.json",
        summary_doc("ud_iq2_xs_mtp", decode=96.817, prefill=1105.999, accept=2.7279),
    )
    write_json(base / "llama-quants/results/ud_iq2_xs_mtp.responses.json", {"ignored": True})
    write_json(
        base / "llama-quants/results/cyber_q4_k_m_nomtp.json",
        summary_doc("cyber_q4_k_m_nomtp", decode=74.416, prefill=1263.352),
    )
    write_json(
        base / "quant-run/results/cyber_q4_k_m_nospec.json",
        raw_cell("cyber_q4_k_m", "nospec", decode=93.8, prefill=1066.8),
    )
    write_json(
        base / "quant-run/results/cyber_q4_k_m_dflash2.json",
        raw_cell("cyber_q4_k_m", "dflash2", decode=160.8, prefill=1059.5, accept=2.95),
    )
    write_json(
        base / "quant-run/results/ud_iq2_xs_nospec.json",
        raw_cell("ud_iq2_xs", "nospec", decode=106, prefill=1547),
    )
    write_json(
        base / "quant-run/results/ud_iq2_xs_dflash2.json",
        raw_cell("ud_iq2_xs", "dflash2", decode=194, prefill=1524, accept=3.04),
    )
    write_json(
        base / "quant-run/results/ud_iq4_xs_nospec.json",
        raw_cell("ud_iq4_xs", "nospec", decode=106, prefill=1819),
    )
    write_json(
        base / "quant-run/results/ud_iq4_xs_dflash2.json",
        raw_cell("ud_iq4_xs", "dflash2", decode=189, prefill=1753, accept=2.79),
    )
    write_json(base / "quant-run/results/quant_summary.json", {"quants": {}})
    write_json(
        base / "competitor/bench/panel_nospec.summary.json",
        summary_doc("maya_qwen4moe_nospec", decode=37.311, prefill=234.898),
    )
    write_json(
        base / "competitor/bench/panel_mtp.summary.json",
        summary_doc("maya_qwen4moe_mtp", decode=32.533, prefill=212.833, accept=2.6382),
    )
    write_json(
        base / "competitor/glm-ds/bench/glm_s24_nospec.summary.json",
        summary_doc("glm53flash_maya_s24_nospec", mode="nospec", decode=15.155, prefill=65.181),
    )
    write_json(
        base / "competitor/glm-ds/bench/glm_s24_spec.summary.json",
        summary_doc("glm53flash_maya_s24_mtp", mode="spec", decode=7.409, prefill=65.695, accept=2.3041),
    )
    write_json(
        base / "competitor/glm-ds/bench/ds4_xs_v2.summary.json",
        summary_doc(
            "DeepSeek-V4.1-Flash Maya-XS v2 IQ1_S (reduced: warmup 1 + measured r1)",
            mode="default",
            requests=28,
            measured_requests=14,
            decode=8.518,
            prefill=39.056,
            warmup_rounds=1,
            measured_rounds=1,
        ),
    )
    write_json(
        base / "competitor/glm-ds/bench/hy4_mtp.summary.json",
        summary_doc(
            "HY4-Flash Maya-S MTP (reduced: warmup 1 + measured r1)",
            mode="mtp",
            requests=28,
            measured_requests=14,
            decode=13.119,
            prefill=106.362,
            warmup_rounds=1,
            measured_rounds=1,
            protocol="reduced: warmup 1 + reps 1 (28 requests per mode)",
            avg_accept_meanlen_est_mean=2.7203,
        ),
    )
    write_json(
        base / "competitor/glm-ds/bench/glm_s24.json",
        {
            "info": {"experts": 12096, "vram_slots": 2193, "ram_slots": 11701, "vram_gb": "14.6"},
            "vram": ["VRAM dev=0 pool=15709122000 slots=2193"],
        },
    )
    (base / "competitor/glm-ds/logs").mkdir(parents=True, exist_ok=True)
    (base / "competitor/glm-ds/logs/glm_s24.engine.log").write_text(
        "glm fast: CUDA0 tiers warm: 12384 experts (88.7 GB)\n"
    )
    write_json(
        base / "competitor/glm-ds/bench/glm_xs.json",
        {
            "info": {"experts": 12096, "vram_slots": 2881, "ram_slots": 11373, "vram_gb": "14.6"},
            "vram": ["VRAM dev=0 pool=15703674400 slots=2881"],
        },
    )
    write_json(
        base / "competitor/glm-ds/bench/ds4_xs_v2.json",
        {
            "info": {"expert_slots": 890, "cpu_experts": 14470, "ram_experts": 14470},
            "vram": ["VRAM dev=0 pool=6631649280 slots=930"],
        },
    )
    write_json(
        base / "competitor/glm-ds/bench/hy4.json",
        {
            "info": {"experts": 20992, "vram_slots": 2091, "expert_slots": 2091},
            "vram": ["VRAM dev=0 pool=4627861504 slots=2091"],
        },
    )
    write_json(base / "llama-fresh/bench/summary_nomtp.json", summary_doc("nomtp", decode=77.097, prefill=1372.471))
    write_json(
        base / "llama-fresh/bench/summary_mtp.json",
        summary_doc("mtp", decode=102.802, prefill=1300.127, accept=2.6236),
    )
    write_json(
        base / "llama-fresh/bench/engine_rc5_panel_nospec.json",
        raw_cell("ud_iq4xs", "nospec", decode=111.613, prefill=1814.332),
    )
    write_json(
        base / "llama-fresh/bench/engine_rc5_panel_dflash2_summary.json",
        summary_doc("engine_rc5_dflash2", decode=190.065, prefill=1760.146, accept=2.7916),
    )


class Q4optTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=BASE)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.q4opt = self.tmp / "q4opt"
        build_tree(self.q4opt)
        self.db = self.tmp / "history.db"

    def import_tree(self):
        storage = SQLiteStorage(self.db)
        return q4opt.import_dir(self.q4opt, storage)

    def test_parse_sources_counts_and_formats(self):
        parsed = q4opt.parse_q4opt(self.q4opt)
        self.assertEqual(
            parsed["parsed_sources"],
            {
                "llama-quants": 3,
                "quant-run": 6,
                "competitor": 2,
                "competitor/glm-ds": 4,
                "llama-fresh": 4,
            },
        )
        self.assertEqual(
            parsed["sources"],
            {
                "llama-quants": 3,
                "quant-run": 6,
                "competitor": 2,
                "competitor/glm-ds": 4,
                "llama-fresh": 2,
            },
        )
        self.assertEqual(len(parsed["duplicates"]), 2)
        records = {
            (record["engine"], record["model"], record["quant"], record["mode"]): record for record in parsed["records"]
        }
        self.assertEqual(len(records), 17)
        llama = records[("llama.cpp", "Qwen4-35B-A3B", "UD-IQ2_XS", "nospec")]
        self.assertEqual(llama["protocol"], "panel-engine_rc5-v1")
        self.assertEqual(llama["source_path"], "llama-quants/results/ud_iq2_xs_nomtp.json")
        self.assertEqual(llama["placement"], "1gpu")
        self.assertAlmostEqual(llama["vram_gib"], 12.49, places=2)
        self.assertFalse(llama["reduced"])
        self.assertIsNone(llama["avg_accept"])
        llama_mtp = records[("llama.cpp", "Qwen4-35B-A3B", "UD-IQ2_XS", "mtp")]
        self.assertEqual(llama_mtp["avg_accept"], 2.7279)
        rc5 = records[("engine_rc5", "Qwen4-35B-A3B", "UD-IQ4_XS", "dflash2")]
        self.assertEqual(rc5["source_group"], "quant-run")
        self.assertEqual(rc5["source_path"], "quant-run/results/ud_iq4_xs_dflash2.json")
        self.assertEqual(rc5["placement"], "1gpu")
        self.assertEqual(rc5["vram_gib"], 16.25)
        self.assertAlmostEqual(rc5["decode_tps"], 189.0)
        self.assertAlmostEqual(rc5["prefill_tps"], 1753.0)
        self.assertAlmostEqual(rc5["avg_accept"], 2.79)
        self.assertEqual(records[("engine_rc5", "Qwen4-35B-A3B", "UD-IQ4_XS", "nospec")]["source_group"], "quant-run")
        cyber_llama = records[("llama.cpp", "Qwen4-35B-A3B", "Cyber-Q4_K_M", "nospec")]
        self.assertAlmostEqual(cyber_llama["decode_tps"], 74.416)
        self.assertIsNone(cyber_llama["avg_accept"])
        maya = records[("Maya", "Qwen4-35B-A3B", "UD-IQ4_XS", "mtp")]
        self.assertAlmostEqual(maya["decode_tps"], 32.533)
        self.assertEqual(maya["avg_accept"], 2.6382)
        glm = records[("Maya", "GLM-5.3-Flash", "IQ2_XXS_S", "spec")]
        self.assertEqual(glm["mode"], "spec")
        self.assertFalse(glm["reduced"])
        ds4 = records[("Maya", "DeepSeek-V4.1-Flash", "IQ1_S", "nospec")]
        self.assertEqual(ds4["mode_raw"], "default")
        self.assertTrue(ds4["reduced"])
        self.assertEqual(ds4["measured_rounds"], 1)
        hy4 = records[("Maya", "HY4-Flash", "IQ2_S", "mtp")]
        self.assertTrue(hy4["reduced"])
        self.assertEqual(hy4["avg_accept"], 2.7203)
        self.assertEqual(hy4["placement"], "1gpu+ram")
        self.assertAlmostEqual(hy4["resident_pct"], 2091 / 20992 * 100, places=2)
        self.assertAlmostEqual(hy4["resident_count"], 2091)
        self.assertAlmostEqual(hy4["total_experts"], 20992)
        self.assertAlmostEqual(hy4["vram_gib"], 4627861504 / 1024**3, places=2)
        self.assertEqual(glm["placement"], "1gpu+ram")
        self.assertAlmostEqual(glm["resident_pct"], 2193 / 12384 * 100, places=2)
        self.assertAlmostEqual(glm["vram_gib"], 15709122000 / 1024**3, places=2)
        ds4 = records[("Maya", "DeepSeek-V4.1-Flash", "IQ1_S", "nospec")]
        self.assertEqual(ds4["placement"], "1gpu+ram")
        self.assertAlmostEqual(ds4["resident_pct"], 890 / 15360 * 100, places=2)
        self.assertEqual(ds4["resident_count"], 890)
        self.assertEqual(ds4["total_experts"], 15360)
        self.assertAlmostEqual(ds4["vram_gib"], 6631649280 / 1024**3, places=2)
        self.assertAlmostEqual(records[("llama.cpp", "Qwen4-35B-A3B", "UD-IQ4_XS", "nospec")]["decode_tps"], 77.097)

    def test_import_is_idempotent_and_history_ignores_q4opt_rows(self):
        first = self.import_tree()
        self.assertEqual((first["found"], first["updated"], first["unchanged"]), (17, 17, 0))
        self.assertEqual(first["sources"]["llama-fresh"], 2)
        self.assertEqual(len(first["duplicates"]), 2)
        second = self.import_tree()
        self.assertEqual((second["found"], second["updated"], second["unchanged"]), (17, 0, 17))
        data = q4opt.load(SQLiteStorage(self.db))
        self.assertEqual(data["count"], 17)
        self.assertEqual(data["reduced"], 2)
        decodes = [record["decode_tps"] for record in data["records"] if record.get("decode_tps") is not None]
        self.assertEqual(decodes, sorted(decodes, reverse=True))
        self.assertIn("engine_rc5", [record["engine"] for record in data["records"]])
        self.assertEqual(history.available_runs(self.q4opt, SQLiteStorage(self.db)), [])

    def test_table_renderer_columns_vertical_and_frame_page(self):
        self.import_tree()
        data = q4opt.load(SQLiteStorage(self.db))
        wide = ["".join(text for text, _ in row) for row in display.q4opt_lines(data, 223)]
        text = "\n".join(wide)
        self.assertIn("sorted by DECODE ratio-of-sums", text)
        headers = ("ENGINE", "MODEL", "QUANT", "MODE", "DECODE ros", "DECODE med", "PREFILL ros", "ACCEPT", "PROTOCOL")
        for header in headers:
            self.assertIn(header, text)
        self.assertIn("panel-engine_rc5-v1 (reduced)", text)
        self.assertIn("nospec~", text)
        self.assertIn("189.00", text)
        medium = "\n".join("".join(text for text, _ in row) for row in display.q4opt_lines(data, 124))
        self.assertIn("ENGINE", medium)
        self.assertIn("DECODE ros", medium)
        narrow = "\n".join("".join(text for text, _ in row) for row in display.q4opt_lines(data, 50))
        self.assertIn("decode ", narrow)
        self.assertIn("source quant-run/results/", narrow)
        rows, _ = display.frame({"history": {"q4opt": data}}, [], 5, 0, 24, 200)
        rendered = "\n".join("".join(text for _, text, _ in row) for row in rows)
        self.assertIn("[6] Q4OPT", rendered)
        self.assertIn("DECODE ros", rendered)
        footer = "".join(text for _, text, _ in rows[-1])
        self.assertIn("6/6", footer)
        self.assertIn("6 q4opt", footer)
        history_rows, _ = display.frame({"history": {}}, [], 3, 0, 24, 223)
        self.assertIn("1..6 Pages", "".join(text for _, text, _ in history_rows[-1]))

    def test_summary_integrates_q4opt_protocols_and_other_models(self):
        self.import_tree()
        root = self.tmp / "root"
        old = root / "old-run"
        old.mkdir(parents=True)
        (old / "meta.json").write_text(json.dumps(dict(status="done", start_ts="2026-12-15T00:00:01+00:00")))
        protocol = {
            "kv": "int8",
            "max_seq": 4096,
            "embed_uva": False,
            "mode": "nospec",
            "prompt_source": "real",
            "prompt_len": 2048,
            "binary_sha": "a" * 64,
            "commit": "b" * 40,
            "max_new": 32,
            "ple": "iq4_nl",
            "execution": "graphed",
            "flags": {"seed": 1},
            "temp": 0,
        }
        (old / "runmon-protocol.json").write_text(
            json.dumps(dict(kind="bench", model="Qwen4-35B-A3B", quant="UD-IQ4_XS", protocol=protocol))
        )
        (old / "results.tsv").write_text("repeat\tprefill_tps\tdecode_tps\tstatus\n1\t999\t99\tok\n")
        history.ingest(root, self.db)
        data = history.snapshot(root, self.db, view="project")
        summary = data["summary"]
        self.assertEqual(summary["protocols"][0], "panel-engine_rc5-v1")
        self.assertEqual(summary["default_protocol"], "panel-engine_rc5-v1")
        self.assertEqual(summary["main"]["nospec"]["source"], "q4opt")
        self.assertEqual(summary["main"]["llama"]["source"], "q4opt")
        self.assertAlmostEqual(summary["main"]["llama"]["decode"], 102.802)
        text = "\n".join(
            "".join(t for t, _ in row)
            for row in display.history_lines(data, 223, summary_ple="iq4_nl")
        )
        self.assertIn("Protocol: panel-engine_rc5-v1", text)
        self.assertIn("VRAM", text)
        self.assertIn("96.8 / 1082", text)
        self.assertIn("74.4 / 1263", text)
        self.assertIn("32.5 / 234.9", text)
        for old_marker in ("96.8 mtp", "74.4 ns", "37.3 ns", "37.3"):
            self.assertNotIn(old_marker, text)
        self.assertNotIn("99.0", text)
        for model in ("DeepSeek-V4.1-Flash", "GLM-5.3-Flash", "HY4-Flash"):
            self.assertIn(model, text)
        self.assertIn("IQ1_S ~", text)
        row = next(line for line in text.splitlines() if line.startswith("UD-IQ2_XS"))
        self.assertNotIn("37.3", row)
        # Panel rows have START=NOW and Δ=0.0%.
        self.assertNotIn("—", row)
        self.assertGreaterEqual(row.count("106.0"), 2)
        self.assertGreaterEqual(row.count("194.0"), 2)
        self.assertIn("0.0%", row)
        # Hierarchy: model line with short caption, family line, then quants.
        self.assertIn("Qwen4-35B-A3B · base model", text)
        self.assertIn("Qwen4-35B-A3B-Cyber · fine-tune", text)
        self.assertIn("DeepSeek-V4.1-Flash · via Maya", text)
        self.assertIn("GLM-5.3-Flash · via Maya", text)
        self.assertIn("HY4-Flash · via Maya", text)
        for family in (
            "  base · Unsloth",
            "  UD · Unsloth Dynamic",
            "  CYBER · sergiogmn",
            "  Maya · Maya-XS-v2",
            "  Maya · Maya-S24",
            "  Maya · Maya-S",
        ):
            self.assertIn(family, text)
        # Base-model placeholders with dashes in all cells.
        lines = text.splitlines()
        for quant in ("Q4_K_M", "Q8_0"):
            placeholder = next(line for line in lines if line.startswith(quant + " "))
            cells = [cell.strip() for cell in placeholder.split("│")]
            self.assertEqual(len(cells), len(row.split("│")))
            self.assertTrue(all(set(cell) <= {"—", " "} for cell in cells[1:]))
            self.assertLess(lines.index(placeholder), lines.index(row))
        # Maya rows carry 1gpu+ram placement, expert residency % and VRAM GiB.
        ds4_row = next(line for line in lines if line.startswith("IQ1_S ~"))
        self.assertIn("1gpu+ram", ds4_row)
        self.assertIn("5.8%", ds4_row)
        self.assertIn("6.2", ds4_row)
        hy4_row = next(line for line in lines if line.startswith("IQ2_S ~"))
        self.assertIn("1gpu+ram", hy4_row)
        self.assertIn("10.0%", hy4_row)
        self.assertIn("4.3", hy4_row)
        glm_row = next(line for line in lines if line.startswith("IQ2_XXS_S"))
        self.assertIn("1gpu+ram", glm_row)
        self.assertIn("17.7%", glm_row)
        self.assertIn("14.6", glm_row)
        for ple in ("iq4_nl", "bf16", "all"):
            filtered = "\n".join(
                "".join(t for t, _ in line)
                for line in display.history_lines(data, 223, summary_ple=ple)
            )
            self.assertIn("UD-IQ2_XS", filtered)
        legacy = "\n".join(
            "".join(t for t, _ in line)
            for line in display.history_lines(data, 223, summary_ple="iq4_nl", summary_protocol="legacy")
        )
        self.assertIn("Protocol: legacy", legacy)
        self.assertIn("99.0", legacy)
        self.assertNotIn("111.5", legacy)

    def test_cli_import_and_q4opt_view(self):
        env = dict(os.environ, HOME=str(self.home), INFERTOP_PROFILE="q4sm", PYTHONPATH=str(SRC))
        command = [sys.executable, "-m", "infertop", "import-q4opt", "--local", "--db", str(self.db)]
        command += ["--q4opt-dir", str(self.q4opt)]
        first = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(first.returncode, 0, first.stderr)
        payload = json.loads(first.stdout)
        self.assertEqual((payload["found"], payload["updated"]), (17, 17))
        second = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(json.loads(second.stdout)["updated"], 0)
        plain = subprocess.run(
            [sys.executable, "-m", "infertop", "--q4opt", "--plain", "--local", "--db", str(self.db), "--width", "200"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertIn("Q4OPT / panel benchmarks", plain.stdout)
        self.assertIn("UD-IQ4_XS", plain.stdout)
        self.assertIn("nospec~", plain.stdout)
        self.assertEqual(json.loads(second.stdout)["found"], 17)
        as_json = subprocess.run(
            [sys.executable, "-m", "infertop", "--q4opt", "--json", "--local", "--db", str(self.db)],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(as_json.returncode, 0, as_json.stderr)
        self.assertEqual(json.loads(as_json.stdout)["count"], 17)


if __name__ == "__main__":
    unittest.main()
