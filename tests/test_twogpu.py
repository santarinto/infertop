"""Two-GPU research importer and topology summary tests."""

import json
import tempfile
import unittest
from pathlib import Path

from infertop.render import display
from infertop.services import history, q4opt, twogpu
from infertop.storage.sqlite import SQLiteStorage

BASE = Path(__file__).resolve().parent


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def panel_summary(protocol, mode, *, decode, prefill, accept=None, prompt_count=14, requests=56, measured=3):
    per_prompt = [
        {
            "prompt_index": index,
            "prompt_id": f"p{index}",
            "task_type": "dialogue" if index % 2 == 0 else "qa",
            "prompt_len": 100,
            "decode_tps": decode,
            "prefill_tps": prefill,
            "avg_accept": accept,
        }
        for index in range(prompt_count)
    ]
    return {
        "protocol": protocol,
        "mode": mode,
        "layout": "single",
        "transport": "ids-file",
        "max_new": 128,
        "max_seq": 65536,
        "status": "ok",
        "errors": [],
        "metrics": {
            "aggregate": {
                "decode_tps": decode,
                "prefill_tps": prefill,
                "avg_accept": accept,
                "ttft_s": 0.1,
                "e2e_tps": 1.0,
            },
            "per_prompt": per_prompt,
            "measured_rounds": list(range(1, measured + 1)),
            "warmup_round_requests": prompt_count if requests > prompt_count * measured else 0,
            "request_count": requests,
        },
        "records": requests,
    }


def old_manifest(layout, mode, *, model_path, ple_path, engine_path, overlap=False):
    return {
        "status": "ok",
        "started_utc": "2026-12-17T12:50:00+00:00",
        "ended_utc": "2026-12-17T12:52:00+00:00",
        "protocol_name": "panel-engine_rc5-v1-ids-file",
        "mode": mode,
        "layout": layout,
        "transport": "ids-file",
        "paths": {
            "engine": {"path": engine_path},
            "model": {"path": model_path},
            "ple": {"path": ple_path},
            "dflash": None,
        },
        "args": {
            "mode": mode,
            "layout": layout,
            "engine": engine_path,
            "model": model_path,
            "ple": ple_path,
            "pp2_overlap": overlap,
        },
    }


def new_manifest(topology, layout, mode, *, quant, overlap, protocol="panel-engine_rc5-v1-short3-ids-file",
                 model_path="/models/base-q8/qwen4_q8_0.q4iq", engine="engine_pp2_df"):
    return {
        "status": "ok",
        "started_utc": "2026-12-17T20:00:00+00:00",
        "ended_utc": "2026-12-17T20:05:00+00:00",
        "protocol_name": protocol,
        "topology": topology,
        "engine": engine,
        "engine_path": "/engines/engine_pp2_df",
        "model": Path(model_path).name,
        "model_path": model_path,
        "quant": quant,
        "mode": mode,
        "overlap": overlap,
        "layout": layout,
        "transport": "ids-file",
        "paths": {
            "engine": {"path": "/engines/engine_pp2_df"},
            "model": {"path": model_path},
            "ple": {"path": "/models/engram-BF16.gguf"},
            "dflash": None,
        },
        "args": {
            "mode": mode,
            "layout": layout,
            "engine": "/engines/engine_pp2_df",
            "model": model_path,
            "ple": "/models/engram-BF16.gguf",
            "pp2_overlap": overlap == "on",
        },
    }


def build_two_gpu_tree(logs, bg):
    ple = "/models/engram-BF16.gguf"
    engine = "/engines/engine_pp2_df"
    q6 = "/models/base-q6/qwen4_q6.q4iq"
    # EXP-008 single/pp2 old manifests (no topology field -> inferred).
    cell = logs / "exp-008/q6-bf16-single-gpu0"
    write_json(
        cell / "manifest.json",
        old_manifest("single", "nospec", model_path=q6, ple_path=ple, engine_path=engine),
    )
    write_json(cell / "summary.json", panel_summary("panel-engine_rc5-v1-ids-file", "nospec", decode=30, prefill=150))
    cell = logs / "exp-008/q6-bf16-pp2"
    write_json(cell / "manifest.json", old_manifest("pp2", "nospec", model_path=q6, ple_path=ple, engine_path=engine))
    write_json(cell / "summary.json", panel_summary("panel-engine_rc5-v1-ids-file", "nospec", decode=96, prefill=828))
    # Duplicate in bg tree must be deduplicated.
    dup = bg / "q4sm-2gpu-exp008-bf16/exp-008/q6-bf16-single-gpu0"
    write_json(
        dup / "manifest.json",
        old_manifest("single", "nospec", model_path=q6, ple_path=ple, engine_path=engine),
    )
    write_json(dup / "summary.json", panel_summary("panel-engine_rc5-v1-ids-file", "nospec", decode=30, prefill=150))
    # EXP-009 overlap ON.
    cell = logs / "exp-009/q6-nospec-pp2-on"
    write_json(
        cell / "manifest.json",
        old_manifest("pp2", "nospec", model_path=q6, ple_path=ple, engine_path=engine, overlap=True),
    )
    write_json(cell / "summary.json", panel_summary("panel-engine_rc5-v1-ids-file", "nospec", decode=96, prefill=1300))
    # EXP-007 soak PP2 Q5.
    cell = logs / "exp-007/soak-pp2q5-hour"
    write_json(
        cell / "manifest.json",
        {
            "cell": "soak-pp2q5-hour",
            "experiment": "EXP-007",
            "mode": "nospec",
            "layout": "pp2",
            "transport": "ids-file",
            "max_new": 128,
            "max_seq": 65536,
            "inputs": {
                "engine": {"path": "/engines/engine_pp2"},
                "model": {"path": "/models/q5/ud_q5_k_xl.q4iq"},
                "ple": {"path": "/models/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"},
            },
            "command": ["/engines/engine_pp2", "--pp2", "--model", "/models/q5/ud_q5_k_xl.q4iq"],
            "started_utc": "2026-12-17T11:26:43+00:00",
        },
    )
    write_json(
        cell / "summary.json",
        {
            "cell": "soak-pp2q5-hour",
            "experiment": "EXP-007",
            "status": "ok",
            "errors": [],
            "warmup_round": 0,
            "warmup_requests": 14,
            "measured_rounds": 185,
            "measured_requests": 2590,
            "total_responses": 2604,
            "aggregate_protocol_from_prompt_medians": {
                "decode_tps": 97.8,
                "prefill_tps": 893.2,
                "e2e_tps": 251.8,
            },
            "round_stats": {
                "decode_tps": {"median": 97.8},
                "prefill_tps": {"median": 893.2},
                "wall_tps": {"median": 79.5},
            },
            "per_prompt_median": [],
        },
    )
    # EXP-012 soak PP2 DFlash2 overlap ON (new-style soak manifest).
    cell = logs / "exp-012/soak-q6-spec-hour"
    write_json(
        cell / "manifest.json",
        {
            "cell": "soak-q6-spec-hour",
            "experiment": "EXP-012",
            "mode": "dflash2",
            "layout": "pp2",
            "transport": "ids-file",
            "overlap": True,
            "max_new": 128,
            "max_seq": 65536,
            "inputs": {
                "engine": {"path": "/engines/engine_pp2_df"},
                "model": {"path": "/models/base-q6/qwen4_q6.q4iq"},
                "ple": {"path": ple},
            },
            "command": ["/engines/engine_pp2_df", "--pp2", "--pp2-overlap", "--mode", "dflash2"],
            "started_utc": "2026-12-17T14:53:42+00:00",
        },
    )
    write_json(
        cell / "summary.json",
        {
            "cell": "soak-q6-spec-hour",
            "experiment": "EXP-012",
            "status": "ok",
            "errors": [],
            "warmup_round": 0,
            "warmup_requests": 14,
            "measured_rounds": 270,
            "measured_requests": 3780,
            "total_responses": 3794,
            "aggregate_protocol_from_prompt_medians": {
                "decode_tps": 148.9,
                "prefill_tps": 1307.1,
                "avg_accept": 2.9911,
            },
            "round_stats": {
                "decode_tps": {"median": 148.9},
                "prefill_tps": {"median": 1307.1},
                "wall_tps": {"median": 120.0},
            },
            "per_prompt_median": [],
        },
    )
    # TASK-007 short3 Q8 cells: pcie-nop2p and future nvlink (comparison).
    for experiment, cell_name, topology, decode, prefill, overlap in (
        ("task-007", "q8-2gpu-pcie-nop2p-nospec-off", "2gpu-pcie-nop2p", 100.0, 800.0, "off"),
        ("task-007", "q8-1gpu-nospec-ram", "1gpu", 30.0, 150.0, "off"),
        ("exp-014", "q8-2gpu-nvlink-nospec-off", "2gpu-nvlink", 110.0, 960.0, "off"),
    ):
        cell = logs / experiment / cell_name
        layout = "single" if topology == "1gpu" else "pp2"
        write_json(
            cell / "manifest.json",
            new_manifest(topology, layout, "nospec", quant="Q8_0", overlap=overlap),
        )
        summary = panel_summary(
            "panel-engine_rc5-v1-short3-ids-file",
            "nospec",
            decode=decode,
            prefill=prefill,
            prompt_count=14,
            requests=42,
            measured=2,
        )
        summary.update(topology=topology, engine="engine_pp2_df", quant="Q8_0", overlap=overlap)
        write_json(cell / "summary.json", summary)


class TwoGpuTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=BASE)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.logs = self.tmp / "logs"
        self.bg = self.tmp / "bg"
        build_two_gpu_tree(self.logs, self.bg)
        self.db = self.tmp / "history.db"

    def test_parse_and_import_two_gpu(self):
        parsed = twogpu.parse_two_gpu(self.logs, self.bg)
        self.assertEqual(parsed["experiments"]["EXP-008"], 2)
        self.assertEqual(parsed["experiments"]["TASK-007"], 2)
        self.assertEqual(len(parsed["duplicates"]), 1)
        by_cell = {record["cell"]: record for record in parsed["records"]}
        single = by_cell["q6-bf16-single-gpu0"]
        self.assertEqual(single["topology"], "1gpu")
        self.assertEqual(single["quant"], "UD-Q6_K")
        self.assertEqual(single["engine"], "engine_pp2_df")
        pp2 = by_cell["q6-bf16-pp2"]
        self.assertEqual(pp2["topology"], "2gpu-pcie-nop2p")
        self.assertEqual(pp2["overlap"], "off")
        self.assertEqual(by_cell["q6-nospec-pp2-on"]["overlap"], "on")
        soak_q5 = by_cell["soak-pp2q5-hour"]
        self.assertEqual(soak_q5["quant"], "UD-Q5_K_XL")
        self.assertEqual(soak_q5["ple"], "iq4_nl")
        self.assertEqual(soak_q5["topology"], "2gpu-pcie-nop2p")
        self.assertTrue(soak_q5["variant"], "soak")
        self.assertIn("soak", soak_q5["protocol_detail"])
        soak_q6 = by_cell["soak-q6-spec-hour"]
        self.assertEqual(soak_q6["overlap"], "on")
        self.assertTrue(soak_q6["variant"], "soak")
        self.assertAlmostEqual(soak_q6["avg_accept"], 2.9911)
        self.assertAlmostEqual(soak_q6["wall_tps"], 120.0)
        short = by_cell["q8-2gpu-pcie-nop2p-nospec-off"]
        self.assertEqual(short["topology"], "2gpu-pcie-nop2p")
        self.assertEqual(short["quant"], "Q8_0")
        self.assertEqual(short["protocol_detail"], "panel-engine_rc5-v1-short3-ids-file")
        self.assertTrue(short["reduced"])
        self.assertEqual(short["measured_rounds"], 2)
        storage = SQLiteStorage(self.db)
        first = twogpu.import_dir(self.logs, self.bg, storage)
        self.assertEqual(first["found"], 8)
        self.assertEqual(first["updated"], 8)
        second = twogpu.import_dir(self.logs, self.bg, storage)
        self.assertEqual((second["updated"], second["unchanged"]), (0, 8))
        data = q4opt.load(storage)
        self.assertEqual(data["count"], 8)
        self.assertEqual(set(data["topologies"]), {"1gpu", "2gpu-pcie-nop2p", "2gpu-nvlink"})
        nvlink = q4opt.load(storage, topology="2gpu-nvlink")
        self.assertEqual(nvlink["count"], 1)
        record = nvlink["records"][0]
        self.assertEqual(record["compare_topology"], "2gpu-pcie-nop2p")
        self.assertAlmostEqual(record["decode_delta_pct"], 10.0, places=1)
        self.assertAlmostEqual(record["prefill_delta_pct"], 20.0, places=1)

    def test_old_records_without_topology_default_to_1gpu(self):
        storage = SQLiteStorage(self.tmp / "old.db")
        storage.migrate()
        base = {
            "run_id": "q4opt:old",
            "kind": "q4opt",
            "status": "done",
            "source": "q4opt",
            "protocol": q4opt.PROTOCOL,
            "engine": "engine_rc5",
            "model": "Qwen4-35B-A3B",
            "quant": "UD-IQ4_XS",
            "mode": "nospec",
            "decode_tps": 111.5,
            "prefill_tps": 1819.4,
            "placement": "1gpu",
            "reduced": False,
            "source_path": "old/q4opt.json",
        }
        storage.upsert_many([("q4opt:old", 1, json.dumps(base))])
        data = q4opt.load(storage)
        self.assertEqual(data["records"][0]["topology"], "1gpu")
        self.assertEqual(q4opt.load(storage, topology="2gpu-pcie-nop2p")["count"], 0)
        rendered = "\n".join(
            "".join(text for text, _ in row) for row in display.q4opt_lines(data, 223)
        )
        self.assertIn("TOPOLOGY", rendered)
        self.assertIn("1gpu", rendered)

    def test_q4opt_table_and_summary_topology_columns(self):
        twogpu.import_dir(self.logs, self.bg, SQLiteStorage(self.db))
        data = q4opt.load(SQLiteStorage(self.db))
        wide = "\n".join("".join(text for text, _ in row) for row in display.q4opt_lines(data, 223))
        self.assertIn("TOPOLOGY", wide)
        self.assertIn("OVERLAP", wide)
        self.assertIn("2gpu-pcie-nop2p", wide)
        self.assertIn("2gpu-nvlink", wide)
        self.assertIn("DEC d%", wide)
        self.assertIn("+20.0%", wide)
        changed = {
            (row.get("cell") or row["run_id"]): row for row in data["records"]
        }
        self.assertIn("q8-2gpu-pcie-nop2p-nospec-off", changed)
        vertical = "\n".join("".join(text for text, _ in row) for row in display.q4opt_lines(data, 50))
        self.assertIn("topo ", vertical)
        self.assertIn("2gpu-nvlink", vertical)
        summary = history.history_summary([], data["records"])
        self.assertIn("2gpu-nvlink", summary["topologies"])
        comparison = [
            item for item in summary["topology_comparison"] if item["quant_key"] == "q80" and item["mode"] == "nospec"
        ]
        self.assertTrue(comparison)
        deltas = comparison[0]["deltas"]
        self.assertIn("2gpu-nvlink_vs_2gpu-pcie-nop2p", deltas)
        self.assertAlmostEqual(deltas["2gpu-nvlink_vs_2gpu-pcie-nop2p"]["decode"], 10.0, places=1)
        lines = display.history_lines(
            {"summary": summary, "quality": {}},
            223,
            summary_ple="all",
        )
        text = "\n".join("".join(t for t, _ in row) for row in lines)
        self.assertIn("TOPOLOGY", text)
        self.assertIn("OVERLAP", text)
        self.assertIn("2gpu-pcie-nop2p", text)
        self.assertIn("2gpu-nvlink", text)
        filtered = display.history_lines(
            {"summary": summary, "quality": {}},
            223,
            summary_ple="all",
            summary_topology="2gpu-nvlink",
        )
        filtered_text = "\n".join("".join(t for t, _ in row) for row in filtered)
        self.assertIn("2gpu-nvlink", filtered_text)
        rows = [
            "".join(t for t, _ in row)
            for row in filtered
        ]
        self.assertFalse(any(line.startswith("Q8_0") and "2gpu-pcie-nop2p" in line for line in rows))


if __name__ == "__main__":
    unittest.main()
