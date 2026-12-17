"""Hardware microbenchmark fact parsing, rendering, CLI and optional PostgreSQL tests."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from infertop import hw_cli
from infertop.config import Settings
from infertop.services import hw
from infertop.storage.hw import HW_SCHEMA_VERSION, open_hw_store

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SRC = ROOT / "src"
PG_DSN = os.getenv("INFERTOP_TEST_PG_DSN")


def sample_fact(**overrides):
    raw = {
        "host": "stand-a",
        "category": "sm_compute",
        "metric": "mma_f16_dep1_cycles_per_op",
        "value": 14.125,
        "unit": "cycles/op",
        "device": "gpu0",
        "payload_bytes": None,
        "experiment_id": "EXP-005",
        "measured_at": "2026-12-17T09:59:00+03:00",
        "source_ref": "benchmarks/exp-005/gpu0/summary.tsv",
        "caveat": "Synthetic 1 warp / 1 SM.",
        "extra": {"p50_cycles": 1393.0, "ols_intercept": 489.0, "verify_ok": 1},
    }
    raw.update(overrides)
    return raw


class NormalizeTests(unittest.TestCase):
    def test_normalize_fact_defaults_and_utc(self):
        fact = hw.normalize_fact(sample_fact(metric="MMA F16/dep1", payload_bytes="4096"))
        self.assertEqual(fact["metric"], "mma_f16_dep1")
        self.assertEqual(fact["value"], 14.125)
        self.assertEqual(fact["payload_bytes"], 4096)
        self.assertEqual(fact["measured_at"], datetime(2026, 12, 17, 6, 59, tzinfo=UTC))
        self.assertEqual(hw.fact_to_json(fact)["measured_at"], "2026-12-17T06:59:00+00:00")

    def test_normalize_fact_accepts_experiment_alias_and_default_time(self):
        raw = sample_fact()
        raw.pop("experiment_id")
        raw["experiment"] = "host-probe"
        raw.pop("measured_at")
        fact = hw.normalize_fact(raw)
        self.assertEqual(fact["experiment_id"], "host-probe")
        self.assertEqual(fact["measured_at"].tzinfo, UTC)

    def test_normalize_fact_rejects_bad_inputs(self):
        for override in (
            {"host": ""},
            {"value": True},
            {"value": "nan"},
            {"payload_bytes": -1},
            {"payload_bytes": 1.5},
            {"extra": [1, 2]},
            {"measured_at": "not-a-date"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                hw.normalize_fact(sample_fact(**override))

    def test_load_facts_text_formats(self):
        raw = sample_fact()
        self.assertEqual(hw.load_facts_text(json.dumps(raw)), [raw])
        self.assertEqual(hw.load_facts_text(json.dumps([raw, raw])), [raw, raw])
        self.assertEqual(hw.load_facts_text(json.dumps({"facts": [raw]})), [raw])
        lines = json.dumps(raw) + "\n" + json.dumps(sample_fact(metric="x")) + "\n"
        self.assertEqual(len(hw.load_facts_text(lines)), 2)
        with self.assertRaises(ValueError):
            hw.load_facts_text("")
        with self.assertRaises(ValueError):
            hw.load_facts_text("nope\n")

    def test_metric_pattern_normalization(self):
        self.assertEqual(hw.normalize_metric_pattern("MMA F16/*"), "mma_f16_%")


class TsvParserTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "summary.tsv"
        rows = [
            [
                "category",
                "series",
                "variant",
                "volume_name",
                "volume_bytes",
                "chain_length",
                "p50_cycles",
                "p95_cycles",
                "series_slope_cycles_per_op",
                "series_intercept_cycles",
                "footprint_nodes",
                "footprint_sectors_32b",
                "footprint_lines_128b",
                "verify_ok",
                "notes",
            ],
            [
                "control",
                "control_iadd",
                "dep",
                "",
                "0",
                "64",
                "2081.000",
                "2094.000",
                "25.000",
                "480.979",
                "0",
                "0",
                "0",
                "1",
                "control note",
            ],
            [
                "mma",
                "m16n8k8_f16_f32",
                "dep1",
                "na",
                "0",
                "64",
                "2050.000",
                "2062.000",
                "24.999",
                "450.167",
                "0",
                "0",
                "0",
                "1",
                "mma note",
            ],
            [
                "pointer_chase",
                "shared",
                "shared_8KiB",
                "shared_8KiB",
                "8192",
                "4096",
                "106637.000",
                "106637.000",
                "26.000",
                "141.000",
                "2048",
                "256",
                "64",
                "1",
                "shared note",
            ],
            [
                "mma",
                "m16n8k8_f16_f32",
                "dep1",
                "na",
                "0",
                "256",
                "2050.000",
                "2062.000",
                "bad",
                "450.167",
                "0",
                "0",
                "0",
                "1",
                "invalid",
            ],
            [
                "mma",
                "m16n8k8_f16_f32",
                "dep1",
                "na",
                "0",
                "1024",
                "1",
                "2",
                "3",
                "4",
                "0",
                "0",
                "0",
                "0",
                "unverified",
            ],
        ]
        self.path.write_text("\n".join("\t".join(row) for row in rows) + "\n", encoding="utf-8")

    def test_parse_tsv_maps_categories_metrics_and_extra(self):
        result = hw.parse_tsv_facts(
            self.path,
            host="stand-a",
            experiment_id="EXP-002",
            device="gpu0",
            measured_at="2026-12-17T08:42:04+03:00",
            source_ref="benchmarks/exp-002/gpu0/summary.tsv",
            commit="4f57459",
            caveat="Synthetic 1 warp / 1 SM.",
            extra={"device_name": "Quadro RTX 6000"},
        )
        self.assertEqual((result["rows"], result["parsed"]), (5, 3))
        self.assertEqual((result["skipped_invalid"], result["skipped_unverified"]), (1, 1))
        facts = {fact["metric"]: fact for fact in result["facts"]}
        self.assertEqual(
            sorted(facts),
            [
                "control_iadd_dep_chain64_cycles_per_op",
                "mma_m16n8k8_f16_f32_dep1_chain64_cycles_per_op",
                "pointer_chase_shared_shared_8kib_chain4096_cycles_per_op",
            ],
        )
        control = facts["control_iadd_dep_chain64_cycles_per_op"]
        self.assertEqual(control["category"], "sm_compute")
        self.assertIsNone(control["payload_bytes"])
        self.assertEqual(control["unit"], "cycles/op")
        self.assertEqual(control["measured_at"], datetime(2026, 12, 17, 5, 42, 4, tzinfo=UTC))
        self.assertIn("Synthetic 1 warp / 1 SM.", control["caveat"])
        self.assertIn("control note", control["caveat"])
        self.assertEqual(control["extra"]["p50_cycles"], 2081.0)
        self.assertEqual(control["extra"]["p95_cycles"], 2094.0)
        self.assertEqual(control["extra"]["ols_intercept"], 480.979)
        self.assertEqual(control["extra"]["commit"], "4f57459")
        self.assertEqual(control["extra"]["device_name"], "Quadro RTX 6000")
        self.assertEqual(control["extra"]["footprint"], {"nodes": 0, "sectors_32b": 0, "lines_128b": 0})
        pointer = facts["pointer_chase_shared_shared_8kib_chain4096_cycles_per_op"]
        self.assertEqual(pointer["category"], "sm_cache_dram")
        self.assertEqual(pointer["payload_bytes"], 8192)
        self.assertEqual(pointer["extra"]["footprint"]["sectors_32b"], 256)

    def test_parse_tsv_overrides_and_unverified(self):
        result = hw.parse_tsv_facts(
            self.path,
            host="stand-a",
            experiment_id="EXP-002",
            device="gpu0",
            category="custom",
            category_map={"custom": "sm_compute"},
            extra={"commit": "abc"},
            include_unverified=True,
        )
        self.assertEqual(result["parsed"], 4)
        self.assertEqual(result["skipped_invalid"], 1)
        self.assertTrue(all(fact["category"] == "custom" for fact in result["facts"]))
        self.assertTrue(any(fact["extra"]["verify_ok"] == 0 for fact in result["facts"]))


class FakeHwStore:
    def __init__(self):
        self.facts = {}
        self.ensured = False
        self.filters = None

    def ensure(self):
        self.ensured = True

    def count(self):
        self.ensure()
        return len(self.facts)

    def _key(self, fact):
        return (
            fact["host"],
            fact["experiment_id"],
            fact["category"],
            fact["metric"],
            fact["device"],
            fact["payload_bytes"],
            fact["measured_at"],
        )

    def upsert_facts(self, facts):
        self.ensure()
        counts = {"received": len(facts), "inserted": 0, "updated": 0, "unchanged": 0}
        for fact in facts:
            key = self._key(fact)
            if key not in self.facts:
                self.facts[key] = fact
                counts["inserted"] += 1
            elif self.facts[key] == fact:
                counts["unchanged"] += 1
            else:
                self.facts[key] = fact
                counts["updated"] += 1
        return counts

    def query_facts(self, filters=None):
        self.filters = filters or {}
        result = list(self.facts.values())
        for key, value in self.filters.items():
            if not value:
                continue
            if key == "experiment":
                result = [fact for fact in result if fact["experiment_id"] == value]
            elif key == "metric" and "%" in value:
                prefix = value.rstrip("%")
                result = [fact for fact in result if fact["metric"].startswith(prefix)]
            else:
                result = [fact for fact in result if fact.get(key) == value]
        return result


class ServiceRenderTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeHwStore()
        self.fact1 = hw.normalize_fact(sample_fact())
        self.fact2 = hw.normalize_fact(
            sample_fact(
                category="host_spec",
                metric="cpu_sockets",
                value=2,
                unit="count",
                device="host",
                payload_bytes=123,
                experiment_id="host-probe",
                measured_at="2026-12-17T20:55:00Z",
                source_ref="hw-docs/dumps/lscpu.txt",
                caveat="Dump caveat | with pipe",
                extra={"note": "x"},
            )
        )

    def test_put_import_json_and_idempotent_counts(self):
        result = hw.put_fact(self.store, sample_fact())
        self.assertEqual(result["inserted"], 1)
        self.assertEqual(result["fact"]["metric"], "mma_f16_dep1_cycles_per_op")
        again = hw.put_fact(self.store, sample_fact())
        self.assertEqual(again["unchanged"], 1)
        updated = hw.put_fact(self.store, sample_fact(value=15.0))
        self.assertEqual(updated["updated"], 1)
        bulk = hw.import_json(
            self.store,
            json.dumps([sample_fact(value=15.0), sample_fact(category="host_spec", metric="m2", unit="u")]),
        )
        self.assertEqual((bulk["parsed"], bulk["unchanged"], bulk["inserted"]), (2, 1, 1))

    def test_query_export_and_rendering(self):
        self.store.upsert_facts([self.fact1, self.fact2])
        all_facts = hw.query_facts(self.store)
        self.assertEqual(len(all_facts), 2)
        filtered = hw.query_facts(self.store, {"category": "Host Spec", "experiment": "host-probe"})
        self.assertEqual([fact["metric"] for fact in filtered], ["cpu_sockets"])
        self.assertEqual(self.store.filters["category"], "host_spec")
        wildcard = hw.query_facts(self.store, {"metric": "mma*"})
        self.assertEqual([fact["metric"] for fact in wildcard], ["mma_f16_dep1_cycles_per_op"])
        self.assertEqual(self.store.filters["metric"], "mma%")
        table = hw.render_table(all_facts)
        self.assertIn("HOST", table)
        self.assertIn("cpu_sockets", table)
        self.assertIn("mma_f16_dep1_cycles_per_op", table)
        tsv = hw.render_tsv(all_facts)
        self.assertEqual(tsv.splitlines()[0].split("\t")[:3], ["host", "category", "metric"])
        self.assertEqual(len(tsv.splitlines()), 3)
        query_json = json.loads(hw.render_json(all_facts))
        self.assertEqual(len(query_json), 2)
        export_json = json.loads(hw.export_facts(self.store, fmt="json"))
        self.assertEqual(export_json["count"], 2)
        self.assertEqual(export_json["by_category"], {"host_spec": 1, "sm_compute": 1})
        self.assertEqual(export_json["by_experiment"], {"EXP-005": 1, "host-probe": 1})
        markdown = hw.export_facts(self.store, fmt="markdown")
        self.assertIn("# Hardware facts summary", markdown)
        self.assertIn("| host_spec | 1 |", markdown)
        self.assertIn("Dump caveat \\| with pipe", markdown)
        with self.assertRaises(ValueError):
            hw.export_facts(self.store, fmt="xml")

    def test_init_and_open_hw_store_requires_postgres(self):
        result = hw.init_store(self.store)
        self.assertEqual(result["table"], "hw_facts")
        self.assertEqual(result["schema_version"], HW_SCHEMA_VERSION)
        with self.assertRaises(ValueError):
            open_hw_store(Settings(storage="sqlite"))

    def test_parse_tsv_summary_metrics_are_unique_per_row(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "summary.tsv"
            path.write_text(
                "category\tseries\tvariant\tvolume_name\tvolume_bytes\tchain_length\tverify_ok\t"
                "series_slope_cycles_per_op\tnotes\n"
                "pointer_chase\tshared\tshared_8KiB\tshared_8KiB\t8192\t4096\t1\t26\tnote\n"
                "pointer_chase\tshared\tshared_8KiB\tshared_8KiB\t8192\t16384\t1\t26\tnote\n",
                encoding="utf-8",
            )
            result = hw.parse_tsv_facts(path, host="stand-a", experiment_id="EXP-002", device="gpu0")
            self.assertEqual(result["parsed"], 2)
            self.assertEqual(len({fact["metric"] for fact in result["facts"]}), 2)


class CliParserTests(unittest.TestCase):
    def test_cli_help_and_parser(self):
        env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1")
        output = subprocess.check_output(
            [sys.executable, "-m", "infertop", "hw", "--help"], env=env, text=True, timeout=15
        )
        self.assertIn("import-tsv", output)
        parser = hw_cli.build_parser()
        args = parser.parse_args(["query", "--category", "gpu_spec", "--json"])
        self.assertEqual((args.command, args.category, args.json), ("query", "gpu_spec", True))
        args = parser.parse_args(["--storage", "postgres", "export", "--format", "json"])
        self.assertEqual((args.command, args.storage, args.format), ("export", "postgres", "json"))
        args = parser.parse_args(["import-tsv", "summary.tsv", "--host", "h", "--experiment", "E"])
        self.assertEqual((args.command, args.host, args.experiment_id), ("import-tsv", "h", "E"))
        with self.assertRaises(ValueError):
            hw_cli._parse_category_map(["bad"])


@unittest.skipUnless(PG_DSN, "set INFERTOP_TEST_PG_DSN to run PostgreSQL hw tests")
class HwPostgresTests(unittest.TestCase):
    def setUp(self):
        try:
            import psycopg
        except ImportError:
            self.skipTest("psycopg is not installed")
        self.psycopg = psycopg
        self.host = f"hw-test-{os.getpid()}"
        self.store = open_hw_store(Settings(storage="postgres", postgres_dsn=PG_DSN))

        def cleanup():
            with psycopg.connect(PG_DSN) as conn:
                conn.execute("DELETE FROM hw_facts WHERE host = %s", (self.host,))

        self.addCleanup(cleanup)

    def test_schema_upsert_update_query_and_idempotency(self):
        self.store.ensure()
        with self.psycopg.connect(PG_DSN) as conn:
            comment = conn.execute("SELECT obj_description('hw_facts'::regclass, 'pg_class')").fetchone()[0]
            self.assertIn(f"schema_version={HW_SCHEMA_VERSION}", comment)
        raw = sample_fact(host=self.host)
        first = hw.put_fact(self.store, raw)
        self.assertEqual(first["inserted"], 1)
        again = hw.put_fact(self.store, raw)
        self.assertEqual(again["unchanged"], 1)
        updated = hw.put_fact(self.store, {**raw, "value": 14.5})
        self.assertEqual(updated["updated"], 1)
        changed = hw.put_fact(self.store, {**raw, "payload_bytes": 4096})
        self.assertEqual(changed["inserted"], 1)
        rows = hw.query_facts(self.store, {"host": self.host, "category": "sm_compute"})
        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(row["value"] for row in rows), [14.5, 14.125])
        self.assertTrue(self.store.count() >= 2)


if __name__ == "__main__":
    unittest.main()
