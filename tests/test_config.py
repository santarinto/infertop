"""Configuration, env and optional-profile tests."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from infertop import i18n, runtime
from infertop.config import Settings, load_settings
from infertop.locales.ru import CATALOG

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SRC = ROOT / "src"


def cli_cmd(*args):
    return [sys.executable, "-m", "infertop", *args]


def cli_env(env=None):
    result = dict(os.environ if env is None else env)
    path = str(SRC)
    if result.get("PYTHONPATH"):
        path += os.pathsep + result["PYTHONPATH"]
    result["PYTHONPATH"] = path
    return result


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.addCleanup(runtime.reset)

    def test_toml_env_and_cli_precedence(self):
        config = self.home / "config.toml"
        config.write_text(
            "\n".join(
                (
                    'profile = "q4sm"',
                    f'root = "{self.home / "runs"}"',
                    f'db = "{self.home / "custom.db"}"',
                    'lang = "ru"',
                    "[ssh]",
                    'host = "bench-node"',
                    'command = "~/bin/infertop"',
                    'local_hostname = "workstation"',
                )
            )
        )
        settings = load_settings(config_file=str(config), env={})
        self.assertEqual(settings.root, self.home / "runs")
        self.assertEqual(settings.db, self.home / "custom.db")
        self.assertEqual(settings.profile, "q4sm")
        self.assertEqual(settings.lang, "ru")
        self.assertEqual(settings.ssh_host, "bench-node")
        self.assertEqual(settings.ssh_command, "~/bin/infertop")
        self.assertEqual(settings.local_hostname, "workstation")
        env = {
            "INFERTOP_ROOT": str(self.home / "env-runs"),
            "INFERTOP_DB": str(self.home / "env.db"),
            "INFERTOP_LANG": "en",
            "INFERTOP_SSH_HOST": "env-node",
        }
        settings = load_settings(config_file=str(config), env=env)
        self.assertEqual(settings.root, self.home / "env-runs")
        self.assertEqual(settings.db, self.home / "env.db")
        self.assertEqual(settings.lang, "en")
        self.assertEqual(settings.ssh_host, "env-node")
        overrides = {
            "root": self.home / "cli-runs",
            "db": self.home / "cli.db",
            "profile": "generic",
            "lang": "en",
        }
        settings = load_settings(config_file=str(config), env=env, overrides=overrides)
        self.assertEqual(settings.root, self.home / "cli-runs")
        self.assertEqual(settings.db, self.home / "cli.db")
        self.assertEqual(settings.profile, "generic")

    def test_q4sm_profile_is_optional(self):
        generic = load_settings(env={"HOME": str(self.home)})
        self.assertIsNone(generic.root)
        self.assertIsNone(generic.db)
        with patch.dict(os.environ, {"HOME": str(self.home)}):
            q4sm = runtime.configure(load_settings(env={"HOME": str(self.home), "INFERTOP_PROFILE": "q4sm"}))
            self.assertEqual(q4sm.root, self.home / "work/q4sm/bg")
            self.assertEqual(q4sm.db, self.home / "work/q4sm/runmon.db")
            self.assertEqual(q4sm.work_dir, self.home / "work")
        with self.assertRaises(ValueError):
            runtime.configure(Settings(profile="missing"))

    def test_version_flag(self):
        env = cli_env({"HOME": str(self.home)})
        out = subprocess.check_output(cli_cmd("--version"), env=env, text=True, timeout=15)
        self.assertEqual(out.strip(), "infertop 0.1.0")

    def test_language_switch_and_cli_flag(self):
        self.assertEqual(i18n.get_lang(), "en")
        source = "No active run, waiting for a new one"
        self.assertEqual(i18n.tr(source), source)
        runtime.configure(Settings(lang="ru"))
        self.assertEqual(i18n.get_lang(), "ru")
        self.assertEqual(i18n.tr(source), CATALOG[source])
        runtime.reset()
        self.assertEqual(i18n.get_lang(), "en")
        runtime.configure(Settings(lang="en"))
        env = cli_env({"HOME": str(self.home)})
        out = subprocess.check_output(
            cli_cmd("--lang", "ru", "--help-legend", "--width", "200"),
            env=env,
            text=True,
            timeout=15,
        )
        self.assertIn(CATALOG["QUANT NOTATION"], out)
        self.assertIn(CATALOG["KEY BINDINGS"], out)
        config = self.home / "ru.toml"
        config.write_text('lang = "ru"\n')
        configured = subprocess.check_output(
            cli_cmd("--config", str(config), "--help-legend", "--width", "200"),
            env=env,
            text=True,
            timeout=15,
        )
        self.assertIn(CATALOG["COLUMNS AND SYMBOLS"], configured)

    def test_generic_cli_works_with_explicit_paths(self):
        root = self.home / "runs"
        run = root / "plain-run"
        run.mkdir(parents=True)
        (run / "meta.json").write_text(
            json.dumps({"run_id": "plain-run", "start_ts": "2026-01-02T00:00:00+00:00", "status": "done"})
        )
        (run / "results.tsv").write_text(
            "repeat\tprefill_tps\tdecode_tps\tstatus\n1\t120.0\t42.0\tok\n"
        )
        (run / "infertop-protocol.json").write_text(
            json.dumps(
                {
                    "kind": "bench",
                    "model": "Model-A",
                    "quant": "Q4_K_M",
                    "protocol": {
                        "kv": "int8",
                        "max_seq": 4096,
                        "embed_uva": False,
                        "mode": "nospec",
                        "prompt_source": "real",
                        "prompt_len": 2052,
                        "binary_sha": "a" * 64,
                        "commit": "b" * 40,
                        "max_new": 32,
                        "ple": "iq4_nl",
                        "execution": "graphed",
                        "flags": {"seed": 1},
                        "temp": 0,
                    },
                }
            )
        )
        db = self.home / "history.db"
        env = cli_env({"HOME": str(self.home), "INFERTOP_PROFILE": ""})
        env.pop("INFERTOP_PROFILE", None)
        result = subprocess.run(
            cli_cmd(
                "ingest",
                "--local",
                "--root",
                str(root),
                "--db",
                str(db),
            ),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["updated"], 1)
        history = subprocess.check_output(
            cli_cmd(
                "--history",
                "--plain",
                "--detailed",
                "--show-legacy",
                "--width",
                "160",
                "--local",
                "--root",
                str(root),
                "--db",
                str(db),
            ),
            env=env,
            text=True,
            timeout=15,
        )
        self.assertIn("plain-run", history)
        self.assertTrue(db.is_file())


if __name__ == "__main__":
    unittest.main()
