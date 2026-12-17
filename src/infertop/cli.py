#!/usr/bin/env python3
"""Watch a run without starting, signalling or locking it."""

import argparse
import curses
import json
import os
import select
import shlex
import socket
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
from infertop import __version__, runtime  # noqa: E402
from infertop.config import default_data_dir, load_settings  # noqa: E402
from infertop.render import display  # noqa: E402
from infertop.render.theme import THEME_NAMES  # noqa: E402
from infertop.services import history, q4opt, twogpu  # noqa: E402
from infertop.services.monitor import REFRESH_SECONDS, Monitor  # noqa: E402
from infertop.sources import timeline as events  # noqa: E402


def changes(s):
    # Do not emit solely because elapsed times or wall clocks advanced.
    if s.get("state") == "idle":
        return dict(state=("idle", None), last_run=s.get("last_run"))
    liveness = s["liveness"]
    return dict(
        state=(s["state"], s["exit_code"]),
        stage=(s["stage"]["name"], s["completed"], s["upcoming"]),
        substep=s["substep"]["name"],
        counters=(s["counters"], s["stage_counters"]),
        errors=s["errors"],
        gpu=(s["gpu_status"], s["gpu"]),
        liveness=(
            liveness["leader"],
            liveness["log_mtime"],
            liveness["engine_mtime"],
            liveness["progress_mtime"],
            liveness["checkpoint_mtime"],
            [(p["pid"], p["state"]) for p in liveness["processes"]],
            (liveness["heartbeat_age_s"] or 0) > 45,
            (liveness["activity_age_s"] or 0) > 120,
        ),
    )


def _unavailable(error):
    detail = str(error).strip().splitlines()
    reason = f"{type(error).__name__}: {detail[0]}" if detail else type(error).__name__
    return f"History unavailable: {reason}"


def samples(session, history_view, stop, q4opt_view=None):
    refresh: float = 0.0
    data = {}
    while not stop.is_set():
        if time.monotonic() >= refresh:
            try:
                data = history_view(False)
            except Exception as error:
                data = {"error": _unavailable(error)}
            if q4opt_view is not None:
                try:
                    data["q4opt"] = q4opt_view()
                except Exception:
                    data["q4opt"] = {"records": [], "count": 0}
            refresh = time.monotonic() + 10
        snap = session.snapshot() if session else {}
        snap["history"] = data
        yield snap, session.tail if session else []
        stop.wait(REFRESH_SECONDS)


def remote_samples(ssh, stop):
    # One connection, no remote terminal. The pipe EOF stops the producer.
    proc = subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    if proc.stdin is None or proc.stdout is None:
        proc.terminate()
        return
    pending = bytearray()
    try:
        while not stop.is_set():
            if not select.select([proc.stdout], [], [], 0.1)[0]:
                continue
            block = proc.stdout.read(65536)
            if not block:
                return
            pending.extend(block)
            while b"\n" in pending:
                line, _, pending = pending.partition(b"\n")
                yield json.loads(line)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            proc.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            # Only our local SSH client, e.g. a stalled handshake.
            proc.terminate()
            proc.wait(timeout=0.5)


def _error_log_path():
    configured = os.getenv("INFERTOP_LOG")
    if configured:
        return Path(configured).expanduser()
    try:
        log_dir = runtime.settings().log_dir
    except Exception:
        log_dir = None
    if log_dir is not None:
        return Path(log_dir) / "error.log"
    return default_data_dir() / "logs" / "error.log"


def _fail(error):
    """Report the real cause (type + text) and log the full traceback."""
    log = _error_log_path()
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} argv={sys.argv[1:]!r} ===\n")
            traceback.print_exc(file=fh)
    except OSError:
        pass
    return f"infertop: {type(error).__name__}: {error} (details: {log}; try --plain)"


def main():
    argv = sys.argv[1:]
    if argv[:1] == ["hw"]:
        from infertop import hw_cli

        return hw_cli.main(argv[1:])
    parser = argparse.ArgumentParser(prog="infertop", description=__doc__)
    ingest = argv[:1] == ["ingest"]
    migrate_storage = argv[:1] == ["migrate-storage"]
    import_q4opt = argv[:1] == ["import-q4opt"]
    import_two_gpu = argv[:1] == ["import-two-gpu"]
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--history", action="store_true", help="inference trends and archived runs")
    parser.add_argument("--backfill", action="store_true", help="re-read every finished run (ingest)")
    parser.add_argument("--quality", action="store_true", help="quality (eval) history screen")
    parser.add_argument("--q4opt", action="store_true", help="q4opt panel benchmark summary screen")
    parser.add_argument("--q4opt-dir", metavar="PATH", help="q4opt sources directory for import-q4opt")
    parser.add_argument("--two-gpu-logs", metavar="PATH", help="two-GPU research logs directory for import-two-gpu")
    parser.add_argument("--two-gpu-bg", metavar="PATH", help="two-GPU bg run root for import-two-gpu")
    parser.add_argument(
        "--topology",
        choices=q4opt.TOPOLOGIES,
        help="summary/q4opt topology filter (1gpu, 2gpu-pcie-nop2p, 2gpu-nvlink)",
    )
    parser.add_argument("--gate-b", metavar="RUN_ID", help="ingest Gate B accuracy JSONs from a run as kind=eval")
    parser.add_argument("--manual", metavar="JSON", help="record documented metrics without a raw run (ingest)")
    parser.add_argument("--source", choices=sorted(history.history_parse.SOURCES))
    parser.add_argument("--hide-synthetic", action="store_true", help="hide synthetic results from history")
    parser.add_argument("--include-synthetic", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--protocol-series", action="store_true", help="show exact-protocol series")
    parser.add_argument("--compare", metavar="RUN_ID", help="compare selected history run with an older run")
    parser.add_argument("--details", action="store_true", help="show run paths and protocol details in --plain history")
    view_mode = parser.add_mutually_exclusive_group()
    view_mode.add_argument("--summary", action="store_true", help="history: compact per-quant summary (default)")
    view_mode.add_argument("--detailed", action="store_true", help="history: detailed measurement table")
    parser.add_argument(
        "--summary-ple",
        choices=history.SUMMARY_PLE_CHOICES,
        default="iq4_nl",
        help="history summary: PLE measurement (default iq4_nl, or all rows)",
    )
    parser.add_argument(
        "--prompt-min",
        type=int,
        choices=(0, 2000, 4096),
        default=2000,
        help="history detailed: minimum prompt length (default 2000)",
    )
    parser.add_argument("--changed-only", action="store_true", help="history detailed: only rows with nonzero delta")
    parser.add_argument("--show-legacy", action="store_true", help="history detailed: include legacy/incompatible rows")
    parser.add_argument(
        "--summary-protocol",
        metavar="NAME",
        help="history summary: protocol filter (default: panel-engine_rc5-v1 if present)",
    )
    parser.add_argument("--no-glossary", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--help-legend", action="store_true", help="print full history help/legend in plain mode")
    parser.add_argument("--width", type=int, default=124, help="line width for --plain output")
    parser.add_argument("--config", metavar="PATH", help="TOML config file")
    parser.add_argument("--profile", metavar="NAME", help="profile name from config")
    parser.add_argument("--root", metavar="PATH", help="directory containing run folders")
    parser.add_argument("--db", "--history-db", dest="db", metavar="PATH", help="SQLite history database path")
    parser.add_argument("--lang", metavar="LANG", help="UI language (en, ru)")
    parser.add_argument("--theme", choices=THEME_NAMES, help="TUI color theme")
    parser.add_argument("--ssh-host", metavar="HOST", help="SSH host for remote runs")
    parser.add_argument("--ssh-command", metavar="CMD", help="remote infertop command")
    parser.add_argument("--work-dir", metavar="PATH", help="allowed base directory for run scripts")
    parser.add_argument("--data-dir", metavar="PATH", help="base directory for infertop data and default history")
    parser.add_argument("--log-dir", metavar="PATH", help="directory for infertop logs")
    parser.add_argument("--storage", choices=("sqlite", "postgres"), help="history storage backend")
    parser.add_argument(
        "--postgres-dsn", metavar="DSN", help="PostgreSQL DSN without password (use ~/.pgpass/PGPASSWORD)"
    )
    parser.add_argument("--postgres-service", metavar="NAME", help="libpq service name from pg_service.conf")
    parser.add_argument(
        "--from", dest="from_spec", metavar="SPEC", help="migrate-storage source (sqlite:PATH or postgres)"
    )
    parser.add_argument(
        "--to", dest="to_spec", metavar="SPEC", help="migrate-storage target (sqlite:PATH or postgres)"
    )
    parser.add_argument("--base-only", action="store_true", help="history: show only base-model generic quants")
    parser.add_argument("--kind", choices=sorted(history.history_parse.KINDS))
    for field in ("model", "quant", "ple", "mode"):
        parser.add_argument("--" + field)
    parser.add_argument("--prompt-len", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--json", action="store_true", help="one JSON object")
    modes.add_argument("--jsonl", action="store_true", help="change stream with --follow")
    modes.add_argument("--plain", action="store_true", help="text without curses")
    parser.add_argument("--follow", action="store_true", help="follow JSONL or plain until exit")
    parser.add_argument("--no-gpu", action="store_true", help="disable nvidia-smi")
    parser.add_argument("--local", action="store_true", help="never forward via SSH")
    parser.add_argument("--feed", action="store_true", help=argparse.SUPPRESS)
    parser.epilog = (
        "infertop ingest [RUN_ID] [--backfill] stores completed runs; "
        "infertop import-q4opt imports q4opt panel results; "
        "infertop import-two-gpu imports two-GPU research cells (topology-aware); "
        "infertop hw init|put|import-tsv|import-json|query|export manages hardware facts; "
        "infertop migrate-storage --from sqlite:PATH --to postgres copies history"
    )
    args = parser.parse_args(
        argv[1:] if (ingest or migrate_storage or import_q4opt or import_two_gpu) else argv
    )
    overrides = {
        "root": Path(args.root).expanduser() if args.root else None,
        "db": Path(args.db).expanduser() if args.db else None,
        "data_dir": Path(args.data_dir).expanduser() if args.data_dir else None,
        "log_dir": Path(args.log_dir).expanduser() if args.log_dir else None,
        "work_dir": Path(args.work_dir).expanduser() if args.work_dir else None,
        "profile": args.profile,
        "lang": args.lang,
        "theme": args.theme,
        "ssh_host": args.ssh_host,
        "ssh_command": args.ssh_command,
        "storage": args.storage,
        "postgres_dsn": args.postgres_dsn,
        "postgres_service": args.postgres_service,
    }
    try:
        settings = runtime.configure(load_settings(config_file=args.config, overrides=overrides))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if any(value and not events.ID.fullmatch(value) for value in (args.run_id, args.compare)):
        parser.error("invalid run ID")
    if not 40 <= args.width <= 400:
        parser.error("--width must be between 40 and 400")
    if args.help_legend:
        print("\n".join("".join(txt for txt, _ in row) for row in display.help_lines(args.width)))
        return
    if migrate_storage:
        if not args.from_spec or not args.to_spec:
            parser.error("migrate-storage requires --from and --to")
        try:
            result = history.migrate_storage(args.from_spec, args.to_spec, settings)
        except Exception as error:
            parser.error(str(error))
        print(history.encoded(result))
        return
    if import_q4opt:
        q4opt_root = (
            Path(args.q4opt_dir).expanduser()
            if args.q4opt_dir
            else settings.root / "q4opt"
            if settings.root is not None
            else None
        )
        if q4opt_root is None:
            parser.error("import-q4opt requires --q4opt-dir, --root or a configured root")
        try:
            storage = history.open_storage(settings, db=Path(args.db).expanduser() if args.db else None)
            result = q4opt.import_dir(q4opt_root, storage)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(history.encoded(result))
        return
    if import_two_gpu:
        logs_dir = Path(args.two_gpu_logs).expanduser() if args.two_gpu_logs else None
        bg_dir = Path(args.two_gpu_bg).expanduser() if args.two_gpu_bg else None
        if logs_dir is None and bg_dir is None:
            parser.error("import-two-gpu requires --two-gpu-logs and/or --two-gpu-bg")
        try:
            storage = history.open_storage(settings, db=Path(args.db).expanduser() if args.db else None)
            result = twogpu.import_dir(logs_dir, bg_dir, storage)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(history.encoded(result))
        return
    if args.include_synthetic and args.hide_synthetic:
        parser.error("use either --hide-synthetic or --include-synthetic")
    if args.jsonl != args.follow and not (args.follow and args.plain):
        parser.error("use --follow --jsonl or --follow --plain")
    detailed_mode = args.detailed or (args.details and not args.summary)
    summary_ple = args.summary_ple
    if args.history and not detailed_mode and args.ple and args.ple.lower() in history.SUMMARY_PLE_CHOICES:
        summary_ple = args.ple.lower()
        args.ple = None
    filters = {
        field: getattr(args, field)
        for field in ("kind", "model", "quant", "ple", "mode", "prompt_len", "source")
        if getattr(args, field) is not None
    }
    filters = {field: value.lower() if isinstance(value, str) else value for field, value in filters.items()}
    if args.backfill and not ingest:
        parser.error("--backfill requires ingest")
    if args.gate_b and not ingest:
        parser.error("--gate-b requires ingest")
    if args.manual and (not ingest or args.backfill or args.run_id):
        parser.error("--manual requires ingest without --backfill or a run ID")
    if args.compare and not args.run_id:
        parser.error("--compare requires the selected run ID")
    if (args.history or args.quality or args.q4opt or ingest) and args.follow:
        parser.error("--follow requires a live monitor")
    interactive = (
        not (ingest or args.json or args.jsonl or args.plain or args.feed)
        and sys.stdin.isatty()
        and sys.stdout.isatty()
        and os.getenv("TERM") not in (None, "dumb")
    )
    root = settings.root
    if root is None:
        parser.error("--root or config root is required")
    local = (root / args.run_id / "meta.json").is_file() if args.run_id else any(root.glob("*/meta.json"))
    hostname = socket.gethostname().split(".")[0]
    local_host = bool(settings.local_hostname and hostname == settings.local_hostname)
    if settings.ssh_host and not (args.local or local or local_host):
        remote_args = ["ingest", "--local", *argv[1:]] if ingest else ["--local", *argv]
        if interactive:
            remote_args.insert(0, "--feed")
        command = settings.ssh_command.strip()
        if command.startswith("exec "):
            command = command[5:].strip()
        remote = "exec " + command + " " + shlex.join(remote_args)
        ssh = [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=5",
            "-oServerAliveInterval=10",
            "-oServerAliveCountMax=3",
            "--",
            settings.ssh_host,
            remote,
        ]
        if interactive:
            return curses.wrapper(
                lambda win: display.tui(
                    win,
                    lambda stop: remote_samples(ssh, stop),
                    args.history,
                    initial_page=4 if args.quality else None,
                    initial_base_only=args.base_only,
                    initial_summary=not detailed_mode,
                    initial_prompt_min=args.prompt_min,
                    initial_changed_only=args.changed_only,
                    initial_show_legacy=args.show_legacy,
                    initial_summary_ple=summary_ple,
                    initial_glossary=not args.no_glossary,
                    initial_summary_protocol=args.summary_protocol,
                    initial_summary_topology=args.topology,
                )
            )
        os.execvp("ssh", ssh)
    try:
        db = history.open_storage(settings, db=Path(args.db).expanduser() if args.db else None)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if args.manual:
        try:
            print(history.encoded(history.ingest_manual(root, db, Path(args.manual).expanduser())))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if ingest:
        if args.gate_b:
            if not events.ID.fullmatch(args.gate_b):
                parser.error("invalid run ID")
            print(history.encoded(history.ingest_gate_b(root, db, args.gate_b)))
            return
        result = history.ingest(root, db, args.run_id, args.backfill or bool(args.run_id))
        if args.run_id and not result["finished"]:
            parser.error("no finished run with that ID")
        print(history.encoded(result))
        return

    def history_view(include_runs):
        return history.snapshot(
            root,
            db,
            args.run_id,
            args.compare,
            filters,
            include_runs,
            view="protocol" if args.protocol_series else "project",
            include_synthetic=not args.hide_synthetic,
        )

    if args.q4opt and not (interactive or args.feed):
        data = q4opt.load(db, topology=args.topology)
        if args.json:
            print(history.encoded(data))
        else:
            lines = display.q4opt_lines(data, args.width)
            print("\n".join("".join(txt for txt, _ in row) for row in lines))
        return

    if args.quality and not (interactive or args.feed):
        data = history_view(False)
        if args.json:
            print(history.encoded(data))
        else:
            lines = display.quality_lines(data.get("quality", {}), args.width)
            print("\n".join("".join(txt for txt, _ in row) for row in lines))
        return

    if args.history and not (interactive or args.feed):
        data = history_view(args.json)
        if args.json:
            print(history.encoded(data))
        else:
            lines = display.history_lines(
                data,
                args.width,
                details=args.details,
                base_only=args.base_only,
                summary=not detailed_mode,
                prompt_min=args.prompt_min,
                changed_only=args.changed_only,
                show_legacy=args.show_legacy,
                summary_ple=summary_ple,
                glossary=not args.no_glossary,
                summary_protocol=args.summary_protocol,
                summary_topology=args.topology,
            )
            print("\n".join("".join(txt for txt, _ in row) for row in lines))
        return

    session = (
        None if args.history else Monitor(root, args.run_id, not args.no_gpu, follow_latest=interactive or args.feed)
    )

    def q4opt_view():
        return q4opt.load(db, topology=args.topology)

    if interactive:
        return curses.wrapper(
            lambda win: display.tui(
                win,
                lambda stop: samples(session, history_view, stop, q4opt_view),
                args.history,
                initial_page=5 if args.q4opt else 4 if args.quality else None,
                initial_base_only=args.base_only,
                initial_summary=not detailed_mode,
                initial_prompt_min=args.prompt_min,
                initial_changed_only=args.changed_only,
                initial_show_legacy=args.show_legacy,
                initial_summary_ple=summary_ple,
                initial_glossary=not args.no_glossary,
                initial_summary_protocol=args.summary_protocol,
                initial_summary_topology=args.topology,
            )
        )
    if args.feed:

        class FeedStop:
            def is_set(self):
                return bool(select.select([sys.stdin], [], [], 0)[0])

            def wait(self, seconds):
                select.select([sys.stdin], [], [], seconds)

        for sample in samples(session, history_view, FeedStop(), q4opt_view):
            print(history.encoded(sample), flush=True)
        return
    if session is None:
        return
    previous: dict[str, Any] = {}
    last: float = 0.0
    while True:
        s = session.snapshot()
        if args.json or args.jsonl:
            current = changes(s)
            changed = [key for key, value in current.items() if previous.get(key) != value]
            if changed or time.monotonic() - last >= 30:
                if args.jsonl:
                    s["event"] = "snapshot" if not previous else "change" if changed else "heartbeat"
                    s["changed"] = changed
                print(json.dumps(s, separators=(",", ":"), allow_nan=False), flush=True)
                previous, last = current, time.monotonic()
        else:
            print(display.plain(s, session.tail, args.width), flush=True)
        if not args.follow or s["state"] != "running":
            break
        time.sleep(REFRESH_SECONDS)


def entry():
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    except sqlite3.Error as error:
        sys.exit(_fail(error))
    except Exception as error:  # report any failure; never a bare traceback/exit
        sys.exit(_fail(error))


if __name__ == "__main__":
    entry()
