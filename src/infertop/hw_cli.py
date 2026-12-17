"""CLI for structured hardware microbenchmark facts (infertop hw ...)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from infertop import runtime
from infertop.config import load_settings
from infertop.services import hw as hw_service
from infertop.storage.hw import open_hw_store


def _add_common(parser: argparse.ArgumentParser, *, suppress: bool = False) -> None:
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument("--config", metavar="PATH", default=default, help="TOML config file")
    parser.add_argument("--profile", metavar="NAME", default=default, help="profile name from config")
    parser.add_argument("--root", metavar="PATH", default=default, help="directory containing run folders")
    parser.add_argument("--db", "--history-db", dest="db", metavar="PATH", default=default, help="SQLite history path")
    parser.add_argument("--data-dir", metavar="PATH", default=default, help="infertop data directory")
    parser.add_argument("--log-dir", metavar="PATH", default=default, help="infertop log directory")
    parser.add_argument("--work-dir", metavar="PATH", default=default, help="workspace base directory")
    parser.add_argument("--storage", choices=("sqlite", "postgres"), default=default, help="storage backend")
    parser.add_argument("--postgres-dsn", metavar="DSN", default=default, help="PostgreSQL DSN without credentials")
    parser.add_argument("--postgres-service", metavar="NAME", default=default, help="libpq service name")
    parser.add_argument("--lang", metavar="LANG", default=default, help="UI language")
    parser.add_argument("--theme", metavar="NAME", default=default, help="TUI color theme")


def _common_subcommand(subparsers, name: str, help_text: str) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(name, help=help_text, description=help_text)
    _add_common(parser, suppress=True)
    return parser


def _add_query_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", metavar="HOST", help="filter by host/stand")
    parser.add_argument("--category", metavar="CATEGORY", help="filter by category")
    parser.add_argument("--metric", metavar="METRIC", help="filter by metric (exact, or * / %% wildcard)")
    parser.add_argument("--experiment", metavar="ID", help="filter by experiment_id")
    parser.add_argument("--device", metavar="DEVICE", help="filter by device/scope")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="infertop hw",
        description="Write, import, query and export structured hardware microbenchmark facts in PostgreSQL.",
    )
    _add_common(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _common_subcommand(subparsers, "init", "create/ensure the PostgreSQL hw_facts schema")

    put = _common_subcommand(subparsers, "put", "upsert one fact from flags or JSON stdin/file")
    put.add_argument("input", nargs="?", metavar="PATH", help="JSON fact file, or - for stdin")
    put.add_argument("--host", metavar="HOST")
    put.add_argument("--category", metavar="CATEGORY")
    put.add_argument("--metric", metavar="METRIC")
    put.add_argument("--value", metavar="NUMBER")
    put.add_argument("--unit", metavar="UNIT")
    put.add_argument("--device", metavar="DEVICE")
    put.add_argument("--payload-bytes", type=int, metavar="N")
    put.add_argument("--experiment", dest="experiment_id", metavar="ID")
    put.add_argument("--measured-at", metavar="ISO8601")
    put.add_argument("--source-ref", metavar="REF")
    put.add_argument("--caveat", metavar="TEXT")
    put.add_argument("--extra", metavar="JSON", help="JSON object stored in extra")

    import_tsv = _common_subcommand(subparsers, "import-tsv", "import a summary.tsv microbenchmark table")
    import_tsv.add_argument("path", type=Path, metavar="PATH")
    import_tsv.add_argument("--host", required=True, metavar="HOST")
    import_tsv.add_argument("--experiment", required=True, dest="experiment_id", metavar="ID")
    import_tsv.add_argument("--device", default="", metavar="DEVICE")
    import_tsv.add_argument("--measured-at", metavar="ISO8601")
    import_tsv.add_argument("--source-ref", metavar="REF")
    import_tsv.add_argument("--commit", metavar="REF", help="commit hash/ref recorded in extra")
    import_tsv.add_argument("--caveat", default="", metavar="TEXT")
    import_tsv.add_argument("--category", metavar="CATEGORY", help="override category for every row")
    import_tsv.add_argument(
        "--category-map",
        action="append",
        default=[],
        metavar="FROM=TO",
        help="map a TSV category to a hw_facts category (repeatable)",
    )
    import_tsv.add_argument("--value-column", metavar="COLUMN")
    import_tsv.add_argument("--unit", default="cycles/op", metavar="UNIT")
    import_tsv.add_argument("--extra", metavar="JSON", help="JSON object merged into every row extra")
    import_tsv.add_argument("--include-unverified", action="store_true")

    import_json = _common_subcommand(subparsers, "import-json", "bulk upsert JSON/JSONL facts")
    import_json.add_argument("path", nargs="?", default="-", metavar="PATH", help="JSON/JSONL file, or - for stdin")

    query = _common_subcommand(subparsers, "query", "query facts as table, JSON or TSV")
    _add_query_filters(query)
    output = query.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="output a JSON array")
    output.add_argument("--tsv", action="store_true", help="output tab-separated values")

    export = _common_subcommand(subparsers, "export", "export a JSON or Markdown summary")
    _add_query_filters(export)
    export.add_argument("--format", choices=("json", "markdown"), default="markdown")
    export.add_argument("--json", dest="json_alias", action="store_true", help="alias for --format json")
    export.add_argument("--output", metavar="PATH", help="write output to a file instead of stdout")
    return parser


def _settings(parser: argparse.ArgumentParser, args: argparse.Namespace):
    def path_attr(name: str) -> Path | None:
        value = getattr(args, name, None)
        return Path(value).expanduser() if value else None

    overrides = {
        "root": path_attr("root"),
        "db": path_attr("db"),
        "data_dir": path_attr("data_dir"),
        "log_dir": path_attr("log_dir"),
        "work_dir": path_attr("work_dir"),
        "profile": getattr(args, "profile", None),
        "lang": getattr(args, "lang", None),
        "theme": getattr(args, "theme", None),
        "storage": getattr(args, "storage", None),
        "postgres_dsn": getattr(args, "postgres_dsn", None),
        "postgres_service": getattr(args, "postgres_service", None),
    }
    try:
        return runtime.configure(load_settings(config_file=getattr(args, "config", None), overrides=overrides))
    except (OSError, ValueError) as error:
        parser.error(str(error))


def _read_text(path: str | None) -> str:
    if path in (None, "-"):
        if sys.stdin.isatty():
            raise ValueError("expected JSON on stdin or a file path")
        return sys.stdin.read()
    return Path(path).expanduser().read_text(encoding="utf-8")


def _json_object(text: str, label: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid {label} JSON: {error.msg}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _parse_category_map(values: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"--category-map expects FROM=TO, got {item!r}")
        source, target = item.split("=", 1)
        if not source.strip() or not target.strip():
            raise ValueError(f"--category-map expects FROM=TO, got {item!r}")
        mapping[source.strip()] = target.strip()
    return mapping


def _put_raw(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, Any]:
    flag_names = ("host", "category", "metric", "value", "unit", "device", "experiment_id", "source_ref")
    has_flags = any(getattr(args, name) is not None for name in flag_names) or args.payload_bytes is not None
    raw: dict[str, Any] = {}
    if args.input is not None:
        raw = _json_object(_read_text(args.input), "put input")
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
        if text.strip():
            raw = _json_object(text, "put input")
    if not raw and not has_flags:
        parser.error("put requires fact flags or JSON on stdin/file")
    overrides = {
        "host": args.host,
        "category": args.category,
        "metric": args.metric,
        "value": args.value,
        "unit": args.unit,
        "device": args.device,
        "payload_bytes": args.payload_bytes,
        "experiment_id": args.experiment_id,
        "measured_at": args.measured_at,
        "source_ref": args.source_ref,
        "caveat": args.caveat,
    }
    for key, value in overrides.items():
        if value is not None:
            raw[key] = value
    if args.extra is not None:
        raw["extra"] = _json_object(args.extra, "--extra")
    return raw


def _query_filters(args: argparse.Namespace) -> dict[str, str | None]:
    return {
        "host": args.host,
        "category": args.category,
        "metric": args.metric,
        "experiment": args.experiment,
        "device": args.device,
    }


def _handle_query(args: argparse.Namespace, store) -> None:
    facts = hw_service.query_facts(store, _query_filters(args))
    if args.json:
        print(hw_service.render_json(facts))
    elif args.tsv:
        print(hw_service.render_tsv(facts))
    else:
        print(hw_service.render_table(facts))


def _handle_export(args: argparse.Namespace, store) -> None:
    fmt = "json" if args.json_alias else args.format
    text = hw_service.export_facts(store, _query_filters(args), fmt)
    if args.output:
        Path(args.output).expanduser().write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = _settings(parser, args)
    try:
        store = open_hw_store(settings)
        if args.command == "init":
            print(json.dumps(hw_service.init_store(store), sort_keys=True, indent=2))
        elif args.command == "put":
            result = hw_service.put_fact(store, _put_raw(parser, args))
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        elif args.command == "import-tsv":
            extra = _json_object(args.extra, "--extra") if args.extra else {}
            result = hw_service.import_tsv(
                store,
                args.path,
                host=args.host,
                experiment_id=args.experiment_id,
                device=args.device,
                measured_at=args.measured_at,
                source_ref=args.source_ref,
                commit=args.commit,
                caveat=args.caveat,
                category=args.category,
                category_map=_parse_category_map(args.category_map),
                value_column=args.value_column,
                unit=args.unit,
                extra=extra,
                include_unverified=args.include_unverified,
            )
            print(json.dumps(result, sort_keys=True, indent=2))
        elif args.command == "import-json":
            result = hw_service.import_json(store, _read_text(args.path))
            print(json.dumps(result, sort_keys=True, indent=2))
        elif args.command == "query":
            _handle_query(args, store)
        elif args.command == "export":
            _handle_export(args, store)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
