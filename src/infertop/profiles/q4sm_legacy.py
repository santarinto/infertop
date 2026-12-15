"""Read known pre-infertop benchmark archives. The run's source path stays relative to bg."""

import json
import logging
import re
from collections import defaultdict
from datetime import UTC, datetime

from infertop.profiles import q4sm as profile
from infertop.sources import history_parse as parse
from infertop.sources import timeline as events

logger = logging.getLogger(__name__)
S1 = "runs/20261211T004826Z-4553ca0f9b92/build/s1-results.json"
PAIRED = "q4sm-32/runs/bench1"
PACKS = {
    "cyber_q4km": "cyber-q4_k_m",
    "gsq_iq3xxs": profile.IQ3_PACK,
    "ud_iq2xs": "ud-iq2_xs",
    "ud_iq4xs": "ud-iq4_xs",
    "ud_q4_k_xl": "ud-q4_k_xl",
    "ud_q5_k_xl": "ud-q5_k_xl",
    "ud_q6_k": "ud-q6_k",
}
SWEEPS = (
    ("q4sm33", "runs/q4sm33-sweep", "d9cc1ed856c099d61021d447bec24556a8b440e2"),
    ("q4sm35", "q4sm-35", "61e86ec82ccd046cbb833f1eba08a3c255575895"),
)


def point(root, path, defaults, row, phase="measured"):
    source_path = "../" + path.relative_to(root).as_posix()
    return parse.measurement("bench", "legacy", source_path, defaults, row, phase)


def record(root, path, name, rows, started, settings):
    _, updated = events.read(path, 1)
    if updated is None or not rows:
        return None
    return dict(
        run_id=name,
        kind="bench",
        status="done",
        source="legacy",
        source_path="../" + path.relative_to(root).as_posix(),
        started_at=datetime.fromtimestamp(started or updated, UTC).isoformat(),
        started=started or updated,
        finished_at=updated,
        exit_code=0,
        protocol=parse.protocol(settings),
        gate_stages=[],
        verifications=[],
        measurements=rows,
    )


def s1(root):
    path = root / S1
    if not path.is_file():
        return
    try:
        receipt = json.loads(parse.text(path))
        timestamp = events.timestamp(receipt["utc"])
        settings = {
            **receipt["parameters"],
            "binary_sha": receipt["engine_sha256"],
            "commit": receipt["source_sha"],
            "model": profile.MAIN_MODEL,
            "quant": profile.IQ3_PACK,
            "ple": "iq4_nl",
            "flags": {"engine": "strata", "prompt_set": "s1-board", "serve_stdin": True, "seed": 42, "stop_ids": -1},
        }
        rows = [
            point(
                root,
                path,
                settings,
                dict(
                    prompt_len=row["prompt_tokens"],
                    prompt_source="real" if row["name"] in ("hello", "code", "json") else "synthetic",
                    repeat=f"{row['process']}-{row['repeat']}",
                    decode_tps=row["decode_tok_s"],
                    prefill_tps=row["prefill_tok_s"],
                    ttft_s=row["observed_ttft_s"],
                    ntokens=row["generated_tokens"],
                ),
            )
            for row in receipt["runs"]
        ]
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as error:
        logger.warning("skipping legacy receipt %s: %s: %s", path.name, type(error).__name__, error)
        return
    if item := record(root, path, "archive-s1-4553ca0", rows, timestamp, settings):
        yield item


def paired(root):
    folder = root / PAIRED
    binary = parse.archived_sha(root / "q4sm-32/build/engine_sm75")
    driver = parse.text(folder.parent / "bench1-driver.log")
    successful = set(re.findall(r"(?m)^(\S+) rc=0(?: |$)", driver))
    groups = defaultdict(list)
    for path in sorted(folder.glob("*.log")):
        name = path.stem
        match = re.fullmatch(r"(cur|cand)(-dp4a)?-(nospec|df)-(\d+)", name)
        if match and name in successful:
            groups[match.groups()[:3]].append((path, match[4]))
    for (pack, dp4a, mode), files in groups.items():
        quant = profile.IQ3_PACK if pack == "cur" else "ud-iq4_xs"
        defaults = dict(
            model=profile.MAIN_MODEL,
            quant=quant,
            binary_sha=binary,
            ple="iq4_nl",
            temp=0,
            max_new=33,
            flags={
                "engine": "strata",
                "prompt_set": "s1-board+2116",
                "matmul": "dp4a" if dp4a else "s8tc",
                "stop_ids": -1,
            },
        )
        rows = []
        stamps = []
        for path, repeat in files:
            raw, updated = events.read(path, limit=None)
            if updated is None:
                continue
            stamps.append((updated, path))
            for row in parse.engine_rows(raw):
                length = row["prompt_len"]
                if length not in (*profile.BOARD_LENGTHS, 2116):
                    continue
                rows.append(
                    point(
                        root,
                        path,
                        defaults,
                        dict(row, repeat=repeat, prompt_source="synthetic" if length == 2116 else "real"),
                    )
                )
        if stamps:
            start, first = min(stamps)
            if item := record(root, first, f"archive-q4sm32-{pack}{dp4a or ''}-{mode}", rows, start, defaults):
                yield item


def early_speed(root):
    base = root / "q4sm-32"
    builds = {}
    for location, driver in (("pr15speed", "pr15speed-driver2.log"), ("hybridshort", "hybridshort-driver.log")):
        successful = re.findall(r"(?m)^([a-z0-9-]+) rc=0$", parse.text(base / "runs" / driver))
        if not successful:
            continue
        for name in successful:
            path = base / "runs" / location / f"{name}.log"
            is_hybrid_sweep = location == "hybridshort"
            binary = (
                "engine_main5381_sm75"
                if is_hybrid_sweep
                else "engine_pr15_sm75"
                if name.startswith("pr15-")
                else "engine_sm75"
            )
            if binary not in builds:
                builds[binary] = parse.archived_sha(base / "build" / binary)
            flags = {
                "engine": "strata",
                "prompt_set": "s1-board+long-synthetic",
                "stop_ids": -1,
                "trace_verify": "hybrid" in name,
            }
            defaults = dict(
                model=profile.MAIN_MODEL,
                quant="ud-iq4_xs" if is_hybrid_sweep else profile.IQ3_PACK,
                binary_sha=builds[binary],
                ple="iq4_nl",
                temp=0,
                max_new=33,
                flags=flags,
            )
            rows = [
                point(
                    root,
                    path,
                    defaults,
                    dict(
                        row,
                        repeat=i + 1,
                        prompt_source="real" if row["prompt_len"] in profile.BOARD_LENGTHS else "synthetic",
                    ),
                )
                for i, row in enumerate(parse.engine_rows(parse.log_text(path)))
                if row["prompt_len"]
            ]
            if len(rows) == 11 and (
                item := record(root, path, f"archive-q4sm32-{location}-{name}", rows, None, defaults)
            ):
                yield item


def sweeps(root):
    for name, location, commit in SWEEPS:
        folder = root / location
        if not (folder / "cells").is_dir():
            continue
        binary = parse.archived_sha(folder / "engine")
        for path in sorted(folder.glob("cells/*/engine.log")):
            match = re.fullmatch(r"(\w+)-(2048|4096)-(nospec|dflash2)", path.parent.name)
            if not match or match[1] not in PACKS:
                continue
            defaults = dict(
                model=profile.MAIN_MODEL,
                quant=PACKS[match[1]],
                binary_sha=binary,
                commit=commit,
                ple="iq4_nl",
                temp=0,
                prompt_source="synthetic",
                max_new=32,
                flags={"engine": "strata", "pf_chunk": 64, "matmul": "s8tc"},
            )
            rows = [
                point(root, path, defaults, dict(row, repeat=i + 1), "measured" if i else "warmup")
                for i, row in enumerate(parse.engine_rows(parse.log_text(path)))
                if row["mode"] == match[3] and row["prompt_len"] == int(match[2])
            ]
            # A complete cell contains one warmup and three measured repetitions.
            if len(rows) == 4:
                run_id = f"archive-{name}-{path.parent.name}"
                if item := record(root, path, run_id, rows, None, defaults):
                    yield item


def build_blocks(raw):
    headings = list(
        re.finditer(r"(?m)^### ENGINE=\S*/(engine_base45|engine_exact) MERGE=([04]) GU=(\d+) DN=(\d+)$", raw)
    )
    for i, heading in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(raw)
        engine, merge, gu, dn = heading.groups()
        yield raw[heading.end() : end], engine, merge, int(gu), int(dn)


def merged(root):
    stand = root / "runs/q4sm45"
    for filename in ("merge-bench.log", "paired-bench.log"):
        path = stand / filename
        raw = parse.log_text(path)
        if not raw:
            continue
        blocks = [(raw, "engine_exact", None, 16, 16)] if filename.startswith("merge") else build_blocks(raw)
        for body, engine, default_merge, gu, dn in blocks:
            binary = parse.archived_sha(stand / engine)
            cells = list(re.finditer(r"(?m)^--- cap=(2052|4096) mode=(nospec|dflash2)(?: merge=([048]))? ---$", body))
            for i, cell in enumerate(cells):
                end = cells[i + 1].start() if i + 1 < len(cells) else len(body)
                cap, mode, merge = cell.groups()
                selected_merge = merge or default_merge
                if selected_merge is None:
                    continue
                flags = {"engine": "strata", "merge": int(selected_merge), "matmul": "s8tc", "pf_chunk": 64}
                if engine != "engine_base45":
                    flags.update(pf_gu_threshold=gu, pf_dn_threshold=dn)
                defaults = dict(
                    model=profile.MAIN_MODEL,
                    quant="ud-iq4_xs",
                    ple="iq4_nl",
                    temp=0,
                    max_seq=65536,
                    max_new=32,
                    prompt_len=cap,
                    mode=mode,
                    kv="int8",
                    binary_sha=binary,
                    prompt_source="synthetic",
                    flags=flags,
                )
                rows = [
                    point(root, path, defaults, dict(row, repeat=j + 1))
                    for j, row in enumerate(parse.engine_rows(body[cell.end() : end]))
                    if row["mode"] == mode
                ]
                if len(rows) == 4:
                    name = f"archive-q4sm45-{path.stem}-{engine}-{cap}-{mode}-merge{selected_merge}-gu{gu}-dn{dn}"
                    if item := record(root, path, name, rows, None, defaults):
                        yield item


def llama_cpp(root):
    path = root / "runmon-receipts/q4sm38-llamacpp-baseline.json"
    if not path.is_file():
        return
    try:
        receipt = json.loads(parse.text(path))
        started = events.timestamp(receipt["created"])
        cells = receipt["cells"]
        if not isinstance(cells, list):
            raise ValueError("cells must be a list")
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as error:
        logger.warning("skipping legacy receipt %s: %s: %s", path.name, type(error).__name__, error)
        return
    for cell in cells:
        try:
            if (
                not isinstance(cell, dict)
                or cell.get("engine") != "llama.cpp"
                or cell.get("status") != "ok"
                or not cell.get("runs")
                or not str(cell.get("model", "")).startswith(profile.MAIN_MODEL + "-")
            ):
                continue
            quant = parse.label(cell.get("quant"))
            match = re.search(r"commit ([0-9a-f]{7,40})\b", str(cell.get("engine_build", "")))
            if not quant or not match:
                continue
            defaults = dict(
                model=profile.MAIN_MODEL,
                quant=quant,
                commit=match[1],
                mode="nospec",
                max_seq=receipt["protocol"]["context"],
                temp=0,
                kv="q8_0",
                max_new=cell["gen"],
                prompt_len=cell["prompt"],
                prompt_source="synthetic",
                flags={"engine": "llama.cpp", "gpu_count": cell["gpu_count"]},
            )
            rows = [point(root, path, defaults, dict(row, repeat=i + 1)) for i, row in enumerate(cell["runs"])]
            name = f"archive-q4sm38-{quant}-{cell['prompt']}-{cell['gpu_count']}gpu-{match[1]}"
            if item := record(root, path, name, rows, started, defaults):
                yield item
        except (ValueError, KeyError, TypeError, OverflowError, AttributeError) as error:
            logger.warning("skipping legacy receipt cell in %s: %s: %s", path.name, type(error).__name__, error)


def records(root):
    archive = root.parent
    for reader in (s1, paired, early_speed, sweeps, merged, llama_cpp):
        try:
            yield from reader(archive)
        except Exception as error:
            logger.warning(
                "skipping legacy archive reader %s: %s: %s", reader.__name__, type(error).__name__, error
            )
