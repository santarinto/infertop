"""Read-only importer and viewer model for q4opt panel benchmark results."""

import json
import math
import re
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from infertop.sources.timeline import read
from infertop.storage.base import encoded
from infertop.storage.sqlite import SQLiteStorage

PROTOCOL = "panel-engine_rc5-v1"
TOPOLOGIES = ("1gpu", "2gpu-pcie-nop2p", "2gpu-nvlink")
TOPOLOGY_ALIASES = {
    "1gpu": "1gpu",
    "2gpu-pcie-nop2p": "2gpu-pcie-nop2p",
    "2gpu-nop2p": "2gpu-pcie-nop2p",
    "2gpu-nvlink": "2gpu-nvlink",
}
TOPOLOGY_ORDER = {name: index for index, name in enumerate(TOPOLOGIES)}


def normalize_topology(value, layout=None):
    """Normalize a topology label; missing/unknown values count as 1gpu."""
    key = str(value or "").strip().lower()
    if key in TOPOLOGY_ALIASES:
        return TOPOLOGY_ALIASES[key]
    layout_key = str(layout or "").strip().lower()
    if layout_key in ("pp2", "replicas"):
        return "2gpu-pcie-nop2p"
    return "1gpu"
ENGINE_LLAMA = "llama.cpp"
ENGINE_RC5 = "engine_rc5"
ENGINE_MAYA = "Maya"
MODEL_QWEN4 = "Qwen4-35B-A3B"
QUANT_LABELS = {
    "ud_iq2_xs": "UD-IQ2_XS",
    "ud_iq4_xs": "UD-IQ4_XS",
    "ud_iq4xs": "UD-IQ4_XS",
    "cyber_q4_k_m": "Cyber-Q4_K_M",
    "ud_q4_k_xl": "UD-Q4_K_XL",
    "ud_q5_k_xl": "UD-Q5_K_XL",
    "ud_q6_k": "UD-Q6_K",
    "q8_0": "Q8_0 (Uncensored-Q8_0)",
}
MODE_MAP = {
    "nospec": "nospec",
    "nomtp": "nospec",
    "mtp": "mtp",
    "spec": "spec",
    "dflash2": "dflash2",
    "default": "nospec",
}
SOURCE_PRIORITY = {
    "llama-quants": 1,
    "quant-run": 5,
    "competitor": 4,
    "competitor/glm-ds": 4,
    "llama-fresh": 3,
}
FILE_RE = re.compile(r"^(?P<key>.+)_(?P<mode>nomtp|mtp|nospec|dflash2|spec)\.json$")


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _integer(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"[0-9,]+", value.strip()):
        try:
            return int(value.replace(",", ""))
        except ValueError:
            return None
    return None


def _read_json(path, limit=4 * 1024 * 1024):
    raw, mtime = read(path, limit)
    if not raw:
        return None, mtime
    try:
        value = json.loads(raw)
    except ValueError:
        return None, mtime
    return value if isinstance(value, dict) else None, mtime


def _slug(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "x"


def _record_id(engine, model, quant, mode):
    parts = [_slug(part) for part in (engine, model, quant, mode)]
    return "q4opt:" + ":".join(parts)


def _table_rows(prompt: dict[str, Any], max_new):
    prompt_len = _num(prompt.get("prompt_len"))
    decode_s = _num(prompt.get("decode_s"))
    prefill_s = _num(prompt.get("prefill_s"))
    decode_tps = _num(prompt.get("decode_tps"))
    prefill_tps = _num(prompt.get("prefill_tps"))
    decode_n = max_new - 1 if isinstance(max_new, int) and max_new > 1 else None
    if decode_s is None and decode_tps and decode_n:
        decode_s = decode_n / decode_tps
    if prefill_s is None and prefill_tps and prompt_len:
        prefill_s = prompt_len / prefill_tps
    if decode_tps is None and decode_s and decode_n:
        decode_tps = decode_n / decode_s
    if prefill_tps is None and prefill_s and prompt_len:
        prefill_tps = prompt_len / prefill_s
    return dict(
        task_type=str(prompt.get("task_type") or ""),
        prompt_len=prompt_len,
        decode_s=decode_s,
        prefill_s=prefill_s,
        decode_tps=decode_tps,
        prefill_tps=prefill_tps,
        avg_accept=_num(prompt.get("avg_accept")),
    )


def summarize_prompts(prompts, max_new=128):
    """Weighted ratio-of-sums plus per-prompt medians and accept."""
    if not isinstance(prompts, list):
        return None
    rows = [_table_rows(prompt, max_new) for prompt in prompts if isinstance(prompt, dict)]
    rows = [row for row in rows if row["prompt_len"] and row["decode_s"] and row["prefill_s"]]
    if not rows:
        return None
    types = sorted({row["task_type"] for row in rows})
    counts = Counter(row["task_type"] for row in rows)

    def weight(row):
        return 1.0 / (len(types) * counts[row["task_type"]]) if types and counts[row["task_type"]] else 0.0

    decode_n = max_new - 1 if isinstance(max_new, int) and max_new > 1 else None
    if not decode_n:
        decode_n = statistics.median([row["decode_tps"] * row["decode_s"] for row in rows if row["decode_s"]])
    sw_dec = sum(weight(row) * row["decode_s"] for row in rows)
    sw_pre = sum(weight(row) * row["prefill_s"] for row in rows)
    sw_n = sum(weight(row) * decode_n for row in rows)
    sw_len = sum(weight(row) * row["prompt_len"] for row in rows)
    decode_tps = round(sw_n / sw_dec, 3) if sw_dec > 0 else None
    prefill_tps = round(sw_len / sw_pre, 3) if sw_pre > 0 else None
    decode_med = round(
        statistics.median(row["decode_tps"] for row in rows if row["decode_tps"] is not None), 3
    )
    prefill_med = round(
        statistics.median(row["prefill_tps"] for row in rows if row["prefill_tps"] is not None), 3
    )
    accepts = [(weight(row), row["avg_accept"]) for row in rows if row["avg_accept"] is not None]
    accept_values = [row["avg_accept"] for row in rows if row["avg_accept"] is not None]
    accept_mean = (
        round(
            sum(weight_ * value for weight_, value in accepts) / sum(weight_ for weight_, _ in accepts),
            4,
        )
        if accepts and sum(weight_ for weight_, _ in accepts) > 0
        else None
    )
    accept_median = round(statistics.median(accept_values), 4) if accept_values else None
    return dict(
        decode_tps=decode_tps,
        prefill_tps=prefill_tps,
        decode_tps_median=decode_med,
        prefill_tps_median=prefill_med,
        avg_accept=accept_mean,
        avg_accept_median=accept_median,
    )


def _reduced(doc):
    label = str(doc.get("label") or "").lower()
    protocol_text = str(doc.get("protocol") or "").lower()
    if "reduced" in label or "reduced" in protocol_text:
        return True
    prompt_count = _integer(doc.get("prompt_count"))
    measured = _integer(doc.get("measured_requests"))
    measured_rounds = _integer(doc.get("measured_rounds"))
    if measured_rounds == 1:
        return True
    return bool(prompt_count and measured is not None and measured <= prompt_count)


def _rounds(doc):
    prompt_count = _integer(doc.get("prompt_count"))
    measured = _integer(doc.get("measured_requests"))
    warmup = _integer(doc.get("warmup_rounds"))
    measured_rounds = _integer(doc.get("measured_rounds"))
    if warmup is None and prompt_count and measured is not None:
        requests = _integer(doc.get("requests"))
        warmup = max(0, requests // prompt_count - max(1, measured // prompt_count)) if requests and prompt_count else 1
    if measured_rounds is None and prompt_count and measured:
        measured_rounds = max(1, measured // prompt_count)
    return warmup if warmup is not None else 1, measured_rounds


def _summary_accept(doc):
    for key in ("avg_accept_meanlen_mean", "avg_accept_meanlen_est_mean"):
        if (value := _num(doc.get(key))) is not None:
            return value
    return None


def _summary_accept_median(doc):
    values = []
    for prompt in doc.get("per_prompt") or []:
        if not isinstance(prompt, dict):
            continue
        for key in ("avg_accept_meanlen_median", "avg_accept_meanlen_est_median"):
            if (value := _num(prompt.get(key))) is not None:
                values.append(value)
                break
    return statistics.median(values) if values else None


def _summary_protocol(doc):
    detail = doc.get("protocol")
    return str(detail) if isinstance(detail, str) and detail else None


def _make_record(
    *,
    engine,
    model,
    quant,
    mode,
    mode_raw,
    source_group,
    source_path,
    mtime,
    prefill_tps,
    decode_tps,
    prefill_tps_median,
    decode_tps_median,
    avg_accept=None,
    avg_accept_median=None,
    accept_total_ratio=None,
    placement=None,
    placement_declared=None,
    backend=None,
    vram_gib=None,
    ram_gib=None,
    resident_pct=None,
    resident_count=None,
    total_experts=None,
    kv=None,
    max_seq=None,
    max_new=None,
    prompt_count=None,
    requests=None,
    measured_requests=None,
    reduced=False,
    protocol_detail=None,
    pack=None,
    elapsed_s=None,
    topology=None,
    overlap=None,
    ple=None,
    experiment=None,
    cell=None,
    variant=None,
    warmup_rounds=None,
    measured_rounds=None,
    wall_tps=None,
):
    allowed_modes = {"nospec", "spec", "mtp", "dflash2"}
    mode = MODE_MAP.get(str(mode or "").lower(), str(mode or "").lower() or "nospec")
    if mode not in allowed_modes:
        mode = "nospec"
    mode_raw = str(mode_raw if mode_raw is not None else mode)
    prefill_tps = _num(prefill_tps)
    decode_tps = _num(decode_tps)
    if prefill_tps is None and decode_tps is None:
        return None
    if warmup_rounds is None or measured_rounds is None:
        auto_warmup, auto_measured = _rounds(
            dict(
                prompt_count=prompt_count,
                requests=requests,
                measured_requests=measured_requests,
                warmup_rounds=1 if not reduced else None,
                measured_rounds=1 if reduced else None,
            )
        )
        if warmup_rounds is None:
            warmup_rounds = auto_warmup
        if measured_rounds is None:
            measured_rounds = auto_measured
    mtime_i = float(mtime or 0)
    record = dict(
        run_id=_record_id(engine, model, quant, mode),
        kind="q4opt",
        status="done",
        source="q4opt",
        source_group=source_group,
        source_path=source_path,
        started_at=datetime.fromtimestamp(mtime_i, UTC).isoformat(timespec="seconds") if mtime_i else None,
        started=int(mtime_i),
        finished_at=mtime_i,
        exit_code=0,
        protocol=PROTOCOL,
        protocol_detail=protocol_detail,
        reduced=bool(reduced),
        warmup_rounds=warmup_rounds,
        measured_rounds=measured_rounds,
        engine=engine,
        model=model,
        quant=quant,
        pack=pack,
        mode=mode,
        mode_raw=mode_raw,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        prefill_tps_median=_num(prefill_tps_median),
        decode_tps_median=_num(decode_tps_median),
        avg_accept=_num(avg_accept),
        avg_accept_median=_num(avg_accept_median),
        accept_total_ratio=_num(accept_total_ratio),
        placement=placement if placement in ("1gpu", "1gpu+ram") else None,
        placement_declared=placement_declared if placement_declared in ("1gpu", "1gpu+ram") else None,
        backend=backend,
        vram_gib=_num(vram_gib),
        ram_gib=_num(ram_gib),
        resident_pct=_num(resident_pct),
        resident_count=_integer(resident_count),
        total_experts=_integer(total_experts),
        kv=kv,
        max_seq=_integer(max_seq),
        max_new=_integer(max_new),
        prompt_count=_integer(prompt_count),
        requests=_integer(requests),
        measured_requests=_integer(measured_requests),
        elapsed_s=_num(elapsed_s),
        topology=normalize_topology(topology),
        overlap=overlap if overlap in ("on", "off") else None,
        ple=ple if ple in ("iq4_nl", "bf16", "q8_0", "f16") else None,
        experiment=experiment,
        cell=cell,
        variant=variant,
        wall_tps=_num(wall_tps),
        gate_stages=[],
        verifications=[],
        measurements=[],
    )
    return record


def _summary_record(
    doc,
    *,
    engine,
    model,
    quant,
    mode,
    mode_raw,
    source_group,
    source_path,
    mtime,
    pack=None,
    placement=None,
    placement_declared=None,
    vram_gib=None,
    ram_gib=None,
    resident_pct=None,
    resident_count=None,
    total_experts=None,
):
    if not isinstance(doc, dict):
        return None
    return _make_record(
        engine=engine,
        model=model,
        quant=quant,
        pack=pack,
        mode=mode,
        mode_raw=mode_raw,
        source_group=source_group,
        source_path=source_path,
        mtime=mtime,
        prefill_tps=doc.get("prefill_tps_ratio_of_sums"),
        decode_tps=doc.get("decode_tps_ratio_of_sums"),
        prefill_tps_median=doc.get("prefill_tps_prompt_median"),
        decode_tps_median=doc.get("decode_tps_prompt_median"),
        avg_accept=_summary_accept(doc),
        avg_accept_median=_summary_accept_median(doc),
        accept_total_ratio=doc.get("avg_accept_meanlen_total_ratio")
        or doc.get("avg_accept_meanlen_est_total_ratio"),
        placement=placement,
        placement_declared=placement_declared,
        vram_gib=vram_gib,
        ram_gib=ram_gib,
        resident_pct=resident_pct,
        resident_count=resident_count,
        total_experts=total_experts,
        protocol_detail=_summary_protocol(doc),
        prompt_count=doc.get("prompt_count"),
        requests=doc.get("requests"),
        measured_requests=doc.get("measured_requests"),
        reduced=_reduced(doc),
        max_new=doc.get("max_new"),
        elapsed_s=doc.get("elapsed_s"),
    )


def _raw_record(doc, *, engine, model, quant, mode, mode_raw, source_group, source_path, mtime):
    if not isinstance(doc, dict):
        return None
    max_new = _integer(doc.get("max_new")) or 128
    metrics = summarize_prompts(doc.get("prompts"), max_new)
    if metrics is None:
        return None
    return _make_record(
        engine=engine,
        model=model,
        quant=quant,
        mode=mode,
        mode_raw=mode_raw,
        source_group=source_group,
        source_path=source_path,
        mtime=mtime,
        prefill_tps=metrics["prefill_tps"],
        decode_tps=metrics["decode_tps"],
        prefill_tps_median=metrics["prefill_tps_median"],
        decode_tps_median=metrics["decode_tps_median"],
        avg_accept=metrics["avg_accept"],
        avg_accept_median=metrics["avg_accept_median"],
        placement=doc.get("placement"),
        placement_declared=doc.get("placement_declared"),
        backend=doc.get("backend"),
        vram_gib=doc.get("vram_gib"),
        ram_gib=doc.get("ram_gib"),
        resident_pct=doc.get("resident_pct"),
        resident_count=doc.get("resident_count"),
        total_experts=doc.get("total_experts"),
        kv=doc.get("kv"),
        max_seq=doc.get("max_seq"),
        max_new=max_new,
        prompt_count=len(doc.get("prompts") or []),
        requests=len(doc.get("prompts") or []) * 4,
        measured_requests=len(doc.get("prompts") or []) * 3,
        reduced=False,
        protocol_detail=None,
    )


def _llama_meta(meta, key, mode_raw):
    llama = (meta or {}).get("llama")
    if not isinstance(llama, dict):
        return {}
    entry = llama.get(key)
    if not isinstance(entry, dict):
        return {}
    value = entry.get(mode_raw)
    return value if isinstance(value, dict) else {}


def _llama_placement(entry):
    placement = entry.get("placement") if isinstance(entry, dict) else None
    if not isinstance(placement, dict):
        return None, None, None
    interp = placement.get("placement_interpret")
    placement_name = None
    if isinstance(interp, dict) and (cpu_experts := _integer(interp.get("cpu_experts"))) is not None:
        placement_name = "1gpu+ram" if cpu_experts > 0 else "1gpu"
    mem_cuda = placement.get("mem_cuda")
    vram_gib = None
    if isinstance(mem_cuda, dict) and (self_mib := _num(mem_cuda.get("self"))) is not None:
        vram_gib = self_mib / 1024
    mem_host = placement.get("mem_host")
    ram_gib = None
    if isinstance(mem_host, dict) and (self_mib := _num(mem_host.get("self"))) is not None:
        ram_gib = self_mib / 1024
    fit = placement.get("fit")
    if isinstance(fit, dict):
        summary = str(fit.get("summary") or "")
        n_part = _integer(fit.get("n_part"))
        if placement_name is None:
            if "all layers on GPU" in summary or n_part == 0:
                placement_name = "1gpu"
            elif n_part:
                placement_name = "1gpu+ram"
        if vram_gib is None and (match := re.search(r"~?([0-9.]+)\s*MiB", summary)):
            vram_gib = float(match[1]) / 1024
    return placement_name, vram_gib, ram_gib


def _maya_placement(raw, log_text=""):  # noqa: C901
    """Extract placement/residency from a maya bench raw document (read-only)."""
    if not isinstance(raw, dict):
        return {}
    info_value = raw.get("info")
    info: dict[Any, Any] = info_value if isinstance(info_value, dict) else {}
    resident = _integer(info.get("vram_slots"))
    if resident is None:
        resident = _integer(info.get("expert_slots"))
    total = _integer(info.get("experts"))
    if match := re.search(r"tiers warm:\s*(\d+)\s+experts", log_text):
        total = int(match[1])
    if total is None:
        cpu = _integer(info.get("cpu_experts"))
        if cpu is None:
            cpu = _integer(info.get("ram_experts"))
        if resident is not None and cpu is not None:
            total = resident + cpu
    if total is None:
        ram_slots = _integer(info.get("ram_slots"))
        if resident is not None and ram_slots is not None:
            total = resident + ram_slots
    resident_pct = None
    if resident is not None and total and total > 0 and resident <= total:
        resident_pct = round(resident * 100.0 / total, 4)
    placement = None
    if resident is not None and total is not None:
        placement = "1gpu+ram" if resident < total else "1gpu"
    elif any(
        _integer(info.get(key))
        for key in ("cpu_experts", "ram_slots", "ram_experts")
    ):
        placement = "1gpu+ram"
    vram_gib = None
    lines = raw.get("vram")
    if isinstance(lines, str):
        lines = [lines]
    if not isinstance(lines, list):
        lines = []
    for line in lines:
        if not isinstance(line, str):
            continue
        match = re.search(r"\bpool=([0-9,]+)", line)
        if match:
            vram_gib = round(int(match[1].replace(",", "")) / (1024**3), 4)
            break
    if vram_gib is None:
        info_vram = _num(info.get("vram_gb"))
        if info_vram is not None:
            vram_gib = info_vram
    return dict(
        placement=placement,
        placement_declared=placement,
        vram_gib=vram_gib,
        resident_pct=resident_pct,
        resident_count=resident,
        total_experts=total,
    )


def parse_q4opt(root):  # noqa: C901
    """Parse all supported q4opt result files without modifying the tree."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"q4opt directory not found: {root}")
    parsed: list[tuple[dict[str, Any], int]] = []
    skipped: list[dict[str, str]] = []
    parsed_sources: Counter[str] = Counter()

    def add(record, mtime_ns, source_group):
        if record is None:
            return
        parsed_sources[source_group] += 1
        parsed.append((record, int(mtime_ns or 0)))

    meta, _ = _read_json(root / "llama-quants/results/llama_quants_summary.json")
    meta_protocol = meta.get("protocol") if isinstance(meta, dict) else None

    def add_llama_per_cell():
        results = root / "llama-quants/results"
        if not results.is_dir():
            return
        for path in sorted(results.glob("*.json")):
            name = path.name
            if name.endswith(".responses.json") or name == "llama_quants_summary.json":
                continue
            match = FILE_RE.fullmatch(name)
            if not match or match["mode"] not in ("nomtp", "mtp"):
                continue
            doc, mtime = _read_json(path)
            if doc is None:
                skipped.append(dict(source_path=path.relative_to(root).as_posix(), error="invalid JSON"))
                continue
            key, raw_mode = match["key"], match["mode"]
            mode = "nospec" if raw_mode == "nomtp" else "mtp"
            entry = _llama_meta(meta, key, raw_mode)
            placement, vram_gib, ram_gib = _llama_placement(entry)
            record = _summary_record(
                doc,
                engine=ENGINE_LLAMA,
                model=MODEL_QWEN4,
                quant=QUANT_LABELS.get(key, key),
                mode=mode,
                mode_raw=raw_mode,
                source_group="llama-quants",
                source_path=path.relative_to(root).as_posix(),
                mtime=mtime,
            )
            if record is not None:
                record.update(
                    placement=placement,
                    placement_declared=placement,
                    vram_gib=vram_gib,
                    ram_gib=ram_gib,
                    protocol_detail=meta_protocol if isinstance(meta_protocol, str) else None,
                )
            add(record, round((mtime or 0) * 1_000_000_000), "llama-quants")

    add_llama_per_cell()

    def add_quant_run():
        results = root / "quant-run/results"
        if not results.is_dir():
            return
        for path in sorted(results.glob("*.json")):
            if path.name == "quant_summary.json":
                continue
            match = FILE_RE.fullmatch(path.name)
            if not match or match["mode"] not in ("nospec", "dflash2"):
                continue
            doc, mtime = _read_json(path)
            if doc is None:
                skipped.append(dict(source_path=path.relative_to(root).as_posix(), error="invalid JSON"))
                continue
            key, raw_mode = match["key"], match["mode"]
            add(
                _raw_record(
                    doc,
                    engine=ENGINE_RC5,
                    model=MODEL_QWEN4,
                    quant=QUANT_LABELS.get(key, key),
                    mode=raw_mode,
                    mode_raw=raw_mode,
                    source_group="quant-run",
                    source_path=path.relative_to(root).as_posix(),
                    mtime=mtime,
                ),
                round((mtime or 0) * 1_000_000_000),
                "quant-run",
            )

    add_quant_run()

    def add_competitor_panel():
        bench = root / "competitor/bench"
        for filename, mode in (("panel_nospec.summary.json", "nospec"), ("panel_mtp.summary.json", "mtp")):
            path = bench / filename
            if not path.is_file():
                continue
            doc, mtime = _read_json(path)
            if doc is None:
                skipped.append(dict(source_path=path.relative_to(root).as_posix(), error="invalid JSON"))
                continue
            add(
                _summary_record(
                    doc,
                    engine=ENGINE_MAYA,
                    model=MODEL_QWEN4,
                    quant="UD-IQ4_XS",
                    mode=mode,
                    mode_raw=mode,
                    source_group="competitor",
                    source_path=path.relative_to(root).as_posix(),
                    mtime=mtime,
                ),
                round((mtime or 0) * 1_000_000_000),
                "competitor",
            )

    add_competitor_panel()

    def add_glm_ds():
        bench = root / "competitor/glm-ds/bench"
        if not bench.is_dir():
            return
        for path in sorted(bench.glob("*.summary.json")):
            stem = path.name.removeprefix("glm_").removeprefix("ds4_").split(".")[0]
            name = path.name
            if name.startswith("glm_s24_"):
                engine, model, quant, pack = ENGINE_MAYA, "GLM-5.3-Flash", "IQ2_XXS_S", "Maya-S24"
            elif name.startswith("glm_xs_"):
                engine, model, quant, pack = ENGINE_MAYA, "GLM-5.3-Flash", "IQ1_S", "Maya-XS"
            elif name.startswith("ds4_"):
                engine, model, quant, pack = ENGINE_MAYA, "DeepSeek-V4.1-Flash", "IQ1_S", "Maya-XS-v2"
            elif name.startswith("hy4_"):
                engine, model, quant, pack = ENGINE_MAYA, "HY4-Flash", "IQ2_S", "Maya-S"
            else:
                skipped.append(dict(source_path=path.relative_to(root).as_posix(), error="unknown model prefix"))
                continue
            doc, mtime = _read_json(path)
            if doc is None:
                skipped.append(dict(source_path=path.relative_to(root).as_posix(), error="invalid JSON"))
                continue
            raw_mode = str(doc.get("mode") or stem.rsplit("_", 1)[-1])
            mode = MODE_MAP.get(raw_mode.lower(), raw_mode.lower())
            raw_name = (
                "glm_s24.json"
                if name.startswith("glm_s24_")
                else "glm_xs.json"
                if name.startswith("glm_xs_")
                else "ds4_xs_v2.json"
                if name.startswith("ds4_")
                else "hy4.json"
                if name.startswith("hy4_")
                else None
            )
            raw_doc = None
            raw_log = ""
            if raw_name is not None and (bench / raw_name).is_file():
                raw_doc, _ = _read_json(bench / raw_name)
                log_path = bench.parent / "logs" / f"{Path(raw_name).stem}.engine.log"
                if log_path.is_file():
                    raw_log, _ = read(log_path, 2 * 1024 * 1024)
            placement_info = _maya_placement(raw_doc, raw_log)
            add(
                _summary_record(
                    doc,
                    engine=engine,
                    model=model,
                    quant=quant,
                    pack=pack,
                    mode=mode,
                    mode_raw=raw_mode,
                    source_group="competitor/glm-ds",
                    source_path=path.relative_to(root).as_posix(),
                    mtime=mtime,
                    **placement_info,
                ),
                round((mtime or 0) * 1_000_000_000),
                "competitor/glm-ds",
            )

    add_glm_ds()

    def add_llama_fresh():
        bench = root / "llama-fresh/bench"
        if not bench.is_dir():
            return
        for path in sorted(bench.glob("summary_*.json")):
            raw_mode = "mtp" if path.stem.endswith("_mtp") and not path.stem.endswith("_nomtp") else "nomtp"
            mode = "mtp" if raw_mode == "mtp" else "nospec"
            doc, mtime = _read_json(path)
            if doc is None:
                skipped.append(dict(source_path=path.relative_to(root).as_posix(), error="invalid JSON"))
                continue
            entry = _llama_meta(meta, "ud_iq4_xs", raw_mode)
            placement, vram_gib, ram_gib = _llama_placement(entry)
            record = _summary_record(
                doc,
                engine=ENGINE_LLAMA,
                model=MODEL_QWEN4,
                quant="UD-IQ4_XS",
                mode=mode,
                mode_raw=raw_mode,
                source_group="llama-fresh",
                source_path=path.relative_to(root).as_posix(),
                mtime=mtime,
            )
            if record is not None:
                record.update(placement=placement, placement_declared=placement, vram_gib=vram_gib, ram_gib=ram_gib)
                if isinstance(meta_protocol, str):
                    record["protocol_detail"] = meta_protocol
            add(record, round((mtime or 0) * 1_000_000_000), "llama-fresh")
        for path in sorted(bench.glob("engine_rc5_panel_*.json")):
            match = re.search(r"_(nospec|dflash2)(?:_summary)?\.json$", path.name)
            doc, mtime = _read_json(path)
            if doc is None:
                skipped.append(dict(source_path=path.relative_to(root).as_posix(), error="invalid JSON"))
                continue
            raw_mode = (doc.get("mode") if isinstance(doc.get("mode"), str) else None) or (
                match[1] if match else "nospec"
            )
            mode = MODE_MAP.get(raw_mode.lower(), raw_mode.lower())
            if isinstance(doc.get("prompts"), list):
                record = _raw_record(
                    doc,
                    engine=ENGINE_RC5,
                    model=MODEL_QWEN4,
                    quant="UD-IQ4_XS",
                    mode=mode,
                    mode_raw=raw_mode,
                    source_group="llama-fresh",
                    source_path=path.relative_to(root).as_posix(),
                    mtime=mtime,
                )
            else:
                record = _summary_record(
                    doc,
                    engine=ENGINE_RC5,
                    model=MODEL_QWEN4,
                    quant="UD-IQ4_XS",
                    mode=mode,
                    mode_raw=raw_mode,
                    source_group="llama-fresh",
                    source_path=path.relative_to(root).as_posix(),
                    mtime=mtime,
                )
            add(record, round((mtime or 0) * 1_000_000_000), "llama-fresh")

    add_llama_fresh()

    chosen: dict[tuple[str, str, str, str], tuple[tuple[int, int], dict[str, Any], int]] = {}
    duplicates = []
    for record, mtime_ns in parsed:
        key = (record["engine"], record["model"], record["quant"], record["mode"])
        rank = (
            SOURCE_PRIORITY.get(record["source_group"], 0),
            mtime_ns,
        )
        current = chosen.get(key)
        if current is None:
            chosen[key] = (rank, record, mtime_ns)
        else:
            duplicates.append(
                dict(
                    key=list(key),
                    kept=current[1]["source_path"],
                    skipped=record["source_path"],
                )
            )
            if rank > current[0]:
                chosen[key] = (rank, record, mtime_ns)
    records = [item[1] for item in sorted(chosen.values(), key=lambda item: item[1]["run_id"])]
    stamps = {item[1]["run_id"]: item[2] for item in chosen.values()}
    source_counts = Counter(record["source_group"] for record in records)
    return dict(
        records=records,
        stamps=stamps,
        parsed_sources=dict(parsed_sources),
        sources=dict(source_counts),
        duplicates=duplicates,
        skipped=skipped,
    )


def import_dir(root, storage):
    """Import q4opt results into storage idempotently."""
    parsed = parse_q4opt(root)
    storage.migrate()
    entries = [
        (record["run_id"], parsed["stamps"][record["run_id"]], encoded(record))
        for record in parsed["records"]
    ]
    updated = storage.upsert_many(entries)
    return dict(
        schema_version=2,
        found=len(entries),
        updated=updated,
        unchanged=len(entries) - updated,
        sources=parsed["sources"],
        parsed_sources=parsed["parsed_sources"],
        duplicates=parsed["duplicates"],
        skipped=parsed["skipped"],
    )


def _storage(target):
    if hasattr(target, "read_runs"):
        return target
    return SQLiteStorage(Path(target).expanduser())


def _overlap_key(record):
    return "on" if record.get("overlap") == "on" else "off"


def attach_topology_comparisons(records):
    """Add before/after deltas between ordered topologies for matching cells."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for record in records:
        key = (
            record.get("engine"),
            record.get("model"),
            record.get("quant"),
            record.get("mode"),
            record.get("ple"),
            record.get("protocol_detail"),
            bool(record.get("reduced")),
        )
        groups.setdefault(key, []).append(record)
    for members in groups.values():
        for record in members:
            topology = normalize_topology(record.get("topology"))
            rank = TOPOLOGY_ORDER.get(topology, 99)
            earlier = [
                item
                for item in members
                if item is not record and TOPOLOGY_ORDER.get(normalize_topology(item.get("topology")), 99) < rank
            ]
            if not earlier:
                continue
            same_overlap = [item for item in earlier if _overlap_key(item) == _overlap_key(record)]
            candidates = same_overlap or earlier
            best_rank = max(
                TOPOLOGY_ORDER.get(normalize_topology(item.get("topology")), 99) for item in candidates
            )
            candidates = [
                item
                for item in candidates
                if TOPOLOGY_ORDER.get(normalize_topology(item.get("topology")), 99) == best_rank
            ]
            candidates.sort(
                key=lambda item: (
                    _num(item.get("started")) or 0.0,
                    _num(item.get("finished_at")) or 0.0,
                    _num(item.get("decode_tps")) or 0.0,
                ),
                reverse=True,
            )
            base = candidates[0]
            record["compare_topology"] = normalize_topology(base.get("topology"))
            record["compare_run_id"] = base.get("run_id")
            for metric, field in (("decode", "decode_tps"), ("prefill", "prefill_tps")):
                current = _num(record.get(field))
                baseline = _num(base.get(field))
                record[f"{metric}_delta_pct"] = (
                    round((current / baseline - 1.0) * 100.0, 2) if current and baseline else None
                )


def load(target, topology=None):
    """Return imported q4opt records sorted by decode ratio-of-sums descending."""
    runs = _storage(target).read_runs()
    all_records = []
    for run in runs:
        if run.get("kind") != "q4opt":
            continue
        record = dict(run)
        record["topology"] = normalize_topology(record.get("topology"))
        all_records.append(record)
    attach_topology_comparisons(all_records)
    records = [
        record
        for record in all_records
        if not topology or record["topology"] == normalize_topology(topology)
    ]
    records.sort(
        key=lambda record: (
            record.get("decode_tps") is not None,
            record.get("decode_tps") or 0.0,
            record.get("prefill_tps") or 0.0,
            record.get("engine") or "",
            record.get("model") or "",
            record.get("quant") or "",
            record.get("mode") or "",
        ),
        reverse=True,
    )
    return dict(
        schema_version=1,
        count=len(records),
        reduced=sum(1 for record in records if record.get("reduced")),
        topologies=sorted({record["topology"] for record in records}),
        records=records,
    )
