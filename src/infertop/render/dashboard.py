"""Plain/dashboard view builders and text renderers (no curses loop)."""

import re
import textwrap
import time
from datetime import datetime
from typing import Any

from infertop.i18n import tr
from infertop.render.common import (
    ACCENT,
    BAD,
    BAND,
    DIM,
    GOOD,
    NORMAL,
    TITLE,
    WARN,
    ago,
    clock,
    ellipsize,
    item_text,
    unicode_terminal,
    val,
    wrapped,
)
from infertop.sources import matrix


def summary(s):
    if s["state"] == "idle":
        return idle_text(s)
    planned = f" plan {clock(s['planned_s'])}" if s.get("planned_s") else ""
    a, b = s["stage"], s["substep"]
    if a["name"] is None and s["completed"]:
        last = s["completed"][-1]
        return (
            f"{s['state']} [{last['i']}/{val(a['n'])} {last['name']}] {last['state']} "
            f"stage {clock(last['elapsed_s'])} run {clock(s['elapsed_s'])} ETA {clock(s['eta_s'])}{planned}"
        )
    return (
        f"{s['state']} [{val(a['i'])}/{val(a['n'])} {val(a['name'])}] "
        f"{val(b['i'])}/{val(b['n'])} {val(b['name'])}  "
        f"stage {clock(a['elapsed_s'])} ETA {clock(a['eta_s'])}  "
        f"run {clock(s['elapsed_s'])} ETA {clock(s['eta_s'])}{planned}"
    )


def metric_fields(c, prompt_units=False):
    fields = {}
    done = c.get("done")
    prompts = c.get("prompts")
    if done is not None:
        kind = "prompts" if prompt_units or prompts == done else "done"
        fields[kind] = f"{done}" + (f"/{c['total']}" if c.get("total") else "")
    if prompts is not None and prompts != done:
        fields["prompts"] = str(prompts)
    if "tokens" in c:
        fields["tokens"] = str(c["tokens"])
    hidden = {"done", "total", "prompt", "prompt_tokens", "prompts", "tokens"}
    for k, v in c.items():
        if k not in hidden:
            fields[k] = str(v)
    return fields


def metrics(c, prompt_units=False):
    fields = metric_fields(c, prompt_units)
    return "    ".join(f"{k} {v}" for k, v in fields.items()) or "awaiting output"


def current_metrics(s):
    if s.get("preflight"):
        liveness = s["liveness"]
        workers = [p for p in liveness["processes"] if p["pid"] != liveness["pgid"]]
        tasks = [p for p in workers if p["name"] not in ("bash", "sh")] or workers
        tasks.sort(key=lambda p: (p["name"] != "sha256sum", p["state"] != "R"))
        detail = "; ".join(f"{process_label(p)}, {p['elapsed_s'] // 60}:{p['elapsed_s'] % 60:02}" for p in tasks[:2])
        phase = tr(" · checking inputs and hashes, GPU waits") if s.get("matrix") else ""
        return "preflight  " + (detail or "waiting for worker process") + phase
    if description := (s.get("matrix") or {}).get("description"):
        return description
    return metrics(s["counters"], prompt_units=s["source"] != "progress")


def process_label(p):
    return f"{p['name']} {p['target']}" if p.get("target") else p["name"]


def idle_text(s):
    text = tr("No active run, waiting for a new one")
    if last := s.get("last_run"):
        text += tr(
            "; last: {run_id} {status} exit {exit}",
            run_id=last["run_id"],
            status=last["status"],
            exit=val(last["exit_code"]),
        )
    return text


def run_banner(s):
    status = s["state"].upper()
    age = s["liveness"].get("process_activity_age_s")
    if age is None:
        age = s["liveness"].get("activity_age_s")
    activity = f"   active {ago(age)} ago" if status == "RUNNING" and age is not None else ""
    return f"RUN: {s['run_id']}   STATUS: {status}{activity}"


def progress(label, index, name, item, width, color):
    pct = item.get("percent")
    est = item.get("estimate_s")
    elapsed = item.get("elapsed_s")
    overrun = pct is None and est and elapsed is not None and elapsed > est
    unknown = pct is None and not overrun
    amount = "100.0%" if overrun else (f"{pct:5.1f}%" if pct is not None else "  —  ")
    name_w = 32
    left = f"{label:<5} {index:>6}  {ellipsize(str(name), name_w):<{name_w}} "
    eta = (
        f"overrun +{clock(elapsed - est)}"
        if overrun
        else "ETA " + (clock(item["eta_s"]) if item.get("eta_s") is not None else "—")
    )
    right = f" {amount}  elapsed {clock(elapsed)}  {eta}"
    size = width - len(left) - len(right) - 2
    rows = []
    if size < 8:
        title = f"{label} {index}  {name}".strip()
        if len(title) + len(right) + 10 <= width:
            left = title + " "
        else:
            rows = wrapped(title, width, color)
            left = ""
        size = width - len(left) - len(right) - 2
    if size < 2:
        return rows + wrapped(right.strip(), width, color)
    if unknown:
        bar = "." * size
    else:
        filled = size if overrun else int((pct or 0) * size / 100)
        if pct and filled == 0:
            filled = 1
        bar = "#" * filled + "." * (size - filled)
    rows.append((left + "[" + bar + "]" + right, color))
    return rows


def format_bytes(value):
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    size = float(max(0, value or 0))
    unit = 0
    while size >= 1024 and unit < len(units) - 1:
        size /= 1024
        unit += 1
    return f"{size:.1f} {units[unit]}"


def format_rate(bytes_per_second):
    if bytes_per_second is None:
        return "—"
    value = max(0.0, float(bytes_per_second))
    if value >= 1e9:
        return f"{value / 1e9:.2f} GB/s"
    if value >= 1e6:
        return f"{value / 1e6:.0f} MB/s"
    if value >= 1e3:
        return f"{value / 1e3:.0f} KB/s"
    return f"{value:.0f} B/s"


def format_mem(kib):
    if kib is None:
        return "-"
    if kib >= 1024 * 1024:
        return f"{kib / 1024 / 1024:.2f}G"
    if kib >= 1024:
        return f"{kib / 1024:.1f}M"
    return f"{kib}K"


def mini_bar(percent, width=10, unknown=False):
    unicode = unicode_terminal()
    fill_ch, empty_ch = ("█", "░") if unicode else ("#", ".")
    if unknown or percent is None:
        return "[" + empty_ch * width + "]"
    value = max(0.0, min(100.0, float(percent)))
    filled = int(round(value * width / 100))
    if value > 0 and filled == 0:
        filled = 1
    return "[" + fill_ch * filled + empty_ch * (width - filled) + "]"


def _num_text(value, suffix="", digits=1):
    if value is None:
        return "—"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.{digits}f}{suffix}"
    return f"{int(value)}{suffix}"


def gpu_line(g):
    util = g.get("util_pct")
    bar = mini_bar(util, 10, unknown=util is None)
    util_text = _num_text(util, "%")
    details = []
    used, total = g.get("used_mib"), g.get("total_mib")
    if used is not None and total is not None:
        details.append(f"{used / 1024:.1f}/{total / 1024:.1f} GiB")
    elif used is not None:
        details.append(f"{used / 1024:.1f} GiB")
    elif total is not None:
        details.append(f"—/{total / 1024:.1f} GiB")
    if g.get("sm_mhz") is not None:
        details.append(_num_text(g.get("sm_mhz"), " MHz"))
    if g.get("temp_c") is not None:
        details.append(_num_text(g.get("temp_c"), "°C"))
    if g.get("power_w") is not None:
        details.append(_num_text(g.get("power_w"), " W"))
    suffix = " · " + " · ".join(details) if details else ""
    return (f"GPU{g.get('index', 0)} {bar} {util_text}{suffix}", GOOD)


def compact_age(seconds):
    """Compact human age: 42s, 16m37s, 1h02m03s, 2d03h04m05s."""
    if seconds is None:
        return "-"
    total = max(0, int(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d{hours:02d}h{minutes:02d}m{secs:02d}s"
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


LOG_WARN_SECONDS = 300
LOG_BAD_SECONDS = 900


def _pack_table(pack_items, count, limits, num_w):
    if not pack_items:
        return []
    numbers = [f"{i}/{count}" for i, _pack in pack_items]
    names = [pack["name"] for _i, pack in pack_items]
    places = [str(pack.get("placement") or "?") for _i, pack in pack_items]
    speeds = [f"{pack['speed']}/{limits['speed']}" for _i, pack in pack_items]
    qualities = [f"{pack['quality']}/{limits['quality']}" for _i, pack in pack_items]
    name_w = max(map(len, names))
    place_w = max(map(len, places))
    speed_w = max(map(len, speeds))
    quality_w = max(map(len, qualities))
    rows = []
    for (_i, pack), number, name, place, speed, quality in zip(
        pack_items, numbers, names, places, speeds, qualities, strict=False
    ):
        mark = ">" if pack.get("active") else " "
        text = (
            f"{number:<{num_w}} {mark} {name:<{name_w}}  {place:<{place_w}}  "
            f"speed {speed:>{speed_w}}  quality {quality:>{quality_w}}"
        )
        if pack["failures"]:
            text += tr(" · fail {failures}", failures=pack["failures"])
        color = BAD if pack["failures"] else ACCENT if pack.get("active") else NORMAL
        rows.append((text, color))
    return rows


def panels(s):
    completed: list[Any] = []
    matrix_info = s.get("matrix")
    fails = 0
    stage_rows = []
    for row in s["completed"]:
        state = row["state"]
        if matrix_info and (matrix.SPEED.fullmatch(row["name"]) or matrix.QUALITY.fullmatch(row["name"])):
            continue
        if state == "fail":
            fails += 1
        stage_rows.append(row)
    pack_count = len(matrix_info["packs"]) if matrix_info and matrix_info.get("packs") else 0
    num_values = [len(str(row["i"])) for row in stage_rows]
    num_values.extend(len(str(row["i"])) for row in s["upcoming"])
    if pack_count:
        num_values.append(len(f"{pack_count}/{pack_count}"))
    num_w = max(num_values, default=1)
    if stage_rows:
        state_w = max(len(row["state"]) for row in stage_rows)
        name_w = min(28, max(len(row["name"]) for row in stage_rows))
        for row in stage_rows:
            state = row["state"]
            color = {"ok": GOOD, "skip": DIM, "cached": DIM, "fail": BAD}.get(state, ACCENT)
            # Only the state word is colored; a past failure never paints the
            # whole row (red fill is reserved for a dying current stage).
            name = ellipsize(row["name"], name_w)
            completed.append(
                [
                    (f"{row['i']:<{num_w}} ", NORMAL),
                    (f"{state:<{state_w}}", color),
                    ("  ", NORMAL),
                    (f"{name:<{name_w}} ", NORMAL),
                    (clock(row["elapsed_s"]), NORMAL),
                ]
            )
    upcoming: list[Any] = []
    finished_packs: list[Any] = []
    upcoming_packs: list[Any] = []
    if matrix_info:
        packs = matrix_info["packs"]
        for i, pack in enumerate(packs, 1):
            speed, quality = pack["speed"], pack["quality"]
            complete = speed >= matrix.LIMITS["speed"] and quality >= matrix.LIMITS["quality"]
            if complete or s["state"] != "running":
                finished_packs.append((i, pack))
            if s["state"] == "running" and not complete:
                upcoming_packs.append((i, pack))
        completed.extend(_pack_table(finished_packs, len(packs), matrix.LIMITS, num_w))
        upcoming.extend(_pack_table(upcoming_packs, len(packs), matrix.LIMITS, num_w))
    sub = s["substep"]
    if sub["next"]:
        upcoming.append(("  remaining in this stage", TITLE))
        step_w = max(2, len(str((sub["i"] or 0) + len(sub["next"]))))
        for i, step in enumerate(sub["next"], (sub["i"] or 0) + 1):
            upcoming.append((f"   {i:>{step_w}}  {step}", NORMAL))
    if s["upcoming"]:
        up_name_w = min(28, max(len(row["name"]) for row in s["upcoming"]))
        basis_w = max((len(row["basis"] or "") for row in s["upcoming"]), default=0)
        for row in s["upcoming"]:
            basis = row["basis"] or ""
            text = f"{row['i']:<{num_w}}  {ellipsize(row['name'], up_name_w):<{up_name_w}}"
            if row.get("estimate_s") is not None:
                text += f"  ~{clock(row['estimate_s'])}"
            if basis:
                text += f"  {basis:<{basis_w}}"
            upcoming.append((text.rstrip(), TITLE))
            steps = row["steps"]
            if steps:
                step_w = max(2, len(str(len(steps))))
                for i, step in enumerate(steps, 1):
                    upcoming.append((f"   {i:>{step_w}}  {step}", NORMAL))
    if matrix_info and matrix_info.get("packs"):
        upcoming.append(
            (
                tr("speed 16 = control+panel × 4 PLE × 2 modes · quality 8 = GSM8K/HumanEval × 4 PLE"),
                DIM,
            )
        )
    extras = ((matrix_info or {}).get("estimate") or {}).get("extras_pending") or []
    if extras:
        arcs = sum(1 for item in extras if str(item.get("name", "")).startswith("arc-"))
        klds = sum(1 for item in extras if str(item.get("name", "")).startswith("kld-"))
        label = f"then: ARC ×{arcs} · KLD ×{klds}"
        upcoming.append((label, DIM))
    info = gpu_processes_lines(s)
    if matrix_info and matrix_info.get("packs"):
        packs = matrix_info["packs"]
        speed_done = sum(p["speed"] for p in packs)
        speed_total = len(packs) * matrix.LIMITS["speed"]
        finished_title = [
            (
                tr(
                    "FINISHED  {stages} stages + {speed_done}/{speed_total} cells",
                    stages=len(stage_rows),
                    speed_done=speed_done,
                    speed_total=speed_total,
                ),
                TITLE,
            )
        ]
    else:
        total = s["stage"]["n"]
        total_label = "?" if matrix_info and total is None else val(total)
        finished_title = [(f"FINISHED  {len(stage_rows)}/{total_label}", TITLE)]
    if fails:
        finished_title.append((f"  {fails} stages failed", ACCENT))
    return [(finished_title, completed), ("NEXT", upcoming), ("GPU & PROCESSES", info)]


def matrix_plan_cells(s):
    """Compact plan list of all matrix speed/quality cells with live marks."""
    info = s.get("matrix") or {}
    packs = [pack["name"] for pack in info.get("packs", [])]
    if not packs:
        return []
    done = {
        row["name"]: row
        for row in s.get("completed", [])
        if matrix.SPEED.fullmatch(row["name"]) or matrix.QUALITY.fullmatch(row["name"])
    }
    active = s.get("stage", {}).get("name")
    names: list[str] = []
    for setname in ("control", "panel"):
        for pack in packs:
            names.extend(
                f"speed-{setname}-{pack}-{ple}-{mode}"
                for ple in ("bf16", "f16", "iq4_nl", "q8_0")
                for mode in ("nospec", "dflash2")
            )
    for pack in packs:
        names.extend(
            f"gateB-{suite}-{pack}-{ple}"
            for ple in ("bf16", "f16", "iq4_nl", "q8_0")
            for suite in ("gsm8k", "humaneval")
        )
    lines = []
    for name in names:
        if name in done and done[name]["state"] != "running":
            row = done[name]
            mark, color = "+", GOOD
            dur = clock(row.get("elapsed_s"))[3:] if row.get("elapsed_s") is not None else ""
        elif name == active:
            mark, color, dur = ">", ACCENT, ""
        else:
            mark, color, dur = ".", DIM, ""
        if m := matrix.SPEED.fullmatch(name):
            setname, pack, ple, mode = m.groups()
            label = f"{'c' if setname == 'control' else 'p'} {pack} {ple} {'ns' if mode == 'nospec' else 'df2'}"
        elif m := matrix.QUALITY.fullmatch(name):
            suite, pack, ple = m.groups()
            label = f"{'gsm' if suite == 'gsm8k' else 'he'} {pack} {ple}"
        else:
            label = name
        text = f"{mark} {label}" + (f" {dur}" if dur else "")
        lines.append((text, color))
    return lines


def live_panel(s):
    # One row per quant: best prefill/decode of the whole current run
    # (in-memory only, accumulated by the monitor; memcheck/sanitizer
    # lines never enter the bests). Shown only when the run has metrics.
    heading = [("LIVE", TITLE)]
    best = s.get("live_best") or {}
    tail = s.get("tail_rows") or []
    if not best and not tail:
        return heading, []
    items = []
    sub = str((s.get("substep") or {}).get("name") or "")
    if "memcheck" in sub or "sanit" in sub:
        items.append((tr("now: memcheck, speed not counted"), DIM))
    for quant in sorted(best):

        def fmt(slot):
            return f"{slot[0]:.1f}" if slot else "-"

        items.append(
            (f"{quant}  prefill {fmt(best[quant].get('prefill'))}  decode {fmt(best[quant].get('decode'))}", NORMAL)
        )
    if tail:
        last = tail[-1]
        acc = f"{last['accept']:.3f}" if last.get("accept") is not None else "-"
        items.append((f"last: {last['decode_tps']:.1f} tok/s accept {acc}", NORMAL))
    return heading, items


SPARK_CHARS = "▁▂▃▄▅▆▇█"


def spark_str(vals):
    vals = [v for v in vals or [] if v is not None]
    if not vals:
        return ""
    if len(vals) == 1 or min(vals) == max(vals):
        return "▄" * len(vals)
    lo, hi = min(vals), max(vals)
    return "".join(SPARK_CHARS[round((v - lo) / (hi - lo) * 7)] for v in vals)


def dynamics_lines(s, width=200, raw_keep=6):
    """Run dynamics: active cell details/commands, cell pace/speed/durations,
    stage timeline, live log hints and raw tail."""
    tail = s.get("tail_rows") or []
    steps = s.get("stage_steps") or []
    raw_tail = s.get("raw_tail") or []
    liveness = s.get("liveness") or {}
    matrix_dyn = (s.get("matrix") or {}).get("dynamics") or {}
    stage = s.get("stage") or {}
    stage_name = stage.get("name")
    if not (
        tail
        or steps
        or raw_tail
        or matrix_dyn
        or stage_name
        or liveness.get("processes")
        or liveness.get("log_age_s") is not None
    ):
        return []
    lines: list[Any] = []
    elapsed = stage.get("elapsed_s") or 0
    header_bits = []
    if matrix_dyn.get("cells_total"):
        done, total = matrix_dyn["cells_done"], matrix_dyn["cells_total"]
        header_bits.append(f"cells {done}/{total}")
        if matrix_dyn.get("cells_percent") is not None:
            header_bits.append(f"{matrix_dyn['cells_percent']:.1f}%")
        if matrix_dyn.get("cells_per_hour") is not None:
            header_bits.append(f"{matrix_dyn['cells_per_hour']:.1f} cells/h")
    lines.append([("DYNAMICS", TITLE), (f"  {' · '.join(header_bits)}" if header_bits else "", NORMAL)])
    log_age = liveness.get("log_age_s")
    if stage_name:
        parts = [f"active  {stage_name}"]
        if stage.get("elapsed_s") is not None:
            parts.append(f"elapsed {compact_age(stage['elapsed_s'])}")
        expected = stage.get("estimate_s")
        if expected is not None:
            if stage.get("elapsed_s") is not None and stage["elapsed_s"] > expected:
                over = compact_age(stage["elapsed_s"] - expected)
                parts.append(f"expected {compact_age(expected)} (overrun +{over})")
            elif stage.get("percent") is not None:
                parts.append(f"expected {compact_age(expected)} ({stage['percent']:.1f}%)")
            else:
                parts.append(f"expected {compact_age(expected)}")
        else:
            parts.append("expected no estimate")
        if log_age is not None:
            parts.append(f"last log {compact_age(log_age)} ago")
        lines.append((" · ".join(parts), NORMAL))
    elif log_age is not None:
        lines.append((f"last log {compact_age(log_age)} ago", NORMAL))
    progress = (s.get("matrix") or {}).get("progress")
    if progress and progress.get("total"):
        total = progress["total"]
        done = progress.get("done")
        if done is None:
            lines.append((f"cell progress  no per-task output yet ({total} tasks)", DIM))
        else:
            pct = done * 100 / total if total else 0
            lines.append((f"cell progress  {done}/{total} tasks ({pct:.1f}%)", NORMAL))
    pgid = liveness.get("pgid")
    commands = [
        p.get("cmdline")
        for p in liveness.get("processes", [])
        if p.get("cmdline") and p.get("pid") != pgid and p.get("name") not in ("bash", "sh")
    ]
    prefix = "active cmd  "
    for command in commands[:2]:
        chunks = textwrap.wrap(
            command, width=max(20, width - len(prefix)), break_long_words=True, break_on_hyphens=False
        ) or [""]
        lines.append((prefix + chunks[0], NORMAL))
        lines.extend((" " * len(prefix) + chunk, NORMAL) for chunk in chunks[1:])
    recent = matrix_dyn.get("recent") or []
    if recent:
        labels = [matrix.cell_label(cell.get("name") or "") for cell in recent]
        label_w = max(len(label) for label in labels)
        for index, (label, cell) in enumerate(zip(labels, recent, strict=False)):
            actual = compact_age(cell.get("duration_s"))
            expected = cell.get("expected_s")
            if expected:
                delta = cell.get("delta_pct")
                delta_text = f"{delta:+.0f}%" if delta is not None else ""
                detail = f"{actual} vs {compact_age(expected)} {delta_text}".rstrip()
            else:
                detail = actual
            delta = cell.get("delta_pct")
            color = BAD if delta is not None and delta > 50 else WARN if delta is not None and delta > 25 else NORMAL
            lead = "recent cells " if index == 0 else "             "
            lines.append((f"{lead}{label:<{label_w}}  {detail}", color))
    speed_cells = matrix_dyn.get("recent_speed") or []
    if speed_cells:
        decodes = [cell["decode_tps"] for cell in speed_cells if cell.get("decode_tps") is not None]
        prefills = [cell["prefill_tps"] for cell in speed_cells if cell.get("prefill_tps") is not None]
        if decodes:
            average = sum(decodes) / len(decodes)
            parts = [
                f"cell speed  decode last {len(decodes)}: {decodes[-1]:.1f} tok/s "
                f"(avg {average:.1f}) {spark_str(decodes)}"
            ]
            if prefills:
                parts.append(f"prefill {prefills[-1]:.1f} tok/s")
            lines.append((" · ".join(parts), NORMAL))
    if tail and elapsed and liveness.get("log") not in (None, "run.log"):
        ppm = len(tail) * 60 / elapsed
        tps = sum(r["out_tok"] for r in tail) / elapsed
        lines.append(
            (
                f"tempo {ppm:.1f} prompts/min · {tps:.1f} output tok/s"
                f" (log tail: {len(tail)} results / stage wall time)",
                DIM,
            )
        )
    if steps:
        known = [st["duration_s"] for st in steps if st.get("duration_s")]
        median_w = known[len(known) // 2] if known else 1
        weights = []
        for st in steps:
            if st["state"] == "current":
                weights.append(max(st.get("elapsed_s") or 0, 1))
            elif st.get("duration_s"):
                weights.append(st["duration_s"])
            else:
                weights.append(median_w if median_w else 1)
        bar_len = 44
        total_w = sum(weights) or 1
        bar = ""
        for st, w in zip(steps, weights, strict=False):
            ch = "#" if st["state"] == "done" else ">" if st["state"] == "current" else "."
            bar += ch * max(1, round(bar_len * w / total_w))
        bar = bar[:bar_len].ljust(bar_len, ".")
        cur = next((st for st in steps if st["state"] == "current"), None)
        cur_txt = f"{cur['name']} {clock(cur.get('elapsed_s'))}" if cur else ""
        lines.append((f"{stage.get('name') or ''} [{bar}] {cur_txt}".strip(), NORMAL))
        flow: list[Any] = []
        for st in steps:
            if flow:
                flow.append((" · ", DIM))
            label = st["name"] + (f" {int(round(st['duration_s']))}s" if st.get("duration_s") else "")
            col = GOOD if st["state"] == "done" else ACCENT if st["state"] == "current" else DIM
            flow.append((label, col))
        lines.append(flow)
    if tail:
        dec = spark_str([r["decode_tps"] for r in tail])
        acc = spark_str([r.get("accept") for r in tail])
        suffix = f"  accept {acc}" if acc else ""
        lines.append((f"engine log · per-prompt decode tok/s {dec}{suffix}", NORMAL))
    if raw_tail and raw_keep > 0:
        lines.append(("RAW LOG", TITLE))
        for ln in raw_tail[-raw_keep:]:
            if "FAIL" in ln or re.search(r"ERROR SUMMARY: [1-9]", ln):
                color = BAD
            elif "passed" in ln or "ERROR SUMMARY: 0" in ln:
                color = GOOD
            else:
                color = NORMAL
            lines.append((ellipsize(ln, max(8, width)), color))
    return lines


def tail_table_lines(rows):
    if not rows:
        return []
    lines = [f"{'PROMPT':>6} | {'IN tok':>6} | {'MODE':<8} | {'OUT tok':>7} | {'tok/s':>7} | {'accept':>6}"]
    for r in rows:
        acc = f"{r['accept']:.3f}" if r.get("accept") is not None else "-"
        in_tok = str(r["in_tok"]) if r.get("in_tok") is not None else "-"
        lines.append(
            f"{r['prompt']:>6} | {in_tok:>6} | {r['mode']:<8} | {r['out_tok']:>7} | {r['decode_tps']:>7.1f} | {acc:>6}"
        )
    return lines


def local_clock_text(moment):
    """System-local clock with derived UTC offset and zone name."""
    local = time.localtime(moment)
    offset = getattr(local, "tm_gmtoff", None)
    if offset is None:
        offset = -time.timezone if not local.tm_isdst else -time.altzone
    sign = "+" if offset >= 0 else "-"
    hours, minutes = divmod(abs(int(offset)) // 60, 60)
    utc = f"UTC{sign}{hours}" + (f":{minutes:02d}" if minutes else "")
    zone = getattr(local, "tm_zone", None) or time.tzname[local.tm_isdst] or time.strftime("%Z", local)
    return f"[{utc}] {zone} {time.strftime('%H:%M:%S', local)}"


def _item_segments(item):
    if isinstance(item, list):
        return item
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
        return [item]
    if isinstance(item, str):
        return [(item, NORMAL)]
    return [(item_text(item), NORMAL)]


def clip_item(item, width):
    out = []
    remaining = max(0, width)
    for text, color in _item_segments(item):
        if remaining <= 0:
            break
        if len(text) > remaining:
            part = text[:remaining]
            if remaining > 1:
                part = part[:-1] + "…"
            out.append((part, color))
            remaining = 0
            break
        out.append((text, color))
        remaining -= len(text)
    return out or [("", NORMAL)]


def _process_row(p):
    name = ellipsize(p.get("name") or p.get("comm") or "process", 22)
    cpu = p.get("cpu_pct")
    cpu_text = f"{cpu:5.1f}%" if isinstance(cpu, (int, float)) else "     -"
    rss = p.get("rss_kib")
    rss_text = format_mem(rss) if rss is not None else "-"
    state = p.get("state", "?")
    text = (
        f"{p.get('pid', 0):7}  {state}  {name:<22} {cpu_text} {rss_text:>8} "
        f"{clock(p.get('elapsed_s'))}"
    )
    return (text, GOOD if state == "R" else NORMAL)


def gpu_processes_lines(s, width=200):
    lv = s.get("liveness") or {}
    running = s.get("state") == "running"
    rows: list[Any] = []
    if lv.get("pgid") is not None or lv.get("leader") is not None or lv.get("processes"):
        leader = lv.get("leader")
        if leader is True:
            status, status_color = "alive", GOOD
        elif leader is False:
            status, status_color = "lost", BAD
        else:
            status, status_color = "unknown", DIM
        count = len(lv.get("processes") or [])
        word = "proc" if count == 1 else "procs"
        rows.append(
            [
                ("PGID ", TITLE),
                (val(lv.get("pgid")), NORMAL),
                (" (", NORMAL),
                (status, status_color),
                (f", {count} {word})", BAD if running and count == 0 else NORMAL),
            ]
        )
    if lv.get("checkpoint_mtime") is not None or lv.get("checkpoint_age_s") is not None:
        rows.append((f"last checkpoint {compact_age(lv.get('checkpoint_age_s'))} ago", NORMAL))
    if lv.get("log_age_s") is not None:
        log_age = lv["log_age_s"]
        expected = (s.get("stage") or {}).get("estimate_s")
        warn_after = expected * 1.5 if expected else LOG_WARN_SECONDS
        bad_after = expected * 2.5 if expected else LOG_BAD_SECONDS
        log_color = (
            BAD if running and log_age > bad_after else WARN if running and log_age > warn_after else NORMAL
        )
        rows.append([("no log output ", NORMAL), (compact_age(log_age) + " ago", log_color)])
    if not s.get("gpu"):
        rows.append(("GPU " + str(s.get("gpu_status", "unavailable")), DIM))
    rows.extend(gpu_line(gpu) for gpu in s.get("gpu") or [])
    procs = lv.get("processes") or []
    if procs:
        rows.append(("    PID  S  PROCESS                    %CPU      RSS  ELAPSED", DIM))
        rows.extend(_process_row(p) for p in procs)
    return rows


def stages_lines(s, width=200):
    if s.get("state") == "idle":
        return []
    (_, finished), (_, upcoming), _ = panels(s)
    matrix_info = s.get("matrix") or {}
    completed = [
        row
        for row in s.get("completed", [])
        if not (matrix_info and (matrix.SPEED.fullmatch(row["name"]) or matrix.QUALITY.fullmatch(row["name"])))
    ]
    stage = s.get("stage") or {}
    stage_name = stage.get("name")
    active = bool(stage_name and stage_name != "preflight" and s.get("state") == "running")
    has_plan = bool(finished or upcoming or active or matrix_info.get("packs"))
    if not has_plan:
        return [("No stage plan yet", DIM)]
    rows: list[Any] = []
    summary_bits = []
    if completed:
        word = "stage" if len(completed) == 1 else "stages"
        summary_bits.append(f"{len(completed)} {word} done")
    estimate = matrix_info.get("estimate") or {}
    if estimate.get("cells_total"):
        summary_bits.append(f"{estimate.get('cells_done', 0)}/{estimate['cells_total']} cells")
    fails = sum(1 for row in completed if row.get("state") == "fail")
    if fails:
        summary_bits.append(f"{fails} failed")
    if summary_bits:
        rows.append((ellipsize(" · ".join(summary_bits), width), DIM))
    rows.extend(clip_item(item, width) for item in finished)
    if active:
        index = val(stage.get("i")) if stage.get("n") is None else f"{val(stage.get('i'))}/{stage.get('n')}"
        text = f"> {index:>5} run   {val(stage_name)}  {clock(stage.get('elapsed_s'))}"
        rows.append((ellipsize(text, width), ACCENT))
    rows.extend(clip_item(item, width) for item in upcoming)
    return rows


def _command_lines(command):
    first = "Command: " + (command.get("name") or "-")
    details = []
    if command.get("model"):
        details.append(f"model {command['model']}")
    if command.get("quant"):
        details.append(f"quant {command['quant']}")
    if command.get("ple"):
        details.append(f"PLE {command['ple']}")
    if details:
        first += " · " + " · ".join(details)
    second = []
    if command.get("mode"):
        second.append(f"mode {command['mode']}")
    if command.get("layout"):
        second.append(command["layout"])
    if command.get("out_dir"):
        second.append(f"out-dir {command['out_dir']}")
    rows: list[Any] = [(first, NORMAL)]
    if second:
        rows.append(("         " + " · ".join(second), NORMAL))
    return rows


def _artifact_text(artifacts):
    parts = []
    if artifacts.get("done") is not None and artifacts.get("total"):
        parts.append(f"progress {artifacts['done']}/{artifacts['total']}")
    if artifacts.get("step") is not None:
        step_label = artifacts.get("label") or "step"
        step = f"{step_label} {artifacts['step']}"
        if artifacts.get("step_total") and artifacts["step_total"] >= artifacts["step"]:
            step += f"/{artifacts['step_total']}"
        parts.append(step)
    if artifacts.get("records"):
        parts.append(f"records {artifacts['records']}")
    if artifacts.get("tokens"):
        parts.append(f"tokens {artifacts['tokens']}")
    if artifacts.get("latest"):
        parts.append(f"latest {artifacts['latest']}")
    if artifacts.get("age_s") is not None:
        parts.append(f"{compact_age(artifacts['age_s'])} ago")
    if not parts:
        parts.append(f"{artifacts.get('files', 0)} files")
    return "Artifacts: " + " · ".join(parts)


def _stage_step_lines(s, width):
    steps = s.get("stage_steps") or []
    if not steps:
        return []
    known = [st["duration_s"] for st in steps if st.get("duration_s")]
    median_w = known[len(known) // 2] if known else 1
    weights = []
    for st in steps:
        if st["state"] == "current":
            weights.append(max(st.get("elapsed_s") or 0, 1))
        elif st.get("duration_s"):
            weights.append(st["duration_s"])
        else:
            weights.append(median_w if median_w else 1)
    bar_len = min(44, max(12, width - 28))
    total_w = sum(weights) or 1
    bar = ""
    for st, weight in zip(steps, weights, strict=False):
        ch = "#" if st["state"] == "done" else ">" if st["state"] == "current" else "."
        bar += ch * max(1, round(bar_len * weight / total_w))
    bar = bar[:bar_len].ljust(bar_len, ".")
    cur = next((st for st in steps if st["state"] == "current"), None)
    cur_text = f"{cur['name']} {clock(cur.get('elapsed_s'))}" if cur else ""
    rows: list[Any] = [
        (f"step progress [{bar}] {cur_text}".strip(), NORMAL)
    ]
    flow: list[Any] = []
    for st in steps:
        if flow:
            flow.append((" · ", DIM))
        label = st["name"] + (f" {int(round(st['duration_s']))}s" if st.get("duration_s") else "")
        color = GOOD if st["state"] == "done" else ACCENT if st["state"] == "current" else DIM
        flow.append((label, color))
    rows.append(flow)
    return rows


def _matrix_progress_lines(s, width):
    matrix_info = s.get("matrix") or {}
    matrix_dyn = matrix_info.get("dynamics") or {}
    rows: list[Any] = []
    if matrix_dyn.get("cells_total"):
        bits = [f"cells {matrix_dyn.get('cells_done')}/{matrix_dyn.get('cells_total')}"]
        if matrix_dyn.get("cells_percent") is not None:
            bits.append(f"{matrix_dyn['cells_percent']:.1f}%")
        if matrix_dyn.get("cells_per_hour") is not None:
            bits.append(f"{matrix_dyn['cells_per_hour']:.1f} cells/h")
        rows.append((" · ".join(bits), NORMAL))
    progress = matrix_info.get("progress")
    if progress and progress.get("total"):
        total = progress["total"]
        done = progress.get("done")
        if done is None:
            rows.append((f"cell progress  no per-task output yet ({total} tasks)", DIM))
        else:
            rows.append((f"cell progress  {done}/{total} tasks ({done * 100 / total:.1f}%)", NORMAL))
    recent = matrix_dyn.get("recent") or []
    if recent:
        labels = [matrix.cell_label(cell.get("name") or "") for cell in recent]
        label_w = max(len(label) for label in labels)
        for index, (label, cell) in enumerate(zip(labels, recent, strict=False)):
            actual = compact_age(cell.get("duration_s"))
            expected = cell.get("expected_s")
            if expected:
                delta = cell.get("delta_pct")
                delta_text = f"{delta:+.0f}%" if delta is not None else ""
                detail = f"{actual} vs {compact_age(expected)} {delta_text}".strip()
            else:
                detail = actual
            delta = cell.get("delta_pct")
            color = BAD if delta is not None and delta > 50 else WARN if delta is not None and delta > 25 else NORMAL
            lead = "recent cells " if index == 0 else "             "
            rows.append((f"{lead}{label:<{label_w}}  {detail}", color))
    speed_cells = matrix_dyn.get("recent_speed") or []
    if speed_cells:
        decodes = [cell["decode_tps"] for cell in speed_cells if cell.get("decode_tps") is not None]
        prefills = [cell["prefill_tps"] for cell in speed_cells if cell.get("prefill_tps") is not None]
        if decodes:
            average = sum(decodes) / len(decodes)
            parts = [
                f"cell speed  decode last {len(decodes)}: {decodes[-1]:.1f} tok/s "
                f"(avg {average:.1f}) {spark_str(decodes)}"
            ]
            if prefills:
                parts.append(f"prefill {prefills[-1]:.1f} tok/s")
            rows.append((" · ".join(parts), NORMAL))
    return rows


def _live_lines(s):
    _heading, items = live_panel(s)
    rows: list[Any] = []
    for index, item in enumerate(items):
        prefix = "Live  " if index == 0 else "      "
        rows.append((prefix + item_text(item), NORMAL))
    return rows


def _plan_cell_lines(s, width):
    cells = matrix_plan_cells(s) if s.get("matrix") else []
    if not cells:
        return []
    done_count = sum(1 for text, _color in cells if text.startswith("+"))
    rows: list[Any] = [(f"Plan cells  {done_count}/{len(cells)}", TITLE)]
    col_w = max(len(text) for text, _color in cells) + 2
    cols = max(1, min(4, max(1, width - 2) // max(1, col_w)))
    for start in range(0, len(cells), cols):
        segments: list[Any] = []
        chunk = cells[start : start + cols]
        for index, (text, color) in enumerate(chunk):
            segments.append((text, color))
            if index < len(chunk) - 1:
                segments.append((" " * max(1, col_w - len(text)), NORMAL))
        rows.append(segments)
    return rows


def progress_lines(s, width=200):
    rows: list[Any] = []
    activity = current_metrics(s)
    if activity and activity != "awaiting output":
        rows.append(("Activity  " + activity, NORMAL))
    info = s.get("progress") or {}
    loading = info.get("loading")
    if loading and loading.get("total_bytes"):
        pct = loading.get("percent")
        bar = mini_bar(pct, 16, unknown=pct is None)
        done = format_bytes(loading.get("done_bytes") or 0)
        total = format_bytes(loading.get("total_bytes") or 0)
        if pct is None:
            pct_text = "—"
        elif float(pct).is_integer():
            pct_text = f"{int(pct)}%"
        else:
            pct_text = f"{pct:.1f}%"
        rate = loading.get("rate_bps")
        rate_text = f" · {format_rate(rate)}" if rate is not None else ""
        rows.append((f"Loading: {done} / {total} ({pct_text}){rate_text} {bar}", ACCENT))
    command = info.get("command")
    if command:
        rows.extend(_command_lines(command))
    artifacts = info.get("artifacts")
    if artifacts:
        rows.append((_artifact_text(artifacts), NORMAL))
    rows.extend(_matrix_progress_lines(s, width))
    rows.extend(_stage_step_lines(s, width))
    tail = s.get("tail_rows") or []
    counters = s.get("counters") or {}
    stage_counts = s.get("stage_counters") or {}
    if counters or stage_counts:
        shown = counters or stage_counts
        rows.append(("Counters  " + metrics(shown), NORMAL))
        if stage_counts and counters and stage_counts != counters:
            rows.append(("Log       " + metrics(stage_counts), DIM))
    if tail:
        dec = spark_str([r["decode_tps"] for r in tail])
        acc = spark_str([r.get("accept") for r in tail])
        last = tail[-1]
        bits = [f"tokens {sum(r['out_tok'] for r in tail)}", f"prompts {len(tail)}"]
        bits.append(f"decode {last['decode_tps']:.1f} tok/s {dec}".strip())
        if acc:
            bits.append(f"accept {acc}")
        rows.append((" · ".join(bits), NORMAL))
    rows.extend(_live_lines(s))
    rows.extend(_plan_cell_lines(s, width))
    if not rows:
        rows.append(("Waiting for progress...", DIM))
    return rows


ISO_UTC_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)(?=\s|$)")


def localize_log_line(line):
    text = line if isinstance(line, str) else str(line)
    match = ISO_UTC_RE.match(text)
    if not match:
        return text
    try:
        moment = datetime.fromisoformat(match.group(1).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return text
    local = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(moment))
    return local + text[match.end() :]


def log_tail_lines(s, tail, width=200):
    source = tail if tail else (s.get("raw_tail") or [])
    if source:
        rows: list[Any] = []
        for raw_line in source:
            norm = localize_log_line(raw_line)
            if "FAIL" in norm or re.search(r"ERROR SUMMARY: [1-9]", norm):
                color = BAD
            elif "passed" in norm or "ERROR SUMMARY: 0" in norm:
                color = GOOD
            else:
                color = NORMAL
            wrapped_lines = (
                textwrap.wrap(norm, max(8, width), break_long_words=True, break_on_hyphens=False) or [""]
            )
            rows.extend((line, color) for line in wrapped_lines)
        return rows
    if rows := s.get("tail_rows"):
        return [(line, NORMAL) for line in tail_table_lines(rows)]
    return [("no log output yet", DIM)]


def header(s, width):
    a, b = s["stage"], s["substep"]
    moment = datetime.fromisoformat(s["observed_at"]).timestamp()
    plan = s.get("planned_s") if s["state"] == "running" else None
    elapsed = s.get("elapsed_s")
    eta_text = clock(s["eta_s"]) if s.get("eta_s") is not None else "—"
    active_age = s["liveness"].get("process_activity_age_s")
    if active_age is None:
        active_age = s["liveness"].get("activity_age_s")
    if s["state"] == "running":
        active = f"   active {ago(active_age)} ago" if active_age is not None else "   active —"
    else:
        active = ""
    finish = ""
    if s.get("eta_s") is not None:
        when = time.strftime("%H:%M:%S", time.localtime(moment + s["eta_s"]))
        finish = f"   finish ~{when}"
    elif plan and elapsed is not None:
        seconds = plan - elapsed
        when = time.strftime("%H:%M:%S", time.localtime(moment + seconds))
        label = "planned finish" if seconds < 0 else "finish"
        finish = f"   {label} ~{when}"
    meta = (
        f" RUN: {s['run_id']}   STATUS: {s['state'].upper()}{active}   "
        f"{local_clock_text(moment)}   ETA: {eta_text}{finish}"
    )
    result: list[Any] = [(ellipsize(meta, width).ljust(width)[:width], BAND)]

    def index(item):
        return f"{val(item['i'])}" if item["n"] is None else f"{val(item['i'])}/{item['n']}"

    def basis_text(basis, samples, detail=None):
        if not basis:
            return "—"
        if basis == "history":
            return f"history n={samples}" if samples is not None else "history"
        if basis == "memcheck-budget":
            return "memcheck budget"
        if basis == "gate-b-variants":
            return "gate-b variants"
        if basis == "matrix-scaled":
            return f"matrix scaled {detail}" if detail else "matrix scaled"
        if basis == "matrix-pack":
            return f"matrix pack n={samples}" if samples is not None else "matrix pack"
        if basis == "matrix-kind":
            return f"matrix kind n={samples}" if samples is not None else "matrix kind"
        if basis == "matrix-extra":
            return "—"
        if basis == "matrix-all":
            return f"matrix n={samples}" if samples is not None else "matrix"
        if basis.startswith("analog-"):
            return f"analog {basis.removeprefix('analog-')}"
        return basis

    run_total = "elapsed / expected"
    if plan:
        run_total = "plan ~" + clock(plan)
    elif s.get("eta_s") is not None and elapsed is not None:
        run_total = "total ~" + clock(elapsed + s["eta_s"])
    cur_failed = s["state"] in ("failed", "stopped") or any(
        e in ("errors", "mismatches", "error_lines", "leader-lost", "run-failed")
        or (a["name"] and e == f"failed:{a['name']}")
        for e in s["errors"]
    )
    stage_color = BAD if cur_failed else GOOD
    result.extend(progress("RUN", "time", run_total, dict(s, estimate_s=plan), width, TITLE))
    result.extend(progress("STAGE", index(a), val(a["name"]), a, width, stage_color))
    result.extend(progress("STEP", index(b), val(b["name"]), b, width, ACCENT))
    result.append((ellipsize("Now   " + current_metrics(s), width), NORMAL))

    has_estimates = bool(
        s.get("eta_s") is not None
        or plan
        or a.get("estimate_s") is not None
        or b.get("estimate_s") is not None
    )
    if not has_estimates:
        result.append(("", DIM))
        return result
    if a["name"] is None:
        stage_part = "stage = " + ("between stages" if s["state"] == "running" else "exit " + val(s["exit_code"]))
    elif a["estimate_s"] is not None:
        stage_eta = clock(a["eta_s"]) if a["eta_s"] is not None else "overrun"
        stage_part = (
            f"stage = {basis_text(a['basis'], a['samples'], a.get('basis_detail'))} {clock(a['estimate_s'])}"
            f" − elapsed {clock(a['elapsed_s'])} = {stage_eta}"
        )
    else:
        stage_part = f"stage = {basis_text(a['basis'], a['samples'], a.get('basis_detail'))}"
    single_step = (
        a["name"] is not None
        and b["name"] == a["name"]
        and b.get("estimate_s") == a.get("estimate_s")
        and b.get("elapsed_s") == a.get("elapsed_s")
        and b.get("basis") == a.get("basis")
    )
    if b["name"] is None:
        step_part = "step = —"
    elif single_step:
        step_part = "step = same"
    elif b["estimate_s"] is not None:
        step_eta = clock(b["eta_s"]) if b["eta_s"] is not None else "overrun"
        step_part = (
            f"step = {basis_text(b['basis'], b.get('samples'), b.get('basis_detail'))} {clock(b['estimate_s'])}"
            f" − elapsed {clock(b['elapsed_s'])} = {step_eta}"
        )
    else:
        step_part = f"step = {basis_text(b['basis'], b.get('samples'), b.get('basis_detail'))}"
    matrix_est = (s.get("matrix") or {}).get("estimate") or {}
    if s.get("eta_source") == "matrix" and matrix_est:
        done, total = matrix_est.get("cells_done"), matrix_est.get("cells_total")
        remaining_text = clock(s["eta_s"]) if s["eta_s"] is not None else "overrun"
        run_part = f"run = matrix {val(done)}/{val(total)} cells remaining {remaining_text}"
    elif plan:
        source_label = s.get("eta_source") or "plan"
        if source_label in ("checkpoint", "checkpoints"):
            source_label = "plan"
        run_part = f"run = {source_label} {clock(plan)} − elapsed"
    else:
        run_part = f"run = Σ remaining stages = {clock(s['eta_s']) if s['eta_s'] is not None else '—'}"
    if matrix_est.get("extras_pending"):
        run_part += " + ARC/KLD"
    eta_line = f"ETA based on: {run_part} | {stage_part} | {step_part}"
    result.append((ellipsize(eta_line, width), DIM))
    return result


def _plain_wrapped(item, width):
    return textwrap.wrap(item_text(item), max(8, width), break_long_words=True, break_on_hyphens=False) or [""]


def plain(s, tail, width=124):
    if s["state"] == "idle":
        return "IDLE   " + idle_text(s)
    lines = [text.rstrip() for text, _ in header(s, width)]
    for heading, items in (
        ("STAGES", stages_lines(s, width)),
        ("GPU & PROCESSES", gpu_processes_lines(s, width)),
    ):
        if items:
            lines.append(heading)
            for item in items:
                lines.extend(_plain_wrapped(item, width))
    log_name = s["liveness"].get("log")
    log_items = log_tail_lines(s, tail, width)
    if log_items and any(item_text(item) != "no log output yet" for item in log_items):
        lines.append("LOG TAIL" + (f"  {log_name}" if log_name else ""))
        for item in log_items:
            lines.extend(_plain_wrapped(item, width))
    progress = progress_lines(s, width)
    if progress:
        lines.append("PROGRESS")
        for item in progress:
            lines.extend(_plain_wrapped(item, width))
    return "\n".join(lines)
