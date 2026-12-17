"""History and quality table renderers."""

import json
import math
import re
from typing import Any

from infertop import runtime
from infertop.i18n import tr
from infertop.parsers import quantmeta
from infertop.parsers.quantfilter import BASE_FILTER_LEGEND, filter_base_rows
from infertop.render.common import (
    ACCENT,
    BAD,
    BAND,
    BLUE,
    BRANCH,
    BUCKET_DIGIT,
    BUCKET_K,
    DIM,
    DOWN,
    GOOD,
    HEADER,
    MODEL,
    MODIFIER,
    NORMAL,
    QUANT_BIT_1,
    QUANT_BIT_2,
    QUANT_BIT_3,
    QUANT_BIT_4,
    QUANT_BIT_5,
    QUANT_BIT_6,
    QUANT_BIT_8,
    QUANT_BIT_16,
    QUANT_FAMILY_IQ,
    QUANT_FAMILY_Q,
    QUANT_MOD1,
    QUANT_MOD2,
    QUANT_NEUTRAL,
    QUANT_UNDERSCORE,
    REFERENCE,
    TITLE,
    WARN,
    WHITE,
    align_cell,
    branch_text,
    ellipsize,
    item_text,
    reference_bg_style,
    reference_mark,
    segment_width,
    val,
    wrap_item,
    wrapped,
)

SUMMARY_TOPOLOGY_ORDER = {"1gpu": 0, "2gpu-pcie-nop2p": 1, "2gpu-nvlink": 2}


def _topology_value(value):
    text = str(value or "").strip().lower()
    if text in SUMMARY_TOPOLOGY_ORDER:
        return text
    if text == "2gpu-nop2p":
        return "2gpu-pcie-nop2p"
    return "1gpu"


def _overlap_value(value):
    return value if value in ("on", "off") else None




def history_label(row):
    p = row["protocol"]
    prefix = "*manual " if row["source"] == "manual" else ""
    label = f"{prefix}{row['kind']} / {val(p['mode'])}"
    if row.get("project"):
        label = f"{val(p['mode'])} / {row['current']['run_id']}"
    carveout = (p.get("flags") or {}).get("carveout")
    if carveout in ("default", "gdn", "gqa", "both"):
        label += f" / {carveout}"
    if not row.get("project"):
        label += f" / {row['current']['run_id']}"
    running = bool(row.get("partial") or (row.get("current") or {}).get("status") == "running")
    if row["diagnostic"]:
        label += f" / {row['source_path'].rsplit('/', 1)[-1]}"
    elif not row["comparable"] and row["source"] != "manual" and not running:
        label += " / incompatible protocol"
    if row["source"] == "legacy":
        label += " / legacy"
    if running:
        label += tr(" / running · partial data")
    return label


MODEL_SIZE = re.compile(r"(?<![a-z0-9])(a?)(\d+(?:\.\d+)?)(b)(?=$|[-_.])", re.I)


def model_segments(model):
    segments = []
    pos = 0
    for match in MODEL_SIZE.finditer(model):
        number, suffix = match[2], match[3]
        segments.extend([(model[pos : match.start(2)], MODEL), (number, GOOD), (suffix, BLUE)])
        pos = match.end()
    segments.append((model[pos:], MODIFIER if pos else MODEL))
    return [(txt, color) for txt, color in segments if txt]


QUANT_PREFIX_COLOR = MODIFIER
QUANT_BODY_COLOR = QUANT_NEUTRAL
QUANT_SUFFIX_COLOR = QUANT_MOD1

ROLE_STYLES = {
    "recipe": MODIFIER,
    "family_q": QUANT_FAMILY_Q,
    "family_iq": QUANT_FAMILY_IQ,
    "bits_1": QUANT_BIT_1,
    "bits_2": QUANT_BIT_2,
    "bits_3": QUANT_BIT_3,
    "bits_4": QUANT_BIT_4,
    "bits_5": QUANT_BIT_5,
    "bits_6": QUANT_BIT_6,
    "bits_8": QUANT_BIT_8,
    "bits_16": QUANT_BIT_16,
    "mod1": QUANT_MOD1,
    "mod2": QUANT_MOD2,
    "underscore": QUANT_UNDERSCORE,
    "neutral": QUANT_NEUTRAL,
}


def role_style(role):
    """Map a quant grammar role to a render style."""
    return ROLE_STYLES.get(role, QUANT_NEUTRAL)


def quant_segments(quant, color=None):
    """Render quant tokens with role-based styles (or one override color)."""
    if color is not None:
        return [(quantmeta.canonical_name(val(quant)), color)]
    return [(text, role_style(role)) for text, role in quantmeta.quant_tokens(quant)]


def model_heading_segments(model, description, width):
    """Model name (bright) and its description (dimmed) on one line."""
    name = _display_model(model)
    desc = val(description) if description else ""
    if not desc:
        return [(name, MODEL)]
    sep = " · "
    room = width - len(name) - len(sep)
    if room <= 0:
        return [(name, MODEL)]
    return [(name, MODEL), (sep, DIM), (ellipsize(desc, room), DIM)]


SPEED_COLUMNS = ("current", "prev", "base")
SPEED_HEADERS = ("CURRENT", "Δ BASE", "PREV", "BASE")
HISTORY_SPEEDS = ("decode_tps", "prefill_tps")
HISTORY_SORTS = ("decode", "delta_decode", "prefill", "delta_prefill", "prompt")
EXTRAS = (
    ("ACCEPT", "avg_accept", "median", 1),
    ("TTFT s", "ttft_s", "median", 1),
    ("VRAM MiB", "vram_peak_mib", "max", 1),
    ("RSS MiB", "host_rss_kb", "max", 1024),
)
WIDE_EXTRAS = EXTRAS[:2]


def table_value(row, field, metric):
    return (row[field] or {}).get("metrics", {}).get(metric, {}).get("best")


def speed_delta(row, metric):
    current = table_value(row, "current", metric)
    base = table_value(row, "base", metric)
    if current is None or not base:
        return None
    delta = (current / base - 1) * 100
    return delta if math.isfinite(delta) else None


def sort_history(rows, sort):
    phase = sort.removeprefix("delta_")

    def key(row):
        if sort == "prompt":
            value = row["protocol"]["prompt_len"]
        elif sort.startswith("delta_"):
            value = speed_delta(row, f"{phase}_tps")
        else:
            value = table_value(row, "current", f"{phase}_tps")
        return value is not None, value or 0

    return sorted(rows, key=key, reverse=True)


def history_groups(rows, sort):
    models: dict[Any, Any] = {}
    for row in rows:
        models.setdefault(row["model"], {}).setdefault(row["quant"], []).append(row)
    for model, quants in sorted(models.items(), key=lambda item: val(item[0]).casefold()):
        sizes: dict[Any, Any] = {}
        for quant, series in quants.items():
            recorded = [run for row in series for run in row["series"] if run.get("bpw") or run.get("pack_bytes")]
            sizes[quant] = max(recorded, key=lambda run: (run["started_at"] or "", run["run_id"]), default={})
        known = [size for size in sizes.values() if size]
        # If byte sizes cover every known pack, they give a common scale
        # when only some of those packs also report BPW.
        by_bytes = all(size.get("pack_bytes") for size in known) and any(not size.get("bpw") for size in known)

        def rank(quant, sizes=sizes, by_bytes=by_bytes):
            size = sizes[quant]
            if not by_bytes and size.get("bpw"):
                return 0, size["bpw"], val(quant).casefold()
            if size.get("pack_bytes"):
                return 1, size["pack_bytes"], val(quant).casefold()
            return 2, 0, val(quant).casefold()

        for quant in sorted(quants, key=rank):
            yield model, quant, bool(sizes[quant]), sort_history(quants[quant], sort)


def peak_group(row):
    protocol = {k: v for k, v in row["protocol"].items() if k != "ple"}
    return row["kind"], row["model"], row["synthetic"], json.dumps(protocol, sort_keys=True)


def history_peaks(measurements):
    peaks: dict[Any, Any] = {}
    for row in measurements:
        p = row["protocol"]
        if not row["comparable"] or p.get("ple") == "bf16":
            continue
        group = peak_group(row)
        for metric in HISTORY_SPEEDS:
            for field in SPEED_COLUMNS:
                if (value := table_value(row, field, metric)) is not None:
                    key = (group, metric, field)
                    peaks[key] = max(peaks.get(key, value), value)
    return peaks


def speed_cells(row, metric, peaks):
    group = peak_group(row)
    result = []
    for field in SPEED_COLUMNS:
        value = table_value(row, field, metric)
        winner = (
            row["comparable"]
            and value is not None
            and row["protocol"].get("ple") != "bf16"
            and value == peaks.get((group, metric, field))
        )
        result.append([(f"{value:.1f}" if value is not None else "-", GOOD if winner else WHITE)])
    delta = speed_delta(row, metric)
    if delta is None:
        change = [("n/a", DIM)]
    else:
        shown = round(delta, 1)
        text = f"{shown:+.1f}%" if shown else "0.0%"
        color = GOOD if shown > 0 else DOWN if shown < 0 else DIM
        change = [(text, color)]
        # The BASE run often ran a different mode/KV (legacy bases), which
        # makes a bare delta misleading -- name it next to the number.
        bp = (row.get("base") or {}).get("protocol") or row["protocol"]
        change.append((f" {val(bp.get('mode'))}/{val(bp.get('kv'))}", DIM))
    result.insert(1, change)
    return result


def layout_line(cells, widths, first_numeric, boundaries=()):
    boundaries = set(boundaries)
    result = []
    for i, (cell, width) in enumerate(zip(cells, widths, strict=False)):
        if i:
            result.append((" │ ", DIM) if i in boundaries else ("  ", WHITE))
        result.extend(align_cell(cell, width, i >= first_numeric))
    return result


def _wrapped_rows(text, width, color=TITLE):
    return [[(t, c)] for t, c in wrapped(text, width, color)]


def _screen_title(tab, fields, width):
    """One TUI-style title line: app · screen · tab, then labelled state fields."""
    segments = [
        ("infertop", TITLE),
        (" · ", DIM),
        ("History", TITLE),
        (" · ", DIM),
        (tr(tab), ACCENT),
    ]
    if fields:
        segments.append(("   ", DIM))
        for index, (label, value) in enumerate(fields):
            if index:
                segments.append((" · ", DIM))
            segments.append((tr(label) + ": ", DIM))
            segments.append((value, ACCENT))
    return wrap_item(segments, width)


def _history_intro(
    history,
    width,
    extra,
    sort,
    base_only,
    measurements,
    *,
    prompt_min=2000,
    changed_only=False,
    show_legacy=False,
):
    rows = []
    title = "ADDITIONAL METRICS" if extra else "tok/s"
    sort_label = sort.replace("delta_", "Δ ").upper()
    filter_label = "BASE ONLY" if base_only else "all quants"
    rows += _screen_title(
        "Detailed",
        (("Metrics", title), ("Sort", sort_label), ("Filter", filter_label)),
        width,
    )
    rows += _wrapped_rows(
        f"FILTERS: prompt≥{prompt_min} · changes: {'only' if changed_only else 'all'} · "
        f"legacy/incompatible: {'shown' if show_legacy else 'hidden'} · repeats: collapsed (Enter)",
        width,
        DIM,
    )
    if run_id := history.get("selected_run"):
        rows += _wrapped_rows(f"Run {run_id}", width, BAND)
    if history.get("view") == "project":
        rows += _wrapped_rows("CURRENT = best real decode   BASE = first run for model + prompt + quant", width, DIM)
        rows += _wrapped_rows(
            "PREV = completed greedy run immediately before CURRENT   j/k select   Enter runs", width, DIM
        )
    else:
        rows += _wrapped_rows(
            "BASE = best in the first completed run in this series   n/a = delta unavailable", width, DIM
        )
        rows += _wrapped_rows(
            "PREV = previous completed run with the same model, quant, prompt, mode, kind and protocol",
            width,
            DIM,
        )
        rows += _wrapped_rows("- in PREV = no earlier compatible value for this metric", width, DIM)
        if measurements and not any(row["prev"] for row in measurements):
            rows += _wrapped_rows("Each displayed series has one compatible run so far.", width, DIM)
    rows += _wrapped_rows("SYN = synthetic (dim)    *manual = documentation    gate = Gate A", width, DIM)
    rows += _wrapped_rows(
        tr("Legend: PROMPT SIZE = input prompt tokens; mode/KV after Δ BASE belongs to BASE."), width, DIM
    )
    rows += _wrapped_rows("b: " + BASE_FILTER_LEGEND, width, DIM)
    if history.get("view") == "project":
        rows += _wrapped_rows(
            "Project baselines may span modes and KV. --protocol-series compares exact protocols.", width, DIM
        )
        if not history.get("synthetic_included"):
            rows += _wrapped_rows("--hide-synthetic: synthetic rows hidden.", width, DIM)
    else:
        rows += _wrapped_rows(
            "Greedy compatible measurements only for BASE, PREV and green max (excluding BF16 PLE)", width, DIM
        )
    if not measurements and history.get("view") == "project":
        message = (
            "No base-quant measurements match these filters."
            if base_only
            else "No measured real runs match these filters."
        )
        rows += _wrapped_rows(message, width, DIM)
    return rows


def _legacy_or_incompatible(row):
    current = row.get("current") or {}
    running = bool(row.get("partial") or current.get("status") == "running")
    if row.get("source") == "legacy":
        return True
    return not row.get("comparable") and not running and row.get("source") != "manual"


def _detailed_filter_rows(rows, *, prompt_min, changed_only, show_legacy):
    result = []
    for row in rows:
        prompt_len = (row.get("protocol") or {}).get("prompt_len") or 0
        if prompt_min and prompt_len < prompt_min:
            continue
        if not show_legacy and _legacy_or_incompatible(row):
            continue
        if changed_only:
            deltas = [speed_delta(row, metric) for metric in HISTORY_SPEEDS]
            if not any(delta is not None and abs(delta) > 1e-9 for delta in deltas):
                continue
        result.append(row)
    return result


def _detailed_source_rows(history, sort, base_only, prompt_min, changed_only, show_legacy):
    source_rows = history.get("rows", [])
    if base_only:
        source_rows = filter_base_rows(source_rows)
    source_rows = _detailed_filter_rows(
        source_rows,
        prompt_min=prompt_min,
        changed_only=changed_only,
        show_legacy=show_legacy,
    )
    return list(history_groups(source_rows, sort))


def _groups_and_measurements(
    history, sort, base_only, prompt_min=0, changed_only=False, show_legacy=True
):
    groups = _detailed_source_rows(history, sort, base_only, prompt_min, changed_only, show_legacy)
    measurements = [row for _, _, _, series in groups for row in series]
    sizes = {(model, quant): known for model, quant, known, _ in groups}
    model_has_sizes: dict[Any, bool] = {}
    for model, _quant, known, _series in groups:
        model_has_sizes[model] = model_has_sizes.get(model, False) or known
    return groups, measurements, sizes, model_has_sizes


def _repeat_signature(row):
    signature = {
        "model": row.get("model"),
        "quant": row.get("quant"),
        "kind": row.get("kind"),
        "protocol": row.get("protocol"),
        "synthetic": row.get("synthetic"),
        "diagnostic": row.get("diagnostic"),
        "source": row.get("source"),
        "comparable": row.get("comparable"),
        "project": row.get("project"),
    }
    return "repeat:" + json.dumps(signature, sort_keys=True, separators=(",", ":"))


def _collapse_entries(measurements):
    entries = []
    by_signature: dict[Any, Any] = {}
    for row in measurements:
        signature = _repeat_signature(row)
        entry = by_signature.get(signature)
        if entry is None:
            entry = {"key": signature, "rows": []}
            by_signature[signature] = entry
            entries.append(entry)
        entry["rows"].append(row)
    return entries


def _detailed_display_items(measurements, selected, expanded):
    items = []
    for entry in _collapse_entries(measurements):
        rows = entry["rows"]
        key = entry["key"]
        if len(rows) > 1:
            if key in expanded:
                for index, row in enumerate(rows):
                    prefix = "▾ " if index == 0 and key == selected else ""
                    items.append(
                        dict(row=row, key=key, label=prefix + history_label(row), series_key=None)
                    )
            else:
                marker = "▸ " if key == selected else " "
                items.append(
                    dict(
                        row=rows[0],
                        key=key,
                        label=f"{marker}{history_label(rows[0])} ×{len(rows)}",
                        series_key=None,
                    )
                )
            continue
        row = rows[0]
        group_key = row.get("group_key")
        label = history_label(row)
        if group_key:
            marker = ("▾" if group_key in expanded else "▸") if group_key == selected else " "
            items.append(
                dict(row=row, key=group_key, label=f"{marker} {label}", series_key=group_key)
            )
        else:
            items.append(dict(row=row, key=None, label=label, series_key=None))
    return items


def detailed_row_keys(
    history,
    sort="decode",
    *,
    base_only=False,
    prompt_min=2000,
    changed_only=False,
    show_legacy=False,
):
    groups = _detailed_source_rows(history, sort, base_only, prompt_min, changed_only, show_legacy)
    measurements = [row for _, _, _, series in groups for row in series]
    keys = []
    for entry in _collapse_entries(measurements):
        if len(entry["rows"]) > 1:
            keys.append(entry["key"])
        elif group_key := entry["rows"][0].get("group_key"):
            keys.append(group_key)
    return keys


def _metric_cell(row, metric, field, scale=1):
    value = row["current"]["metrics"].get(metric, {}).get(field)
    return [(f"{value / scale:.3f}" if value is not None else "-", WHITE)]


def _history_speed_groups(sort):
    group_colors = {"decode": BLUE, "prefill": MODIFIER, "metrics": ACCENT}
    speed_groups = []
    for phase in ("decode", "prefill"):
        arrow = "▼ " if sort == phase else ""
        group_title = f"{phase.upper()} {arrow}tok/s"
        headings = list(SPEED_HEADERS)
        if sort == f"delta_{phase}":
            headings[1] += " ▼"
        speed_groups.append((phase, group_title, group_colors[phase], headings))
    prompt_header = "PROMPT SIZE ▼" if sort == "prompt" else "PROMPT SIZE"
    return prompt_header, speed_groups, group_colors


def _build_history_table(measurements, extra, peaks, prompt_header, speed_groups, syn_col, wide_extra):
    header = [prompt_header]
    if syn_col:
        header.append("SYN")
    if extra:
        header.extend(label for label, *_ in EXTRAS)
    else:
        header.extend(label for _, _, _, headings in speed_groups for label in headings)
        if wide_extra:
            header.extend(label for label, *_ in WIDE_EXTRAS)
    table_rows = []
    for row in measurements:
        prompt = [(val(row["protocol"]["prompt_len"]), GOOD)]
        if extra:
            values = [_metric_cell(row, metric, field, scale) for _, metric, field, scale in EXTRAS]
        else:
            values = [cell for metric in HISTORY_SPEEDS for cell in speed_cells(row, metric, peaks)]
            if wide_extra:
                values.extend(_metric_cell(row, metric, field, scale) for _, metric, field, scale in WIDE_EXTRAS)
        cells_row = [prompt]
        if syn_col:
            cells_row.append([("SYN", DIM)] if row["synthetic"] else [("", NORMAL)])
        cells_row.extend(values)
        table_rows.append(cells_row)
    widths = [max([len(label)] + [segment_width(row[i]) for row in table_rows]) for i, label in enumerate(header)]
    boundary_count = 1 if extra else (3 if wide_extra else 2)
    need = sum(widths) + 2 * (len(widths) - 1) + boundary_count
    return header, table_rows, widths, need


def _history_labels(measurements, selected, expanded):
    labels = []
    for row in measurements:
        label = history_label(row)
        if key := row.get("group_key"):
            marker = ("▾" if key in expanded else "▸") if key == selected else " "
            label = f"{marker} {label}"
        labels.append(label)
    return labels


def _zone_header_rows(widths, zones, colors):
    title_segs, rule_segs = [], []
    for zi, (zone_title, color, start, end) in enumerate(zones):
        if zi:
            title_segs.append((" │ ", DIM))
            rule_segs.append((" │ ", DIM))
        count = end - start
        span = (sum(widths[start:end]) + 2 * (count - 1)) if count > 0 else 0
        if zone_title and span > 0:
            text = zone_title if len(zone_title) <= span else zone_title[:span]
            title_segs.append((text.center(span), color))
            rule_segs.append(("─" * span, color))
        else:
            title_segs.append((" " * max(0, span), WHITE))
            rule_segs.append((" " * max(0, span), WHITE))
    return title_segs, rule_segs


def _zone_header_specs(header_len, first_numeric, extra, speed_groups, group_colors, use_wide_extra, group_size):
    if extra:
        return {first_numeric}, [
            ("", WHITE, 0, first_numeric),
            ("METRICS", group_colors["metrics"], first_numeric, header_len),
        ]
    boundaries = {first_numeric, first_numeric + group_size}
    if use_wide_extra:
        boundaries.add(first_numeric + 2 * group_size)
    zones = [("", WHITE, 0, first_numeric)]
    for index, (_phase, title, color, _headings) in enumerate(speed_groups):
        start = first_numeric + index * group_size
        zones.append((title, color, start, start + group_size))
    if use_wide_extra:
        zones.append(("METRICS", group_colors["metrics"], first_numeric + 2 * group_size, header_len))
    return boundaries, zones


def _history_layout(
    measurements, extra, peaks, prompt_header, speed_groups, group_colors, syn_col, width, labels=None
):
    group_size = len(SPEED_HEADERS)
    use_wide_extra = False
    header, cells, widths, need = _build_history_table(
        measurements, extra, peaks, prompt_header, speed_groups, syn_col, False
    )
    if not extra and width >= 180:
        wide_header, wide_cells, wide_widths, wide_need = _build_history_table(
            measurements, extra, peaks, prompt_header, speed_groups, syn_col, True
        )
        if width >= wide_need:
            header, cells, widths, need = wide_header, wide_cells, wide_widths, wide_need
            use_wide_extra = True
    horizontal = width >= need
    inline = False
    boundaries = set()
    header_rows = []
    first_numeric = 0
    if measurements and horizontal:
        remaining = width - need
        label_list = labels if labels is not None else _history_labels(measurements, None, ())
        longest = max(map(len, label_list), default=0)
        label_width = min(remaining - 2, longest)
        if label_width >= min(12, longest):
            header.insert(1, "RUN")
            widths.insert(1, label_width)
            remaining -= label_width + 2
            inline = True
        first_numeric = (2 if inline else 1) + (1 if syn_col else 0)
        pad, tail = divmod(remaining, len(widths))
        widths = [size + pad + (i >= len(widths) - tail) for i, size in enumerate(widths)]
        boundaries, zones = _zone_header_specs(
            len(header), first_numeric, extra, speed_groups, group_colors, use_wide_extra, group_size
        )
        title_segs, rule_segs = _zone_header_rows(widths, zones, group_colors)
        header_rows = [
            title_segs,
            rule_segs,
            layout_line([[(label, HEADER)] for label in header], widths, first_numeric, boundaries),
        ]
    return dict(
        horizontal=horizontal,
        inline=inline,
        first_numeric=first_numeric,
        widths=widths,
        boundaries=boundaries,
        header_rows=header_rows,
        cells=cells,
        use_wide_extra=use_wide_extra,
    )


def _group_heading_rows(group, previous_group, sizes, model_has_sizes, width):
    if group == previous_group:
        return []
    rows = []
    if previous_group is None or group[0] != previous_group[0]:
        rows.extend(wrap_item(model_segments(val(group[0])), width))
    quant_header = [("  ", WHITE), (val(group[1]).upper() if group[1] else "-", WHITE)]
    if not sizes[group] and model_has_sizes.get(group[0]):
        quant_header.append(("  (size unknown)", DIM))
    rows.extend(wrap_item(quant_header, width))
    return rows


def _vertical_table_rows(table, prompt_header, speed_groups, group_size, syn_col, extra, group_colors, width):
    rows = []
    syn_offset = 1 if syn_col else 0
    rows.append([(f"  {prompt_header} ", TITLE), *table[0]])
    if extra:
        rows.append([("  METRICS", group_colors["metrics"])])
        for (title, *_), value in zip(EXTRAS, table[1 + syn_offset :], strict=False):
            rows.append([(f"  {title} ", TITLE), *value])
        return rows
    for index, (_phase, title, color, headings) in enumerate(speed_groups):
        offset = 1 + syn_offset + index * group_size
        values = table[offset : offset + group_size]
        head = [(f"  {title} ", color)]
        for name, value in zip(headings, values, strict=False):
            head.extend([("  " + name + " ", TITLE), *value])
        if segment_width(head) <= width:
            rows.append(head)
        else:
            rows.append([(f"  {title}", color)])
            for name, value in zip(headings, values, strict=False):
                rows.append([(f"    {name} ", TITLE), *value])
    return rows


def _history_error_rows(history, sort, width):
    rows = _wrapped_rows(f"INFERENCE HISTORY / {sort.upper()}", width)
    return rows + _wrapped_rows(history.get("error", ""), width, BAD)


def _history_runs_rows(history, width):
    if not (history.get("runs") and history.get("view") != "project"):
        return []
    rows = _wrapped_rows("RUNS", width)
    for run in history["runs"]:
        rows += _wrapped_rows(f"{run['run_id']}  {run['kind']}  {run['status']}", width, DIM)
    return rows


def _series_graph(series):
    marks = "._-:^=#"
    lo, hi = min(series), max(series)
    return "".join(
        marks[round((len(marks) - 1) * (point - lo) / (hi - lo)) if hi > lo else 3] for point in series[-24:]
    )


def _protocol_detail_line(row):
    p = row["protocol"]
    extra_proto = ""
    if p.get("placement"):
        extra_proto += f" / placement {p['placement']}"
    if p.get("task_type"):
        extra_proto += f" / task {p['task_type']}"
    if p.get("prompt_id"):
        extra_proto += f" / prompt {p['prompt_id']}"
    return (
        f"  temp {val(p.get('temp'))} / kv {val(p['kv'])} / seq {val(p['max_seq'])} / UVA {val(p['embed_uva'])}"
        f" / PLE {val(p['ple'])}{extra_proto} / commit {val(p['commit'])[:12]} / "
        f"binary {val(p['binary_sha'])[:12]}",
        DIM,
    )


def _row_aux_lines(row, details, expanded, key, shown_label=None, label=None):
    lines = []
    for attempt in row.get("live") or []:
        if attempt["run_id"] == row["current"]["run_id"]:
            continue
        rates = [attempt.get("metrics", {}).get(metric, {}).get("best") for metric in HISTORY_SPEEDS]
        decode, prefill = (f"{n:.1f}" if n is not None else "-" for n in rates)
        proto = attempt.get("protocol") or {}
        lines.append(
            (
                tr(
                    "  running  {run_id}  {mode}/{kv}  decode {decode}  prefill {prefill}  (partial data)",
                    run_id=attempt["run_id"],
                    mode=val(proto.get("mode")),
                    kv=val(proto.get("kv")),
                    decode=decode,
                    prefill=prefill,
                ),
                ACCENT,
            )
        )
    if compared := row["comparison"]:
        stats = compared["metrics"]
        vals = [stats.get(metric, {}).get("best") for metric in HISTORY_SPEEDS]
        decode, prefill = (f"{n:.1f}" if n is not None else "-" for n in vals)
        lines.append((f"  Compare {compared['run_id']} / decode {decode} / prefill {prefill}", DIM))
    if key in expanded:
        for attempt in row["series"]:
            protocol = attempt["protocol"]
            rates = [attempt["metrics"].get(metric, {}).get("best") for metric in HISTORY_SPEEDS]
            decode, prefill = (f"{n:.1f}" if n is not None else "-" for n in rates)
            date = (attempt["started_at"] or "-").replace("T", " ")[:16]
            pl = f" [{protocol['placement']}]" if protocol.get("placement") else ""
            running = tr("  running · partial") if attempt.get("status") == "running" else ""
            lines.append(
                (
                    f"  {date}  {val(protocol['mode'])}/{val(protocol['kv'])}{pl}  {attempt['run_id']}"
                    f"  decode {decode}  prefill {prefill}{running}",
                    ACCENT if attempt == row["current"] else DIM,
                )
            )
    if details:
        if shown_label != label:
            lines.append((label, DIM))
        lines.extend(_detail_lines(row))
    return lines


def _detail_lines(row):
    lines = [(f"  {row['source']} / {path}", DIM) for path in row["current"]["source_paths"]]
    for name, metric in zip(("decode", "prefill"), HISTORY_SPEEDS, strict=False):
        c = row["current"]["metrics"].get(metric)
        if not c:
            continue
        if len(row["current"]["source_paths"]) > 1:
            lines.extend((f"  {name} best / {path}", DIM) for path in c["source_paths"])
        series = [point["metrics"][metric]["best"] for point in row["series"] if metric in point["metrics"]]
        graph = _series_graph(series)
        lines.append(
            (
                f"  {name} {graph}  n={c['repeats']}  median {c['median']:.1f} range {c['min']:.1f}-{c['max']:.1f}",
                WHITE,
            )
        )
    lines.append(_protocol_detail_line(row))
    if row.get("project"):
        for field in ("base", "prev"):
            if reference := row[field]:
                rp = reference["protocol"]
                lines.append((f"  {field.upper()} {reference['run_id']} / {rp['mode']} / KV {rp['kv']}", DIM))
    return lines


HISTORY_PLES = ("iq4_nl", "bf16", "q8_0", "f16", "all")
SUMMARY_PANEL_BUCKET = "PANEL"
SUMMARY_FIXED_BUCKETS = ("PANEL", "2K", "4K", "32K")
SUMMARY_ENGINES = ("llama.cpp", "Strata", "Maya")


def _normalize_ple(ple):
    text = ple.lower() if isinstance(ple, str) else ""
    return text if text in HISTORY_PLES else "iq4_nl"


def _summary_decode_cells(stats):
    if not stats:
        return ([( "·", DIM)], [("·", DIM)], [("·", DIM)])
    if stats.get("mixed"):
        return ([("mixed", DOWN)], [("mixed", DOWN)], [("mixed", DOWN)])
    if stats.get("pending"):
        previous = stats.get("previous")
        start = [(f"{previous:.1f}", DIM)] if previous is not None else [("—", DIM)]
        return (start, [("…", DIM)], [("—", DIM)])
    now = stats.get("now")
    if now is None:
        return ([( "·", DIM)], [("·", DIM)], [("·", DIM)])
    if stats.get("single") or stats.get("delta") is None or stats.get("start") is None:
        return ([("—", DIM)], [(f"{now:.1f}", WHITE)], [("—", DIM)])
    start = stats.get("start")
    shown = round(stats["delta"], 1)
    text = f"{shown:+.1f}%" if shown else "0.0%"
    color = GOOD if shown > 0 else DOWN if shown < 0 else DIM
    return ([(f"{start:.1f}", WHITE)], [(f"{now:.1f}", WHITE)], [(text, color)])


def _summary_metric_cell(row, key, fmt, mode):
    if row is None:
        return [("·", DIM)]
    if row.get("mixed"):
        return [("mixed", DOWN)]
    pending = (row.get(f"{key}_pending") or {}).get(mode)
    previous = (row.get(f"{key}_previous") or {}).get(mode)
    value = (row.get(key) or {}).get(mode)
    if pending:
        if previous is not None:
            return [(fmt.format(previous) + " → …", DIM)]
        return [("…", DIM)]
    return [(fmt.format(value), WHITE)] if value is not None else [("·", DIM)]


def _display_model(model):
    text = val(model)
    names = getattr(runtime.profile(), "MODEL_NAMES", {})
    return names.get(text.lower(), text) if isinstance(names, dict) else text


def bucket_segments(bucket):
    """Split numeric buckets such as 2K/4K/32K into a muted K suffix."""
    text = val(bucket)
    match = re.fullmatch(r"(\d+)(K)", text)
    if match:
        return [(match[1], BUCKET_DIGIT), (match[2], BUCKET_K)]
    return [(text, BUCKET_DIGIT)]


def _reference_quant_key():
    quant = getattr(runtime.profile(), "REFERENCE_QUANT", None)
    return quantmeta.quant_key(quant) if isinstance(quant, str) and quant else None


def _bucket_cell(bucket, reference=False):
    segments = bucket_segments(bucket)
    if reference:
        segments = [*segments, (" " + reference_mark(), REFERENCE)]
    return segments


def _reference_entities(entities, ple):
    reference_key = _reference_quant_key()
    if reference_key is None:
        return {}
    references: dict[Any, Any] = {}
    for entity in entities:
        if entity.get("quant_key") != reference_key:
            continue
        row = (entity.get("buckets") or {}).get("PANEL")
        placement = (
            "mixed"
            if row is not None and row.get("mixed")
            else (row.get("placement") if row is not None else entity.get("placement"))
        )
        if placement != "1gpu":
            continue
        if _topology_value(entity.get("topology")) != "1gpu":
            continue
        if ple != "all" and entity.get("ple") != ple:
            continue
        references.setdefault(entity.get("ple"), entity)
    return references


def _summary_pending_row(config, ple):
    meta = quantmeta.classify(config.get("quant"))
    active_modes = set(config.get("modes") or ())
    return dict(
        model=meta["model"],
        quant=config.get("quant"),
        quant_key=config.get("quant_key"),
        recipe=meta["recipe"],
        author=meta["author"],
        ple=ple,
        placement=config.get("placement", "?"),
        placement_group=config.get("placement_group", "hot"),
        topology="1gpu",
        overlap=None,
        bucket=config.get("bucket", "?"),
        synthetic=False,
        running=True,
        nospec={"pending": True, "previous": None, "single": False} if "nospec" in active_modes else None,
        dflash2={"pending": True, "previous": None, "single": False} if "dflash2" in active_modes else None,
        prefill=dict.fromkeys(("nospec", "dflash2")),
        prefill_pending={mode: mode in active_modes for mode in ("nospec", "dflash2")},
        prefill_previous=dict.fromkeys(("nospec", "dflash2")),
        accept={"dflash2": None},
        accept_pending={"dflash2": "dflash2" in active_modes},
        accept_previous={"dflash2": None},
    )


def _summary_entities(data, ple, base_only, protocol=None, topology_filter=None):
    panel_protocol = protocol == "panel-engine_rc5-v1"
    topology_filter = _topology_value(topology_filter) if topology_filter else None
    all_rows = [
        row
        for row in data.get("rows") or []
        if (protocol is None or row.get("protocol", "legacy") == protocol)
        and (topology_filter is None or _topology_value(row.get("topology")) == topology_filter)
    ]
    grid = [
        entity
        for entity in data.get("grid") or []
        if (protocol is None or entity.get("protocol", "legacy") == protocol)
        and (topology_filter is None or _topology_value(entity.get("topology")) == topology_filter)
    ]
    pending_rows = []
    if ple != "all" and not panel_protocol and topology_filter in (None, "1gpu"):
        existing = {
            (
                row.get("model"),
                row.get("quant_key"),
                row.get("ple"),
                row.get("placement_group"),
                row.get("bucket"),
            )
            for row in all_rows
        }
        for config in data.get("running_configs") or []:
            if ple not in (config.get("ples") or ()):
                continue
            pending_key = (
                config.get("model"),
                config.get("quant_key"),
                ple,
                config.get("placement_group"),
                config.get("bucket"),
            )
            if pending_key in existing:
                continue
            pending_rows.append(_summary_pending_row(config, ple))
            existing.add(pending_key)
    flat = all_rows + pending_rows
    if not grid:
        grid.extend(
            dict(
                model=row.get("model"),
                quant=row.get("quant"),
                quant_key=row.get("quant_key"),
                recipe=row.get("recipe"),
                author=row.get("author"),
                placement=row.get("placement"),
                placement_group=row.get("placement_group", "hot"),
                topology=_topology_value(row.get("topology")),
                overlap=_overlap_value(row.get("overlap")),
                ples=[] if panel_protocol else [row.get("ple")],
                reduced=row.get("reduced", False),
                main_engine=row.get("main_engine"),
                protocol=row.get("protocol", "legacy"),
            )
            for row in flat
        )
    grouped_grid = {}
    for entity in grid:
        group = entity.get("placement_group") or (
            "1gpu+ram" if entity.get("placement") == "1gpu+ram" else "hot"
        )
        topology = _topology_value(entity.get("topology"))
        overlap = _overlap_value(entity.get("overlap"))
        grid_key = (entity.get("model"), entity.get("quant_key"), group, topology, overlap)
        if grid_key not in grouped_grid:
            grouped_grid[grid_key] = dict(
                entity,
                placement_group=group,
                topology=topology,
                overlap=overlap,
                ples=set(entity.get("ples") or []),
                placements=set(),
                reduced=bool(entity.get("reduced")),
                pack=entity.get("pack"),
                placeholder=bool(entity.get("placeholder")),
            )
        if entity.get("pack") and not grouped_grid[grid_key].get("pack"):
            grouped_grid[grid_key]["pack"] = entity.get("pack")
        grouped_grid[grid_key]["placeholder"] = grouped_grid[grid_key].get("placeholder") or bool(
            entity.get("placeholder")
        )
        if entity.get("placement") not in (None, "mixed"):
            grouped_grid[grid_key]["placements"].add(entity.get("placement"))
        grouped_grid[grid_key]["ples"].update(entity.get("ples") or [])
        grouped_grid[grid_key]["reduced"] = grouped_grid[grid_key].get("reduced") or bool(entity.get("reduced"))
        if entity.get("main_engine") and not grouped_grid[grid_key].get("main_engine"):
            grouped_grid[grid_key]["main_engine"] = entity.get("main_engine")
    entities = []
    for (model, quant_key, placement_group, topology, overlap), entity in grouped_grid.items():
        chosen_ples: list[Any]
        if panel_protocol:
            chosen_ples = ["?"]
        elif ple == "all":
            ple_values = set(entity["ples"])
            ple_values.update(
                row.get("ple")
                for row in flat
                if row.get("model") == model
                and row.get("quant_key") == quant_key
                and row.get("placement_group") == placement_group
            )
            ordered = [value for value in HISTORY_PLES if value in ple_values]
            chosen_ples = ordered or [HISTORY_PLES[0]]
        else:
            chosen_ples = [ple]
        for chosen_ple in chosen_ples:
            if base_only and not panel_protocol and not filter_base_rows(
                [dict(model=model, quant=entity.get("quant"), quant_key=quant_key)]
            ):
                continue
            buckets = {}
            row_placements = set()
            row_mixed = False
            for bucket in SUMMARY_FIXED_BUCKETS:
                row = next(
                    (
                        candidate
                        for candidate in flat
                        if candidate.get("model") == model
                        and candidate.get("quant_key") == quant_key
                        and (
                            candidate.get("ple") == chosen_ple
                            or (
                                panel_protocol
                                and candidate.get("q4opt")
                                and candidate.get("ple") in (None, "?")
                            )
                        )
                        and candidate.get("placement_group", "hot") == placement_group
                        and _topology_value(candidate.get("topology")) == topology
                        and _overlap_value(candidate.get("overlap")) == overlap
                        and candidate.get("bucket") == bucket
                    ),
                    None,
                )
                buckets[bucket] = row
                if row is not None:
                    if row.get("mixed"):
                        row_mixed = True
                    elif row.get("placement") not in (None, "mixed"):
                        row_placements.add(row.get("placement"))
            if row_mixed or len(row_placements) > 1:
                placement = "mixed"
            elif row_placements:
                placement = next(iter(row_placements))
            else:
                grid_placements = set(entity["placements"])
                placement = (
                    next(iter(grid_placements))
                    if len(grid_placements) == 1
                    else entity.get("placement") or "mixed"
                )
            row_list = [row for row in buckets.values() if row is not None]
            reduced = bool(entity.get("reduced")) or any(row.get("reduced") for row in row_list)
            main_engine = entity.get("main_engine") or next(
                (row.get("main_engine") for row in row_list if row.get("main_engine")), None
            )
            entities.append(
                dict(
                    model=model,
                    quant=entity.get("quant"),
                    quant_key=quant_key,
                    recipe=entity.get("recipe"),
                    author=entity.get("author"),
                    ple=chosen_ple,
                    placement=placement,
                    placement_group=placement_group,
                    topology=topology,
                    overlap=overlap,
                    buckets=buckets,
                    has_data=any(bucket_row is not None for bucket_row in buckets.values()),
                    reduced=reduced,
                    main_engine=main_engine,
                    pack=entity.get("pack"),
                    placeholder=bool(entity.get("placeholder")),
                )
            )
    ple_rank = {value: index for index, value in enumerate(HISTORY_PLES)}
    placement_rank = {"1gpu": 0, "1gpu+ram": 1, "?": 2}

    def model_rank(model):
        if model == quantmeta.BASE_MODEL:
            return (0, "")
        if model == quantmeta.CYBER_MODEL:
            return (1, "")
        return (2, val(model).casefold())

    entities.sort(
        key=lambda entity: (
            model_rank(entity.get("model")),
            quantmeta.recipe_rank(entity.get("recipe")),
            val(entity.get("quant")).casefold(),
            ple_rank.get(val(entity.get("ple")), 9),
            placement_rank.get(val(entity.get("placement")), 9),
            val(entity.get("placement")),
            SUMMARY_TOPOLOGY_ORDER.get(_topology_value(entity.get("topology")), 9),
            val(entity.get("topology")),
            val(entity.get("overlap")),
        )
    )
    return entities, ple == "all" and not panel_protocol


HELP_SECTIONS = (
    (
        "QUANT NOTATION",
        (
            "Qn = average bits per weight",
            "_0 = plain legacy block quant (scale only per block)",
            "_1 = scale + bias",
            "K = k-quant (superblocks with nested scales)",
            "S/M/L/XL = small/medium/large/extra-large — which tensors get more bits",
            "IQ = i-quant (importance matrix/lattice quant, more accurate at low bits)",
            "XXS/XS = extra-extra-small/extra-small size variants",
            "UD = Unsloth Dynamic (different bitness per layer)",
            "GSQ-RCO = base Qwen4-35B-A3B quant by ISTA-DASLab (not a fine-tune)",
            "CYBER = sergiogmn fine-tune on top of Qwen4-35B-A3B",
            "base = base Qwen4-35B-A3B quants (base-q6/base-q8_0; GGUF quantized_by=Unsloth)",
            "BF16/F16 = no quantization",
            "PLE = per-layer embeddings table format",
        ),
    ),
    (
        "COLUMNS AND SYMBOLS",
        (
            "DECODE = generation speed tok/s (nospec — no speculative decoding, dflash2 — with DFlash2)",
            "PREFILL = prompt processing speed tok/s (separate nospec/dflash2)",
            "ACCEPT = average accepted tokens per speculation step (dflash2 only; nospec has no accept)",
            "PLACE = 1gpu (fully on one card) / 1gpu+ram (offload to RAM) / ? (unknown) / mixed (mixed)",
            "TOPOLOGY = 1gpu / 2gpu-pcie-nop2p (two cards, PCIe, no NVLink) / 2gpu-nvlink "
            "(missing topology in old records is counted as 1gpu); OVERLAP = PP2 prefill overlap on/off",
            "BUCKET = PANEL (whole Spec-Bench panel, ratio-of-sums median); 2K/4K/32K — "
            "future real long prompts ~2048/~4096/~32768 (32 new tokens); "
            "control 2048×32 of the matrix is synthetic, not in summary and shown in detailed (v)",
            "START / NOW / Δ% = first and last comparable run of the same protocol and now/start − 1; "
            "panel rows with one run show START=NOW and 0.0%; — = one run; protocols are never mixed in one Δ "
            "(t switches protocol, default panel-engine_rc5-v1)",
            "COMPARISON = decode / prefill tok/s of llama.cpp / Strata / Maya for the same bucket/PANEL and quant; "
            "decode prefers MTP/spec, else nospec; prefill is nospec; · = no measurement; ~ = reduced protocol",
            "PANEL = Spec-Bench panel (14 prompts, up to 128 new tokens, median over repeats, ratio-of-sums)",
            "VRAM = experts in VRAM % · expert VRAM GiB where recorded; "
            "~ = short/reduced protocol (fewer than 3 measured rounds)",
            "★ (ASCII *) = reference row (profile reference quant, 1gpu, PANEL, current PLE)",
            "· = no measurement; — = one comparable run / no Δ; ≈ = different quant, approximate comparison; "
            "? = unknown; mixed = mixed placement; … = running has not measured yet",
            "Summary uses real Spec-Bench measurements only; synthetic stays in detailed mode (v); "
            "legacy/incompatible are excluded; q4opt rows have no PLE and are kept by every PLE filter",
            "b: " + BASE_FILTER_LEGEND,
        ),
    ),
    (
        "KEY BINDINGS",
        (
            "? / h — help; Esc / ? / h / q — close help",
            "v — summary/detailed; t — protocol (summary); e — PLE (iq4_nl/bf16/q8_0/f16/all); b — base-only; "
            "o — topology (all / 1gpu / 2gpu-pcie-nop2p / 2gpu-nvlink)",
            "p — prompt≥ (0/2000/4096); c — changes only; l — legacy/incompatible; s — sort",
            "Tab — metrics; i — details; j/k — selection; Enter — expand series/repeats",
            "1..6 — sections; ←/→ — sections; ↑/↓/PgUp/PgDn/Home — scroll; q — quit",
        ),
    ),
)


def help_lines(width):
    out = []
    for title, entries in HELP_SECTIONS:
        out += _wrapped_rows(tr(title), width, TITLE)
        for entry in entries:
            out += _wrapped_rows("  " + tr(entry), width, WHITE)
        out.append([])
    return out[:-1] if out else out


def _summary_intro(width, base_only, entities, ple_label, glossary=True, protocol_label=None):
    out = []
    filter_label = "BASE ONLY" if base_only else "all quants"
    fields = []
    if protocol_label:
        fields.append(("Protocol", protocol_label))
    fields.append(("PLE", ple_label))
    fields.append(("Filter", filter_label))
    out += _screen_title("Summary", tuple(fields), width)
    if not entities:
        message = (
            "No base-quant measurements match these filters."
            if base_only
            else "No measurements match these filters."
        )
        out += _wrapped_rows(message, width, DIM)
    return out


def _summary_vram_cell(pct, vram):
    parts = []
    if pct is not None:
        parts.append(f"{pct:.1f}%")
    if vram is not None:
        parts.append(f"{vram:.1f}")
    if not parts:
        return [("·", DIM)]
    return [(" · ".join(parts), WHITE)]


def _summary_vertical_items(
    entity,
    show_ple,
    engine_index,
    *,
    reference=False,
    buckets=None,
    show_vram=False,
    show_topology=False,
    show_overlap=False,
):
    buckets = buckets or SUMMARY_FIXED_BUCKETS
    quant = quant_segments(entity.get("quant"))
    if reference:
        quant = [(text, REFERENCE) for text, _ in quant]
    if entity.get("reduced"):
        quant.append((" ~", WARN))
    running = any(
        row is not None and row.get("running") for row in entity["buckets"].values()
    )
    if running:
        quant.append((" · running", DIM))
    tags = []
    if show_ple:
        tags.append(entity["ple"].upper())
    placement_tag = val(entity.get("placement"))
    if entity.get("placeholder"):
        placement_tag = "—"
    tags.append(placement_tag)
    if show_topology:
        tags.append(_topology_value(entity.get("topology")))
    if show_overlap:
        tags.append("ovl " + (_overlap_value(entity.get("overlap")) or "·"))
    quant.append((f" · {' · '.join(tags)}", DIM))
    items = [quant]
    if not entity.get("has_data"):
        dash = "—" if entity.get("placeholder") else "·"
        segments = [
            (f"  {dash} ", DIM),
            ("ns ", DIM),
            (f"{dash}/{dash}/{dash}", DIM),
            ("  df2 ", DIM),
            (f"{dash}/{dash}/{dash}", DIM),
            ("  pre ns ", DIM),
            (dash, DIM),
            ("  pre df2 ", DIM),
            (dash, DIM),
            ("  acc df2 ", DIM),
            (dash, DIM),
        ]
        if show_vram:
            segments.extend([("  vram ", DIM), (dash, DIM)])
        for engine in SUMMARY_ENGINES:
            segments.extend([(f"  {engine} ", DIM), (dash, DIM)])
        items.append(segments)
        return items
    for bucket_index, bucket in enumerate(buckets):
        row = entity["buckets"].get(bucket)
        ns_start, ns_now, ns_delta = _summary_decode_cells((row or {}).get("nospec"))
        df_start, df_now, df_delta = _summary_decode_cells((row or {}).get("dflash2"))
        branch = branch_text(last=bucket_index == len(buckets) - 1) if len(buckets) > 1 else " "
        bucket_segs = _bucket_cell(bucket, reference=reference and bucket == "PANEL" and row is not None)
        segments = [(branch, BRANCH), (" ", TITLE), *bucket_segs, (" ", TITLE), ("ns ", DIM)]
        for index, cell in enumerate((ns_start, ns_now, ns_delta)):
            if index:
                segments.append(("/", DIM))
            segments.extend(cell)
        segments.extend([("  df2 ", DIM)])
        for index, cell in enumerate((df_start, df_now, df_delta)):
            if index:
                segments.append(("/", DIM))
            segments.extend(cell)
        segments.append(("  pre ns ", DIM))
        segments.extend(_summary_metric_cell(row, "prefill", "{:.1f}", "nospec"))
        segments.append(("  pre df2 ", DIM))
        segments.extend(_summary_metric_cell(row, "prefill", "{:.1f}", "dflash2"))
        segments.append(("  acc df2 ", DIM))
        segments.extend(_summary_metric_cell(row, "accept", "{:.3f}", "dflash2"))
        if show_vram:
            segments.append(("  vram ", DIM))
            segments.extend(
                _summary_vram_cell((row or {}).get("resident_pct"), (row or {}).get("vram_gib"))
            )
        for engine in SUMMARY_ENGINES:
            segments.append((f"  {engine} ", DIM))
            segments.extend(_summary_engine_cell(engine, entity, bucket, engine_index))
        items.append(segments)
    return items

def _summary_engine_index(engines):
    exact: dict[Any, Any] = {}
    approx: dict[Any, Any] = {}
    for entry in engines:
        engine = val(entry.get("engine"))
        model = val(entry.get("model"))
        quant_key = val(entry.get("quant_key"))
        bucket = val(entry.get("bucket"))
        exact[(engine, model, quant_key, bucket)] = entry
        if entry.get("source") != "q4opt":
            approx.setdefault((engine, model, bucket), {})[quant_key] = entry
    return exact, approx


def _engine_metric_text(value, *, prefill=False):
    if value is None:
        return "·"
    if prefill and value >= 1000:
        return f"{value:.0f}"
    return f"{value:.1f}"


def _summary_engine_text(entry):
    decode = entry.get("decode")
    prefill = entry.get("prefill")
    if decode is None and prefill is None:
        return "·"
    text = f"{_engine_metric_text(decode)} / {_engine_metric_text(prefill, prefill=True)}"
    if entry.get("reduced"):
        text += "~"
    return text


def _summary_engine_cell(engine, entity, bucket, engine_index):
    if entity.get("main_engine") == engine:
        return [("·", DIM)]
    exact, approx = engine_index
    model = val(entity.get("model"))
    quant_key = val(entity.get("quant_key"))
    entry = exact.get((engine, model, quant_key, val(bucket)))
    if entry is not None:
        return [(_summary_engine_text(entry), WHITE)]
    candidates = approx.get((engine, model, val(bucket)), {})
    if len(candidates) == 1:
        entry = next(iter(candidates.values()))
        text = _summary_engine_text(entry)
        if text == "·":
            return [("·", DIM)]
        return [(f"≈{text}", DOWN)]
    return [("·", DIM)]

def _summary_placement_cell(placement, dim=False):
    text = val(placement)
    if text in ("", "-"):
        text = "·"
    color = DIM if dim or text != "1gpu" else WHITE
    return [(text, color)]


def _summary_topology_cell(topology, dim=False):
    text = _topology_value(topology)
    color = DIM if dim else (WHITE if text == "1gpu" else ACCENT)
    return [(text, color)]


def _summary_overlap_cell(overlap, dim=False):
    text = _overlap_value(overlap)
    if text is None:
        return [("·", DIM)]
    color = DIM if dim else WHITE
    return [(text, color)]


def _summary_grid_row(
    entity,
    bucket,
    row,
    show_ple,
    show_vram,
    engine_index,
    entity_placement,
    *,
    show_topology=False,
    show_overlap=False,
    placeholder=False,
    quant_cell=None,
    reference=False,
):
    cells = [quant_cell if quant_cell is not None else quant_segments(entity.get("quant"))]
    if show_ple:
        ple_text = entity["ple"].upper() if entity.get("ple") not in (None, "?") else "—"
        cells.append([(ple_text, WHITE)])
    dash_placeholder = bool(entity.get("placeholder"))
    if placeholder:
        dash = "—" if dash_placeholder else "·"
        if dash_placeholder:
            cells.append([(dash, DIM)])
        else:
            cells.append(_summary_placement_cell(entity.get("placement"), dim=True))
        if show_topology:
            cells.append([(dash, DIM)])
        if show_overlap:
            cells.append([(dash, DIM)])
        cells.append([(dash, DIM)])
        if show_vram:
            cells.append([(dash, DIM)])
        if dash_placeholder:
            cells.extend([[(dash, DIM)] for _ in range(9 + len(SUMMARY_ENGINES))])
            return cells
    else:
        placement = (
            "mixed"
            if row is not None and row.get("mixed")
            else (row.get("placement") if row is not None else entity_placement)
        )
        cells.append(_summary_placement_cell(placement))
        if show_topology:
            topology = row.get("topology") if row is not None else entity.get("topology")
            cells.append(_summary_topology_cell(topology))
        if show_overlap:
            overlap = row.get("overlap") if row is not None else entity.get("overlap")
            cells.append(_summary_overlap_cell(overlap))
        cells.append(_bucket_cell(bucket, reference=reference))
        if show_vram:
            cells.append(
                _summary_vram_cell(
                    row.get("resident_pct") if row is not None else None,
                    row.get("vram_gib") if row is not None else None,
                )
            )
    ns_start, ns_now, ns_delta = _summary_decode_cells((row or {}).get("nospec"))
    df_start, df_now, df_delta = _summary_decode_cells((row or {}).get("dflash2"))
    cells.extend([ns_start, ns_now, ns_delta, df_start, df_now, df_delta])
    cells.append(_summary_metric_cell(row, "prefill", "{:.1f}", "nospec"))
    cells.append(_summary_metric_cell(row, "prefill", "{:.1f}", "dflash2"))
    cells.append(_summary_metric_cell(row, "accept", "{:.3f}", "dflash2"))
    engine_bucket = "·" if placeholder else bucket
    cells.extend(_summary_engine_cell(engine, entity, engine_bucket, engine_index) for engine in SUMMARY_ENGINES)
    return cells


def _maya_pack_map(entities):
    packs: dict[str, set[str]] = {}
    for entity in entities:
        if val(entity.get("recipe")) != "Maya":
            continue
        pack = val(entity.get("pack"))
        if pack:
            packs.setdefault(val(entity.get("model")), set()).add(pack)
    return {model: " / ".join(sorted(values)) for model, values in packs.items()}


def _summary_family_heading(entity, maya_packs):
    recipe = val(entity.get("recipe"))
    if recipe == "Maya":
        packs = maya_packs.get(val(entity.get("model")))
        if packs:
            return f"Maya · {packs}"
    return quantmeta.recipe_heading(recipe, entity.get("author"))


def _summary_topologies(data):
    values = set()
    for key in ("rows", "grid"):
        for item in data.get(key) or []:
            values.add(_topology_value(item.get("topology")))
    return values


def summary_lines(
    history,
    width,
    *,
    sort="decode",
    base_only=False,
    summary_ple="iq4_nl",
    glossary=True,
    summary_protocol=None,
    summary_topology=None,
):
    data = history.get("summary") or {}
    protocols = list(data.get("protocols") or [])
    if not protocols:
        protocols = sorted(
            {
                item.get("protocol")
                for key in ("rows", "grid", "engines")
                for item in (data.get(key) or [])
                if item.get("protocol")
            }
        )
    protocol = summary_protocol if summary_protocol in protocols else None
    if protocol is None:
        protocol = data.get("default_protocol") or (protocols[0] if protocols else None)
    panel_protocol = protocol == "panel-engine_rc5-v1"
    if protocols:
        view = dict(
            data,
            rows=[row for row in data.get("rows") or [] if row.get("protocol", "legacy") == protocol],
            grid=[entity for entity in data.get("grid") or [] if entity.get("protocol", "legacy") == protocol],
            engines=[
                entry for entry in data.get("engines") or [] if entry.get("protocol", "legacy") == protocol
            ],
        )
    else:
        view = data
    ple = _normalize_ple(summary_ple)
    topology_filter = _topology_value(summary_topology) if summary_topology else None
    if topology_filter and topology_filter not in (_summary_topologies(view)):
        topology_filter = None
    entities, show_ple = _summary_entities(view, ple, base_only, protocol, topology_filter)
    show_topology = topology_filter is not None or any(
        _topology_value(entity.get("topology")) != "1gpu" for entity in entities
    )
    show_overlap = any(_overlap_value(entity.get("overlap")) for entity in entities)
    ple_label = "ALL" if ple == "all" else ple.upper()
    out = _summary_intro(
        width,
        base_only,
        entities,
        ple_label,
        glossary=glossary,
        protocol_label=protocol or "legacy",
    )
    if not entities:
        return out
    engine_index = _summary_engine_index(view.get("engines") or [])
    show_vram = any(
        row.get("vram_gib") is not None or row.get("resident_pct") is not None
        for row in view.get("rows") or []
    )
    header = ["QUANT"]
    if show_ple:
        header.append("PLE")
    header += ["PLACE"]
    if show_topology:
        header.append("TOPOLOGY")
    if show_overlap:
        header.append("OVERLAP")
    header += ["BUCKET"]
    if show_vram:
        header.append("VRAM")
    header += [
        tr("START"),
        tr("NOW"),
        "Δ%",
        tr("START"),
        tr("NOW"),
        "Δ%",
        "ns",
        "df2",
        "df2",
        *SUMMARY_ENGINES,
    ]
    render_buckets = (SUMMARY_PANEL_BUCKET,) if panel_protocol else SUMMARY_FIXED_BUCKETS
    reference_entities = _reference_entities(entities, "?" if panel_protocol else ple)
    maya_packs = _maya_pack_map(entities)

    def is_reference(entity):
        return reference_entities.get(entity.get("ple")) is entity

    def build_horizontal():
        entity_groups = []
        table_rows = []
        for entity in entities:
            entity_placement = val(entity.get("placement"))
            entity_rows = []
            if entity.get("has_data"):
                for bucket_index, bucket in enumerate(render_buckets):
                    row = entity["buckets"][bucket]
                    reference_row = is_reference(entity) and bucket == "PANEL" and row is not None
                    if bucket_index == 0:
                        quant_cell = quant_segments(entity.get("quant"))
                        if entity.get("reduced"):
                            quant_cell = [*quant_cell, (" ~", WARN)]
                        if reference_row:
                            quant_cell = [(text, REFERENCE) for text, _ in quant_cell]
                    else:
                        branch = branch_text(last=bucket_index == len(render_buckets) - 1)
                        quant_cell = [(branch, BRANCH)]
                    cells = _summary_grid_row(
                        entity,
                        bucket,
                        row,
                        show_ple,
                        show_vram,
                        engine_index,
                        entity_placement,
                        show_topology=show_topology,
                        show_overlap=show_overlap,
                        quant_cell=quant_cell,
                        reference=reference_row,
                    )
                    entity_rows.append(cells)
                    table_rows.append(cells)
            else:
                cells = _summary_grid_row(
                    entity,
                    "·",
                    None,
                    show_ple,
                    show_vram,
                    engine_index,
                    entity_placement,
                    show_topology=show_topology,
                    show_overlap=show_overlap,
                    placeholder=True,
                )
                entity_rows.append(cells)
                table_rows.append(cells)
            entity_groups.append((entity, entity_rows))
        return entity_groups, table_rows

    zone_titles = ("DECODE nospec", "DECODE dflash2", "PREFILL tok/s", "ACCEPT avg", tr("COMPARISON"))
    spans = (3, 3, 2, 1, 3)

    def table_layout(table_rows):
        widths = [
            max([len(label)] + [segment_width(cells[i]) for cells in table_rows])
            for i, label in enumerate(header)
        ]
        first_numeric = len(header) - (9 + len(SUMMARY_ENGINES))
        starts = (
            first_numeric,
            first_numeric + 3,
            first_numeric + 6,
            first_numeric + 8,
            first_numeric + 9,
        )
        for start, title, span in zip(starts, zone_titles, spans, strict=False):
            if span == 1:
                widths[start] = max(widths[start], len(title))
            elif sum(widths[start : start + span]) + 2 * (span - 1) < len(title):
                widths[start + span - 1] += len(title) - (sum(widths[start : start + span]) + 2 * (span - 1))
        boundaries = set(starts)
        need = sum(widths) + 2 * (len(widths) - 1) + len(boundaries)
        return dict(widths=widths, first_numeric=first_numeric, starts=starts, boundaries=boundaries, need=need)

    entity_groups, table_rows = build_horizontal()
    layout = table_layout(table_rows)
    if width >= layout["need"]:
        widths = layout["widths"]
        first_numeric = layout["first_numeric"]
        boundaries = layout["boundaries"]
        extra = width - layout["need"]
        pad, tail = divmod(extra, len(widths))
        if extra:
            widths = [size + pad + (i >= len(widths) - tail) for i, size in enumerate(widths)]
        zones = [("", WHITE, 0, first_numeric)]
        zone_colors = (BLUE, BLUE, MODIFIER, ACCENT, ACCENT)
        for start, title, color, span in zip(layout["starts"], zone_titles, zone_colors, spans, strict=False):
            zones.append((title, color, start, start + span))
        title_segs, rule_segs = _zone_header_rows(widths, zones, {})
        out.append(title_segs)
        out.append(rule_segs)
        out.append(layout_line([[(label, HEADER)] for label in header], widths, first_numeric, boundaries))
        previous_model = None
        previous_recipe = None
        for entity, entity_rows in entity_groups:
            model = _display_model(entity.get("model"))
            if model != previous_model:
                description = quantmeta.model_info(entity.get("model")).get("description", "")
                out.append(model_heading_segments(model, description, width))
                previous_model = model
                previous_recipe = None
            heading = _summary_family_heading(entity, maya_packs)
            if heading != previous_recipe:
                out += _wrapped_rows(f"  {heading}", width, MODIFIER)
                previous_recipe = heading
            reference_entity = is_reference(entity)
            has_panel_row = entity.get("has_data") and entity["buckets"].get("PANEL") is not None
            for row_index, cells in enumerate(entity_rows):
                line = layout_line(cells, widths, first_numeric, boundaries)
                if reference_entity and has_panel_row and row_index == 0:
                    line = [(text, reference_bg_style(style)) for text, style in line]
                    missing = width - segment_width(line)
                    if missing > 0:
                        line.append((" " * missing, reference_bg_style(WHITE)))
                out.append(line)
    else:
        prepared = []
        for entity in entities:
            items = _summary_vertical_items(
                entity,
                show_ple,
                engine_index,
                reference=is_reference(entity),
                buckets=render_buckets,
                show_vram=show_vram,
                show_topology=show_topology,
                show_overlap=show_overlap,
            )
            prepared.append((entity, items))
        previous_model = None
        previous_recipe = None
        for entity, items in prepared:
            model = _display_model(entity.get("model"))
            if model != previous_model:
                description = quantmeta.model_info(entity.get("model")).get("description", "")
                out.append(model_heading_segments(model, description, width))
                previous_model = model
                previous_recipe = None
            heading = _summary_family_heading(entity, maya_packs)
            if heading != previous_recipe:
                out += _wrapped_rows(f"  {heading}", width, MODIFIER)
                previous_recipe = heading
            reference_entity = is_reference(entity)
            has_data = entity.get("has_data")
            for item_index, item in enumerate(items):
                wrapped_rows = wrap_item(item, width)
                is_reference_line = reference_entity and (
                    item_index == 0 or (item_index == 1 and has_data)
                )
                if is_reference_line:
                    for row in wrapped_rows:
                        styled = [(text, reference_bg_style(style)) for text, style in row]
                        missing = width - segment_width(styled)
                        if missing > 0:
                            styled.append((" " * missing, reference_bg_style(WHITE)))
                        out.append(styled)
                else:
                    out.extend(wrapped_rows)
    return out

def history_lines(
    history,
    width,
    details=False,
    extra=False,
    sort="decode",
    *,
    selected=None,
    expanded=(),
    anchors=None,
    base_only=False,
    summary=True,
    prompt_min=2000,
    changed_only=False,
    show_legacy=False,
    summary_ple="iq4_nl",
    glossary=True,
    summary_protocol=None,
    summary_topology=None,
):
    rows = []
    if history.get("error"):
        return _history_error_rows(history, sort, width)
    if summary:
        return summary_lines(
            history,
            width,
            sort=sort,
            base_only=base_only,
            summary_ple=summary_ple,
            glossary=glossary,
            summary_protocol=summary_protocol,
            summary_topology=summary_topology,
        )
    groups, measurements, sizes, model_has_sizes = _groups_and_measurements(
        history,
        sort,
        base_only,
        prompt_min=prompt_min,
        changed_only=changed_only,
        show_legacy=show_legacy,
    )
    rows.extend(
        _history_intro(
            history,
            width,
            extra,
            sort,
            base_only,
            measurements,
            prompt_min=prompt_min,
            changed_only=changed_only,
            show_legacy=show_legacy,
        )
    )
    peaks = history_peaks(measurements) if not extra else {}
    items = _detailed_display_items(measurements, selected, expanded)
    display_rows = [item["row"] for item in items]
    labels = [item["label"] for item in items]
    prompt_header, speed_groups, group_colors = _history_speed_groups(sort)
    group_size = len(SPEED_HEADERS)
    syn_col = any(row["synthetic"] for row in display_rows)
    layout = _history_layout(
        display_rows, extra, peaks, prompt_header, speed_groups, group_colors, syn_col, width, labels=labels
    )
    if not display_rows:
        rows += _wrapped_rows(
            "No eligible measurements" if not base_only else "No base-quant measurements match these filters.",
            width,
            DIM,
        )
    else:
        rows.extend(layout["header_rows"])
    previous_group = None
    for item, label, table in zip(items, labels, layout["cells"], strict=False):
        row = item["row"]
        group = row["model"], row["quant"]
        rows.extend(_group_heading_rows(group, previous_group, sizes, model_has_sizes, width))
        previous_group = group
        key = item["key"]
        if key and anchors is not None:
            anchors.setdefault(key, len(rows))
        shown_label = ellipsize(label, layout["widths"][1] if layout["inline"] else width)
        if layout["horizontal"]:
            table[0] = align_cell(table[0], layout["widths"][0], right=True)
            if layout["inline"]:
                table = [table[0], [(shown_label, DIM)], *table[1:]]
            rows.append(layout_line(table, layout["widths"], layout["first_numeric"], layout["boundaries"]))
        else:
            rows.extend(
                _vertical_table_rows(
                    table,
                    prompt_header,
                    speed_groups,
                    group_size,
                    syn_col,
                    extra,
                    group_colors,
                    width,
                )
            )
        if not layout["inline"]:
            prefix = "SYN  " if row["synthetic"] else ""
            line_label = ellipsize(label, max(0, width - len(prefix)))
            rows.append([(prefix + line_label, DIM)])
        series_key = item["series_key"]
        for txt, color in _row_aux_lines(
            row, details, expanded if series_key else (), series_key, shown_label, label
        ):
            rows.extend(_wrapped_rows(txt, width, color))
    rows.extend(_history_runs_rows(history, width))
    return rows


def quality_lines(quality, width):
    """Gate B / eval history: per (model, quant, ple), per-dataset value ±CI
    and Δ vs the REF point (BF16 PLE), grey when within combined CI.
    MODE column carries the residency placement (1gpu vs 1gpu+ram hybrid
    offload); DECODE is split into nospec / dflash2 (+ accept), PREFILL is
    the nospec-run prefill. 1gpu+ram speeds render grey -- hybrid-offload
    numbers are not comparable with hot-resident ones."""
    rows = []

    def line(txt, color=TITLE):
        rows.extend([[(t, c)] for t, c in wrapped(txt, width, color)])

    line(
        tr("QUALITY / Δ vs BF16 PLE of the same pack; grey Δ = within combined CI; [lo,hi] = Wilson 95%"),
        DIM,
    )
    data_rows = quality.get("rows", [])
    datasets = quality.get("datasets", [])
    if not data_rows:
        line(tr("No eval measurements (run: infertop ingest --gate-b <run_id>)"), DIM)
        return rows
    bench0 = 4 + len(datasets)  # first bench column index in cells
    header = ["MODEL", "QUANT", "PLE", "MODE"] + [d.upper() for d in datasets] + ["DECODE", "DECODE", "PREFILL"]
    cells = []
    for row in data_rows:
        placement = row.get("placement")
        ram = placement == "1gpu+ram"
        left = [
            model_segments(val(row["model"])),
            [(quantmeta.canonical_name(val(row["quant"])), WHITE)],
            [(val(row["ple"]), WHITE)],
            [(val(placement), DIM if ram else WHITE)],
        ]
        values = []
        for ds in datasets:
            cell = row["datasets"].get(ds)
            if cell is None or cell.get("value") is None:
                values.append([("-", DIM)])
                continue
            segs = [(f"{cell['value']:.2f}", WHITE)]
            if cell.get("ci_lo") is not None and cell.get("ci_hi") is not None:
                segs.append((f" [{cell['ci_lo']:.1f},{cell['ci_hi']:.1f}]", DIM))
            elif cell.get("ci95") is not None:
                segs.append((f"±{cell['ci95']:.2f}", DIM))
            if cell.get("delta") is not None:
                lower_better = str(cell.get("metric") or "").startswith("kld")
                favorable = cell["delta"] <= 0 if lower_better else cell["delta"] > 0
                color = DIM if cell.get("within") else (GOOD if favorable else BAD)
                segs.append((f" ({cell['delta']:+.2f})", color))
            values.append(segs)
        bench = row.get("bench") or {}

        def bench_cell(metric, src_key, accept=None, bench=bench, ram=ram):
            v = bench.get(metric)
            if not v:
                return [("-", DIM)]
            segs = [(f"{v:.1f}", DIM if (ram or bench.get(src_key) == "syn") else WHITE)]
            if bench.get(src_key) == "syn":
                segs.append((" syn", DIM))
            if accept is not None:
                segs.append((f" ·a{accept:.2f}", DIM))
            return segs

        values.append(bench_cell("decode_tps", "decode_src"))
        values.append(bench_cell("decode_dflash2_tps", "decode_dflash2_src", bench.get("avg_accept")))
        values.append(bench_cell("prefill_tps", "prefill_src"))
        cells.append(left + values)

    def any_src(key):
        return any((r.get("bench") or {}).get(key) == "syn" for r in data_rows)

    syn_ns, syn_df, syn_p = any_src("decode_src"), any_src("decode_dflash2_src"), any_src("prefill_src")
    header_cells = [[(label, TITLE)] for label in header]
    header_cells[bench0] = [("DECODE", TITLE), (" ns", DIM)] + ([(" syn", DIM)] if syn_ns else [])
    header_cells[bench0 + 1] = [("DECODE", TITLE), (" df2", DIM)] + ([(" syn", DIM)] if syn_df else [])
    header_cells[bench0 + 2] = [("PREFILL", TITLE)] + ([(" syn", DIM)] if syn_p else [])
    widths = [
        max([segment_width(header_cells[i])] + [segment_width(row[i]) for row in cells]) for i in range(len(header))
    ]

    def grouped(cells_row):
        groups = [(0, 1, 2, 3)] + [(4 + i,) for i in range(len(datasets))] + [(bench0, bench0 + 1, bench0 + 2)]
        out = []
        for gi, grp in enumerate(groups):
            if gi:
                out.append((" │ ", DIM))
            for j, ci in enumerate(grp):
                if j:
                    out.append(("  ", WHITE))
                out.extend(align_cell(cells_row[ci], widths[ci], ci >= 4))
        return out

    need = sum(widths) + 2 * (len(widths) - 1) + (len(datasets) + 1)
    if width >= need:
        rows.append(grouped(header_cells))
        rows.extend(grouped(row) for row in cells)
    else:
        for cell in cells:
            ident = [*cell[0], ("  ", WHITE), *cell[1], ("  ", WHITE), *cell[2], ("  ", WHITE), *cell[3]]
            rows.append(ident if segment_width(ident) <= width else [(item_text(cell[0]), TITLE)])
            for ds, value in zip(datasets, cell[4:bench0], strict=False):
                rows.append([(f"  {ds.upper()} ", TITLE), *value])
            rows.append([("  DECODE ns ", TITLE), *cell[bench0]])
            rows.append([("  DECODE df2 ", TITLE), *cell[bench0 + 1]])
            rows.append([("  PREFILL ", TITLE), *cell[bench0 + 2]])
    if syn_ns or syn_df or syn_p:
        line(tr("syn = synthetic (prompt_source=synthetic / decode_artifact), not a benchmark"), DIM)
    if any(r.get("placement") == "1gpu+ram" for r in data_rows):
        line(
            tr("1gpu+ram = experts offloaded to RAM (hybrid/UVA): speed is not comparable with hot 1gpu"),
            DIM,
        )
    return rows
