"""Q4OPT panel benchmark summary table."""

from infertop.i18n import tr
from infertop.render.common import (
    ACCENT,
    BAD,
    DIM,
    GOOD,
    HEADER,
    NORMAL,
    TITLE,
    WARN,
    WHITE,
    align_cell,
    segment_width,
    val,
    wrap_item,
    wrapped,
)

COLUMNS = (
    ("engine", "ENGINE", False, 1),
    ("model", "MODEL", False, 1),
    ("quant", "QUANT", False, 1),
    ("mode", "MODE", False, 1),
    ("topology", "TOPOLOGY", False, 1),
    ("overlap", "OVERLAP", False, 1),
    ("decode_tps", "DECODE ros", True, 2),
    ("decode_tps_median", "DECODE med", True, 2),
    ("prefill_tps", "PREFILL ros", True, 2),
    ("prefill_tps_median", "PREFILL med", True, 2),
    ("decode_delta_pct", "DEC d%", True, 1),
    ("prefill_delta_pct", "PRE d%", True, 1),
    ("avg_accept", "ACCEPT", True, 3),
    ("placement", "PLACE", False, 1),
    ("vram_gib", "VRAM GiB", True, 1),
    ("protocol", "PROTOCOL", False, 1),
)
COLUMN_MAP = {column[0]: column for column in COLUMNS}
COLUMN_SETS = (
    tuple(column[0] for column in COLUMNS),
    (
        "engine",
        "model",
        "quant",
        "mode",
        "topology",
        "overlap",
        "decode_tps",
        "decode_tps_median",
        "prefill_tps",
        "prefill_tps_median",
        "decode_delta_pct",
        "prefill_delta_pct",
        "avg_accept",
        "placement",
        "protocol",
    ),
    (
        "engine",
        "model",
        "quant",
        "mode",
        "topology",
        "overlap",
        "decode_tps",
        "decode_tps_median",
        "prefill_tps",
        "prefill_tps_median",
        "avg_accept",
    ),
    ("engine", "model", "quant", "mode", "decode_tps", "decode_tps_median", "prefill_tps", "prefill_tps_median"),
    ("engine", "model", "quant", "mode", "decode_tps", "prefill_tps"),
)


def _number(value, digits):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return f"{value:.{digits}f}"


def _protocol_text(record):
    protocol = str(record.get("protocol") or "panel-engine_rc5-v1")
    return protocol + (" (reduced)" if record.get("reduced") else "")


def _mode_text(record):
    mode = str(record.get("mode") or "nospec")
    return mode + ("~" if record.get("reduced") else "")


def _topology_cell(record, key):
    if key == "placement":
        placement = record.get("placement")
        return [(str(placement), NORMAL)] if placement else [("·", DIM)]
    if key == "topology":
        topology = record.get("topology") or "1gpu"
        return [(str(topology), WHITE if topology == "1gpu" else ACCENT)]
    if key == "overlap":
        overlap = record.get("overlap")
        return [(str(overlap), NORMAL)] if overlap else [("·", DIM)]
    value = record.get(key)
    if value is None:
        return [("·", DIM)]
    color = GOOD if value >= 0 else BAD
    return [(f"{value:+.1f}%", color)]


def _cell(record, key):
    if key in ("topology", "overlap", "decode_delta_pct", "prefill_delta_pct", "placement"):
        return _topology_cell(record, key)
    if key in ("engine", "model", "quant"):
        colors = {"engine": ACCENT, "model": TITLE, "quant": WHITE}
        return [(val(record.get(key)), colors[key])]
    if key == "mode":
        color = WARN if record.get("reduced") else NORMAL
        return [(_mode_text(record), color)]
    if key == "protocol":
        color = WARN if record.get("reduced") else NORMAL
        return [(_protocol_text(record), color)]

    if key == "vram_gib":
        text = _number(record.get("vram_gib"), 1)
        return [(text, NORMAL)] if text is not None else [("·", DIM)]
    if key == "avg_accept":
        text = _number(record.get("avg_accept"), 3)
        return [(text, NORMAL)] if text is not None else [("·", DIM)]
    digits = COLUMN_MAP[key][3]
    text = _number(record.get(key), digits)
    if text is None:
        return [("·", DIM)]
    return [(text, GOOD if key == "decode_tps" else NORMAL)]


def _need(rows, keys):
    widths = []
    for key in keys:
        header = COLUMN_MAP[key][1]
        widths.append(max([len(header)] + [segment_width(_cell(row, key)) for row in rows]))
    return sum(widths) + 2 * (len(widths) - 1), widths


def _horizontal(rows, keys, widths):
    output = []
    header = []
    for index, key in enumerate(keys):
        if index:
            header.append(("  ", WHITE))
        cell = [(COLUMN_MAP[key][1], HEADER)]
        header.extend(align_cell(cell, widths[index], COLUMN_MAP[key][2]))
    output.append(header)
    for row in rows:
        line = []
        for index, key in enumerate(keys):
            if index:
                line.append(("  ", WHITE))
            line.extend(align_cell(_cell(row, key), widths[index], COLUMN_MAP[key][2]))
        output.append(line)
    return output


def _vertical(rows, width):
    output = []
    for record in rows:
        ident = [
            (val(record.get("engine")), ACCENT),
            ("  ", WHITE),
            (val(record.get("model")), TITLE),
            ("  ", WHITE),
            (val(record.get("quant")), WHITE),
            ("  ", WHITE),
            (_mode_text(record), WARN if record.get("reduced") else NORMAL),
        ]
        output.extend(wrap_item(ident, width))
        decode = [
            ("  decode ", DIM),
            (_number(record.get("decode_tps"), 2) or "·", GOOD),
            (" / ", DIM),
            (_number(record.get("decode_tps_median"), 2) or "·", NORMAL),
            ("  prefill ", DIM),
            (_number(record.get("prefill_tps"), 2) or "·", NORMAL),
            (" / ", DIM),
            (_number(record.get("prefill_tps_median"), 2) or "·", NORMAL),
        ]
        output.extend(wrap_item(decode, width))
        meta = [
            ("  accept ", DIM),
            (_number(record.get("avg_accept"), 3) or "·", NORMAL),
            ("  topo ", DIM),
            (val(record.get("topology") or "1gpu"), NORMAL),
            ("  ovl ", DIM),
            (val(record.get("overlap")), NORMAL),
            ("  place ", DIM),
            (val(record.get("placement")), NORMAL),
            ("  vram ", DIM),
            (_number(record.get("vram_gib"), 1) + " GiB" if _number(record.get("vram_gib"), 1) else "·", NORMAL),
        ]
        output.extend(wrap_item(meta, width))
        if record.get("compare_topology"):
            decode_delta = _number(record.get("decode_delta_pct"), 1)
            prefill_delta = _number(record.get("prefill_delta_pct"), 1)
            delta = [
                ("  vs ", DIM),
                (val(record.get("compare_topology")), NORMAL),
                ("  decode ", DIM),
                (decode_delta + "%" if decode_delta is not None else "·", NORMAL),
                ("  prefill ", DIM),
                (prefill_delta + "%" if prefill_delta is not None else "·", NORMAL),
            ]
            output.extend(wrap_item(delta, width))
        protocol = [("  ", DIM), (_protocol_text(record), WARN if record.get("reduced") else NORMAL)]
        output.extend(wrap_item(protocol, width))
        if source := record.get("source_path"):
            output.extend([[(txt, DIM)] for txt, _c in wrapped("  source " + str(source), width, DIM)])
    return output


def q4opt_lines(data, width):
    """Render imported q4opt measurements as a compact table sorted by decode."""
    records = list((data or {}).get("records") or [])
    records.sort(
        key=lambda record: (
            record.get("decode_tps") is not None,
            record.get("decode_tps") or 0.0,
            record.get("prefill_tps") or 0.0,
            record.get("engine") or "",
        ),
        reverse=True,
    )
    rows = []
    title = tr(
        "Q4OPT / panel benchmarks ({count} records, sorted by DECODE ratio-of-sums ↓)",
        count=len(records),
    )
    rows.extend([[(txt, TITLE if idx == 0 else DIM)] for idx, (txt, _color) in enumerate(wrapped(title, width, TITLE))])
    if not records:
        empty = tr("No q4opt measurements (run: infertop import-q4opt)")
        rows.extend([[(txt, DIM)] for txt, _c in wrapped(empty, width, DIM)])
        return rows
    reduced = sum(1 for record in records if record.get("reduced"))
    if reduced:
        legend = tr(
            "{count} reduced/short-protocol rows (~): fewer than 3 measured rounds, "
            "not directly comparable with 3-round rows",
            count=reduced,
        )
        rows.extend([[(txt, DIM)] for txt, _c in wrapped(legend, width, DIM)])
    rows.append([])
    chosen = None
    for keys in COLUMN_SETS:
        need, widths = _need(records, keys)
        if need <= width:
            chosen = (keys, widths)
            break
    if chosen:
        keys, widths = chosen
        rows.extend(_horizontal(records, keys, widths))
        rows.append([])
        legend = tr(
            "ros = ratio-of-sums; med = median of 14 per-prompt medians; "
            "· = not available; ~ = reduced/short protocol; d% = delta vs earlier topology"
        )
        rows.extend([[(txt, DIM)] for txt, _c in wrapped(legend, width, DIM)])
    else:
        rows.extend(_vertical(records, width))
    return rows
