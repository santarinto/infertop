"""Curses TUI frame, scrolling and event loop for infertop."""

import contextlib
import curses
import os
import queue
import textwrap
import threading
import time
from typing import Any

from infertop.i18n import tr
from infertop.render.common import (
    ACCENT,
    BAD,
    BAND,
    DIM,
    GOOD,
    NO_ESTIMATE,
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
    STYLE_COUNT,
    TITLE,
    clock,
    ellipsize,
    item_text,
    val,
    wrap_item,
    wrapped,
)
from infertop.render.common import BLUE as BLUE
from infertop.render.common import DOWN as DOWN
from infertop.render.common import MODIFIER as MODIFIER
from infertop.render.common import WHITE as WHITE
from infertop.render.common import ago as ago
from infertop.render.common import align_cell as align_cell
from infertop.render.common import segment_width as segment_width
from infertop.render.dashboard import current_metrics as current_metrics
from infertop.render.dashboard import dynamics_lines as dynamics_lines
from infertop.render.dashboard import header as header
from infertop.render.dashboard import idle_text as idle_text
from infertop.render.dashboard import live_panel as live_panel
from infertop.render.dashboard import matrix_plan_cells as matrix_plan_cells
from infertop.render.dashboard import metric_fields as metric_fields
from infertop.render.dashboard import metrics as metrics
from infertop.render.dashboard import panels as panels
from infertop.render.dashboard import plain as plain
from infertop.render.dashboard import process_label as process_label
from infertop.render.dashboard import progress as progress
from infertop.render.dashboard import run_banner as run_banner
from infertop.render.dashboard import summary as summary
from infertop.render.dashboard import tail_table_lines as tail_table_lines
from infertop.render.history import EXTRAS as EXTRAS
from infertop.render.history import HISTORY_PLES as HISTORY_PLES
from infertop.render.history import (
    HISTORY_SORTS,
    history_lines,
    quality_lines,
)
from infertop.render.history import HISTORY_SPEEDS as HISTORY_SPEEDS
from infertop.render.history import QUANT_BODY_COLOR as QUANT_BODY_COLOR
from infertop.render.history import QUANT_PREFIX_COLOR as QUANT_PREFIX_COLOR
from infertop.render.history import QUANT_SUFFIX_COLOR as QUANT_SUFFIX_COLOR
from infertop.render.history import ROLE_STYLES as ROLE_STYLES
from infertop.render.history import WIDE_EXTRAS as WIDE_EXTRAS
from infertop.render.history import bucket_segments as bucket_segments
from infertop.render.history import detailed_row_keys as detailed_row_keys
from infertop.render.history import help_lines as help_lines
from infertop.render.history import history_groups as history_groups
from infertop.render.history import history_label as history_label
from infertop.render.history import history_peaks as history_peaks
from infertop.render.history import model_heading_segments as model_heading_segments
from infertop.render.history import model_segments as model_segments
from infertop.render.history import quant_segments as quant_segments
from infertop.render.history import role_style as role_style
from infertop.render.history import sort_history as sort_history
from infertop.render.history import speed_cells as speed_cells
from infertop.render.history import speed_delta as speed_delta
from infertop.render.history import summary_lines as summary_lines
from infertop.render.history import table_value as table_value


def style_fg_colors(colors_available):
    """Map each style index to a foreground color for the terminal capability."""
    colors = {1: 6, 2: 2, 3: 1, 4: 3, 5: 7, 6: 6, 7: 7, 8: 4, 9: 5, 10: 1}
    if colors_available >= 256:
        colors.update(
            {
                QUANT_FAMILY_Q: 213,
                QUANT_FAMILY_IQ: 141,
                QUANT_BIT_1: 21,
                QUANT_BIT_2: 27,
                QUANT_BIT_3: 39,
                QUANT_BIT_4: 34,
                QUANT_BIT_5: 148,
                QUANT_BIT_6: 208,
                QUANT_BIT_8: 196,
                QUANT_BIT_16: 199,
                QUANT_MOD1: 66,
                QUANT_MOD2: 244,
                QUANT_UNDERSCORE: 240,
                QUANT_NEUTRAL: 252,
            }
        )
    elif colors_available >= 16:
        colors.update(
            {
                QUANT_FAMILY_Q: 13,
                QUANT_FAMILY_IQ: 12,
                QUANT_BIT_1: 4,
                QUANT_BIT_2: 4,
                QUANT_BIT_3: 6,
                QUANT_BIT_4: 2,
                QUANT_BIT_5: 3,
                QUANT_BIT_6: 3,
                QUANT_BIT_8: 1,
                QUANT_BIT_16: 9,
                QUANT_MOD1: 6,
                QUANT_MOD2: 8,
                QUANT_UNDERSCORE: 8,
                QUANT_NEUTRAL: 7,
            }
        )
    else:
        colors.update(
            {
                QUANT_FAMILY_Q: 5,
                QUANT_FAMILY_IQ: 4,
                QUANT_BIT_1: 4,
                QUANT_BIT_2: 4,
                QUANT_BIT_3: 6,
                QUANT_BIT_4: 2,
                QUANT_BIT_5: 3,
                QUANT_BIT_6: 3,
                QUANT_BIT_8: 1,
                QUANT_BIT_16: 1,
                QUANT_MOD1: 6,
                QUANT_MOD2: 7,
                QUANT_UNDERSCORE: 7,
                QUANT_NEUTRAL: 7,
            }
        )
    return colors


def palette():
    colors = [0] * STYLE_COUNT
    colors[NORMAL] = 0
    colors[TITLE] = curses.A_BOLD
    colors[GOOD] = curses.A_BOLD
    colors[BAD] = curses.A_REVERSE
    colors[ACCENT] = curses.A_BOLD
    colors[DIM] = curses.A_DIM
    colors[BAND] = curses.A_REVERSE | curses.A_BOLD
    colors[WHITE] = curses.A_NORMAL
    colors[BLUE] = curses.A_BOLD
    colors[MODIFIER] = curses.A_BOLD
    colors[DOWN] = curses.A_BOLD
    colors[QUANT_FAMILY_Q] = curses.A_BOLD
    colors[QUANT_FAMILY_IQ] = curses.A_BOLD
    for style in (
        QUANT_BIT_1,
        QUANT_BIT_2,
        QUANT_BIT_3,
        QUANT_BIT_4,
        QUANT_BIT_5,
        QUANT_BIT_6,
        QUANT_BIT_8,
        QUANT_BIT_16,
    ):
        colors[style] = curses.A_BOLD
    colors[QUANT_MOD1] = curses.A_NORMAL
    colors[QUANT_MOD2] = curses.A_NORMAL
    colors[QUANT_UNDERSCORE] = curses.A_DIM
    colors[QUANT_NEUTRAL] = curses.A_NORMAL
    if not os.getenv("NO_COLOR") and curses.has_colors():
        try:
            curses.use_default_colors()
            available = int(getattr(curses, "COLORS", 8))
            for style, fg in style_fg_colors(available).items():
                if style:
                    curses.init_pair(style, fg, -1)
                    colors[style] |= curses.color_pair(style)
        except curses.error:
            pass
    return colors


def wide_layout(height, width):
    return width >= 136 and height >= 32


PAGE_NAMES = ["OVERVIEW", "PLAN", "TAIL", "HISTORY", "QUALITY"]


def footer_text(
    page,
    width,
    height,
    notice="",
    base_only=False,
    *,
    summary=True,
    prompt_min=2000,
    changed_only=False,
    show_legacy=False,
    summary_ple="iq4_nl",
    glossary=True,
):
    # Leave the bottom-right curses cell unused. Reserve quit before anything else.
    budget = max(0, width - 1)
    if budget < len("q quit"):
        return "q"[:budget]
    size = f"{width}x{height}"
    suffix = "q quit"
    if len(suffix) + len(size) + 1 <= budget:
        suffix += ("   " if len(suffix) + len(size) + 3 <= budget else " ") + size
    room = budget - len(suffix)
    if notice:
        prefix = ellipsize(notice, room - 2) if room > 2 else ""
    else:
        full = f" {page + 1}/5   1 overview   2 plan   3 tail   4 history   5 quality"
        compact = " 1 main  2 plan  3 tail  4 history  5 quality"
        short = " 1  2  3  4  5"
        if page == 3:
            state = "ON" if base_only else "OFF"
            view_full = tr("detailed" if summary else "summary")
            view_compact = tr("details" if summary else "summary")
            on_c, on_l = ("ON" if changed_only else "OFF"), ("ON" if show_legacy else "OFF")
            ple_label = "ALL" if summary_ple == "all" else summary_ple.upper()
            full = (
                f" {page + 1}/5  overview plan tail history quality  v {view_full}  e PLE: {ple_label}"
                f"  b base quants: {state}  p prompt≥{prompt_min}  c changes: {on_c}  l legacy: {on_l}"
                f"  Tab metrics i details s sort"
            )
            compact += (
                f"  v:{view_compact}  e:{ple_label}  b:{state}  p:{prompt_min}"
                f"  c:{on_c}  l:{on_l}  Tab metrics  i details  s sort"
            )
            short = f" Tab  i  s b:{state} e:{ple_label} p:{prompt_min}"
        compact += "  ?"
        full += "   arrows scroll   ? help"
        hints = tr("   |   no estimate   ~ estimate   |   refresh 2s")
        prefix = next((p for p in (full + hints, full, compact, short) if len(p) + 2 <= room), "")
    return prefix + ("  " if prefix else "") + suffix


def frame(
    s,
    tail,
    page,
    scroll,
    height,
    width,
    notice="",
    details=False,
    extra=False,
    history_sort="decode",
    *,
    selected=None,
    expanded=(),
    focus=False,
    help_open=False,
    base_only=False,
    summary=True,
    prompt_min=2000,
    changed_only=False,
    show_legacy=False,
    summary_ple="iq4_nl",
    glossary=True,
):
    """Build a bounded frame. Every long list is reachable by scrolling."""
    height, width = max(1, height), max(1, width)
    rows: list[list[Any]] = [[] for _ in range(height)]

    def put(y, x, text, color=NORMAL):
        if text and 0 <= y < height and x < width:
            rows[y].append((x, text[: width - x], color))

    put(
        height - 1,
        0,
        footer_text(
            page,
            width,
            height,
            notice,
            base_only=base_only,
            summary=summary,
            prompt_min=prompt_min,
            changed_only=changed_only,
            show_legacy=show_legacy,
            summary_ple=summary_ple,
            glossary=glossary,
        ).ljust(width),
        BAD if notice else BAND,
    )
    if width < 50 or height < 10:
        msg = tr("terminal too small: min 50×10, now {width}×{height}", width=width, height=height)
        if height > 1:
            put(0, 0, msg, TITLE)
        return rows, 0

    if help_open:
        put(0, 0, "INFERTOP   HELP   ? / h / Esc / q close", BAND)
        lines = help_lines(width)
        limit = max(0, len(lines) - (height - 2))
        start = min(max(0, scroll), limit)
        for i, row in enumerate(lines[start : start + height - 2], 1):
            x = 0
            for txt, color in row:
                if x >= width:
                    break
                put(i, x, txt, color)
                x += len(txt)
        return rows, start

    if page in (3, 4):
        anchors: dict[str, int] = {}
        body = (
            history_lines(
                s.get("history", {}),
                width,
                details,
                extra,
                history_sort,
                selected=selected,
                expanded=expanded,
                anchors=anchors,
                base_only=base_only,
                summary=summary,
                prompt_min=prompt_min,
                changed_only=changed_only,
                show_legacy=show_legacy,
                summary_ple=summary_ple,
                glossary=glossary,
            )
            if page == 3
            else quality_lines(s.get("history", {}).get("quality", {}), width)
        )
        body = [[(f"[{page + 1}] {PAGE_NAMES[page]}", BAND)]] + body
        if focus and selected in anchors:
            line_index = anchors[selected]
            if not scroll < line_index < scroll + height - 1:
                scroll = max(0, line_index - 2)
        limit = max(0, len(body) - height + 1)
        start = min(scroll, limit)
        view = body[:1] + body[start + 1 : start + height - 1]
        for y, row in enumerate(view):
            x = 0
            for txt, color in row:
                put(y, x, txt, color)
                x += len(txt)
    elif s["state"] == "idle":
        put(0, 0, f"[{page + 1}] {PAGE_NAMES[page]}   INFERTOP   IDLE", BAND)
        for y, row in enumerate(wrapped(idle_text(s), width), 1):
            if y >= height - 1:
                break
            put(y, 0, *row)
        limit = 0
    else:
        head = [(f"[{page + 1}] {PAGE_NAMES[page]}", BAND)] + header(s, width)
        boxes = panels(s)
        title = "TAIL  " + val(s["liveness"]["log"])
        if s.get("tail_rows"):
            lines = [(line, NORMAL) for line in tail_table_lines(s["tail_rows"])]
        else:
            lines = [row for line in tail for row in wrapped(line, width)]
        limit = 0

        def draw_row(y, x, row, max_w):
            if isinstance(row, list):
                segs = row
            elif isinstance(row, tuple) and len(row) == 2 and isinstance(row[0], str):
                segs = [row]
            elif isinstance(row, str):
                segs = [(row, NORMAL)]
            else:
                segs = []
            cx, end = x, x + max_w
            for txt, color in segs:
                if cx >= end:
                    break
                part = txt[: end - cx]
                if part:
                    put(y, cx, part, color)
                    cx += len(part)
                if len(part) < len(txt):
                    break

        def tail_pane(left_w):
            if s.get("tail_rows"):
                tbl = tail_table_lines(s["tail_rows"])
                hdr = tbl[0]
                full = hdr + " ----- " + title + " / parsed metrics "
                strip = full if len(full) <= left_w - 1 else hdr + " ---- TAIL"
                return strip, [[(line, NORMAL)] for line in tbl[1:]]
            strip = " " + title + " / parsed metrics "
            raw = tail if tail else (s.get("raw_tail") or [])
            data = []
            for line in raw:
                data.extend([[(part, NORMAL)] for part in (textwrap.wrap(line, max(8, left_w - 1)) or [""])])
            return strip, data

        def draw_panes(top_y, bottom_h):
            if bottom_h < 2:
                return
            body_rows = bottom_h - 1
            cells_plan = matrix_plan_cells(s) if (width >= 210 and s.get("matrix")) else []
            if cells_plan:
                left_w = max(64, width * 31 // 100)
                dyn_w = max(60, width * 33 // 100)
                cells_x = left_w + 2 + dyn_w + 2
                cells_w = width - cells_x
                if cells_w < 38:
                    cells_plan = []
                else:
                    right_x, right_w = left_w + 2, dyn_w
            if not cells_plan:
                left_w = max(50, width * 58 // 100)
                right_x = left_w + 2
                right_w = width - right_x
                if right_w < 24:
                    left_w, right_x, right_w = width, width, 0
                cells_x = cells_w = 0
            strip_left, left_data = tail_pane(left_w)
            if s.get("tail_rows") and len(strip_left) > left_w - 1:
                strip_left = tail_table_lines(s["tail_rows"])[0] + " TAIL"
            put(top_y, 0, strip_left[: left_w - 1].ljust(left_w - 1, "-"), TITLE)
            shown_rows = left_data[-body_rows:] if body_rows > 0 else []
            for i, row in enumerate(shown_rows, top_y + 1):
                draw_row(i, 0, row, left_w - 1)
            if right_w <= 0:
                return
            rw = max(8, right_w - 1)
            probe_dyn = [r for item in dynamics_lines(s, rw, raw_keep=0) for r in wrap_item(item, rw)]
            room = body_rows - len(probe_dyn)
            raw_avail = len(s.get("raw_tail") or [])
            raw_keep = min(raw_avail, max(0, room - 1)) if raw_avail and room >= 2 else 0
            dyn_rows = [r for item in dynamics_lines(s, rw, raw_keep=raw_keep) for r in wrap_item(item, rw)]
            if dyn_rows:
                first = item_text(dyn_rows[0])
                put(top_y, right_x, (first + " ")[: right_w - 1].ljust(right_w - 1, "-"), TITLE)
                right_body = dyn_rows[1:]
            else:
                put(top_y, right_x, " DYNAMICS ".ljust(right_w - 1, "-")[: right_w - 1], TITLE)
                right_body = []
            for i, row in enumerate(right_body[:body_rows], top_y + 1):
                draw_row(i, right_x, row, right_w - 1)
            if cells_plan:
                done_count = sum(1 for text_, _ in cells_plan if text_.startswith("+"))
                strip_cells = f" PLAN CELLS {done_count}/{len(cells_plan)} (+ done, > now) "
                put(top_y, cells_x, strip_cells[: cells_w - 1].ljust(cells_w - 1, "-"), TITLE)
                cols = 2 if cells_w >= 58 else 1
                col_w = max(8, (cells_w - 1 - (cols - 1)) // cols)
                for idx, (text_, color) in enumerate(cells_plan[: body_rows * cols]):
                    row_i, col = divmod(idx, cols)
                    y = top_y + 1 + row_i
                    if y >= height - 1:
                        break
                    draw_row(y, cells_x + col * (col_w + 1), [(ellipsize(text_, col_w), color)], col_w)

        def draw_stacked_bottom(top_y, bottom_h):
            if bottom_h < 2:
                return
            if s.get("tail_rows"):
                tbl = tail_table_lines(s["tail_rows"])
                strip = tbl[0] + " ----- " + title + " / parsed metrics "
                tail_data = [[(line, NORMAL)] for line in tbl[1:]]
            else:
                strip = " " + title + "   /   parsed metrics "
                tail_data = lines
            put(top_y, 0, strip.ljust(width, "-")[:width], TITLE)
            body_rows = bottom_h - 1
            probe_dyn = [r for item in dynamics_lines(s, width, raw_keep=0) for r in wrap_item(item, width)]
            room = body_rows - len(probe_dyn)
            raw_avail = len(s.get("raw_tail") or [])
            raw_keep = min(raw_avail, max(0, room - 1)) if raw_avail and room >= 2 else 0
            dyn_rows = [r for item in dynamics_lines(s, width, raw_keep=raw_keep) for r in wrap_item(item, width)]
            tail_cap = max(0, body_rows - len(dyn_rows) - (1 if dyn_rows and tail_data else 0))
            shown_tail = tail_data[-tail_cap:] if tail_cap > 0 else []
            for i, row in enumerate(shown_tail, top_y + 1):
                if i >= height - 1:
                    break
                draw_row(i, 0, row, width)
            if dyn_rows:
                dy = top_y + 1 + len(shown_tail) + (1 if shown_tail else 0)
                for i, row in enumerate(dyn_rows, dy):
                    if i >= height - 1:
                        break
                    draw_row(i, 0, row, width)

        def draw_wide_dashboard(page_no, dashboard_head):
            nonlocal limit, scroll
            for i, row in enumerate(dashboard_head):
                put(i, 0, *row)
            top = len(dashboard_head)
            lh, li = live_panel(s)
            if width >= 210:
                sizes = [width * 23 // 100, width * 31 // 100, width * 23 // 100]
                sizes.append(width - sum(sizes))
                col_specs = [boxes[0], boxes[1], boxes[2], (lh, li)]
            else:
                third_heading, third_items = boxes[2]
                if li:
                    third_items = list(third_items) + [("  LIVE", TITLE)] + list(li)
                sizes = [max(42, width * 30 // 100), width * 37 // 100]
                sizes.append(width - sum(sizes))
                col_specs = [boxes[0], boxes[1], (third_heading, third_items)]
            wrapped_cols = []
            for (heading, items), size in zip(col_specs, sizes, strict=False):
                col_w = max(4, size - 2)
                wrapped_cols.append((heading, [r for item in items for r in wrap_item(item, col_w)]))
            avail_rows = height - top - 1
            min_bottom = 12 if height >= 35 else 4
            max_box = max(2, avail_rows - min_bottom)
            max_items = max((len(rows_) for _, rows_ in wrapped_cols), default=0)
            box_height = min(max(2, max_items + 1), max_box)
            cap = max(1, box_height - 1)
            if page_no == 1:
                limit = max(0, max_items - cap)
                scroll = min(scroll, limit)
                offset = scroll
            else:
                offset = 0
            x = 0
            for idx, ((heading, item_rows), size) in enumerate(zip(wrapped_cols, sizes, strict=False)):
                segs = heading if isinstance(heading, list) else [(heading, TITLE)]
                cx = x
                for j, (txt, color) in enumerate(segs):
                    if j == 0:
                        txt = " " + txt
                    room_w = x + size - 1 - cx
                    if room_w <= 0:
                        break
                    part = txt[:room_w]
                    if part:
                        put(top, cx, part, color)
                        cx += len(part)
                if cx < x + size - 1:
                    put(top, cx, "-" * (x + size - 1 - cx), TITLE)
                total = len(item_rows)
                if page_no == 1 and total > cap:
                    shown = item_rows[offset : offset + cap]
                    if offset > 0:
                        shown = [[(f"  ↑ {offset} above", DIM)]] + shown[1:]
                    if offset + cap < total:
                        shown = shown[:-1] + [[(f"  +{total - offset - cap} more below (scroll)", ACCENT)]]
                elif total > cap:
                    more = [[(f"  +{total - cap + 1} more on page 2", ACCENT)]]
                    shown = (more + item_rows[-(cap - 1) :]) if idx == 0 else (item_rows[: cap - 1] + more)
                else:
                    shown = item_rows
                for i, row in enumerate(shown, top + 1):
                    if i >= height - 1:
                        break
                    draw_row(i, x, row, max(1, size - 1))
                x += size
            bottom_y = top + box_height
            if width >= 210:
                draw_panes(bottom_y, height - 1 - bottom_y)
            else:
                draw_stacked_bottom(bottom_y, height - 1 - bottom_y)

        if wide_layout(height, width) and page in (0, 1):
            dashboard_head = head if page == 0 else [head[0]]
            draw_wide_dashboard(page, dashboard_head)
        elif wide_layout(height, width) and page == 2:
            put(0, 0, *head[0])
            if width >= 210:
                draw_panes(1, height - 3)
            else:
                draw_stacked_bottom(1, height - 3)
        else:
            if page == 0 or width < 60 or height < 12:
                put(0, 0, *head[1])
            else:
                put(0, 0, *head[0])
            if page == 2:
                if s.get("tail_rows"):
                    hdr = tail_table_lines(s["tail_rows"])[0]
                    strip = hdr + " ----- " + title + " / parsed metrics "
                    put(1, 0, strip.ljust(width, "-")[:width], TITLE)
                    data_lines = [(line, NORMAL) for line in tail_table_lines(s["tail_rows"])[1:]]
                else:
                    put(1, 0, title, TITLE)
                    data_lines = lines
                dyn_page2 = [r for item in dynamics_lines(s, width) for r in wrap_item(item, width)]
                if dyn_page2:
                    data_lines = data_lines + [("", NORMAL)] + dyn_page2
                available = max(0, height - 3)
                limit = max(0, len(data_lines) - available)
                start = max(0, limit - scroll)
                for y, row in enumerate(data_lines[start : start + available], 2):
                    draw_row(y, 0, row, width)
            else:
                body = head[:1] + head[2:] if page == 0 else []
                if page == 0 and (width < 60 or height < 12):
                    a, b = s["stage"], s["substep"]
                    body = []
                    no_estimate = tr(NO_ESTIMATE)
                    pct = f"{s['percent']}%" if s.get("percent") is not None else no_estimate
                    eta = clock(s["eta_s"]) if s.get("eta_s") is not None else no_estimate
                    stage_idx = val(a["i"]) if a["n"] is None else f"{val(a['i'])}/{a['n']}"
                    step_idx = f"{val(b['i'])}/{val(b['n'])}"
                    for text, color in [
                        (f"RUN {pct}  ETA {eta}", TITLE),
                        (f"STAGE {stage_idx} {val(a['name'])}", GOOD),
                        (
                            "" if s.get("preflight") else f"STEP {step_idx} {val(b['name'])} {clock(b['elapsed_s'])}",
                            ACCENT,
                        ),
                        (current_metrics(s), NORMAL),
                    ]:
                        body += wrapped(text, width, color)
                for n in [2, 0, 1] if page == 0 else [0, 1, 2]:
                    name, items = boxes[n]
                    body.extend(wrap_item(name if isinstance(name, list) else (name, TITLE), width))
                    for item in items:
                        body.extend(wrap_item(item, width))
                    if n == 1:
                        lh, li = live_panel(s)
                        if li:
                            body.extend(wrap_item(lh, width))
                            for item in li:
                                body.extend(wrap_item(item, width))
                for item in dynamics_lines(s, width):
                    body.extend(wrap_item(item, width))
                limit = max(0, len(body) - height + 2)
                start = min(scroll, limit)
                for y, row in enumerate(body[start : start + height - 2], 1):
                    draw_row(y, 0, row, width)
    scroll = min(scroll, limit)
    return rows, scroll


def safe_addstr(win, y, x, text, attr):
    """addstr that never crashes the TUI: encoding failures (e.g. Cyrillic
    text under a C locale) fall back to UTF-8 bytes, then to skipping."""
    try:
        win.addstr(y, x, text, attr)
    except (curses.error, UnicodeEncodeError):
        with contextlib.suppress(curses.error, UnicodeEncodeError, ValueError):
            win.addstr(y, x, text.encode("utf-8", "replace"), attr)


def paint(win, colors, rows, previous):
    """Update changed rows only and commit the screen in one curses update."""
    for y, row in enumerate(rows):
        if previous is not None and row == previous[y]:
            continue
        try:
            win.move(y, 0)
            win.clrtoeol()
        except (curses.error, UnicodeEncodeError):
            continue
        for x, text, color in row:
            safe_addstr(win, y, x, text, colors[color])
    with contextlib.suppress(curses.error, UnicodeEncodeError):
        win.noutrefresh()
        curses.doupdate()


def collect(source, updates, stop):
    """Only this thread performs I/O. Curses always runs on the main thread."""
    try:
        for sample in source(stop):
            if stop.is_set():
                return
            if updates.full():
                with contextlib.suppress(queue.Empty):
                    updates.get_nowait()
            updates.put_nowait(sample)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not stop.is_set():
        updates.put(None)


def tui(
    win,
    source,
    history_only=False,
    initial_page=None,
    initial_base_only=False,
    initial_summary=True,
    initial_prompt_min=2000,
    initial_changed_only=False,
    initial_show_legacy=False,
    initial_summary_ple="iq4_nl",
    initial_glossary=True,
):
    with contextlib.suppress(curses.error):
        curses.curs_set(0)
    win.leaveok(True)
    colors = palette()
    previous = size = snap = None
    page, scroll = (initial_page if initial_page is not None else 3 if history_only else 0), 0
    extra, details = False, False
    base_only = bool(initial_base_only)
    summary = bool(initial_summary)
    summary_ple = initial_summary_ple.lower() if isinstance(initial_summary_ple, str) else "iq4_nl"
    if summary_ple not in HISTORY_PLES:
        summary_ple = "iq4_nl"
    prompt_min = initial_prompt_min if initial_prompt_min in (0, 2000, 4096) else 2000
    changed_only = bool(initial_changed_only)
    show_legacy = bool(initial_show_legacy)
    glossary = bool(initial_glossary)
    help_open = False
    sort_index = 0
    selected, focus = None, False
    expanded: set[str] = set()
    updates: queue.Queue[Any] = queue.Queue(maxsize=1)
    stop = threading.Event()
    reader = threading.Thread(target=collect, args=(source, updates, stop), daemon=True)
    reader.start()
    win.timeout(150)
    received, dirty, failed, old_notice = time.monotonic(), True, False, ""
    try:
        while True:
            try:
                sample = updates.get_nowait()
                if sample is None:
                    failed = True
                else:
                    old_run = snap.get("run_id") if snap else None
                    snap, tail = sample
                    if page < 3 and snap.get("run_id") != old_run:
                        scroll = 0
                    received, dirty = time.monotonic(), True
            except queue.Empty:
                pass
            delay = int(time.monotonic() - received)
            notice = "Connection lost" if failed else f"Waiting for data ({delay}s)" if delay >= 6 else ""
            height, width = win.getmaxyx()
            if size != (height, width):
                size, previous, dirty = (height, width), None, True
            if dirty or notice != old_notice:
                # Reserve the terminal's bottom-right cell to avoid ERR on wrap.
                if snap:
                    if page == 3 and not summary:
                        groups = detailed_row_keys(
                            snap.get("history", {}),
                            HISTORY_SORTS[sort_index],
                            base_only=base_only,
                            prompt_min=prompt_min,
                            changed_only=changed_only,
                            show_legacy=show_legacy,
                        )
                    else:
                        groups = []
                    if selected not in groups:
                        selected = groups[0] if groups else None
                    rows, scroll = frame(
                        snap,
                        tail,
                        page,
                        scroll,
                        height,
                        width,
                        notice,
                        details,
                        extra,
                        HISTORY_SORTS[sort_index],
                        selected=selected,
                        expanded=expanded,
                        focus=focus,
                        help_open=help_open,
                        base_only=base_only,
                        summary=summary,
                        prompt_min=prompt_min,
                        changed_only=changed_only,
                        show_legacy=show_legacy,
                        summary_ple=summary_ple,
                        glossary=glossary,
                    )
                    focus = False
                else:
                    rows = [[] for _ in range(height)]
                    if height > 1:
                        rows[0] = [(0, (notice or "Connecting...")[:width], TITLE)]
                    rows[-1] = [
                        (
                            0,
                            footer_text(
                                page,
                                width,
                                height,
                                notice,
                                base_only=base_only,
                                summary=summary,
                                prompt_min=prompt_min,
                                changed_only=changed_only,
                                show_legacy=show_legacy,
                                summary_ple=summary_ple,
                                glossary=glossary,
                            ).ljust(width),
                            BAND,
                        )
                    ]
                rows = rows[:height]
                rows[-1] = [(x, txt[: max(0, width - 1 - x)], color) for x, txt, color in rows[-1]]
                try:
                    paint(win, colors, rows, previous)
                    previous, dirty, old_notice = rows, False, notice
                except curses.error:
                    previous, dirty = None, True  # SIGWINCH during paint
            key = win.getch()
            if key == -1:
                continue
            if key in (ord("q"), ord("Q")):
                if help_open:
                    help_open = False
                    dirty = True
                    continue
                return
            dirty = True
            if key == curses.KEY_RESIZE:
                curses.update_lines_cols()
                previous = None
                scroll = 0
            elif help_open:
                if key in (27, ord("?"), ord("h"), ord("H")):
                    help_open = False
                elif key in (curses.KEY_UP, curses.KEY_DOWN, curses.KEY_NPAGE, curses.KEY_PPAGE, curses.KEY_HOME):
                    delta = -1 if key in (curses.KEY_UP, curses.KEY_PPAGE) else 1
                    if key in (curses.KEY_NPAGE, curses.KEY_PPAGE):
                        delta *= max(1, height - 4)
                    scroll = 0 if key == curses.KEY_HOME else max(0, scroll + delta)
                continue
            elif key in (ord("?"), ord("h"), ord("H")):
                help_open = True
                scroll = 0
            elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")) and not history_only:
                page, scroll = key - ord("1"), 0
            elif key in (curses.KEY_LEFT, curses.KEY_RIGHT) and not history_only:
                page, scroll = (page + (1 if key == curses.KEY_RIGHT else -1)) % 5, 0
            elif key == 9 and page == 3:
                extra = not extra
                scroll = 0
            elif key == ord("s") and page == 3:
                sort_index = (sort_index + 1) % len(HISTORY_SORTS)
                scroll = 0
                selected = None
            elif key in (ord("v"), ord("V")) and page == 3:
                summary = not summary
                scroll = 0
                selected = None
                focus = False
            elif key in (ord("e"), ord("E")) and page == 3:
                index = HISTORY_PLES.index(summary_ple) if summary_ple in HISTORY_PLES else 0
                summary_ple = HISTORY_PLES[(index + 1) % len(HISTORY_PLES)]
                scroll = 0
                selected = None
                focus = False
            elif key == ord("p") and page == 3:
                prompt_min = {0: 2000, 2000: 4096, 4096: 0}[prompt_min]
                scroll = 0
                selected = None
                focus = False
            elif key == ord("c") and page == 3:
                changed_only = not changed_only
                scroll = 0
                selected = None
                focus = False
            elif key == ord("l") and page == 3:
                show_legacy = not show_legacy
                scroll = 0
                selected = None
                focus = False
            elif key in (ord("b"), ord("B")) and page == 3:
                base_only = not base_only
                scroll = 0
                focus = False
            elif key in (ord("j"), ord("k")) and page == 3 and selected:
                delta = 1 if key == ord("j") else -1
                selected = groups[max(0, min(len(groups) - 1, groups.index(selected) + delta))]
                focus = True
            elif key in (10, 13, curses.KEY_ENTER) and page == 3 and selected:
                expanded.symmetric_difference_update({selected})
                focus = True
            elif key == ord("i") and page == 3:
                details = not details
                scroll = 0
            elif key in (curses.KEY_UP, curses.KEY_DOWN, curses.KEY_NPAGE, curses.KEY_PPAGE):
                delta = -1 if key in (curses.KEY_UP, curses.KEY_PPAGE) else 1
                if key in (curses.KEY_NPAGE, curses.KEY_PPAGE):
                    delta *= max(1, height - 4)
                if page == 0 and wide_layout(height, width):
                    page = 1
                scroll = max(0, scroll + (-delta if page == 2 else delta))
            elif key == curses.KEY_HOME:
                scroll = 0
    finally:
        stop.set()
        reader.join(timeout=0.2)
