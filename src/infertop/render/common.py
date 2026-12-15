"""Shared color/style constants and small formatting primitives for renderers."""

import textwrap

NORMAL, TITLE, GOOD, BAD, ACCENT, DIM, BAND, WHITE, BLUE, MODIFIER, DOWN = range(11)
(
    QUANT_FAMILY_Q,
    QUANT_FAMILY_IQ,
    QUANT_BIT_1,
    QUANT_BIT_2,
    QUANT_BIT_3,
    QUANT_BIT_4,
    QUANT_BIT_5,
    QUANT_BIT_6,
    QUANT_BIT_8,
    QUANT_BIT_16,
    QUANT_MOD1,
    QUANT_MOD2,
    QUANT_UNDERSCORE,
    QUANT_NEUTRAL,
) = range(11, 25)
STYLE_COUNT = 25
NO_ESTIMATE = "no estimate"


def val(x):
    return "-" if x is None else str(x)


def clock(seconds):
    if seconds is None:
        return "--:--:--"
    h, rem = divmod(int(seconds), 3600)
    return f"{h:02}:{rem // 60:02}:{rem % 60:02}"


def ago(seconds):
    return "-" if seconds is None else f"{seconds}s"


def wrapped(text, width, color=NORMAL):
    return [(line, color) for line in textwrap.wrap(text, max(1, width), break_on_hyphens=False)]


def wrap_item(item, width):
    """Wrap a (text, color) tuple or a segment list into segment-list rows."""
    if isinstance(item, tuple):
        return [[(line, item[1])] for line, _ in wrapped(item[0], width, item[1])]
    tokens = []
    for txt, col in item:
        parts = txt.split(" ")
        for j, w in enumerate(parts):
            tokens.append((w + (" " if j < len(parts) - 1 else ""), col))
    rows: list[list[tuple[str, int]]] = []
    cur: list[tuple[str, int]] = []
    cur_len = 0
    for tok, col in tokens:
        while len(tok) > width:
            if cur:
                rows.append(cur)
                cur, cur_len = [], 0
            rows.append([(tok[:width], col)])
            tok = tok[width:]
        if tok and cur and cur_len + len(tok) > width:
            rows.append(cur)
            cur, cur_len = [], 0
        if tok:
            cur.append((tok, col))
            cur_len += len(tok)
    if cur:
        rows.append(cur)
    return rows or [[("", NORMAL)]]


def item_text(item):
    return item if isinstance(item, str) else (item[0] if isinstance(item, tuple) else "".join(t for t, _ in item))


def segment_width(segments):
    return sum(len(txt) for txt, _ in segments)


def ellipsize(label, width):
    return label if len(label) <= width else label[: max(0, width - 1)] + "…"


def align_cell(cell, width, right=False):
    pad = (" " * max(0, width - segment_width(cell)), WHITE)
    return [pad, *cell] if right else [*cell, pad]
