#!/usr/bin/env bash
set -eu
if [[ ! -t 0 || ! -t 1 ]]; then
    echo "An interactive terminal is required. For SSH use ssh -t." >&2
    exit 1
fi

# Keep the terminal input on fd 3 while Python reads its program from stdin.
exec python3 -I - "$0" 3<&0 <<'PY'
import curses
import datetime
import locale
import os
from pathlib import Path
import signal
import sys
import tempfile

target = Path(sys.argv[1]).resolve().with_name("term-size.txt")
term = os.getenv("TERM", "")
colorterm = os.getenv("COLORTERM", "")
colors = -1
rgb = False
try:
    curses.setupterm(fd=1)
    colors = curses.tigetnum("colors")
    rgb = any(curses.tigetflag(key) == 1 for key in ("RGB", "Tc"))
except curses.error:
    pass

# SSH may omit COLORTERM. Absence of a capability hint is inconclusive.
direct = (rgb or colors >= 1 << 24 or term.endswith("-direct")
          or colorterm.lower() in ("truecolor", "24bit"))
utf8 = locale.nl_langinfo(locale.CODESET).upper().replace("-", "") == "UTF8"
erase = b"\r\033[K" if term and term != "dumb" else b"\r"

def redraw(*_):
    cols, rows = os.get_terminal_size(1)
    os.write(1, erase + f"{cols} x {rows}  ".encode())

def measure():
    prompt = "Resize the window, then press Enter. Ctrl+C to cancel."
    print(prompt, flush=True)
    signal.signal(signal.SIGWINCH, redraw)
    redraw()
    with os.fdopen(3, "rb") as tty:
        if not tty.readline().endswith(b"\n"):
            raise EOFError
    signal.signal(signal.SIGWINCH, signal.SIG_IGN)
    cols, rows = os.get_terminal_size(1)
    if not cols or not rows:
        sys.exit("Invalid terminal size. Try ssh -t.")
    data = {
        "cols": cols,
        "rows": rows,
        "TERM": term,
        "COLORTERM": colorterm,
        "colors": colors if colors >= 0 else "unknown",
        "colors_256": "yes" if colors >= 256 or "256color" in term else
                      ("no" if 0 <= colors < 256 else "unknown"),
        "truecolor": "yes" if direct else "unknown",
        "unicode": "yes" if utf8 else "no",
        "locale": locale.setlocale(locale.LC_CTYPE),
        "charmap": locale.nl_langinfo(locale.CODESET),
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with tempfile.NamedTemporaryFile(dir=target.parent, mode="w", encoding="utf-8",
                                     delete=False) as tmp:
        try:
            for key, value in data.items():
                tmp.write(f"{key}={ascii_field(value)}\n")
            tmp.close()
            os.replace(tmp.name, target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print(f"{cols} x {rows} -> {target.name}")

def ascii_field(value):
    return "".join(c for c in str(value) if " " <= c <= "~")

try:
    measure()
except (KeyboardInterrupt, EOFError):
    sys.exit("\nCancelled.")
PY
