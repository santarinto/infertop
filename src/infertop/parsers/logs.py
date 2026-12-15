"""Bounded/safe log readers, incremental tail and sanitized projection."""

import os
import re
import stat
from collections import deque

from infertop.parsers import runparse


class IncrementalTail:
    """Read only appended bytes of one log; fall back to a tail window on rotation."""

    def __init__(self, limit=None):
        self.limit = limit
        self.key = None
        self.offset = 0
        self.mtime_ns = None
        self.mtime = None
        self.buffer = b""

    def read(self, path):
        text, mtime, _chunk, _reset = self.update(path)
        return text, mtime

    def update(self, path):
        """Return (text, mtime, new_text, reset)."""
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    return "", None, "", False
                key = (str(path), info.st_dev, info.st_ino)
                same = (
                    key == self.key
                    and info.st_size >= self.offset
                    and (info.st_size != self.offset or info.st_mtime_ns == self.mtime_ns)
                )
                if same:
                    if info.st_size > self.offset:
                        if self.limit is not None and info.st_size - self.offset > self.limit:
                            text, mtime = self._reset(stream, path, info)
                            return text, mtime, text, True
                        stream.seek(self.offset)
                        chunk = stream.read(info.st_size - self.offset)
                        if not chunk:
                            return "", info.st_mtime, "", False
                        text_chunk = chunk.decode(errors="replace")
                        self.buffer = (
                            self.buffer + chunk if self.limit is None else (self.buffer + chunk)[-self.limit :]
                        )
                        self.offset = info.st_size
                        self.mtime_ns, self.mtime = info.st_mtime_ns, info.st_mtime
                        return (self.buffer.decode(errors="replace"), self.mtime, text_chunk, False)
                    return (self.buffer.decode(errors="replace"), self.mtime, "", False)
                text, mtime = self._reset(stream, path, info)
                return text, mtime, text, True
        except OSError:
            return "", None, "", False

    def _reset(self, stream, path, info):
        size = info.st_size
        if self.limit is not None and size > self.limit:
            stream.seek(-self.limit, 2)
            raw = stream.read(self.limit)
            # Drop the first partial line just like a bounded tail read.
            if b"\n" in raw:
                raw = raw.split(b"\n", 1)[1]
        else:
            stream.seek(0)
            raw = stream.read() if self.limit is None else stream.read(self.limit)
        self.key = (str(path), info.st_dev, info.st_ino)
        self.offset = size
        self.mtime_ns, self.mtime = info.st_mtime_ns, info.st_mtime
        self.buffer = raw if self.limit is None else raw[-self.limit :]
        return self.buffer.decode(errors="replace"), self.mtime


def _project_special(line, counts, lines):
    if m := runparse.SANITIZER_RE.search(line):
        counts["errors"] = counts.get("errors", 0) + int(m[1])
        lines.append(f"sanitizer   {m[1]} errors")
        return True
    if m := runparse.MEMCHECK_RE.match(line):
        lines.append(f"PLE memory   {m[1]} GiB   {m[2]}")
        return True
    if m := runparse.PREFILL_SERIAL_RE.fullmatch(line):
        lines.append(f"prefill   {m[1]} tokens   serial {m[2]}   batch {m[3]}   x{m[4]}")
        return True
    if m := runparse.PASSED_RE.match(line):
        lines.append(f"{m[1]}   passed")
        return True
    if runparse.ERROR_MARKER_RE.search(line) and not re.search(
        r"\b(?:0\s+errors?|errors?\s*[:=]\s*0|fail\s*=\s*0)\b", line, re.I
    ):
        counts["error_lines"] = counts.get("error_lines", 0) + 1
        lines.append("! error marker (details hidden)")
        return True
    if m := runparse.PTXAS_REG_RE.search(line):
        lines.append(f"ptxas   {m[1]} registers")
        return True
    return False


def project_line(line, counts, lines):
    """Apply one log line to the sanitized projection state."""
    if p := runparse.prompt(line):
        idx, tokens = p
        counts.update(prompt=idx + 1, prompt_tokens=tokens)
        lines.append(f"prompt {idx + 1}   input {tokens} tokens")
    elif m := runparse.metric(line):
        counts["tokens"] = counts.get("tokens", 0) + m["out_tok"]
        counts["prompts"] = counts.get("prompts", 0) + 1
        detail = f"   {m['decode_tps']} tok/s   accept {m['accept']}" if m["accept"] is not None else ""
        lines.append(f"{m['mode'].upper():8} {m['out_tok']} tokens{detail}")
    elif t := runparse.token_line(line):
        mode, tokens = t
        counts["tokens"] = counts.get("tokens", 0) + tokens
        counts["prompts"] = counts.get("prompts", 0) + 1
        lines.append(f"{mode:8} {tokens} tokens")
    elif m := runparse.MISMATCH_RE.search(line):
        counts["mismatches"] = counts.get("mismatches", 0) + int(m[1])
        mode = re.match(r"(?:dflash2 |hybrid )?(?:eager|graphed|memcheck):", line)
        lines.append(f"{mode[0] if mode else 'greedy:'} {m[1]} mismatches")
    else:
        _project_special(line, counts, lines)


class Projector:
    """Incremental sanitized projection for a growing stage log."""

    def __init__(self):
        self.counts: dict[str, int] = {}
        self.lines: deque[str] = deque(maxlen=60)
        self.pending = ""

    def reset(self):
        self.counts, self.lines, self.pending = {}, deque(maxlen=60), ""

    def feed(self, text, reset=False, flush=False):
        if reset:
            self.reset()
        self.pending += text
        if "\n" in self.pending:
            parts = self.pending.split("\n")
            self.pending = parts.pop()
            for line in parts:
                project_line(line, self.counts, self.lines)
        if flush and self.pending:
            project_line(self.pending, self.counts, self.lines)
            self.pending = ""

    def snapshot(self):
        return dict(self.counts), list(self.lines)


def parsed(raw):
    """Project known metrics. No free text, token IDs or arbitrary strings."""
    projector = Projector()
    projector.feed(raw, flush=True)
    return projector.snapshot()
