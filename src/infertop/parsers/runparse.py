"""Strict shared parsers for infertop metrics, prompts and checkpoints.

The live monitor, stage-log projection and history archiver all read the same
engine/checkpoint formats.  Keeping the formats here prevents the three copies
from drifting apart when the engine output changes.
"""

import re

PROMPT_RE = re.compile(r"^=== PROMPT_IDX (\d{1,6}) \((\d{1,8}) tokens\) ===")
METRIC_RE = re.compile(
    r"^\[(DFLASH2|HYBRID|NOSPEC)\]\s+(\d{1,8}) tokens\s+\|\s+([\d.]+) tok/s"
    r"(?:\s+\|\s+avg_accept=([\d.]+))?"
    r"\s+\|\s+prefill=([\d.]+) tok/s"
    r"(?:\s+\(ttft=([\d.]+)s\))?"
)
TOKEN_RE = re.compile(r"^\[(DFLASH2|HYBRID|NOSPEC)\]\s+(\d{1,8}) tokens\b")
READY_RE = re.compile(r"Ready! max_seq=(\d+) \((\w+) KV")
CHECKPOINT_RE = re.compile(r"(start|ok|skip|FAIL)(?:\((\d+)\))?: ([\w.-]+)")
VARIANT_RE = re.compile(r"\bvariant=([\w.-]+)\b")
MATRIX_START_RE = re.compile(r"start: ([\w.-]+)")
MATRIX_RESULT_RE = re.compile(r"(ok:|skip:|FAIL(?:\(\d+\))?:) ([\w.-]+)(?: .*)?")
MATRIX_CACHED_RE = re.compile(r"ok: ([\w.-]+) cached \([^)]+\)")
MISMATCH_RE = re.compile(r"\b(\d{1,8}) greedy (?:token )?mismatches")
SANITIZER_RE = re.compile(r"(?:ERROR|RACECHECK) SUMMARY: .*?(\d{1,8}) errors?\b")
MEMCHECK_RE = re.compile(r"^\[memcheck\] PLE table: need=([\d.]{1,10}) GiB.*? -> (ok|fail)")
PREFILL_SERIAL_RE = re.compile(r"^(\d{1,7}),([\d.]+),([\d.]+),([\d.]+)$")
PASSED_RE = re.compile(r"^(racecheck|synccheck|Suffix rollback|Sampled token).*: passed")
ERROR_MARKER_RE = re.compile(r"\b(?:FATAL|FAIL|ERROR|Traceback)\b")
PTXAS_REG_RE = re.compile(r"Used (\d+) registers")
GATE_BLOCK = re.compile(r"(?m)^(?:(dflash2|hybrid) )?(eager|graphed): \d+ greedy (?:token )?mismatches[^\n]*\n")


def prompt(line):
    """Return (prompt_index, input_tokens) for an engine prompt marker."""
    m = PROMPT_RE.match(line)
    return (int(m[1]), int(m[2])) if m else None


def metric(line):
    """Parse a complete engine metric row; return None for anything else."""
    m = METRIC_RE.match(line)
    if not m:
        return None
    return dict(
        mode=m[1].lower(),
        out_tok=int(m[2]),
        decode_tps=float(m[3]),
        accept=float(m[4]) if m[4] else None,
        prefill_tps=float(m[5]),
        ttft_s=float(m[6]) if m[6] else None,
    )


def token_line(line):
    """Return (UPPER mode, out_tokens) for a metric header row."""
    m = TOKEN_RE.match(line)
    return (m[1], int(m[2])) if m else None


def ready(line):
    """Return (max_seq, KV label) from an engine Ready! banner."""
    m = READY_RE.search(line)
    return (m[1], m[2]) if m else None


def checkpoint_message(msg):
    """Parse a checkpoints.log message, keeping the variant token if present."""
    m = CHECKPOINT_RE.match(msg)
    if not m:
        return None
    variant = VARIANT_RE.search(msg[m.end() :])
    return m[1].lower(), m[3], variant[1] if variant else None


def matrix_checkpoint(msg):
    """Return ('start', name), ('result', state, name) or ('cached', name)."""
    if m := MATRIX_START_RE.fullmatch(msg):
        return "start", m[1]
    if m := MATRIX_RESULT_RE.fullmatch(msg):
        name = m[2]
        if m[1] == "ok:" and MATRIX_CACHED_RE.fullmatch(msg):
            return "cached", name
        state = "skip" if m[1] == "skip:" else "ok" if m[1] == "ok:" else "fail"
        return "result", state, name
    return None
