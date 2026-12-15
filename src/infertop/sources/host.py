"""Read-only process and device probes. Process argv is path-sanitized."""

import os
import re
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

from infertop.parsers import runparse as runparse
from infertop.parsers.logs import IncrementalTail as IncrementalTail
from infertop.parsers.logs import Projector as Projector
from infertop.parsers.logs import parsed as parsed
from infertop.parsers.logs import project_line as project_line
from infertop.sources.timeline import LABEL, read, valid_log

PROC = Path("/proc")
KNOWN = {
    "python3",
    "python",
    "bash",
    "sh",
    "nvcc",
    "ptxas",
    "cuobjdump",
    "sha256sum",
    "compute-sanitiz",
    "TreeLauncherSub",
    "qwen4_fast_iq_s",
    "qwen4_fast_iq",
    "ple_lookup_test",
    "ple_bench",
    "g++",
    "cc1plus",
}
MODEL_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.(?:q4iq|gguf|gguf_file|safetensors)")
CPU_WORKERS = {"nvcc", "ptxas", "g++", "cc1plus", "sha256sum", "ple_gguf_test"}
CMD_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.~-])/(?:[A-Za-z0-9_.~+-]+/)*([A-Za-z0-9_.~+-]+)")


def cmdline(pid):
    try:
        raw = (PROC / str(pid) / "cmdline").read_bytes()[:8192]
    except OSError:
        return ""
    args = []
    for part in raw.split(b"\0"):
        if not part:
            continue
        text = "".join(ch if ch.isprintable() else " " for ch in part.decode(errors="replace")).strip()
        if text:
            args.append(CMD_PATH_RE.sub(r"\1", text))
    return " ".join(args)[:2000]


def fields(pid):
    try:
        data = (PROC / str(pid) / "stat").read_text(errors="replace")
        cmd, rest = data.rsplit(")", 1)
        return cmd.partition("(")[2], rest.split()
    except (OSError, ValueError):
        return "", []


_BOOT_ID = None


def boot_id():
    global _BOOT_ID
    if not _BOOT_ID:
        _BOOT_ID = read(PROC / "sys/kernel/random/boot_id")[0].strip()
    return _BOOT_ID


def leader(meta):
    pid = meta.get("pgid")
    if type(pid) is not int or pid < 1:
        return None
    _, f = fields(pid)
    boot = boot_id()
    return bool(
        len(f) >= 20
        and f[0] not in ("Z", "X")
        and f[2] == f[3] == str(pid)
        and f[19] == str(meta.get("start_ticks"))
        and boot
        and boot == meta.get("boot_id")
    )


def hash_target(entry):
    """Report only the basename of a model file currently open by sha256sum."""
    try:
        for fd in (entry / "fd").iterdir():
            if fd.name in ("1", "2"):
                continue
            try:
                name = Path(os.readlink(fd)).name
            except OSError:
                continue
            if MODEL_FILE.fullmatch(name):
                return name
    except OSError:
        pass
    return None


def counters(path):
    raw, _ = read(path, 16384)
    return {name: int(number) for name, number in re.findall(r"^(\w+):\s+([0-9]+)(?: kB)?$", raw, re.M)}


def host_resources():
    raw, _ = read(PROC / "stat", 16384)
    cpu = next(iter(raw.splitlines()), "").split()
    ticks = [int(n) for n in cpu[1:9]] if cpu[:1] == ["cpu"] and all(n.isdecimal() for n in cpu[1:9]) else []
    memory = counters(PROC / "meminfo")
    return dict(
        cpu_ticks=(sum(ticks), sum(ticks[3:5])) if len(ticks) == 8 else None,
        ram_total_kib=memory.get("MemTotal"),
        ram_avail_kib=memory.get("MemAvailable"),
        swap_total_kib=memory.get("SwapTotal"),
        swap_free_kib=memory.get("SwapFree"),
    )


GROUP_POLL_SECONDS = 2.5
_GROUP_CACHE: dict[Any, Any] = {}


def _group_member(entry, pgid, hz, uptime):
    try:
        if os.getpgid(int(entry.name)) != pgid:
            return None
    except OSError:
        return None
    name, f = fields(entry.name)
    if len(f) < 20 or f[2] != str(pgid) or f[0] in ("Z", "X"):
        return None
    process = dict(
        pid=int(entry.name),
        name=name if name in KNOWN else "other",
        state=f[0],
        elapsed_s=max(0, int(uptime - int(f[19]) / hz)),
        start_ticks=int(f[19]),
        cpu_ticks=int(f[11]) + int(f[12]),
    )
    if command := cmdline(entry.name):
        process["cmdline"] = command
    if name == "sha256sum" and (target := hash_target(entry)):
        process["target"] = target
    io = counters(entry / "io")
    if "read_bytes" in io and "write_bytes" in io:
        process.update(read_bytes=io["read_bytes"], write_bytes=io["write_bytes"])
    output, modified = "", None
    if name.startswith("qwen4_fast_iq"):
        try:
            path = (entry / "fd/1").resolve(strict=True)
            if re.fullmatch(r"/tmp/tmp\.[\w-]+/[\w.-]+", str(path)) and path.stat().st_uid == os.getuid():
                output, modified = read(path, limit=None)
        except (OSError, RuntimeError):
            pass
    return process, output, modified


def group(meta):
    key = (meta.get("pgid"), meta.get("start_ticks"), meta.get("boot_id"))
    now = time.monotonic()
    cached = _GROUP_CACHE.get(key)
    if cached and now - cached[0] < GROUP_POLL_SECONDS:
        return cached[1]
    procs, output, modified = [], "", None
    hz = os.sysconf("SC_CLK_TCK")
    uptime = time.clock_gettime(time.CLOCK_BOOTTIME)
    for entry in PROC.iterdir():
        if not entry.name.isdecimal():
            continue
        member = _group_member(entry, meta["pgid"], hz, uptime)
        if member is None:
            continue
        process, member_output, member_modified = member
        procs.append(process)
        if member_output or member_modified is not None:
            output, modified = member_output, member_modified
    result = (sorted(procs, key=lambda p: p["pid"]), output, modified)
    _GROUP_CACHE[key] = (now, result)
    if len(_GROUP_CACHE) > 32:
        _GROUP_CACHE.pop(next(iter(_GROUP_CACHE)))
    return result


class Devices:
    def __init__(self, enabled=True):
        self.state = "unavailable" if enabled else "disabled"
        self.last = None
        self.cards = []

    def poll(self):
        if self.state == "disabled" or self.last is not None and time.monotonic() - self.last < 4:
            return self.cards
        self.last = time.monotonic()
        keys = ["index", "util_pct", "used_mib", "total_mib", "sm_mhz", "temp_c", "power_w"]
        try:
            raw = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total,"
                    "clocks.current.sm,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                timeout=1.8,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            cards = []
            for line in raw.splitlines():
                values = [float(x) if re.fullmatch(r"\d+(?:\.\d+)?", x.strip()) else None for x in line.split(",")]
                if len(values) == len(keys) and values[0] is not None:
                    cards.append(
                        dict(
                            zip(keys, [int(v) if v is not None and v.is_integer() else v for v in values], strict=False)
                        )
                    )
            self.cards = cards
        except (OSError, subprocess.SubprocessError, ValueError):
            self.cards = []
        self.state = "ok" if self.cards else "unavailable"
        return self.cards


def stage_log_candidates(folder, stage, explicit, engine_log=None):
    paths = [engine_log] if engine_log is not None and not engine_log.parent.parent.is_symlink() else []
    if explicit and valid_log(explicit):
        paths.append(folder / explicit)
    if stage and LABEL.fullmatch(stage):
        paths.extend([folder / (stage + ".log"), *folder.glob("*/" + stage + ".log")])
        if stage == "sass-resources":
            paths.append(next(folder.glob("*/sass-check.txt"), folder / "sass-check.txt"))
    paths.append(folder / "run.log")
    return paths


def stage_log_path(folder, stage, explicit, engine_log=None):
    for path in stage_log_candidates(folder, stage, explicit, engine_log):
        if path.parent.is_symlink():
            continue
        try:
            if stat.S_ISREG(path.lstat().st_mode):
                return path
        except OSError:
            continue
    return None
