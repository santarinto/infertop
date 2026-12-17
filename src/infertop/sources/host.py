"""Read-only process and device probes. Process argv is path-sanitized."""

import json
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
MODEL_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.(?:q4iq|gguf|gguf_file|safetensors)")
CPU_WORKERS = {"nvcc", "ptxas", "g++", "cc1plus", "sha256sum", "ple_gguf_test"}
CMD_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.~-])/(?:[A-Za-z0-9_.~+-]+/)*([A-Za-z0-9_.~+-]+)")
OUT_TEXT = {".jsonl", ".json", ".log", ".txt", ".tsv", ".csv"}
JSON_STEP_KEYS = ("step", "round", "iteration", "prompt_idx", "prompt_index", "index")
JSON_TOTAL_KEYS = ("total_steps", "steps_total", "total_rounds", "rounds_total", "n_prompts", "total_prompts", "total")
JSON_TOKEN_KEYS = ("tokens", "out_tok", "output_tokens", "completion_tokens", "generated_tokens")
JSON_DONE_KEYS = ("done", "completed", "progress_done")
STEP_LINE_RE = re.compile(r"\b(step|round)\s*[=:]?\s*(\d+)(?:\s*/\s*(\d+))?", re.I)
TOKEN_LINE_RE = re.compile(r"\btokens?\s*[=:]\s*(\d+)", re.I)


def raw_args(pid):
    try:
        raw = (PROC / str(pid) / "cmdline").read_bytes()[:8192]
    except OSError:
        return []
    args = []
    for part in raw.split(b"\0"):
        if not part:
            continue
        text = "".join(ch if ch.isprintable() else " " for ch in part.decode(errors="replace")).strip()
        if text:
            args.append(text)
    return args


def sanitized_cmdline(args):
    return " ".join(CMD_PATH_RE.sub(r"\1", text) for text in args)[:2000]


def cmdline(pid):
    return sanitized_cmdline(raw_args(pid))


def _basename(value):
    if not value:
        return None
    text = str(value).rstrip("/")
    name = Path(text).name
    return (name or text)[:80] if name or text else None


def process_name(comm, args):
    base = _basename(args[0]) if args else None
    name = base if base and not base.startswith("-") else (comm or "process")
    name = "".join(ch if ch.isprintable() else " " for ch in name).strip()
    return (name or "process")[:32]


def arg_value(args, *names):
    for index, arg in enumerate(args):
        for name in names:
            if arg == name and index + 1 < len(args):
                return args[index + 1]
            if arg.startswith(name + "="):
                return arg.partition("=")[2]
    return None


def _resolve_path(value, cwd):
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute() and cwd:
        path = Path(cwd) / path
    return path


def _file_size(path):
    if path is None:
        return 0
    try:
        info = path.stat()
    except OSError:
        return 0
    return info.st_size if stat.S_ISREG(info.st_mode) else 0


def _rss_kib(pid):
    raw, _ = read(PROC / str(pid) / "statm", 4096)
    parts = raw.split()
    if len(parts) >= 2 and parts[1].isdecimal():
        return int(parts[1]) * os.sysconf("SC_PAGE_SIZE") // 1024
    return None


def _out_files(root):
    files: list[tuple[float, str, Path, int]] = []
    stack = [(root, 0)]
    while stack and len(files) < 80:
        folder, depth = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if depth < 2:
                        stack.append((Path(entry.path), depth + 1))
                elif entry.is_file(follow_symlinks=False):
                    info = entry.stat(follow_symlinks=False)
                    files.append((info.st_mtime, entry.name, Path(entry.path), info.st_size))
            except OSError:
                continue
    files.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return files


def _as_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def _update_max(obj, keys, stats, target, label=None):
    values = [(value, key) for key in keys if (value := _as_int(obj.get(key))) is not None]
    if values:
        value, key = max(values)
        stats[target] = max(stats.get(target, 0), max(item for item, _key in values))
        if label:
            stats["label"] = "round" if key.startswith("round") else label


def _object_stats(obj, stats, sum_tokens, depth=0):
    if not isinstance(obj, dict):
        return
    _update_max(obj, JSON_STEP_KEYS, stats, "step", "step")
    _update_max(obj, JSON_TOTAL_KEYS, stats, "step_total")
    _update_max(obj, JSON_DONE_KEYS, stats, "done")
    token_total = sum(_as_int(obj.get(key)) or 0 for key in (*JSON_TOKEN_KEYS, "total_tokens"))
    if token_total:
        old = stats.get("tokens", 0)
        stats["tokens"] = old + token_total if sum_tokens else max(old, token_total)
    if depth < 1:
        for key in ("progress", "metrics", "stats", "result"):
            _object_stats(obj.get(key), stats, False, depth + 1)


def _scan_jsonl(path, stats):
    raw, _ = read(path, 524288, tail=True)
    for line in raw.splitlines():
        if not line.strip():
            continue
        stats["records"] = stats.get("records", 0) + 1
        try:
            value = json.loads(line)
        except ValueError:
            continue
        _object_stats(value, stats, True)


def _scan_json(path, stats):
    raw, _ = read(path, 2 * 1024 * 1024)
    if not raw:
        return
    try:
        value = json.loads(raw)
    except ValueError:
        return
    _object_stats(value, stats, False)


def _scan_text(path, stats):
    raw, _ = read(path, 524288, tail=True)
    for line in raw.splitlines():
        metric = runparse.metric(line)
        if metric:
            stats["records"] = stats.get("records", 0) + 1
            stats["tokens"] = stats.get("tokens", 0) + metric["out_tok"]
        if match := STEP_LINE_RE.search(line):
            stats["step"] = max(stats.get("step", 0), int(match[2]))
            stats["label"] = match[1].lower()
            if match[3]:
                stats["step_total"] = max(stats.get("step_total", 0), int(match[3]))
        elif match := TOKEN_LINE_RE.search(line):
            stats["tokens"] = max(stats.get("tokens", 0), int(match[1]))


def out_dir_progress(root):
    files = _out_files(root)
    if not files:
        return None
    stats: dict[str, Any] = {"files": len(files)}
    for _mtime, _name, path, size in files[:4]:
        if size <= 0:
            continue
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            _scan_jsonl(path, stats)
        elif suffix == ".json":
            _scan_json(path, stats)
        elif suffix in OUT_TEXT:
            _scan_text(path, stats)
    stats["latest"] = files[0][1]
    stats["mtime"] = files[0][0]
    return stats


def _process_out_dir(out_dir, cwd):
    resolved = _resolve_path(out_dir, cwd)
    if resolved is not None and resolved.is_dir() and (progress := out_dir_progress(resolved)):
        return progress
    return None


def _load_total_bytes(model, ple, cwd):
    total = 0
    seen = set()
    for value in (model, ple):
        path = _resolve_path(value, cwd)
        if path is not None and str(path) not in seen:
            seen.add(str(path))
            total += _file_size(path)
    return total


def process_args(pid, args):
    info: dict[str, Any] = {}
    try:
        cwd = os.readlink(PROC / str(pid) / "cwd")
    except OSError:
        cwd = None
    model = arg_value(args, "--model")
    ple = arg_value(args, "--ple-gguf")
    mode = arg_value(args, "--mode")
    out_dir = arg_value(args, "--out-dir", "--outdir", "--output-dir")
    if model:
        info["model_name"] = _basename(model)
    if ple:
        info["ple_name"] = _basename(ple)
    if mode:
        info["mode"] = mode[:40]
    if any(arg in ("--pp2", "--pp2-overlap") or arg.startswith("--pp2-") for arg in args):
        info["layout"] = "pp2"
    if out_dir:
        info["out_dir"] = _basename(out_dir)
        if artifacts := _process_out_dir(out_dir, cwd):
            info["artifacts"] = artifacts
    if total := _load_total_bytes(model, ple, cwd):
        info["load_total_bytes"] = total
    return info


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


def _process_io(process, entry):
    io = counters(entry / "io")
    if "read_bytes" in io and "write_bytes" in io:
        process.update(read_bytes=io["read_bytes"], write_bytes=io["write_bytes"])
    if "rchar" in io:
        process["rchar"] = io["rchar"]
    reads = [io[key] for key in ("read_bytes", "rchar") if key in io]
    if reads:
        process["io_read_bytes"] = max(reads)


def _process_output(entry, comm):
    if not comm.startswith("qwen4_fast_iq"):
        return "", None
    try:
        path = (entry / "fd/1").resolve(strict=True)
        if re.fullmatch(r"/tmp/tmp\.[\w-]+/[\w.-]+", str(path)) and path.stat().st_uid == os.getuid():
            return read(path, limit=None)
    except (OSError, RuntimeError):
        pass
    return "", None


def _group_member(entry, pgid, hz, uptime):
    try:
        if os.getpgid(int(entry.name)) != pgid:
            return None
    except OSError:
        return None
    comm, f = fields(entry.name)
    if len(f) < 20 or f[2] != str(pgid) or f[0] in ("Z", "X"):
        return None
    args = raw_args(entry.name)
    process = dict(
        pid=int(entry.name),
        name=process_name(comm, args),
        state=f[0],
        elapsed_s=max(0, int(uptime - int(f[19]) / hz)),
        start_ticks=int(f[19]),
        cpu_ticks=int(f[11]) + int(f[12]),
    )
    if command := sanitized_cmdline(args):
        process["cmdline"] = command
    process.update(process_args(entry.name, args))
    if comm == "sha256sum" and (target := hash_target(entry)):
        process["target"] = target
    if (rss := _rss_kib(entry.name)) is not None:
        process["rss_kib"] = rss
    _process_io(process, entry)
    output, modified = _process_output(entry, comm)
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
