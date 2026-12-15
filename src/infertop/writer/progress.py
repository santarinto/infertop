"""Opt-in writer for NEW jobs. The observer never imports this module."""

import fcntl
import json
import os
import select
import sys
import tempfile
import time
from pathlib import Path

from infertop import runtime
from infertop.render.display import summary
from infertop.services.monitor import Monitor
from infertop.sources.timeline import ID, metadata, timeline, validate


def event(kind, *args):
    e = dict(v=1, ts=int(time.time()), event=kind)
    if kind == "plan":
        stages = {}
        for arg in args:
            stage, _, steps = arg.partition("=")
            stages[stage] = steps.split(",") if steps else []
        if len(stages) != len(args):
            raise ValueError
        e.update(stages=stages)
    elif kind in ("stage", "substep") and len(args) in (1, 2):
        e.update(name=args[0])
        if len(args) == 2 and kind == "stage":
            e.update(log=args[1])
        elif len(args) > 1:
            raise ValueError
    elif kind == "end" and len(args) == 1:
        e.update(result=args[0])
    elif kind == "counter":
        e.update(values={k: int(v) for k, v in (a.split("=", 1) for a in args)})
    if not validate(e):
        raise ValueError
    return e


def refresh(folder, final=None):
    session = Monitor(folder.parent, folder.name, gpu=False)
    snap = session.snapshot()
    if final is not None:
        # The launcher, outside this group, owns the authoritative meta.json.
        snap["state"] = final
    line = summary(snap) + "  basis=" + (snap["stage"]["basis"] or "-")
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
        tmp.write(line + "\n")
    os.replace(tmp.name, folder / "progress.txt")


def update(folder, e=None, final=None):
    # Serialize only these writers, never the observing infertop process.
    with (folder / ".progress.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if e:
            tl = timeline(metadata(folder))
            kind, active = e["event"], tl["active"]
            if kind == "plan":
                if tl["source"] == "progress":
                    raise ValueError
            elif tl["source"] != "progress":
                raise ValueError
            elif kind == "stage":
                pending = [k for k in tl["plan"] if k not in tl["rows"]]
                if active or not pending or pending[0] != e["name"]:
                    raise ValueError
            elif not active:
                raise ValueError
            elif kind == "substep":
                steps = tl["plan"][active]
                index = steps.index(tl["sub"]) + 1 if tl["sub"] else 0
                if index >= len(steps) or steps[index] != e["name"]:
                    raise ValueError
            with (folder / "progress.jsonl").open("a") as output:
                output.write(json.dumps(e, separators=(",", ":")) + "\n")
        else:
            (folder / "heartbeat").touch()
        refresh(folder, final)


def run_folder(settings=None):
    settings = settings or runtime.settings()
    value = os.getenv("INFERTOP_RUN_DIR")
    if not value:
        legacy = getattr(runtime.profile(), "LEGACY_RUN_DIR_ENV", None)
        if legacy:
            value = os.getenv(legacy)
    if not value or settings.root is None:
        raise ValueError
    folder = Path(value)
    if folder.parent != settings.root or folder.is_symlink() or not ID.fullmatch(folder.name):
        raise ValueError
    return folder


def main():
    os.umask(0o077)
    folder = run_folder()
    if sys.argv[1:] == ["--watch"]:
        update(folder)
        while not select.select([0], [], [], 15)[0]:
            update(folder)
        result = sys.stdin.readline(8).strip()
        final = f"command-exit={int(result)}" if result.isdecimal() else "command-disconnected"
        update(folder, final=final)
    else:
        update(folder, event(*sys.argv[1:]))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError):
        sys.exit("infertop progress: invalid event, sequence or run directory")
