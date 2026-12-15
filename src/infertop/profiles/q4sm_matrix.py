"""Read the q4sm65 matrix's declared packs and live cell artifacts."""

import json
import re

from infertop.i18n import tr
from infertop.sources.timeline import LABEL, read

FOLDER = "q4sm65-matrix"
SPEED = re.compile(r"speed-(control|panel)-([\w.-]+)-(bf16|f16|iq4_nl|q8_0)-(nospec|dflash2)")
QUALITY = re.compile(r"gateB-(gsm8k|humaneval)-([\w.-]+)-(bf16|f16|iq4_nl|q8_0)")
LIMITS = {"speed": 16, "quality": 8}


def pack_of(stage):
    if m := SPEED.fullmatch(stage or ""):
        return m[2]
    if m := QUALITY.fullmatch(stage or ""):
        return m[2]
    if stage and (stage.startswith("arc-") or stage.startswith("kld-dump-")):
        return stage.split("-", 2)[-1] if stage.startswith("arc-") else stage.removeprefix("kld-dump-")
    return None


def speed_dir(folder):
    return folder / FOLDER / "speed"


def engine_log(folder, stage):
    if m := SPEED.fullmatch(stage or ""):
        panel, pack, ple, mode = m.groups()
        return folder / FOLDER / "speed" / f"{panel}-{pack}__{ple}__{mode}.engine.log"
    return None


def declared_placements(folder):
    raw, _ = read(folder / FOLDER / "packs-declared.tsv", 65536)
    placements = {}
    for line in raw.splitlines():
        cells = line.split("\t")
        if len(cells) == 4 and LABEL.fullmatch(cells[0]) and cells[3] in ("1gpu", "1gpu+ram"):
            placements[cells[0]] = cells[3]
    return placements


def pack_placement(folder, pack):
    return declared_placements(folder).get(pack, "?")


def pack_progress(folder, rows, active):
    declared = declared_placements(folder)
    packs: dict[str, dict[str, object]] = {}

    def pack(name):
        return packs.setdefault(name, dict(name=name, active=False, failures=0, speed=0, quality=0))

    for name, placement in declared.items():
        pack(name)["placement"] = placement
    for stage, row in rows.items():
        speed = SPEED.fullmatch(stage)
        cell = speed or QUALITY.fullmatch(stage)
        if cell:
            item = pack(cell[2])
            if row["state"] != "running":
                item["speed" if speed else "quality"] += 1
                item["failures"] += row["state"] in ("fail", "stopped")
            item["active"] |= stage == active
    return list(packs.values())


def load_phase(raw):
    """Best-effort engine startup phase from the stage engine log."""
    if not raw:
        return None
    if "Ready!" in raw:
        return tr("engine ready, waiting for the first prompt")
    if "Experts resident" in raw:
        return tr("experts resident, preparing the first prompt")
    if "Loaded PLE" in raw:
        return tr("PLE loaded, laying out experts")
    if "Loaded dense weights" in raw:
        need = re.search(r"PLE table: need=([\d.]+) GiB", raw)
        size = f" ({need[1]} GiB)" if need else ""
        return tr("loading PLE table{size} into UVA RAM, this may take minutes", size=size)
    if "[memcheck] PLE table" in raw:
        return tr("checking and loading the PLE table")
    if "embed_tokens" in raw or "GPU:" in raw:
        return tr("loading dense weights")
    if "SPEED_ENV" in raw or "GPU_PRE" in raw:
        return tr("starting engine")
    return None


def cell_description(folder, stage, counts, raw=""):
    if m := SPEED.fullmatch(stage or ""):
        panel, pack, ple, mode = m.groups()
        mode = tr("no speculation") if mode == "nospec" else "DFlash2"
        title = tr("control") if panel == "control" else tr("panel")
        meta_raw, _ = read(folder / FOLDER / "speed" / f"{panel}-prompts.meta.json", 65536)
        try:
            meta = json.loads(meta_raw)
            n, warmup, reps, tokens = (meta[k] for k in ("n_prompts", "warmup", "reps", "max_new"))
            if not all(type(v) is int for v in (n, warmup, reps, tokens)) or min(n, reps, tokens) <= 0 or warmup < 0:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return tr(
                "Speed test · pack {pack} · PLE {ple} · {mode} · {title}",
                pack=pack,
                ple=ple,
                mode=mode,
                title=title,
            )
        prompt = counts.get("prompt")
        if prompt and prompt <= n * (warmup + reps):
            round_i, prompt_i = divmod(prompt - 1, n)
            label = (
                tr("warmup {index}/{warmup}", index=round_i + 1, warmup=warmup)
                if round_i < warmup
                else tr("repeat {index}/{reps}", index=round_i + 1 - warmup, reps=reps)
            )
            title = tr(
                "{title} {input_tokens}×{tokens} · prompt {prompt}/{n} · {label}",
                title=title,
                input_tokens=counts["prompt_tokens"],
                tokens=tokens,
                prompt=prompt_i + 1,
                n=n,
                label=label,
            )
        else:
            phase = load_phase(raw) or tr("waiting for engine output")
            title = tr(
                "{title} · {n} prompts × up to {tokens} new tokens · {phase}",
                title=title,
                n=n,
                tokens=tokens,
                phase=phase,
            )
        return tr(
            "Speed test · pack {pack} · PLE {ple} · {mode} · {title}",
            pack=pack,
            ple=ple,
            mode=mode,
            title=title,
        )
    if m := QUALITY.fullmatch(stage or ""):
        suite, pack, ple = m.groups()
        label, total = ("GSM8K", 200) if suite == "gsm8k" else ("HumanEval", 164)
        prompt = counts.get("prompt")
        progress = (
            tr("task {prompt}/{total}", prompt=prompt, total=total)
            if prompt and prompt <= total
            else tr("{total} tasks · batch progress is not logged", total=total)
        )
        return tr(
            "Quality check · {label} · pack {pack} · PLE {ple} · {progress}",
            label=label,
            pack=pack,
            ple=ple,
            progress=progress,
        )
    if stage and stage.startswith("arc-"):
        return tr(
            "ARC-Challenge check · pack {pack} · PLE IQ4_NL",
            pack=stage.removeprefix("arc-"),
        )
    if stage and stage.startswith("kld-dump-"):
        return tr(
            "Writing logits for KLD · pack {pack} · PLE IQ4_NL",
            pack=stage.removeprefix("kld-dump-"),
        )
    return {
        "build-engine": tr(
            "Building CUDA sm_75 engine · nvcc compiles, ptxas emits GPU code · measurements after build"
        ),
        "cpu-tests": tr("CPU tests for PLE GGUF loading and sm_75 validation · GPU waits for checks"),
        "gsm-convert": tr("Converting and validating 200 GSM8K tasks · GPU waits"),
        "freeze-datasets": tr("Freezing datasets and their checksums · GPU waits"),
        "speed-aggregate": tr("Aggregating speed medians from completed cells"),
        "kld-compare": tr("Comparing saved logits with the reference pack"),
        "summary-quality": tr("Checking completeness and building quality summary"),
        "summary-tsv": tr("Checking and saving the final table"),
    }.get(stage)
