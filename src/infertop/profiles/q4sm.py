"""q4sm profile: paths and artifact formats for qwen4-fast-sm75 benchmark runs."""

import re
from pathlib import Path
from typing import Any

from infertop.profiles import q4sm_matrix as matrix

NAME = "q4sm"
MANIFESTS = ("runmon-protocol.json", "infertop-protocol.json")
LEGACY_RUN_DIR_ENV = "Q4SM_RUN_DIR"
MATRIX = matrix
MATRIX_FOLDER = matrix.FOLDER
MATRIX_BEGIN = "q4sm65-matrix begin "
MAIN_MODEL = "Qwen4-35B-A3B"
IQ3_PACK = "gsq-rco-iq3_xxs"
BOARD_LENGTHS = (10, 17, 16)
PLE_AB = "q4sm41-ab-ple"
CARVEOUT_AB = "q4sm47-ab"
STEP_FOLDER = re.compile(r"q4sm41-step1(?:-.*)?")
GATE_STEP = re.compile(r"gateA-(s3|s4linear|s4tree)-(iq4|q8)\.log$")
MODEL_FILES = {"qwen4_iq.q4iq": IQ3_PACK, "qwen4_ud_iq4xs.q4iq": "ud-iq4_xs"}
STEPS = {
    "s3": ["serial", "serial-logits", "batched", "batched-logits", "memcheck"],
    "s4linear": ["nospec", "eager", "graphed", "stop", "sample-ref", "sample", "memcheck"],
    "s4tree": [
        "nospec",
        "dflash2-graphed",
        "dflash2-graphed-memcheck",
        "hybrid-graphed",
        "hybrid-graphed-memcheck",
        "dflash2-eager",
        "dflash2-eager-memcheck",
        "hybrid-eager",
        "hybrid-eager-memcheck",
        "rollback",
        "stop-graphed",
        "stop-eager",
        "sample-graphed",
        "sample-eager",
        "racecheck",
        "synccheck",
    ],
}
AB = {
    "build sm_75 engine": "build",
    "gate-a full verify": "gate-a-full",
    "gate-a int8 cross-check": "gate-a-int8",
    "paired ab bench": "paired-ab",
}
GATE_B = ("gateB-gsm8k", "gateB-humaneval")
GATE_B_VARIANTS = ("bf16", "iq4_nl", "q8_0", "f16")
REFERENCE_MODEL = "Qwen4-35B-A3B"
REFERENCE_QUANT = "UD-IQ4_XS"
REFERENCE_README = {
    "llama.cpp": {"prefill": 2211.2, "decode": 72.1},
    "nospec": {"prefill": 1802.7, "decode": 105.6},
    "dflash2": {"prefill": 1793.4, "decode": 138.4},
}
MODEL_NAMES = {
    "qwen4-35b-a3b": "Qwen4-35B-A3B",
    "qwen4-35b-a3b-cyber": "Qwen4-35B-A3B-Cyber",
}


def default_root():
    return Path.home() / "work" / "q4sm" / "bg"


def default_db(root):
    return root.parent / "runmon.db"


def default_work_dir(root):
    return Path.home() / "work"


def quant_from_model_file(name):
    return MODEL_FILES.get(name)


def ple_archive(folder):
    return folder.parent / "q4sm41-step1-r2" / "q4sm41-step1"


def legacy_plan(text):
    plan: dict[str, list[Any]] = {}
    variants = GATE_B_VARIANTS
    gate_b_added = False
    for line in text.splitlines():
        if m := re.fullmatch(r"\s*variants=\(([\w ]+)\)", line):
            variants = tuple(dict.fromkeys(m[1].split()))
        if 'stage "start: gateB-${suite}"' in line and not gate_b_added:
            plan.update((suite, list(variants)) for suite in GATE_B)
            gate_b_added = True
        if 'stage "ok: gateB-verdict"' in line:
            plan.setdefault("gateB-verdict", [])
        m = re.match(r'\s*(?:run_stage\s+|stage "start: )([\w.-]+)(?=\s|")', line)
        if m and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}", m[1]):
            name = m[1]
            if name == "gateB-":
                continue
            kind = name.split("-")[1] if name.startswith("gateA-") else ""
            plan[name] = list(variants) if name in GATE_B else STEPS.get(kind, [])
        elif 'stage "ok: ple-q8 sha256' in line:
            plan["ple-q8"] = ["sha256"]
        for marker, name in AB.items():
            if 'q4sm_checkpoint "' + marker in line:
                plan[name] = []
    return plan


def legacy_records(root):
    from infertop.profiles import q4sm_legacy

    return q4sm_legacy.records(root)
