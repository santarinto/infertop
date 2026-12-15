"""Generic profile: no host paths and no project-specific artifact formats."""

NAME = "generic"
MANIFESTS = ("infertop-protocol.json",)
LEGACY_RUN_DIR_ENV = None
MATRIX = None
GATE_B = ()
GATE_B_VARIANTS = ()
STEPS: dict[str, list[str]] = {}
AB: dict[str, str] = {}
REFERENCE_MODEL = None
REFERENCE_QUANT = None
REFERENCE_README: dict[str, dict[str, float]] = {}
MODEL_NAMES: dict[str, str] = {}


def default_root():
    return None


def default_db(root):
    return None


def default_work_dir(root):
    return None


def legacy_plan(text):
    return {}


def legacy_records(root):
    return iter(())
