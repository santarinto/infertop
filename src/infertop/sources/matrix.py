"""Profile-driven matrix artifact adapter.

The generic profile has no matrix format; the optional profile supplies a
matrix module with SPEED/QUALITY patterns, limits and cell helpers.
"""

import re

from infertop import runtime

_NEVER = re.compile(r"(?!)")


class _NoMatrix:
    FOLDER = None
    SPEED = _NEVER
    QUALITY = _NEVER
    LIMITS = {"speed": 0, "quality": 0}

    @staticmethod
    def pack_of(stage):
        return None

    @staticmethod
    def engine_log(folder, stage):
        return None

    @staticmethod
    def speed_dir(folder):
        return None

    @staticmethod
    def pack_placement(folder, pack):
        return "?"

    @staticmethod
    def pack_progress(folder, rows, active):
        return []

    @staticmethod
    def cell_description(folder, stage, counts, raw=""):
        return None

    @staticmethod
    def plan_summary(folder, rows, active=None, elapsed_s=None):
        return None

    @staticmethod
    def dynamics(folder, rows, active=None, elapsed_s=None, limit=4):
        return None

    @staticmethod
    def recent_speed_cells(folder, limit=6):
        return []

    @staticmethod
    def pack_speeds(folder):
        return {}

    @staticmethod
    def cell_progress(folder, stage, counts):
        return None

    @staticmethod
    def cell_label(stage):
        return stage or "-"


_NO_MATRIX = _NoMatrix()


def active():
    profile = runtime.profile()
    return getattr(profile, "MATRIX", None) or _NO_MATRIX


def __getattr__(name):
    return getattr(active(), name)


def speed_dir(folder):
    return active().speed_dir(folder)


def engine_log(folder, stage):
    return active().engine_log(folder, stage)


def pack_of(stage):
    return active().pack_of(stage)


def pack_placement(folder, pack):
    return active().pack_placement(folder, pack)


def pack_progress(folder, rows, active_stage):
    return active().pack_progress(folder, rows, active_stage)


def cell_description(folder, stage, counts, raw=""):
    return active().cell_description(folder, stage, counts, raw=raw)


def plan_summary(folder, rows, active_stage=None, elapsed_s=None):
    return active().plan_summary(folder, rows, active_stage, elapsed_s)


def dynamics(folder, rows, active_stage=None, elapsed_s=None, limit=4):
    return active().dynamics(folder, rows, active_stage, elapsed_s, limit)


def recent_speed_cells(folder, limit=6):
    return active().recent_speed_cells(folder, limit)


def pack_speeds(folder):
    return active().pack_speeds(folder)


def cell_progress(folder, stage, counts):
    return active().cell_progress(folder, stage, counts)


def cell_label(stage):
    return active().cell_label(stage)
