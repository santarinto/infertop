"""Built-in profiles. The core works with explicit paths; profiles add format adapters."""

from importlib import import_module

_PROFILES = {
    "generic": "infertop.profiles.generic",
    "q4sm": "infertop.profiles.q4sm",
}


def profile_names():
    return tuple(sorted(_PROFILES))


def get_profile(name=None):
    key = (name or "generic").strip().lower()
    if key in ("", "none"):
        key = "generic"
    if key not in _PROFILES:
        raise ValueError(f"unknown profile: {name}")
    return import_module(_PROFILES[key])
