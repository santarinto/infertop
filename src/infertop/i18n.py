"""Tiny string catalog for interface locales. English is the source language."""

from importlib import import_module

_LANG = "en"
_CATALOG: dict[str, str] = {}


def normalize_lang(lang):
    text = (lang or "en").strip().lower().replace("_", "-")
    return "ru" if text == "ru" or text.startswith("ru-") else "en"


def set_lang(lang):
    global _LANG, _CATALOG
    _LANG = normalize_lang(lang)
    if _LANG == "en":
        _CATALOG = {}
    else:
        module = import_module(f"infertop.locales.{_LANG}")
        catalog = getattr(module, "CATALOG", {})
        _CATALOG = catalog if isinstance(catalog, dict) else {}


def get_lang():
    return _LANG


def tr(text, **kwargs):
    translated = _CATALOG.get(text, text)
    return translated.format(**kwargs) if kwargs else translated
