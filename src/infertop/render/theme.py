"""Semantic color roles and named palettes for all TUI renderers.

Every style index used by the renderers maps to one semantic role here.
Palettes are adapted from popular terminal themes: Catppuccin Mocha (default)
and Tokyo Night. Each theme has a 256-color map plus 16- and 8-color fallbacks.
Renderers must never hardcode terminal color numbers outside this module.
"""

from __future__ import annotations

import curses
from typing import Any

NORMAL, TITLE, GOOD, BAD, ACCENT, DIM, BAND, WHITE, BLUE, MODIFIER, DOWN = range(11)
(
    QUANT_FAMILY_Q,
    QUANT_FAMILY_IQ,
    QUANT_BIT_1,
    QUANT_BIT_2,
    QUANT_BIT_3,
    QUANT_BIT_4,
    QUANT_BIT_5,
    QUANT_BIT_6,
    QUANT_BIT_8,
    QUANT_BIT_16,
    QUANT_MOD1,
    QUANT_MOD2,
    QUANT_UNDERSCORE,
    QUANT_NEUTRAL,
) = range(11, 25)
(
    HEADER,
    WARN,
    MODEL,
    BRANCH,
    BUCKET_DIGIT,
    BUCKET_K,
    STATUS_BAR,
    KEY,
    REFERENCE,
) = range(25, 34)
STYLE_COUNT = 34
REFERENCE_BG = STYLE_COUNT
STYLE_TOTAL = STYLE_COUNT * 2
NO_ESTIMATE = "no estimate"

# Human-readable semantic roles. The legacy style names above remain exported
# for compatibility, but each maps to one of these roles.
ROLE_STYLES = {
    "title": TITLE,
    "status_bar": STATUS_BAR,
    "header": HEADER,
    "dim": DIM,
    "accent": ACCENT,
    "good": GOOD,
    "bad": BAD,
    "warn": WARN,
    "model": MODEL,
    "quant_family_q": QUANT_FAMILY_Q,
    "quant_family_iq": QUANT_FAMILY_IQ,
    "bits_1": QUANT_BIT_1,
    "bits_2": QUANT_BIT_2,
    "bits_3": QUANT_BIT_3,
    "bits_4": QUANT_BIT_4,
    "bits_5": QUANT_BIT_5,
    "bits_6": QUANT_BIT_6,
    "bits_8": QUANT_BIT_8,
    "bits_16": QUANT_BIT_16,
    "modifier_1": QUANT_MOD1,
    "modifier_2": QUANT_MOD2,
    "under_score": QUANT_UNDERSCORE,
    "neutral": QUANT_NEUTRAL,
    "bucket_digits": BUCKET_DIGIT,
    "bucket_k": BUCKET_K,
    "branch": BRANCH,
    "key": KEY,
    "reference": REFERENCE,
    "reference_bg": REFERENCE_BG,
}

# Catppuccin Mocha, mapped to the closest xterm-256 indices.
_CATPPUCCIN_MOCHA_256 = {
    TITLE: 147,  # lavender
    HEADER: 111,  # blue
    GOOD: 114,  # green
    BAD: 210,  # red
    WARN: 223,  # yellow
    ACCENT: 183,  # mauve
    DIM: 242,  # overlay0
    BAND: 147,
    WHITE: 189,  # text
    BLUE: 111,
    MODIFIER: 216,  # peach
    DOWN: 211,  # maroon
    MODEL: 189,  # text
    BRANCH: 242,  # overlay0
    BUCKET_DIGIT: 223,  # yellow
    BUCKET_K: 242,  # overlay0
    STATUS_BAR: 111,  # blue
    KEY: 223,  # yellow
    REFERENCE: 224,  # rosewater
    QUANT_FAMILY_Q: 218,  # pink
    QUANT_FAMILY_IQ: 141,  # purple
    QUANT_BIT_1: 117,  # sky
    QUANT_BIT_2: 111,  # blue (cool)
    QUANT_BIT_3: 75,  # sapphire
    QUANT_BIT_4: 116,  # teal
    QUANT_BIT_5: 114,  # green
    QUANT_BIT_6: 223,  # yellow
    QUANT_BIT_8: 216,  # peach
    QUANT_BIT_16: 210,  # red (warm)
    QUANT_MOD1: 147,  # lavender
    QUANT_MOD2: 244,  # overlay1
    QUANT_UNDERSCORE: 240,  # surface2
    QUANT_NEUTRAL: 189,  # text
}

# Tokyo Night, mapped to xterm-256 indices.
_TOKYO_NIGHT_256 = {
    TITLE: 147,  # purple
    HEADER: 111,  # blue
    GOOD: 113,  # green
    BAD: 204,  # red
    WARN: 179,  # yellow
    ACCENT: 141,  # magenta
    DIM: 241,  # dark3
    BAND: 147,
    WHITE: 189,  # fg
    BLUE: 111,
    MODIFIER: 208,  # orange
    DOWN: 204,
    MODEL: 189,
    BRANCH: 241,
    BUCKET_DIGIT: 179,
    BUCKET_K: 241,
    STATUS_BAR: 111,
    KEY: 179,
    REFERENCE: 212,  # pink
    QUANT_FAMILY_Q: 204,  # pink/red
    QUANT_FAMILY_IQ: 141,  # purple
    QUANT_BIT_1: 117,  # cyan (cool)
    QUANT_BIT_2: 111,  # blue
    QUANT_BIT_3: 75,
    QUANT_BIT_4: 79,  # teal
    QUANT_BIT_5: 113,  # green
    QUANT_BIT_6: 179,  # yellow
    QUANT_BIT_8: 208,  # orange
    QUANT_BIT_16: 204,  # red (warm)
    QUANT_MOD1: 117,
    QUANT_MOD2: 245,
    QUANT_UNDERSCORE: 240,
    QUANT_NEUTRAL: 189,
}

_SIXTEEN = {
    TITLE: 13,
    HEADER: 4,
    GOOD: 2,
    BAD: 1,
    WARN: 3,
    ACCENT: 5,
    DIM: 8,
    BAND: 7,
    WHITE: 7,
    BLUE: 4,
    MODIFIER: 6,
    DOWN: 1,
    MODEL: 7,
    BRANCH: 8,
    BUCKET_DIGIT: 3,
    BUCKET_K: 8,
    STATUS_BAR: 4,
    KEY: 3,
    REFERENCE: 13,
    QUANT_FAMILY_Q: 13,
    QUANT_FAMILY_IQ: 5,
    QUANT_BIT_1: 6,
    QUANT_BIT_2: 4,
    QUANT_BIT_3: 12,
    QUANT_BIT_4: 6,
    QUANT_BIT_5: 2,
    QUANT_BIT_6: 3,
    QUANT_BIT_8: 11,
    QUANT_BIT_16: 1,
    QUANT_MOD1: 6,
    QUANT_MOD2: 14,
    QUANT_UNDERSCORE: 8,
    QUANT_NEUTRAL: 7,
}

_EIGHT = {
    TITLE: 5,
    HEADER: 4,
    GOOD: 2,
    BAD: 1,
    WARN: 3,
    ACCENT: 5,
    DIM: 7,
    BAND: 7,
    WHITE: 7,
    BLUE: 4,
    MODIFIER: 6,
    DOWN: 1,
    MODEL: 7,
    BRANCH: 7,
    BUCKET_DIGIT: 3,
    BUCKET_K: 7,
    STATUS_BAR: 4,
    KEY: 3,
    REFERENCE: 5,
    QUANT_FAMILY_Q: 5,
    QUANT_FAMILY_IQ: 4,
    QUANT_BIT_1: 6,
    QUANT_BIT_2: 4,
    QUANT_BIT_3: 4,
    QUANT_BIT_4: 6,
    QUANT_BIT_5: 2,
    QUANT_BIT_6: 3,
    QUANT_BIT_8: 1,
    QUANT_BIT_16: 5,
    QUANT_MOD1: 6,
    QUANT_MOD2: 7,
    QUANT_UNDERSCORE: 7,
    QUANT_NEUTRAL: 7,
}

PALETTES = {
    "catppuccin-mocha": {256: _CATPPUCCIN_MOCHA_256, 16: _SIXTEEN, 8: _EIGHT},
    "tokyo-night": {256: _TOKYO_NIGHT_256, 16: _SIXTEEN, 8: _EIGHT},
}
# Soft row background for the reference row: surface0 in 256-color themes;
# 16/8-color terminals fall back to bold instead of a background color.
REFERENCE_BG_COLORS = {
    "catppuccin-mocha": {256: 236, 16: None, 8: None},
    "tokyo-night": {256: 235, 16: None, 8: None},
}
THEME_NAMES = tuple(PALETTES)
DEFAULT_THEME = "catppuccin-mocha"
_active_theme = DEFAULT_THEME


def normalize_theme(name: str | None) -> str:
    text = (name or DEFAULT_THEME).strip().lower().replace("_", "-")
    return text if text in PALETTES else DEFAULT_THEME


def configure_theme(name: str | None) -> str:
    global _active_theme
    _active_theme = normalize_theme(name)
    return _active_theme


def current_theme() -> str:
    return _active_theme


def reference_bg_style(style: int) -> int:
    """Foreground role index combined with the soft reference-row background."""
    return style if style >= STYLE_COUNT else STYLE_COUNT + style


def reference_bg_color(colors_available: int, theme_name: str | None = None) -> int | None:
    palette = REFERENCE_BG_COLORS[normalize_theme(theme_name or _active_theme)]
    if colors_available >= 256:
        return palette[256]
    if colors_available >= 16:
        return palette[16]
    return palette[8]


def style_fg_colors(colors_available: int, theme_name: str | None = None) -> dict[int, int]:
    """Map each style index to a foreground color for the terminal capability."""
    palette = PALETTES[normalize_theme(theme_name or _active_theme)]
    if colors_available >= 256:
        return dict(palette[256])
    if colors_available >= 16:
        return dict(palette[16])
    return dict(palette[8])


def style_attrs() -> dict[int, Any]:
    """Non-color curses attributes per role (used for NO_COLOR and fallbacks)."""
    attributes = dict.fromkeys(range(STYLE_COUNT), curses.A_NORMAL)
    attributes.update(
        {
            TITLE: curses.A_BOLD,
            HEADER: curses.A_BOLD,
            GOOD: curses.A_BOLD,
            BAD: curses.A_BOLD,
            WARN: curses.A_BOLD,
            ACCENT: curses.A_BOLD,
            DIM: curses.A_DIM,
            BAND: curses.A_REVERSE | curses.A_BOLD,
            BLUE: curses.A_BOLD,
            DOWN: curses.A_BOLD,
            MODEL: curses.A_BOLD,
            BRANCH: curses.A_DIM,
            BUCKET_DIGIT: curses.A_BOLD,
            BUCKET_K: curses.A_DIM,
            STATUS_BAR: curses.A_REVERSE,
            KEY: curses.A_REVERSE | curses.A_BOLD,
            REFERENCE: curses.A_BOLD,
            QUANT_FAMILY_Q: curses.A_BOLD,
            QUANT_FAMILY_IQ: curses.A_BOLD,
            QUANT_BIT_1: curses.A_BOLD,
            QUANT_BIT_2: curses.A_BOLD,
            QUANT_BIT_3: curses.A_BOLD,
            QUANT_BIT_4: curses.A_BOLD,
            QUANT_BIT_5: curses.A_BOLD,
            QUANT_BIT_6: curses.A_BOLD,
            QUANT_BIT_8: curses.A_BOLD,
            QUANT_BIT_16: curses.A_BOLD,
            QUANT_UNDERSCORE: curses.A_DIM,
        }
    )
    return attributes
