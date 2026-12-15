"""Active configuration and profile for the current process."""

from infertop import i18n, profiles
from infertop.config import Settings, load_settings, with_profile_defaults
from infertop.render import theme

_settings: Settings | None = None


def configure(settings: Settings) -> Settings:
    """Set process-wide settings and return the resolved settings."""
    global _settings
    profile = profiles.get_profile(settings.profile)
    resolved = with_profile_defaults(settings, profile)
    _settings = resolved
    i18n.set_lang(resolved.lang)
    theme.configure_theme(resolved.theme)
    return resolved


def reset():
    global _settings
    _settings = None
    i18n.set_lang("en")
    theme.configure_theme("catppuccin-mocha")


def settings() -> Settings:
    if _settings is None:
        configure(load_settings())
    current = _settings
    if current is None:
        raise RuntimeError("settings not configured")
    return current


def profile():
    return profiles.get_profile(settings().profile)
