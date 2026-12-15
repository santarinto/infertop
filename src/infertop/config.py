"""Configuration loading for infertop: TOML file, INFERTOP_* env and CLI flags."""

import os
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    root: Path | None = None
    db: Path | None = None
    work_dir: Path | None = None
    profile: str | None = None
    lang: str = "en"
    ssh_host: str | None = None
    ssh_command: str = "infertop"
    local_hostname: str | None = None


def default_config_path():
    xdg = os.getenv("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "infertop" / "config.toml"


def _read_toml(path):
    if not path.is_file():
        return {}
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    return data if isinstance(data, dict) else {}


def _path(value):
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError("path setting must be a string")
    return Path(value).expanduser()


def _text(value):
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError("text setting must be a string")
    return value


def load_settings(config_file=None, env=None, overrides=None):
    """Load settings; explicit CLI overrides win over env, env over config file."""
    env = os.environ if env is None else env
    explicit = config_file or env.get("INFERTOP_CONFIG")
    path = Path(explicit).expanduser() if explicit else default_config_path()
    data = _read_toml(path)
    ssh = data.get("ssh") if isinstance(data.get("ssh"), dict) else {}
    values = dict(
        root=_path(data.get("root")),
        db=_path(data.get("db")),
        work_dir=_path(data.get("work_dir")),
        profile=_text(data.get("profile")),
        lang=data.get("lang") if isinstance(data.get("lang"), str) and data.get("lang") else "en",
        ssh_host=_text(data.get("ssh_host") or ssh.get("host")),
        ssh_command=_text(data.get("ssh_command") or ssh.get("command")) or "infertop",
        local_hostname=_text(data.get("local_hostname") or ssh.get("local_hostname")),
    )
    env_map = {
        "root": ("INFERTOP_ROOT", _path),
        "db": ("INFERTOP_DB", _path),
        "work_dir": ("INFERTOP_WORK_DIR", _path),
        "profile": ("INFERTOP_PROFILE", _text),
        "lang": ("INFERTOP_LANG", _text),
        "ssh_host": ("INFERTOP_SSH_HOST", _text),
        "ssh_command": ("INFERTOP_SSH_COMMAND", _text),
        "local_hostname": ("INFERTOP_LOCAL_HOSTNAME", _text),
    }
    for key, (name, convert) in env_map.items():
        if value := env.get(name):
            values[key] = convert(value)
    if overrides:
        for key, value in overrides.items():
            if value is not None and key in values:
                values[key] = value
    values["lang"] = values["lang"] or "en"
    values["ssh_command"] = values["ssh_command"] or "infertop"
    return Settings(**values)


def with_profile_defaults(settings, profile):
    """Fill unset path fields from the active profile defaults."""
    updates = {}
    root = settings.root
    if root is None and (default_root := profile.default_root()):
        root = default_root
        updates["root"] = root
    if settings.db is None and root is not None and (default_db := profile.default_db(root)):
        updates["db"] = default_db
    if settings.work_dir is None and (work_dir := profile.default_work_dir(root)):
        updates["work_dir"] = work_dir
    return replace(settings, **updates) if updates else settings
