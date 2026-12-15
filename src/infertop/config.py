"""Configuration loading for infertop: TOML file, INFERTOP_* env and CLI flags."""

import os
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    root: Path | None = None
    db: Path | None = None
    data_dir: Path | None = None
    log_dir: Path | None = None
    work_dir: Path | None = None
    profile: str | None = None
    lang: str = "en"
    theme: str = "catppuccin-mocha"
    ssh_host: str | None = None
    ssh_command: str = "infertop"
    local_hostname: str | None = None
    storage: str = "sqlite"
    postgres_dsn: str | None = None
    postgres_service: str | None = None
    data_dir_explicit: bool = True


DSN_PASSWORD_RE = re.compile(r"(?i)(?:^|\s)password\s*=")
URI_CRED_RE = re.compile(r"://[^/@\s]+:[^/@\s]+@")
SERVICE_RE = re.compile(r"[A-Za-z0-9_.-]+")


def validate_postgres_dsn(dsn):
    if not isinstance(dsn, str) or not dsn.strip():
        raise ValueError("PostgreSQL DSN must be a non-empty string")
    if DSN_PASSWORD_RE.search(dsn) or URI_CRED_RE.search(dsn):
        raise ValueError("PostgreSQL password must come from ~/.pgpass or PGPASSWORD, not config/DSN")
    return dsn.strip()


def validate_postgres_service(service):
    if not isinstance(service, str) or not SERVICE_RE.fullmatch(service):
        raise ValueError("PostgreSQL service name must match [A-Za-z0-9_.-]+")
    return service


def _env_home(env):
    home = env.get("HOME") if env else None
    return Path(home).expanduser() if home else Path.home()


def default_data_dir(env=None):
    env = os.environ if env is None else env
    xdg = env.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else _env_home(env) / ".local" / "share"
    return base / "infertop"


def default_config_path(env=None):
    env = os.environ if env is None else env
    xdg = env.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else _env_home(env) / ".config"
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


def _config_values(data):
    ssh = data.get("ssh") if isinstance(data.get("ssh"), dict) else {}
    postgres = data.get("postgres") if isinstance(data.get("postgres"), dict) else {}
    return dict(
        root=_path(data.get("root")),
        db=_path(data.get("db")),
        data_dir=_path(data.get("data_dir")),
        log_dir=_path(data.get("log_dir")),
        work_dir=_path(data.get("work_dir")),
        profile=_text(data.get("profile")),
        lang=data.get("lang") if isinstance(data.get("lang"), str) and data.get("lang") else "en",
        theme=_text(data.get("theme")) or "catppuccin-mocha",
        ssh_host=_text(data.get("ssh_host") or ssh.get("host")),
        ssh_command=_text(data.get("ssh_command") or ssh.get("command")) or "infertop",
        local_hostname=_text(data.get("local_hostname") or ssh.get("local_hostname")),
        storage=_text(data.get("storage")) or "sqlite",
        postgres_dsn=_text(data.get("postgres_dsn") or postgres.get("dsn") or data.get("dsn")),
        postgres_service=_text(
            data.get("postgres_service") or postgres.get("service") or data.get("service")
        ),
    )


ENV_MAP = {
    "root": ("INFERTOP_ROOT", _path),
    "db": ("INFERTOP_DB", _path),
    "data_dir": ("INFERTOP_DATA_DIR", _path),
    "log_dir": ("INFERTOP_LOG_DIR", _path),
    "work_dir": ("INFERTOP_WORK_DIR", _path),
    "profile": ("INFERTOP_PROFILE", _text),
    "lang": ("INFERTOP_LANG", _text),
    "theme": ("INFERTOP_THEME", _text),
    "ssh_host": ("INFERTOP_SSH_HOST", _text),
    "ssh_command": ("INFERTOP_SSH_COMMAND", _text),
    "local_hostname": ("INFERTOP_LOCAL_HOSTNAME", _text),
    "storage": ("INFERTOP_STORAGE", _text),
    "postgres_dsn": ("INFERTOP_POSTGRES_DSN", _text),
    "postgres_service": ("INFERTOP_POSTGRES_SERVICE", _text),
}
ENV_ALIASES = {
    "postgres_dsn": ("INFERTOP_POSTGRES_DSN", "INFERTOP_PG_DSN"),
    "postgres_service": ("INFERTOP_POSTGRES_SERVICE", "INFERTOP_PG_SERVICE"),
}


def _apply_env(values, env):
    for key, (name, convert) in ENV_MAP.items():
        if value := env.get(name):
            values[key] = convert(value)
    for key, (primary, alias) in ENV_ALIASES.items():
        if not env.get(primary) and env.get(alias):
            values[key] = _text(env.get(alias))


def _resolve_options(values, env):
    values["lang"] = values["lang"] or "en"
    values["ssh_command"] = values["ssh_command"] or "infertop"
    theme = (values["theme"] or "catppuccin-mocha").strip().lower().replace("_", "-")
    from infertop.render.theme import THEME_NAMES

    if theme not in THEME_NAMES:
        raise ValueError("theme must be one of: " + ", ".join(THEME_NAMES))
    values["theme"] = theme
    storage = (values["storage"] or "sqlite").lower()
    if storage not in ("sqlite", "postgres"):
        raise ValueError("storage must be 'sqlite' or 'postgres'")
    values["storage"] = storage
    if values["postgres_dsn"] is not None:
        values["postgres_dsn"] = validate_postgres_dsn(values["postgres_dsn"])
    if values["postgres_service"] is not None:
        values["postgres_service"] = validate_postgres_service(values["postgres_service"])
    if storage == "postgres" and not (values["postgres_dsn"] or values["postgres_service"]):
        raise ValueError("postgres storage requires postgres_dsn or postgres_service")
    data_dir_explicit = values["data_dir"] is not None
    if values["data_dir"] is None:
        values["data_dir"] = default_data_dir(env)
    if values["log_dir"] is None:
        values["log_dir"] = Path(values["data_dir"]) / "logs"
    values["data_dir_explicit"] = data_dir_explicit
    return values


def load_settings(config_file=None, env=None, overrides=None):
    """Load settings; explicit CLI overrides win over env, env over config file."""
    env = os.environ if env is None else env
    explicit = config_file or env.get("INFERTOP_CONFIG")
    path = Path(explicit).expanduser() if explicit else default_config_path(env)
    values = _config_values(_read_toml(path))
    _apply_env(values, env)
    if overrides:
        for key, value in overrides.items():
            if value is not None and key in values:
                values[key] = value
    return Settings(**_resolve_options(values, env))

def with_profile_defaults(settings, profile):
    """Fill unset path fields from data_dir and the active profile defaults."""
    updates = {}
    data_dir = settings.data_dir
    if data_dir is None:
        data_dir = default_data_dir()
        updates["data_dir"] = data_dir
    if settings.log_dir is None:
        updates["log_dir"] = Path(data_dir) / "logs"
    root = settings.root
    if root is None and (default_root := profile.default_root()):
        root = default_root
        updates["root"] = root
    if settings.db is None:
        if settings.data_dir_explicit and data_dir is not None:
            updates["db"] = Path(data_dir) / "history.db"
        elif root is not None and (default_db := profile.default_db(root)):
            updates["db"] = default_db
        elif data_dir is not None:
            updates["db"] = Path(data_dir) / "history.db"
    if settings.work_dir is None and (work_dir := profile.default_work_dir(root)):
        updates["work_dir"] = work_dir
    return replace(settings, **updates) if updates else settings
