"""Configuration for fpl-super-agent.

Resolution order for each value:
1. the ``FPL_SUPER_*`` environment variable,
2. ``config.toml`` under ``FPL_SUPER_HOME`` (default: ``~/.config/fpl-super-agent``),
3. the built-in default.

Nothing here is required for the core engine to work.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "fpl-super-agent"
DEFAULT_HOME = Path.home() / ".config" / APP_NAME
DEFAULT_CACHE = Path.home() / ".cache" / APP_NAME
DEFAULT_USER_AGENT = (
    "fpl-super-agent/0.1 "
    "(+https://github.com/ahmedmhirsi/fpl-super-agent; personal FPL super agent)"
)


def home_dir() -> Path:
    override = os.environ.get("FPL_SUPER_HOME")
    return Path(override).expanduser() if override else DEFAULT_HOME


def current_season_start_year(today: "datetime.date | None" = None) -> int:
    """Return the year the current FPL season started (e.g. 2026 for 2026/27)."""
    import datetime

    today = today or datetime.date.today()
    return today.year if today.month >= 7 else today.year - 1


def _as_int(value: object) -> int | None:
    if value in (None, "", 0, "0"):
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(str(value)))
        except (TypeError, ValueError):
            return None


def _as_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    return default


def _as_positive_int(value: object, default: int) -> int:
    number = _as_int(value)
    return number if number is not None and number > 0 else default


@dataclass(frozen=True)
class Settings:
    entry_id: int | None = None
    # Optional: override entry id from env/config for testing
    override_entry_id: int | None = field(default=None, repr=False)

    cache_dir: Path = field(default_factory=lambda: DEFAULT_CACHE)
    cache_ttl: int = 3600  # 1 hour default
    user_agent: str = DEFAULT_USER_AGENT
    # If True, use cached/historical data and never call the live FPL API
    use_mock_data: bool = False

    @property
    def use_mock(self) -> bool:
        """Alias for ``use_mock_data`` matching the config/env key name."""
        return self.use_mock_data

    @property
    def effective_entry_id(self) -> int | None:
        """Entry ID taking the test override into account when present."""
        return (
            self.override_entry_id
            if self.override_entry_id is not None
            else self.entry_id
        )

    def season(self) -> int:
        return current_season_start_year()


def _load_file() -> dict:
    path = home_dir() / "config.toml"
    if not path.exists():
        return {}
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def load_settings() -> Settings:
    data = _load_file()

    env_entry_id = os.environ.get("FPL_SUPER_ENTRY_ID")
    env_override = os.environ.get(
        "FPL_SUPER_OVERRIDE_ENTRY_ID",
        os.environ.get("FPL_SUPER_ENTRY_ID_OVERRIDE"),
    )
    env_cache_dir = os.environ.get("FPL_SUPER_CACHE_DIR")
    env_cache_ttl = os.environ.get("FPL_SUPER_CACHE_TTL")
    env_user_agent = os.environ.get("FPL_SUPER_USER_AGENT")
    env_use_mock = os.environ.get("FPL_SUPER_USE_MOCK")

    raw_cache_dir = env_cache_dir or data.get("cache_dir")
    cache_dir = (
        Path(str(raw_cache_dir)).expanduser() if raw_cache_dir else DEFAULT_CACHE
    )

    if env_use_mock is not None:
        use_mock = _as_bool(env_use_mock, default=False)
    elif "use_mock" in data:
        use_mock = _as_bool(data.get("use_mock"), default=False)
    else:
        use_mock = _as_bool(data.get("use_mock_data"), default=False)

    entry_id = (
        _as_int(env_entry_id)
        if env_entry_id not in (None, "")
        else _as_int(data.get("entry_id"))
    )
    override_entry_id = (
        _as_int(env_override)
        if env_override not in (None, "")
        else _as_int(data.get("override_entry_id"))
    )

    return Settings(
        entry_id=entry_id,
        override_entry_id=override_entry_id,
        cache_dir=cache_dir,
        cache_ttl=_as_positive_int(
            env_cache_ttl
            if env_cache_ttl not in (None, "")
            else data.get("cache_ttl"),
            3600,
        ),
        user_agent=(
            env_user_agent
            or data.get("user_agent")
            or DEFAULT_USER_AGENT
        ),
        use_mock_data=use_mock,
    )
