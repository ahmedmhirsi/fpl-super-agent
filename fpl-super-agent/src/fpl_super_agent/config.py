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
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class Settings:
    entry_id: int | None = None
    # Optional: override entry id from env for testing
    override_entry_id: int | None = field(default=None, repr=False)

    cache_dir: Path = field(default_factory=lambda: DEFAULT_CACHE)
    cache_ttl: int = 3600  # 1 hour default
    user_agent: str = DEFAULT_USER_AGENT
    # If True, use historical test data instead of live FPL API calls
    use_mock_data: bool = False

    def season(self) -> int:
        return current_season_start_year()


def _load_file() -> dict:
    path = home_dir() / "config.toml"
    if not path.exists():
        return {}
    try:
        with open(path, "rb") as fh:
            return tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def load_settings() -> Settings:
    data = _load_file()

    cache_dir = os.environ.get("FPL_SUPER_CACHE_DIR")
    cache_ttl = os.environ.get("FPL_SUPER_CACHE_TTL")
    use_mock = os.environ.get("FPL_SUPER_USE_MOCK", "0")

    return Settings(
        entry_id=_as_int(os.environ.get("FPL_SUPER_ENTRY_ID") or data.get("entry_id")),
        cache_dir=Path(cache_dir).expanduser() if cache_dir else DEFAULT_CACHE,
        cache_ttl=int(cache_ttl) if cache_ttl else int(data.get("cache_ttl") or 3600),
        user_agent=data.get("user_agent") or os.environ.get("FPL_SUPER_USER_AGENT") or DEFAULT_USER_AGENT,
        use_mock_data=use_mock.lower() in ("1", "true", "yes") if use_mock else False,
    )
