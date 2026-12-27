"""Historical FPL data loader with SQLite persistence and provenance tracking.

Responsibilities:
- Fetch bootstrap-static, fixtures, and per-element summaries from the public
  FPL API using a synchronous HTTP client.
- Persist observed data into SQLite with per-row source URL, fetch timestamp,
  and TTL metadata (provenance).
- Cache raw API responses on disk (in SQLite) with TTL and stale-degrade
  fallback when the network is unavailable.
- Support a no-network mock mode that only reads previously cached data and
  never fabricates responses.
- Capture genuinely pre-deadline snapshots when bootstrap-static is fetched
  before an upcoming Gameweek deadline; post-deadline captures are never stored
  as pre-deadline rows.
- Keep the observed historical results (``element_summary``), pre-deadline
  snapshots (``predeadline_snapshots``), and current/future fixtures
  (``fixtures``) in separate tables with schema versioning.

Design notes:
- Public endpoints only; no authentication logic is duplicated here.
- Data model separates observed facts from estimated fields.
- All persisted tables carry provenance metadata for auditability.
"""

from __future__ import annotations

import json
import math
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import load_settings

# --------------------------------------------------------------------------- #
# FPL API base
# --------------------------------------------------------------------------- #
BASE = "https://fantasy.premierleague.com/api"

# TTL defaults (seconds)
TTL_BOOTSTRAP = 3600  # 1 hour - bootstrap-static is mostly stable
TTL_FIXTURES = 3600  # 1 hour - fixtures change occasionally
TTL_ELEMENT = 900  # 15 minutes - element-summary changes GWly
TTL_ENTRY = 300  # 5 minutes - entry data

# Schema version for SQLite migration tracking
SCHEMA_VERSION = 1

# --------------------------------------------------------------------------- #
# SQLite schema (static string; used in executescript)
# --------------------------------------------------------------------------- #
SQL_CREATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Bootstrap-static: player/team/element-type definitions.
-- ``record_type`` disambiguates numeric IDs that overlap between the three
-- API collections (e.g. element_type id 1 and team id 1 both exist).
CREATE TABLE IF NOT EXISTS bootstrap_static (
    id INTEGER NOT NULL,
    is_player INTEGER NOT NULL DEFAULT 1,   -- 1 = player, 0 = team or element_type
    element_count INTEGER,
    -- Player fields (when record_type='player')
    web_element_type INTEGER,
    team INTEGER,
    now_cost INTEGER,
    cost_change_start INTEGER,
    cost_change_event INTEGER,
    real_cost INTEGER,
    value_season INTEGER,
    value_form INTEGER,
    bonus INTEGER,
    bps INTEGER,
    influence FLOAT,
    creativity FLOAT,
    threat FLOAT,
    ict_index FLOAT,
    expected_goals FLOAT,
    expected_assists FLOAT,
    expected_goal_involvements FLOAT,
    expected_goals_per_90 FLOAT,
    expected_assists_per_90 FLOAT,
    expected_goal_involvements_per_90 FLOAT,
    defensive_contribution_per_90 FLOAT,
    inches FLOAT,
    starts_per_90 INTEGER,
    corners_and_indirect_freekicks_order TEXT,
    direct_freekicks_order TEXT,
    penalties_order TEXT,
    short_name TEXT,
    second_name TEXT,
    first_name TEXT,
    web_name TEXT,
    singular_name TEXT,
    squad_number INTEGER,
    status TEXT,
    chance_of_playing_next_round FLOAT,
    news TEXT,
    scout_risks TEXT,
    scout_news_link TEXT,
    form FLOAT,
    points_per_game FLOAT,
    total_points INTEGER,
    minutes INTEGER,
    starts INTEGER,
    goals_scored INTEGER,
    assists INTEGER,
    clean_sheets INTEGER,
    goals_conceded INTEGER,
    saves INTEGER,
    penalty_saves INTEGER,
    penalty_misses INTEGER,
    yellow_cards INTEGER,
    red_cards INTEGER,
    bonuses INTEGER,
    sum_of_weights INTEGER,
    ep_next FLOAT,
    ep_this FLOAT,
    -- Team / element-type fields
    team_name TEXT,
    team_short_name TEXT,
    -- Provenance
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL,
    gw INTEGER DEFAULT 0,
    record_type TEXT NOT NULL DEFAULT 'player',
    PRIMARY KEY (record_type, id)
);

-- Gameweek events: deadlines, completion state, and current/next markers
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    name TEXT,
    deadline_time TEXT,
    deadline_epoch INTEGER,
    finished INTEGER DEFAULT 0,
    is_current INTEGER DEFAULT 0,
    is_next INTEGER DEFAULT 0,
    is_previous INTEGER DEFAULT 0,
    data_checked INTEGER DEFAULT 0,
    average_entry_score INTEGER,
    highest_score INTEGER,
    most_selected INTEGER,
    most_captained INTEGER,
    most_transferred_in INTEGER,
    top_element INTEGER,
    chip_plays TEXT,
    -- Provenance
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL
);

-- Fixtures: full season fixture list (event may be NULL before scheduling)
CREATE TABLE IF NOT EXISTS fixtures (
    id INTEGER PRIMARY KEY,
    event INTEGER,
    team_h INTEGER NOT NULL,
    team_a INTEGER NOT NULL,
    team_h_score INTEGER,
    team_a_score INTEGER,
    team_h_difficulty INTEGER,
    team_a_difficulty INTEGER,
    finished INTEGER,
    kicked_off_at TEXT,
    -- provenance
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL
);

-- Element summary per Gameweek: one row per player per GW (observed results)
CREATE TABLE IF NOT EXISTS element_summary (
    player_id INTEGER NOT NULL,
    gw INTEGER NOT NULL,
    -- Basic stats
    minutes INTEGER,
    goals_scored INTEGER,
    assists INTEGER,
    bps INTEGER,
    bonus INTEGER,
    tackles INTEGER,
    interceptions INTEGER,
    blocks INTEGER,
    -- Fantasy points
    total_points INTEGER,
    -- FPL expected stats (observed values when supplied by the API)
    ep_next FLOAT,
    ep_this FLOAT,
    expected_goals FLOAT,
    expected_assists FLOAT,
    expected_goal_involvements FLOAT,
    -- observed/estimated flag
    xg_source TEXT DEFAULT 'estimated',
    xa_source TEXT DEFAULT 'estimated',
    -- Context fields (optional, populated from bootstrap/fixtures when known)
    element_type INTEGER,
    fixture_difficulty FLOAT,
    -- provenance per row
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL,
    UNIQUE (player_id, gw)
);

-- Genuine pre-deadline snapshots: captured_at must be strictly before
-- deadline_at.  Timestamps are integer UTC epoch seconds.
CREATE TABLE IF NOT EXISTS predeadline_snapshots (
    player_id INTEGER NOT NULL,
    gw INTEGER NOT NULL,
    captured_at INTEGER NOT NULL,
    deadline_at INTEGER NOT NULL,
    ep_next FLOAT,
    ep_this FLOAT,
    form FLOAT,
    xg FLOAT,
    previous_minutes FLOAT,
    position INTEGER,
    fixture_difficulty FLOAT,
    p_playing_any FLOAT,
    player_name TEXT,
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL,
    UNIQUE (player_id, gw, captured_at)
);

-- Per-entry history: manager summary, rank, bank, value
CREATE TABLE IF NOT EXISTS entry_history (
    entry_id INTEGER NOT NULL,
    gw INTEGER NOT NULL,
    -- Ranking & points
    rank INTEGER,
    total_points INTEGER,
    -- Money & transfers
    bank INTEGER,
    value INTEGER,
    -- Chips played
    chips_played TEXT,
    -- observed/estimated
    free_transfers_source TEXT DEFAULT 'estimated',
    -- provenance
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL,
    UNIQUE (entry_id, gw)
);

-- Raw HTTP response cache for TTL freshness and stale-degrade fallback
CREATE TABLE IF NOT EXISTS http_cache (
    url TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL
);
"""

SQL_INSERT_SCHEMA_META = "INSERT OR IGNORE INTO schema_meta (key, value) VALUES ('version', ?)"

# --------------------------------------------------------------------------- #
# Bootstrap schema columns / coercion tables
# --------------------------------------------------------------------------- #

BOOTSTRAP_COLUMNS: tuple[str, ...] = (
    "id",
    "is_player",
    "element_count",
    "web_element_type",
    "team",
    "now_cost",
    "cost_change_start",
    "cost_change_event",
    "real_cost",
    "value_season",
    "value_form",
    "bonus",
    "bps",
    "influence",
    "creativity",
    "threat",
    "ict_index",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_per_90",
    "expected_assists_per_90",
    "expected_goal_involvements_per_90",
    "defensive_contribution_per_90",
    "inches",
    "starts_per_90",
    "corners_and_indirect_freekicks_order",
    "direct_freekicks_order",
    "penalties_order",
    "short_name",
    "second_name",
    "first_name",
    "web_name",
    "singular_name",
    "squad_number",
    "status",
    "chance_of_playing_next_round",
    "news",
    "scout_risks",
    "scout_news_link",
    "form",
    "points_per_game",
    "total_points",
    "minutes",
    "starts",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "saves",
    "penalty_saves",
    "penalty_misses",
    "yellow_cards",
    "red_cards",
    "bonuses",
    "sum_of_weights",
    "ep_next",
    "ep_this",
    "source_url",
    "fetched_at",
    "ttl_seconds",
    "gw",
    "team_name",
    "team_short_name",
    "record_type",
)

_BOOTSTRAP_FLOAT_FIELDS = {
    "influence",
    "creativity",
    "threat",
    "ict_index",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_per_90",
    "expected_assists_per_90",
    "expected_goal_involvements_per_90",
    "defensive_contribution_per_90",
    "inches",
    "chance_of_playing_next_round",
    "form",
    "points_per_game",
    "ep_next",
    "ep_this",
}

_BOOTSTRAP_INT_FIELDS = {
    "element_count",
    "web_element_type",
    "team",
    "now_cost",
    "cost_change_start",
    "cost_change_event",
    "real_cost",
    "value_season",
    "value_form",
    "bonus",
    "bps",
    "starts_per_90",
    "squad_number",
    "total_points",
    "minutes",
    "starts",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "saves",
    "penalty_saves",
    "penalty_misses",
    "yellow_cards",
    "red_cards",
    "bonuses",
    "sum_of_weights",
    "gw",
}

_BOOTSTRAP_INSERT_SQL = (
    f"INSERT OR REPLACE INTO bootstrap_static ({', '.join(BOOTSTRAP_COLUMNS)}) "
    f"VALUES ({', '.join(':' + column for column in BOOTSTRAP_COLUMNS)})"
)

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _utc_ts() -> int:
    """Current UTC timestamp as integer seconds."""
    return int(datetime.now(timezone.utc).timestamp())


def _provenance(url: str, ttl: int) -> dict[str, Any]:
    """Build a provenance dict for caching/storing."""
    return {
        "source_url": url,
        "fetched_at": _utc_ts(),
        "ttl_seconds": ttl,
    }


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _to_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(float(text))
        except ValueError:
            return None
    return None


def _parse_datetime_epoch(value: Any) -> int | None:
    """Parse an ISO-8601 datetime string (or epoch number) to UTC seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return int(number) if math.isfinite(number) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(float(text))
        except ValueError:
            pass
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    return None


# --------------------------------------------------------------------------- #
# Core loader class
# --------------------------------------------------------------------------- #


class HistoricalDataLoader:
    """Load and persist historical FPL data into SQLite with provenance."""

    def __init__(
        self,
        settings=None,
        db_path: Path | str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.settings = settings or load_settings()
        self.db_path = (
            Path(db_path)
            if db_path is not None
            else Path(self.settings.cache_dir) / "fpl_history.db"
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.timeout = float(timeout)
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            self._client = httpx.Client(
                headers={"User-Agent": self.settings.user_agent},
                timeout=self.timeout,
                follow_redirects=True,
            )
            self._owns_client = True
        self._conn: sqlite3.Connection | None = None
        # Non-fatal degradations (stale cache fallback, partial failures, ...)
        self.warnings: list[str] = []

    # ------------------------------------------------------------------- #
    # Lifecycle
    # ------------------------------------------------------------------- #

    def __enter__(self) -> "HistoricalDataLoader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._ensure_schema()
        return self._conn

    def _ensure_schema(self) -> None:
        """Create tables (idempotently) and validate schema version."""
        if self._conn is None:
            raise RuntimeError("Database connection is not open")
        conn = self._conn
        # executescript is idempotent because every statement uses IF NOT EXISTS
        conn.executescript(SQL_CREATE_SCHEMA)
        row = conn.execute(
            "SELECT value FROM schema_meta WHERE key='version'"
        ).fetchone()
        if row is None:
            conn.execute(SQL_INSERT_SCHEMA_META, (str(SCHEMA_VERSION),))
            conn.commit()
        elif str(row[0]) != str(SCHEMA_VERSION):
            try:
                conn.close()
            finally:
                self._conn = None
            raise NotImplementedError(
                f"Schema migration {row[0]} -> {SCHEMA_VERSION} not yet implemented"
            )

    # ------------------------------------------------------------------- #
    # Configuration / warnings helpers
    # ------------------------------------------------------------------- #

    def _is_mock(self) -> bool:
        return bool(
            getattr(self.settings, "use_mock_data", False)
            or getattr(self.settings, "use_mock", False)
        )

    def _warn(self, message: str) -> None:
        self.warnings.append(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    # ------------------------------------------------------------------- #
    # HTTP + cache
    # ------------------------------------------------------------------- #

    def _fetch_json(
        self, url: str, ttl: int, force: bool = False
    ) -> tuple[Any, dict[str, Any]]:
        """Fetch JSON from ``url`` with SQLite cache, TTL, and stale fallback.

        Returns ``(payload, meta)`` where ``meta`` contains ``source_url``,
        ``fetched_at``, ``ttl_seconds``, ``from_cache`` and ``stale``.

        In mock mode no network request is attempted: only a cached response
        can be returned, otherwise a RuntimeError is raised.  Responses are
        never fabricated.
        """
        conn = self._connect()
        cached_payload: Any = None
        cached_row = conn.execute(
            "SELECT payload, fetched_at, ttl_seconds FROM http_cache WHERE url = ?",
            (url,),
        ).fetchone()
        cached_fetched_at: int | None = None
        cached_ttl = int(ttl)
        if cached_row is not None:
            try:
                cached_payload = json.loads(cached_row["payload"])
                cached_fetched_at = int(cached_row["fetched_at"])
                cached_ttl = int(cached_row["ttl_seconds"])
            except (TypeError, ValueError, json.JSONDecodeError):
                cached_payload = None
                cached_fetched_at = None

        now = _utc_ts()
        is_fresh = (
            cached_payload is not None
            and cached_fetched_at is not None
            and (now - cached_fetched_at) < cached_ttl
        )

        if is_fresh and not force:
            return cached_payload, {
                "source_url": url,
                "fetched_at": cached_fetched_at,
                "ttl_seconds": cached_ttl,
                "from_cache": True,
                "stale": False,
            }

        if self._is_mock():
            if cached_payload is not None and cached_fetched_at is not None:
                stale = not is_fresh
                if stale:
                    self._warn(
                        f"Mock mode: using stale cached response for {url} "
                        f"(fetched_at={cached_fetched_at}, ttl={cached_ttl}s)."
                    )
                return cached_payload, {
                    "source_url": url,
                    "fetched_at": cached_fetched_at,
                    "ttl_seconds": cached_ttl,
                    "from_cache": True,
                    "stale": stale,
                }
            raise RuntimeError(
                f"Mock mode is enabled but no cached response exists for {url}. "
                "Populate the cache with a non-mock run first; mock mode never "
                "fabricates API data."
            )

        try:
            response = self._client.get(url, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, (dict, list)):
                raise ValueError("JSON response is not an object or array")
        except Exception as exc:
            # Any transport/decoding failure at the HTTP boundary may degrade
            # to a previously cached response; otherwise report it explicitly.
            if cached_payload is not None and cached_fetched_at is not None:
                self._warn(
                    f"Network fetch failed for {url} ({exc}); using stale cached "
                    f"response fetched_at={cached_fetched_at}."
                )
                return cached_payload, {
                    "source_url": url,
                    "fetched_at": cached_fetched_at,
                    "ttl_seconds": cached_ttl,
                    "from_cache": True,
                    "stale": True,
                }
            raise RuntimeError(f"Failed to fetch {url}: {exc}") from exc

        fetched_at = _utc_ts()
        conn.execute(
            """INSERT OR REPLACE INTO http_cache (
                url, payload, source_url, fetched_at, ttl_seconds
            ) VALUES (?, ?, ?, ?, ?)""",
            (url, json.dumps(payload), url, fetched_at, int(ttl)),
        )
        conn.commit()
        return payload, {
            "source_url": url,
            "fetched_at": fetched_at,
            "ttl_seconds": int(ttl),
            "from_cache": False,
            "stale": False,
        }

    # ------------------------------------------------------------------- #
    # Bootstrap persistence helpers
    # ------------------------------------------------------------------- #

    @staticmethod
    def _base_bootstrap_row(
        *,
        source_url: str,
        fetched_at: int,
        ttl: int,
        record_type: str,
        is_player: int,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {column: None for column in BOOTSTRAP_COLUMNS}
        row.update(
            {
                "is_player": is_player,
                "source_url": source_url,
                "fetched_at": fetched_at,
                "ttl_seconds": int(ttl),
                "gw": 0,
                "record_type": record_type,
            }
        )
        return row

    def _player_bootstrap_row(
        self,
        element: dict[str, Any],
        *,
        source_url: str,
        fetched_at: int,
        ttl: int,
    ) -> dict[str, Any] | None:
        player_id = _to_int(element.get("id"))
        if player_id is None:
            return None
        row = self._base_bootstrap_row(
            source_url=source_url,
            fetched_at=fetched_at,
            ttl=ttl,
            record_type="player",
            is_player=1,
        )
        for column in BOOTSTRAP_COLUMNS:
            if column in {
                "id",
                "is_player",
                "source_url",
                "fetched_at",
                "ttl_seconds",
                "gw",
                "record_type",
                "element_count",
                "team_name",
                "team_short_name",
                "web_element_type",
            }:
                continue
            if column in _BOOTSTRAP_FLOAT_FIELDS:
                row[column] = _to_float(element.get(column))
            elif column in _BOOTSTRAP_INT_FIELDS:
                row[column] = _to_int(element.get(column))
            else:
                value = element.get(column)
                row[column] = value if value is None or isinstance(value, str) else str(value)
        row["id"] = player_id
        row["element_count"] = 0
        row["web_element_type"] = _to_int(element.get("element_type"))
        row["team"] = _to_int(element.get("team"))
        return row

    def _team_bootstrap_row(
        self,
        team: dict[str, Any],
        *,
        source_url: str,
        fetched_at: int,
        ttl: int,
    ) -> dict[str, Any] | None:
        team_id = _to_int(team.get("id"))
        if team_id is None:
            return None
        row = self._base_bootstrap_row(
            source_url=source_url,
            fetched_at=fetched_at,
            ttl=ttl,
            record_type="team",
            is_player=0,
        )
        row["id"] = team_id
        row["element_count"] = 0
        row["team"] = team_id
        row["short_name"] = team.get("short_name")
        row["web_name"] = team.get("name")
        row["team_name"] = team.get("name")
        row["team_short_name"] = team.get("short_name")
        row["form"] = _to_float(team.get("form"))
        row["points_per_game"] = _to_float(team.get("points_per_game"))
        row["total_points"] = _to_int(team.get("points"))
        row["status"] = team.get("status")
        row["web_element_type"] = _to_int(team.get("element_type"))
        return row

    def _element_type_bootstrap_row(
        self,
        element_type: dict[str, Any],
        count: int,
        *,
        source_url: str,
        fetched_at: int,
        ttl: int,
    ) -> dict[str, Any] | None:
        type_id = _to_int(element_type.get("id"))
        if type_id is None:
            return None
        row = self._base_bootstrap_row(
            source_url=source_url,
            fetched_at=fetched_at,
            ttl=ttl,
            record_type="element_type",
            is_player=0,
        )
        row["id"] = type_id
        row["element_count"] = count
        row["web_element_type"] = type_id
        row["team"] = 0
        row["singular_name"] = element_type.get("singular_name")
        row["short_name"] = (
            element_type.get("short_name")
            or element_type.get("singular_name_short")
        )
        row["web_name"] = (
            element_type.get("plural_name") or element_type.get("singular_name")
        )
        return row

    @staticmethod
    def _validate_bootstrap(payload: Any) -> None:
        if not isinstance(payload, dict):
            raise RuntimeError("Invalid bootstrap-static payload: expected object")
        for key in ("elements", "teams", "element_types"):
            value = payload.get(key)
            if value is not None and not isinstance(value, list):
                raise RuntimeError(
                    f"Invalid bootstrap-static payload: '{key}' must be a list"
                )
        if "events" in payload and payload["events"] is not None:
            if not isinstance(payload["events"], list):
                raise RuntimeError(
                    "Invalid bootstrap-static payload: 'events' must be a list"
                )

    def _persist_bootstrap(
        self, data: dict[str, Any], meta: dict[str, Any]
    ) -> None:
        conn = self._connect()
        elements = data.get("elements") or []
        teams = data.get("teams") or []
        element_types = data.get("element_types") or []
        events = data.get("events") or []
        source_url = meta["source_url"]
        fetched_at = int(meta["fetched_at"])
        ttl = int(meta["ttl_seconds"])

        elements = [item for item in elements if isinstance(item, dict)]
        teams = [item for item in teams if isinstance(item, dict)]
        element_types = [item for item in element_types if isinstance(item, dict)]
        events = [item for item in events if isinstance(item, dict)]

        count_by_type: dict[int, int] = {}
        for element in elements:
            type_id = _to_int(element.get("element_type"))
            if type_id is not None:
                count_by_type[type_id] = count_by_type.get(type_id, 0) + 1

        rows: list[dict[str, Any]] = []
        for element_type in element_types:
            type_id = _to_int(element_type.get("id"))
            if type_id is None:
                continue
            row = self._element_type_bootstrap_row(
                element_type,
                count_by_type.get(type_id, 0),
                source_url=source_url,
                fetched_at=fetched_at,
                ttl=ttl,
            )
            if row is not None:
                rows.append(row)
        for team in teams:
            row = self._team_bootstrap_row(
                team,
                source_url=source_url,
                fetched_at=fetched_at,
                ttl=ttl,
            )
            if row is not None:
                rows.append(row)
        for element in elements:
            row = self._player_bootstrap_row(
                element,
                source_url=source_url,
                fetched_at=fetched_at,
                ttl=ttl,
            )
            if row is not None:
                rows.append(row)

        try:
            conn.execute("DELETE FROM bootstrap_static")
            conn.executemany(_BOOTSTRAP_INSERT_SQL, rows)

            conn.execute("DELETE FROM events")
            for event in events:
                event_id = _to_int(event.get("id"))
                if event_id is None:
                    continue
                chip_plays = event.get("chip_plays")
                chip_plays_json = (
                    json.dumps(chip_plays)
                    if isinstance(chip_plays, (list, dict))
                    else (chip_plays if isinstance(chip_plays, str) else None)
                )
                conn.execute(
                    """INSERT OR REPLACE INTO events (
                        id, name, deadline_time, deadline_epoch, finished,
                        is_current, is_next, is_previous, data_checked,
                        average_entry_score, highest_score, most_selected,
                        most_captained, most_transferred_in, top_element,
                        chip_plays, source_url, fetched_at, ttl_seconds
                    ) VALUES (
                        :id, :name, :deadline_time, :deadline_epoch, :finished,
                        :is_current, :is_next, :is_previous, :data_checked,
                        :average_entry_score, :highest_score, :most_selected,
                        :most_captained, :most_transferred_in, :top_element,
                        :chip_plays, :source_url, :fetched_at, :ttl_seconds
                    )""",
                    {
                        "id": event_id,
                        "name": event.get("name"),
                        "deadline_time": event.get("deadline_time"),
                        "deadline_epoch": _parse_datetime_epoch(
                            event.get("deadline_time")
                        ),
                        "finished": 1 if event.get("finished") else 0,
                        "is_current": 1 if event.get("is_current") else 0,
                        "is_next": 1 if event.get("is_next") else 0,
                        "is_previous": 1 if event.get("is_previous") else 0,
                        "data_checked": 1 if event.get("data_checked") else 0,
                        "average_entry_score": _to_int(
                            event.get("average_entry_score")
                        ),
                        "highest_score": _to_int(event.get("highest_score")),
                        "most_selected": _to_int(event.get("most_selected")),
                        "most_captained": _to_int(event.get("most_captained")),
                        "most_transferred_in": _to_int(
                            event.get("most_transferred_in")
                        ),
                        "top_element": _to_int(event.get("top_element")),
                        "chip_plays": chip_plays_json,
                        "source_url": source_url,
                        "fetched_at": fetched_at,
                        "ttl_seconds": ttl,
                    },
                )
            self._persist_predeadline_snapshots(
                elements=elements,
                events=events,
                source_url=source_url,
                fetched_at=fetched_at,
                ttl=ttl,
                conn=conn,
            )
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            raise

    def _persist_predeadline_snapshots(
        self,
        *,
        elements: list[dict[str, Any]],
        events: list[dict[str, Any]],
        source_url: str,
        fetched_at: int,
        ttl: int,
        conn: sqlite3.Connection,
    ) -> int:
        """Capture genuine pre-deadline snapshots for the upcoming Gameweek.

        Only stores rows when the fetch timestamp is strictly before the target
        event's deadline.  Post-deadline bootstrap data is never written to the
        pre-deadline table, preventing look-ahead contamination.
        """
        candidates: list[tuple[int, int]] = []  # (gw, deadline_epoch)
        for event in events:
            event_id = _to_int(event.get("id"))
            deadline_epoch = _parse_datetime_epoch(event.get("deadline_time"))
            if event_id is None or deadline_epoch is None:
                continue
            if fetched_at < deadline_epoch and not event.get("finished"):
                candidates.append((event_id, deadline_epoch))
        if not candidates:
            return 0
        gw, deadline_epoch = min(candidates, key=lambda item: item[1])
        count = 0
        for element in elements:
            player_id = _to_int(element.get("id"))
            if player_id is None:
                continue
            ep_next = _to_float(element.get("ep_next"))
            ep_this = _to_float(element.get("ep_this"))
            form = _to_float(element.get("form"))
            if ep_next is None and ep_this is None and form is None:
                continue
            xg = _to_float(element.get("expected_goals_per_90"))
            if xg is None:
                xg = _to_float(element.get("expected_goals"))
            chance = _to_float(element.get("chance_of_playing_next_round"))
            p_playing_any = (
                max(0.0, min(1.0, chance / 100.0))
                if chance is not None
                else None
            )
            conn.execute(
                """INSERT OR REPLACE INTO predeadline_snapshots (
                    player_id, gw, captured_at, deadline_at, ep_next, ep_this,
                    form, xg, previous_minutes, position, fixture_difficulty,
                    p_playing_any, player_name, source_url, fetched_at,
                    ttl_seconds
                ) VALUES (
                    :player_id, :gw, :captured_at, :deadline_at, :ep_next,
                    :ep_this, :form, :xg, :previous_minutes, :position,
                    :fixture_difficulty, :p_playing_any, :player_name,
                    :source_url, :fetched_at, :ttl_seconds
                )""",
                {
                    "player_id": player_id,
                    "gw": gw,
                    "captured_at": fetched_at,
                    "deadline_at": deadline_epoch,
                    "ep_next": ep_next,
                    "ep_this": ep_this,
                    "form": form,
                    "xg": xg,
                    "previous_minutes": None,
                    "position": _to_int(element.get("element_type")),
                    "fixture_difficulty": None,
                    "p_playing_any": p_playing_any,
                    "player_name": element.get("web_name") or element.get("first_name"),
                    "source_url": source_url,
                    "fetched_at": fetched_at,
                    "ttl_seconds": int(ttl),
                },
            )
            count += 1
        return count

    # ------------------------------------------------------------------- #
    # Public API
    # ------------------------------------------------------------------- #

    def load_bootstrap(self, force: bool = False) -> dict[str, Any]:
        """Load and persist bootstrap-static data with provenance.

        Uses the cached response when fresh unless ``force`` is true.  On
        network failure, a stale cached response is used with a warning.  In
        mock mode no network call is attempted.

        Returns the raw bootstrap-static dict.
        """
        url = f"{BASE}/bootstrap-static/"
        payload, meta = self._fetch_json(url, TTL_BOOTSTRAP, force=force)
        self._validate_bootstrap(payload)
        assert isinstance(payload, dict)
        self._persist_bootstrap(payload, meta)
        return payload

    def load_fixtures(self, force: bool = False) -> list[dict[str, Any]]:
        """Load and persist full season fixtures with provenance."""
        url = f"{BASE}/fixtures/"
        payload, meta = self._fetch_json(url, TTL_FIXTURES, force=force)
        if not isinstance(payload, list):
            raise RuntimeError("Invalid fixtures payload: expected a list")

        conn = self._connect()
        source_url = meta["source_url"]
        fetched_at = int(meta["fetched_at"])
        ttl = int(meta["ttl_seconds"])
        fixtures = [item for item in payload if isinstance(item, dict)]

        try:
            conn.execute("DELETE FROM fixtures")
            for fixture in fixtures:
                fixture_id = _to_int(fixture.get("id"))
                if fixture_id is None:
                    continue
                team_h = _to_int(fixture.get("team_h"))
                team_a = _to_int(fixture.get("team_a"))
                if team_h is None or team_a is None:
                    continue
                finished_value = fixture.get("finished")
                conn.execute(
                    """INSERT OR REPLACE INTO fixtures (
                        id, event, team_h, team_a, team_h_score, team_a_score,
                        team_h_difficulty, team_a_difficulty, finished,
                        kicked_off_at, source_url, fetched_at, ttl_seconds
                    ) VALUES (
                        :id, :event, :team_h, :team_a, :team_h_score, :team_a_score,
                        :team_h_difficulty, :team_a_difficulty, :finished,
                        :kicked_off_at, :source_url, :fetched_at, :ttl_seconds
                    )""",
                    {
                        "id": fixture_id,
                        "event": _to_int(fixture.get("event")),
                        "team_h": team_h,
                        "team_a": team_a,
                        "team_h_score": _to_int(fixture.get("team_h_score")),
                        "team_a_score": _to_int(fixture.get("team_a_score")),
                        "team_h_difficulty": _to_int(
                            fixture.get("team_h_difficulty")
                        ),
                        "team_a_difficulty": _to_int(
                            fixture.get("team_a_difficulty")
                        ),
                        "finished": (
                            None
                            if finished_value is None
                            else (1 if finished_value else 0)
                        ),
                        "kicked_off_at": fixture.get("kickoff_time")
                        or fixture.get("kicked_off_at"),
                        "source_url": source_url,
                        "fetched_at": fetched_at,
                        "ttl_seconds": ttl,
                    },
                )
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            raise

        return fixtures

    def load_element_summaries(
        self,
        gw: int | None = None,
        force: bool = False,
        player_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Load and persist element-summary data for players and Gameweeks.

        Each FPL ``element-summary/{player_id}/`` response contains the
        player's per-round ``history``.  All players persisted in
        ``bootstrap_static`` (optionally restricted by ``player_ids``) are
        requested.  Only history rows whose round is in the selected
        Gameweeks are stored in ``element_summary`` as observed results.

        When ``gw`` is None, finished Gameweeks from the persisted ``events``
        table are loaded (plus the current Gameweek if no Gameweek has finished
        yet).  No synthetic rows are ever generated here.
        """
        conn = self._connect()
        player_rows = conn.execute(
            """SELECT id, web_element_type FROM bootstrap_static
               WHERE is_player = 1 ORDER BY id"""
        ).fetchall()
        players: list[tuple[int, int | None]] = []
        for row in player_rows:
            player_id = _to_int(row["id"])
            if player_id is None:
                continue
            players.append((player_id, _to_int(row["web_element_type"])))
        if not players:
            raise RuntimeError(
                "No players are stored in bootstrap_static. Call "
                "load_bootstrap() before load_element_summaries()."
            )
        if player_ids is not None:
            wanted = {_to_int(pid) for pid in player_ids}
            wanted.discard(None)
            players = [
                (pid, element_type)
                for pid, element_type in players
                if pid in wanted
            ]
            if not players:
                raise RuntimeError(
                    "None of the requested player_ids exist in bootstrap_static."
                )

        if gw is not None:
            target_gw = _to_int(gw)
            if target_gw is None or target_gw < 1:
                raise ValueError("Gameweek must be a positive integer")
            target_gws = [target_gw]
        else:
            target_gws = self._get_gameweek_ids_from_bootstrap(conn)
            if not target_gws:
                raise RuntimeError(
                    "No finished/current Gameweek found in events. Call "
                    "load_bootstrap() with events data first, or pass gw."
                )
        target_set = set(target_gws)

        results: list[dict[str, Any]] = []
        failures: list[str] = []
        for player_id, bootstrap_type in players:
            summary_url = f"{BASE}/element-summary/{player_id}/"
            try:
                data, meta = self._fetch_json(
                    summary_url, TTL_ELEMENT, force=force
                )
            except RuntimeError as exc:
                failures.append(f"player {player_id}: {exc}")
                continue
            if not isinstance(data, dict):
                failures.append(f"player {player_id}: summary payload is not an object")
                continue

            history = data.get("history")
            if history is None:
                history = []
            if not isinstance(history, list):
                failures.append(f"player {player_id}: 'history' is not a list")
                continue
            results.append(data)

            fetched_at = int(meta["fetched_at"])
            ttl = int(meta["ttl_seconds"])
            source_url = meta["source_url"]
            rows_to_store: list[dict[str, Any]] = []
            for entry in history:
                if not isinstance(entry, dict):
                    continue
                round_value = _to_int(entry.get("round") or entry.get("event"))
                if round_value is None or round_value not in target_set:
                    continue
                expected_goals = _to_float(entry.get("expected_goals"))
                expected_assists = _to_float(entry.get("expected_assists"))
                expected_goal_involvements = _to_float(
                    entry.get("expected_goal_involvements")
                )
                if (
                    expected_goal_involvements is None
                    and expected_goals is not None
                    and expected_assists is not None
                ):
                    expected_goal_involvements = expected_goals + expected_assists
                rows_to_store.append(
                    {
                        "player_id": player_id,
                        "gw": round_value,
                        "minutes": _to_int(entry.get("minutes")),
                        "goals_scored": _to_int(entry.get("goals_scored")),
                        "assists": _to_int(entry.get("assists")),
                        "bps": _to_int(entry.get("bps")),
                        "bonus": _to_int(entry.get("bonus")),
                        "tackles": _to_int(entry.get("tackles")),
                        "interceptions": _to_int(entry.get("interceptions")),
                        "blocks": _to_int(entry.get("blocks")),
                        "total_points": _to_int(entry.get("total_points")),
                        "ep_next": None,
                        "ep_this": None,
                        "expected_goals": expected_goals,
                        "expected_assists": expected_assists,
                        "expected_goal_involvements": expected_goal_involvements,
                        "xg_source": (
                            "fpl_api" if expected_goals is not None else "unavailable"
                        ),
                        "xa_source": (
                            "fpl_api" if expected_assists is not None else "unavailable"
                        ),
                        "element_type": _to_int(entry.get("element_type"))
                        or bootstrap_type,
                        "fixture_difficulty": None,
                        "source_url": source_url,
                        "fetched_at": fetched_at,
                        "ttl_seconds": ttl,
                    }
                )

            if rows_to_store:
                try:
                    conn.executemany(
                        """INSERT OR REPLACE INTO element_summary (
                            player_id, gw, minutes, goals_scored, assists, bps,
                            bonus, tackles, interceptions, blocks, total_points,
                            ep_next, ep_this, expected_goals, expected_assists,
                            expected_goal_involvements, xg_source, xa_source,
                            element_type, fixture_difficulty, source_url,
                            fetched_at, ttl_seconds
                        ) VALUES (
                            :player_id, :gw, :minutes, :goals_scored, :assists,
                            :bps, :bonus, :tackles, :interceptions, :blocks,
                            :total_points, :ep_next, :ep_this, :expected_goals,
                            :expected_assists, :expected_goal_involvements,
                            :xg_source, :xa_source, :element_type,
                            :fixture_difficulty, :source_url, :fetched_at,
                            :ttl_seconds
                        )""",
                        rows_to_store,
                    )
                except sqlite3.Error:
                    conn.rollback()
                    raise

        conn.commit()
        if failures:
            message = (
                f"{len(failures)} player summary request(s) failed: "
                + "; ".join(failures[:3])
            )
            if not results:
                raise RuntimeError(message)
            self._warn(message)
        return results

    def _get_gameweek_ids_from_bootstrap(
        self, conn: sqlite3.Connection
    ) -> list[int]:
        """Return finished Gameweek IDs (or the current GW) from ``events``."""
        rows = conn.execute(
            "SELECT id FROM events WHERE finished = 1 ORDER BY id"
        ).fetchall()
        gws = [int(row["id"]) for row in rows if _to_int(row["id"]) is not None]
        if gws:
            return gws
        current = conn.execute(
            "SELECT id FROM events WHERE is_current = 1 ORDER BY id LIMIT 1"
        ).fetchone()
        if current is not None and _to_int(current["id"]) is not None:
            return [int(current["id"])]
        return []

    # ------------------------------------------------------------------- #
    # Cleanup
    # ------------------------------------------------------------------- #

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None


# --------------------------------------------------------------------------- #
# Convenience CLI when run directly
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys

    loader = HistoricalDataLoader()

    if len(sys.argv) < 2:
        print("Usage: python -m fpl_super_agent.data_loader <command> [args]")
        print("Commands: bootstrap, fixtures, summaries [gw]")
        sys.exit(1)

    cmd = sys.argv[1]
    try:
        if cmd == "bootstrap":
            data = loader.load_bootstrap(force=False)
            print(
                f"bootstrap-static: {len(data.get('elements', []))} players, "
                f"{len(data.get('teams', []))} teams, "
                f"{len(data.get('events', []))} events"
            )
        elif cmd == "fixtures":
            fixtures = loader.load_fixtures(force=False)
            print(f"fixtures: {len(fixtures)} rows")
        elif cmd == "summaries":
            gw = int(sys.argv[2]) if len(sys.argv) > 2 else None
            summaries = loader.load_element_summaries(gw=gw, force=False)
            print(f"element summaries: {len(summaries)} players")
        else:
            print(f"Unknown command: {cmd}")
    finally:
        loader.close()
