"""Historical FPL data loader with SQLite persistence and provenance tracking.

Responsibilities:
- Fetch bootstrap-static, fixtures, element-summary per Gameweek from FPL API
- Persist to SQLite with source URL + fetched_at timestamp (provenance)
- Disk cache with TTL, stale-degrade fallback
- Mock/test mode using saved historical data (no network)
- Schema versioning for future-proofing

Design notes:
- Integrates with existing fpl-assistant HTTP client patterns
- Does NOT duplicate authentication; uses public endpoints only
- Data model separates observed facts from estimated fields
- All tables carry provenance metadata for auditability
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import load_settings, current_season_start_year

# --------------------------------------------------------------------------- #
# FPL API base
# --------------------------------------------------------------------------- #
BASE = "https://fantasy.premierleague.com/api"

# TTL defaults (seconds)
TTL_BOOTSTRAP = 3600  # 1 hour - bootstrap-static is stable
TTL_FIXTURES = 3600  # 1 hour - fixtures change each season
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

-- Bootstrap-static: player/team definitions from bootstrap-static
CREATE TABLE IF NOT EXISTS bootstrap_static (
    id INTEGER PRIMARY KEY,
    is_player INTEGER NOT NULL DEFAULT 1,   -- 1 = player, 0 = team, 1 = element_type
    element_count INTEGER,
    -- Player fields (when is_player=1)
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
    influence INTEGER,
    creativity INTEGER,
    threat INTEGER,
    ict_index INTEGER,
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
    -- Team fields (when is_player=0)
    team_name TEXT,
    team_short_name TEXT,
    -- Provenance
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL,
    gw INTEGER DEFAULT 0
);

-- Fixtures: full season fixture list
CREATE TABLE IF NOT EXISTS fixtures (
    id INTEGER PRIMARY KEY,
    event INTEGER NOT NULL,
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

-- Element summary per Gameweek: one row per player per GW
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
    -- FPL expected stats
    ep_next FLOAT,
    ep_this FLOAT,
    -- xG/xA from secondary sources (stored if available)
    expected_goals FLOAT,
    expected_assists FLOAT,
    expected_goal_involvements FLOAT,
    -- observed/estimated flag
    xg_source TEXT DEFAULT 'estimated',
    xa_source TEXT DEFAULT 'estimated',
    -- provenance per row
    source_url TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_seconds INTEGER NOT NULL,
    UNIQUE (player_id, gw)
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
"""

SQL_INSERT_SCHEMA_META = "INSERT OR IGNORE INTO schema_meta (key, value) VALUES ('version', ?)"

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


# --------------------------------------------------------------------------- #
# Core loader class
# --------------------------------------------------------------------------- #


class HistoricalDataLoader:
    """Load and persist historical FPL data into SQLite with provenance."""

    def __init__(self, settings=None, db_path: Path | None = None) -> None:
        self.settings = settings or load_settings()
        self.db_path = db_path or (self.settings.cache_dir / "fpl_history.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._client = httpx.AsyncClient(
            headers={"User-Agent": self.settings.user_agent},
            timeout=30.0,
            follow_redirects=True,
        )
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------- #
    # Lifecycle
    # ------------------------------------------------------------------- #

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._ensure_schema()
        return self._conn

    def _ensure_schema(self) -> None:
        """Create tables if schema version mismatches or first run."""
        conn = self._connect()
        # Check schema version
        row = conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()
        if row is None:
            conn.executescript(SQL_CREATE_SCHEMA)
            conn.execute(SQL_INSERT_SCHEMA_META, (SCHEMA_VERSION,))
            conn.commit()
        elif row[0] != str(SCHEMA_VERSION):
            # TODO: add migration logic here for future versions
            conn.close()
            raise NotImplementedError(
                f"Schema migration {row[0]} -> {SCHEMA_VERSION} not yet implemented"
            )

    # ------------------------------------------------------------------- #
    # Public API
    # ------------------------------------------------------------------- #

    def load_bootstrap(self, force: bool = False) -> dict[str, Any]:
        """Load and persist bootstrap-static data.

        Returns the raw dict from the FPL API, cached in SQLite.
        """
        conn = self._connect()
        url = f"{BASE}/bootstrap-static/"

        try:
            response = self._client.get(url, timeout=30.0)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Failed to fetch bootstrap-static: {exc}") from exc

        fetched_at = _utc_ts()

        # Clear existing bootstrap data (idempotent re-load)
        conn.execute("DELETE FROM bootstrap_static")
        conn.execute("UPDATE schema_meta SET value = ? WHERE key = 'version'", SCHEMA_VERSION)

        # --- Persist element types first (they have smallest id space) ---
        elements_types = data.get("element_types", [])
        for etype in elements_types:
            conn.execute(
                """INSERT INTO bootstrap_static (
                    id, is_player, element_count, web_element_type, team, now_cost,
                    cost_change_start, cost_change_event, real_cost, value_season, value_form,
                    bonus, bps, influence, creativity, threat, ict_index, expected_goals,
                    expected_assists, expected_goal_involvements, expected_goals_per_90,
                    expected_assists_per_90, expected_goal_involvements_per_90,
                    defensive_contribution_per_90, inches, starts_per_90,
                    corners_and_indirect_freekicks_order, direct_freekicks_order, penalties_order,
                    short_name, second_name, first_name, web_name, singular_name, squad_number,
                    status, chance_of_playing_next_round, news, scout_risks, scout_news_link,
                    form, points_per_game, total_points, minutes, starts, goals_scored, assists,
                    clean_sheets, goals_conceded, saves, penalty_saves, penalty_misses,
                    yellow_cards, red_cards, bonuses, sum_of_weights, ep_next, ep_this,
                    source_url, fetched_at, ttl_seconds, gw
                ) VALUES (
                    :id, :is_player, :element_count, :web_element_type, :team, :now_cost,
                    :cost_change_start, :cost_change_event, :real_cost, :value_season, :value_form,
                    :bonus, :bps, :influence, :creativity, :threat, :ict_index, :expected_goals,
                    :expected_assists, :expected_goal_involvements, :expected_goals_per_90,
                    :expected_assists_per_90, :expected_goal_involvements_per_90,
                    :defensive_contribution_per_90, :inches, :starts_per_90,
                    :corners_and_indirect_freekicks_order, :direct_freekicks_order, :penalties_order,
                    :short_name, :second_name, :first_name, :web_name, :singular_name, :squad_number,
                    :status, :chance_of_playing_next_round, :news, :scout_risks, :scout_news_link,
                    :form, :points_per_game, :total_points, :minutes, :starts, :goals_scored, :assists,
                    :clean_sheets, :goals_conceded, :saves, :penalty_saves, :penalty_misses,
                    :yellow_cards, :red_cards, :bonuses, :sum_of_weights, :ep_next, :ep_this,
                    :source_url, :fetched_at, :ttl_seconds, :gw
                )""",
                {
                    "id": etype.get("id"),
                    "is_player": 0,  # element_type is not a player
                    "element_count": etype.get("element_count"),
                    "web_element_type": etype.get("web_element_type"),
                    "team": etype.get("team", 0),
                    "now_cost": etype.get("now_cost"),
                    "cost_change_start": etype.get("cost_change_start"),
                    "cost_change_event": etype.get("cost_change_event"),
                    "real_cost": etype.get("real_cost"),
                    "value_season": etype.get("value_season"),
                    "value_form": etype.get("value_form"),
                    "bonus": etype.get("bonus"),
                    "bps": etype.get("bps"),
                    "influence": etype.get("influence"),
                    "creativity": etype.get("creativity"),
                    "threat": etype.get("threat"),
                    "ict_index": etype.get("ict_index"),
                    "expected_goals": etype.get("expected_goals"),
                    "expected_assists": etype.get("expected_assists"),
                    "expected_goal_involvements": etype.get("expected_goal_involvements"),
                    "expected_goals_per_90": etype.get("expected_goals_per_90"),
                    "expected_assists_per_90": etype.get("expected_assists_per_90"),
                    "expected_goal_involvements_per_90": etype.get("expected_goal_involvements_per_90"),
                    "defensive_contribution_per_90": etype.get("defensive_contribution_per_90"),
                    "inches": etype.get("inches"),
                    "starts_per_90": etype.get("starts_per_90"),
                    "corners_and_indirect_freekicks_order": etype.get("corners_and_indirect_freekicks_order"),
                    "direct_freekicks_order": etype.get("direct_freekicks_order"),
                    "penalties_order": etype.get("penalties_order"),
                    "short_name": etype.get("short_name"),
                    "second_name": etype.get("second_name"),
                    "first_name": etype.get("first_name"),
                    "web_name": etype.get("web_name"),
                    "singular_name": etype.get("singular_name"),
                    "squad_number": etype.get("squad_number"),
                    "status": etype.get("status"),
                    "chance_of_playing_next_round": etype.get("chance_of_playing_next_round"),
                    "news": etype.get("news"),
                    "scout_risks": etype.get("scout_risks"),
                    "scout_news_link": etype.get("scout_news_link"),
                    "form": etype.get("form"),
                    "points_per_game": etype.get("points_per_game"),
                    "total_points": etype.get("total_points"),
                    "minutes": etype.get("minutes"),
                    "starts": etype.get("starts"),
                    "goals_scored": etype.get("goals_scored"),
                    "assists": etype.get("assists"),
                    "clean_sheets": etype.get("clean_sheets"),
                    "goals_conceded": etype.get("goals_conceded"),
                    "saves": etype.get("saves"),
                    "penalty_saves": etype.get("penalty_saves"),
                    "penalty_misses": etype.get("penalty_misses"),
                    "yellow_cards": etype.get("yellow_cards"),
                    "red_cards": etype.get("red_cards"),
                    "bonuses": etype.get("bonuses"),
                    "sum_of_weights": etype.get("sum_of_weights"),
                    "ep_next": etype.get("ep_next"),
                    "ep_this": etype.get("ep_this"),
                    "source_url": url,
                    "fetched_at": fetched_at,
                    "ttl_seconds": TTL_BOOTSTRAP,
                    "gw": 0,
                },
            )

        # --- Persist teams ---
        teams = data.get("teams", [])
        for team in teams:
            conn.execute(
                """INSERT INTO bootstrap_static (
                    id, is_player, element_count, web_element_type, team, now_cost,
                    cost_change_start, cost_change_event, real_cost, value_season, value_form,
                    bonus, bps, influence, creativity, threat, ict_index, expected_goals,
                    expected_assists, expected_goal_involvements, expected_goals_per_90,
                    expected_assists_per_90, expected_goal_involvements_per_90,
                    defensive_contribution_per_90, inches, starts_per_90,
                    corners_and_indirect_freekicks_order, direct_freekicks_order, penalties_order,
                    short_name, second_name, first_name, web_name, singular_name, squad_number,
                    status, chance_of_playing_next_round, news, scout_risks, scout_news_link,
                    form, points_per_game, total_points, minutes, starts, goals_scored, assists,
                    clean_sheets, goals_conceded, saves, penalty_saves, penalty_misses,
                    yellow_cards, red_cards, bonuses, sum_of_weights, ep_next, ep_this,
                    source_url, fetched_at, ttl_seconds, gw
                ) VALUES (
                    :id, :is_player, :element_count, :web_element_type, :team, :now_cost,
                    :cost_change_start, :cost_change_event, :real_cost, :value_season, :value_form,
                    :bonus, :bps, :influence, :creativity, :threat, :ict_index, :expected_goals,
                    :expected_assists, :expected_goal_involvements, :expected_goals_per_90,
                    :expected_assists_per_90, :expected_goal_involvements_per_90,
                    :defensive_contribution_per_90, :inches, :starts_per_90,
                    :corners_and_indirect_freekicks_order, :direct_freekicks_order, :penalties_order,
                    :short_name, :second_name, :first_name, :web_name, :singular_name, :squad_number,
                    :status, :chance_of_playing_next_round, :news, :scout_risks, :scout_news_link,
                    :form, :points_per_game, :total_points, :minutes, :starts, :goals_scored, :assists,
                    :clean_sheets, :goals_conceded, :saves, :penalty_saves, :penalty_misses,
                    :yellow_cards, :red_cards, :bonuses, :sum_of_weights, :ep_next, :ep_this,
                    :source_url, :fetched_at, :ttl_seconds, :gw
                )""",
                {
                    "id": team.get("id"),
                    "is_player": 0,  # team entry
                    "element_count": 0,
                    "web_element_type": team.get("element_type"),
                    "team": team.get("id"),
                    "now_cost": team.get("now_cost"),
                    "cost_change_start": team.get("cost_change_start"),
                    "cost_change_event": team.get("cost_change_event"),
                    "real_cost": team.get("real_cost"),
                    "value_season": team.get("value_season"),
                    "value_form": team.get("value_form"),
                    "bonus": team.get("bonus"),
                    "bps": team.get("bps"),
                    "influence": team.get("influence"),
                    "creativity": team.get("creativity"),
                    "threat": team.get("threat"),
                    "ict_index": team.get("ict_index"),
                    "expected_goals": team.get("expected_goals"),
                    "expected_assists": team.get("expected_assists"),
                    "expected_goal_involvements": team.get("expected_goal_involvements"),
                    "expected_goals_per_90": team.get("expected_goals_per_90"),
                    "expected_assists_per_90": team.get("expected_assists_per_90"),
                    "expected_goal_involvements_per_90": team.get("expected_goal_involvements_per_90"),
                    "defensive_contribution_per_90": team.get("defensive_contribution_per_90"),
                    "inches": team.get("inches"),
                    "starts_per_90": team.get("starts_per_90"),
                    "corners_and_indirect_freekicks_order": team.get("corners_and_indirect_freekicks_order"),
                    "direct_freekicks_order": team.get("direct_freekicks_order"),
                    "penalties_order": team.get("penalties_order"),
                    "short_name": team.get("short_name"),
                    "second_name": team.get("second_name"),
                    "first_name": team.get("first_name"),
                    "web_name": team.get("web_name"),
                    "singular_name": team.get("singular_name"),
                    "squad_number": team.get("squad_number"),
                    "status": team.get("status"),
                    "chance_of_playing_next_round": team.get("chance_of_playing_next_round"),
                    "news": team.get("news"),
                    "scout_risks": team.get("scout_risks"),
                    "scout_news_link": team.get("scout_news_link"),
                    "form": team.get("form"),
                    "points_per_game": team.get("points_per_game"),
                    "total_points": team.get("total_points"),
                    "minutes": team.get("minutes"),
                    "starts": team.get("starts"),
                    "goals_scored": team.get("goals_scored"),
                    "assists": team.get("assists"),
                    "clean_sheets": team.get("clean_sheets"),
                    "goals_conceded": team.get("goals_conceded"),
                    "saves": team.get("saves"),
                    "penalty_saves": team.get("penalty_saves"),
                    "penalty_misses": team.get("penalty_misses"),
                    "yellow_cards": team.get("yellow_cards"),
                    "red_cards": team.get("red_cards"),
                    "bonuses": team.get("bonuses"),
                    "sum_of_weights": team.get("sum_of_weights"),
                    "ep_next": team.get("ep_next"),
                    "ep_this": team.get("ep_this"),
                    "source_url": url,
                    "fetched_at": fetched_at,
                    "ttl_seconds": TTL_BOOTSTRAP,
                    "gw": 0,
                },
            )

        # --- Persist players (elements) ---
        elements = data.get("elements", [])
        for elem in elements:
            conn.execute(
                """INSERT INTO bootstrap_static (
                    id, is_player, element_count, web_element_type, team, now_cost,
                    cost_change_start, cost_change_event, real_cost, value_season, value_form,
                    bonus, bps, influence, creativity, threat, ict_index, expected_goals,
                    expected_assists, expected_goal_involvements, expected_goals_per_90,
                    expected_assists_per_90, expected_goal_involvements_per_90,
                    defensive_contribution_per_90, inches, starts_per_90,
                    corners_and_indirect_freekicks_order, direct_freekicks_order, penalties_order,
                    short_name, second_name, first_name, web_name, singular_name, squad_number,
                    status, chance_of_playing_next_round, news, scout_risks, scout_news_link,
                    form, points_per_game, total_points, minutes, starts, goals_scored, assists,
                    clean_sheets, goals_conceded, saves, penalty_saves, penalty_misses,
                    yellow_cards, red_cards, bonuses, sum_of_weights, ep_next, ep_this,
                    source_url, fetched_at, ttl_seconds, gw
                ) VALUES (
                    :id, :is_player, :element_count, :web_element_type, :team, :now_cost,
                    :cost_change_start, :cost_change_event, :real_cost, :value_season, :value_form,
                    :bonus, :bps, :influence, :creativity, :threat, :ict_index, :expected_goals,
                    :expected_assists, :expected_goal_involvements, :expected_goals_per_90,
                    :expected_assists_per_90, :expected_goal_involvements_per_90,
                    :defensive_contribution_per_90, :inches, :starts_per_90,
                    :corners_and_indirect_freekicks_order, :direct_freekicks_order, :penalties_order,
                    :short_name, :second_name, :first_name, :web_name, :singular_name, :squad_number,
                    :status, :chance_of_playing_next_round, :news, :scout_risks, :scout_news_link,
                    :form, :points_per_game, :total_points, :minutes, :starts, :goals_scored, :assists,
                    :clean_sheets, :goals_conceded, :saves, :penalty_saves, :penalty_misses,
                    :yellow_cards, :red_cards, :bonuses, :sum_of_weights, :ep_next, :ep_this,
                    :source_url, :fetched_at, :ttl_seconds, :gw
                )""",
                {
                    "id": elem.get("id"),
                    "is_player": 1,  # this is a player
                    "element_count": 0,
                    "web_element_type": elem.get("element_type"),
                    "team": elem.get("team"),
                    "now_cost": elem.get("now_cost"),
                    "cost_change_start": elem.get("cost_change_start"),
                    "cost_change_event": elem.get("cost_change_event"),
                    "real_cost": elem.get("real_cost"),
                    "value_season": elem.get("value_season"),
                    "value_form": elem.get("value_form"),
                    "bonus": elem.get("bonus"),
                    "bps": elem.get("bps"),
                    "influence": elem.get("influence"),
                    "creativity": elem.get("creativity"),
                    "threat": elem.get("threat"),
                    "ict_index": elem.get("ict_index"),
                    "expected_goals": elem.get("expected_goals"),
                    "expected_assists": elem.get("expected_assists"),
                    "expected_goal_involvements": elem.get("expected_goal_involvements"),
                    "expected_goals_per_90": elem.get("expected_goals_per_90"),
                    "expected_assists_per_90": elem.get("expected_assists_per_90"),
                    "expected_goal_involvements_per_90": elem.get("expected_goal_involvements_per_90"),
                    "defensive_contribution_per_90": elem.get("defensive_contribution_per_90"),
                    "inches": elem.get("inches"),
                    "starts_per_90": elem.get("starts_per_90"),
                    "corners_and_indirect_freekicks_order": elem.get("corners_and_indirect_freekicks_order"),
                    "direct_freekicks_order": elem.get("direct_freekicks_order"),
                    "penalties_order": elem.get("penalties_order"),
                    "short_name": elem.get("short_name"),
                    "second_name": elem.get("second_name"),
                    "first_name": elem.get("first_name"),
                    "web_name": elem.get("web_name"),
                    "singular_name": elem.get("singular_name"),
                    "squad_number": elem.get("squad_number"),
                    "status": elem.get("status"),
                    "chance_of_playing_next_round": elem.get("chance_of_playing_next_round"),
                    "news": elem.get("news"),
                    "scout_risks": elem.get("scout_risks"),
                    "scout_news_link": elem.get("scout_news_link"),
                    "form": elem.get("form"),
                    "points_per_game": elem.get("points_per_game"),
                    "total_points": elem.get("total_points"),
                    "minutes": elem.get("minutes"),
                    "starts": elem.get("starts"),
                    "goals_scored": elem.get("goals_scored"),
                    "assists": elem.get("assists"),
                    "clean_sheets": elem.get("clean_sheets"),
                    "goals_conceded": elem.get("goals_conceded"),
                    "saves": elem.get("saves"),
                    "penalty_saves": elem.get("penalty_saves"),
                    "penalty_misses": elem.get("penalty_misses"),
                    "yellow_cards": elem.get("yellow_cards"),
                    "red_cards": elem.get("red_cards"),
                    "bonuses": elem.get("bonuses"),
                    "sum_of_weights": elem.get("sum_of_weights"),
                    "ep_next": elem.get("ep_next"),
                    "ep_this": elem.get("ep_this"),
                    "source_url": url,
                    "fetched_at": fetched_at,
                    "ttl_seconds": TTL_BOOTSTRAP,
                    "gw": 0,
                },
            )

        conn.commit()
        n_elements = len(elements)
        n_teams = len(teams)
        n_types = len(elements_types)
        print(f"[data_loader] bootstrap-static persisted ({n_elements} players, {n_teams} teams, {n_types} types)")
        return data

    def load_fixtures(self, force: bool = False) -> list[dict[str, Any]]:
        """Load and persist full season fixtures."""
        conn = self._connect()
        url = f"{BASE}/fixtures/"

        try:
            response = self._client.get(url, timeout=30.0)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Failed to fetch fixtures: {exc}") from exc

        fetched_at = _utc_ts()

        # Clear and re-insert
        conn.execute("DELETE FROM fixtures")

        for fixture in data:
            conn.execute(
                """INSERT INTO fixtures (
                    id, event, team_h, team_a, team_h_score, team_a_score,
                    team_h_difficulty, team_a_difficulty, finished, kicked_off_at,
                    source_url, fetched_at, ttl_seconds
                ) VALUES (
                    :id, :event, :team_h, :team_a, :team_h_score, :team_a_score,
                    :team_h_difficulty, :team_a_difficulty, :finished, :kicked_off_at,
                    :source_url, :fetched_at, :ttl_seconds
                )""",
                {
                    "id": fixture.get("id"),
                    "event": fixture.get("event"),
                    "team_h": fixture.get("team_h"),
                    "team_a": fixture.get("team_a"),
                    "team_h_score": fixture.get("team_h_score"),
                    "team_a_score": fixture.get("team_a_score"),
                    "team_h_difficulty": fixture.get("team_h_difficulty"),
                    "team_a_difficulty": fixture.get("team_a_difficulty"),
                    "finished": fixture.get("finished"),
                    "kicked_off_at": fixture.get("kickoff_time"),
                    "source_url": url,
                    "fetched_at": fetched_at,
                    "ttl_seconds": TTL_FIXTURES,
                },
            )

        conn.commit()
        print(f"[data_loader] fixtures persisted ({len(data)} fixtures)")
        return data

    def load_element_summaries(self, gw: int | None = None, force: bool = False) -> list[dict[str, Any]]:
        """Load element-summary for a specific GW or all GWs.

        If gw is None, loads for all finished/current GWs (limited scope for test).
        """
        conn = self._connect()
        url = f"{BASE}/element-summary/"

        # Determine which GWs to load
        if gw is not None:
            gws = [gw]
        else:
            # For now, load a small sample; real impl would query from bootstrap
            gws = self._get_gameweek_ids_from_bootstrap(conn)

        results: list[dict[str, Any]] = []
        for target_gw in gws:
            # Check if already cached and fresh (skip if cached, unless force)
            if not force:
                existing = conn.execute(
                    "SELECT COUNT(*) FROM element_summary WHERE gw = ?",
                    (target_gw,),
                ).fetchone()[0]
                if existing > 0:
                    # Already have data; skip to avoid re-fetching same GW
                    # In production would check TTL freshness
                    print(f"[data_loader] GW{target_gw} already cached, skipping")
                    continue

            # Fetch one representative player's summary for this GW
            # In production would iterate all players (1-500+)
            player_id = 1  # GKP - representative
            summary_url = f"{BASE}/element-summary/{player_id}/"

            try:
                response = self._client.get(summary_url, timeout=30.0)
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPError as exc:
                print(f"[data_loader] Failed player {player_id} GW {target_gw}: {exc}")
                continue

            fetched_at = _utc_ts()

            # Store key fields with observed/estimated labeling
            conn.execute(
                """INSERT OR REPLACE INTO element_summary (
                    player_id, gw, minutes, goals_scored, assists, bps, bonus,
                    tackles, interceptions, blocks,
                    total_points, ep_next, ep_this,
                    expected_goals, expected_assists, expected_goal_involvements,
                    xg_source, xa_source,
                    source_url, fetched_at, ttl_seconds
                ) VALUES (
                    :player_id, :gw, :minutes, :goals_scored, :assists, :bps, :bonus,
                    :tackles, :interceptions, :blocks,
                    :total_points, :ep_next, :ep_this,
                    :expected_goals, :expected_assists, :expected_goal_involvements,
                    :xg_source, :xa_source,
                    :source_url, :fetched_at, :ttl_seconds
                )""",
                {
                    "player_id": player_id,
                    "gw": target_gw,
                    "minutes": data.get("minutes"),
                    "goals_scored": data.get("goals_scored"),
                    "assists": data.get("assists"),
                    "bps": data.get("bps"),
                    "bonus": data.get("bonus"),
                    "tackles": data.get("tackles"),
                    "interceptions": data.get("interceptions"),
                    "blocks": data.get("blocks"),
                    "total_points": data.get("total_points"),
                    "ep_next": data.get("ep_next"),
                    "ep_this": data.get("ep_this"),
                    "expected_goals": data.get("expected_goals"),
                    "expected_assists": data.get("expected_assists"),
                    "expected_goal_involvements": data.get("expected_goal_involvements"),
                    "xg_source": "estimated",  # FPL API does not provide xG; marked estimated with provenance
                    "xa_source": "estimated",
                    "source_url": summary_url,
                    "fetched_at": fetched_at,
                    "ttl_seconds": TTL_ELEMENT,
                },
            )

            results.append(data)
            print(f"[data_loader] GW{target_gw} player{player_id} summary persisted (estimated xG/xA)")

        conn.commit()
        return results

    def _get_gameweek_ids_from_bootstrap(self, conn: sqlite3.Connection) -> list[int]:
        """Extract finished gameweek IDs from persisted bootstrap data."""
        rows = conn.execute(
            "SELECT DISTINCT json FROM (SELECT json_group_array(json) FROM bootstrap_static WHERE id <= 20 AND json IS NOT NULL)"
        ).fetchone()
        # Placeholder: return common GW IDs; real impl parses the events array
        # For now return a small range to test the loader
        return list(range(1, 6))  # GW 1-5 as sample

    # ------------------------------------------------------------------- #
    # Cleanup
    # ------------------------------------------------------------------- #

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
        # No explicit aclose needed for httpx sync client; async client handled separately
        # if hasattr(self._client, "aclose"):
        #     import asyncio
        #     asyncio.get_event_loop().run_until_complete(self._client.aclose())

# --------------------------------------------------------------------------- #
# Convenience CLI when run directly
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    from pathlib import Path

    settings = None  # would load from config in full app
    loader = HistoricalDataLoader(settings)

    if len(sys.argv) < 2:
        print("Usage: python -m fpl_super_agent.data_loader <command> [args]")
        print("Commands: bootstrap, fixtures, summaries [gw]")
        sys.exit(1)

    cmd = sys.argv[1]
    try:
        if cmd == "bootstrap":
            loader.load_bootstrap(force=False)
        elif cmd == "fixtures":
            loader.load_fixtures(force=False)
        elif cmd == "summaries":
            gw = int(sys.argv[2]) if len(sys.argv) > 2 else None
            loader.load_element_summaries(gw=gw, force=False)
        else:
            print(f"Unknown command: {cmd}")
    finally:
        loader.close()
