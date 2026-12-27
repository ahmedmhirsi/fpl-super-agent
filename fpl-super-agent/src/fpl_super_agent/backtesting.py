"""Historical backtesting engine with strict temporal separation.

Data-integrity rules
--------------------
* **Actual results** come from ``element_summary`` (one row per player and
  Gameweek).  They are used only as targets/metrics, never as model inputs for
  the same Gameweek.
* **Prediction features** come exclusively from ``predeadline_snapshots`` whose
  ``captured_at`` is strictly before the Gameweek ``deadline_at``.  Rows with
  missing timestamps or ``captured_at >= deadline_at`` are rejected and counted
  as look-ahead leakage.
* **Walk-forward validation**: for every target Gameweek, calibration and
  minutes models are fitted only on observations from earlier Gameweeks
  (``gw < target_gw``).  No future row is used to predict an earlier Gameweek.
* **No fabricated data or metrics**: missing snapshots produce an honest
  result with ``mae``/``rmse`` set to ``None`` and a warning instead of
  synthetic accuracy numbers.  Synthetic fixtures are allowed only when rows
  are explicitly labelled with a ``synthetic://`` source URL, and such results
  are flagged as synthetic.
* **Scope limitations**: transfer/chip simulations require manager squad and
  transfer history that is not present in this dataset, so those metrics are
  explicitly reported as unavailable rather than invented.

The engine uses the existing :class:`PredictionEngine`,
:class:`ExpectedPointsBaseline`, and :class:`MinutesModel` implementations;
it does not duplicate prediction logic.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import load_settings
from .data_loader import _provenance, _utc_ts
from .decision_framework import DecisionFramework
from .expected_points import ExpectedPointsBaseline
from .minutes_model import MinutesModel
from .optimizer import SquadOptimizer
from .prediction_engine import PredictionEngine


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _as_timestamp(value: Any) -> int | None:
    """Parse epoch seconds or an ISO-8601 datetime into integer UTC seconds."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return None
        return int(float(value))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(float(text))
        except ValueError:
            pass
        try:
            iso = text.replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            return None
    return None


def _source_kind(source_url: Any) -> str:
    if not isinstance(source_url, str) or not source_url.strip():
        return "unknown"
    lowered = source_url.strip().lower()
    if lowered.startswith("synthetic://") or lowered.startswith("synthetic:"):
        return "synthetic"
    return "historical"


def _is_present(row: Dict[str, Any], *keys: str) -> bool:
    return any(key in row and row[key] is not None for key in keys)


def _first_value(row: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _normalise_position(value: Any) -> int:
    mapping = {
        "GKP": 1,
        "GK": 1,
        "GOALKEEPER": 1,
        "DEF": 2,
        "DEFENDER": 2,
        "MID": 3,
        "MIDFIELDER": 3,
        "FWD": 4,
        "FORWARD": 4,
    }
    if isinstance(value, str):
        key = value.strip().upper()
        if key in mapping:
            return mapping[key]
        value = _as_int(value)
    number = _as_int(value)
    return number if number in (1, 2, 3, 4) else 3


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _error_metrics(
    predicted: Sequence[float], actual: Sequence[float]
) -> Tuple[float | None, float | None]:
    if not predicted or len(predicted) != len(actual):
        return None, None
    pred = np.asarray(predicted, dtype=float)
    act = np.asarray(actual, dtype=float)
    mae = float(np.mean(np.abs(pred - act)))
    rmse = float(np.sqrt(np.mean((pred - act) ** 2)))
    return mae, rmse


# --------------------------------------------------------------------------- #
# Backtest Result
# --------------------------------------------------------------------------- #


@dataclass
class BacktestResult:
    """Result of a genuine, provenance-aware backtest."""

    start_gameweek: int
    end_gameweek: int
    n_gameweeks: int

    predicted_points: float
    actual_points: float
    mae: float | None
    rmse: float | None

    baseline_comparisons: Dict[str, Any]
    captaincy_performance: Dict[str, Any]
    transfer_performance: Dict[str, Any]
    chip_performance: Dict[str, Any]

    total_simulated_points: float
    actual_total_points: float
    net_benefit: float | None

    random_seed: int
    trained_at: int

    n_predictions: int = 0
    data_kind: str = "unavailable"  # historical | synthetic | mixed | unavailable
    leakage_rejected: int = 0
    missing_actuals: int = 0
    missing_snapshots: int = 0
    warnings: List[str] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)
    gameweek_details: List[Dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Historical Data Sampler
# --------------------------------------------------------------------------- #


class HistoricalDataSampler:
    """Read historical FPL data and validated pre-deadline snapshots.

    All read methods are deterministic and network-free.  ``sample_gameweek``
    reads only real rows stored in SQLite; synthetic data is available solely
    through the explicitly labelled ``synthetic_gameweek`` helper.
    """

    def __init__(self, db_path: str | Path | None = None, settings=None) -> None:
        self.settings = settings or load_settings()
        self.db_path = (
            Path(db_path)
            if db_path is not None
            else self.settings.cache_dir / "fpl_history.db"
        )
        self._cache: Dict[int, Dict[int, Dict[str, Any]]] = {}

    # ------------------------------------------------------------------- #
    # SQLite helpers
    # ------------------------------------------------------------------- #

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (table,)
        ).fetchone()
        return row is not None

    @staticmethod
    def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
        try:
            return {
                row[1]
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
        except sqlite3.Error:
            return set()

    def _read_actual_rows(
        self,
        conn: sqlite3.Connection,
        where_sql: str,
        params: Sequence[Any],
    ) -> List[Dict[str, Any]]:
        if not self._table_exists(conn, "element_summary"):
            return []
        cols = self._table_columns(conn, "element_summary")
        if not {"player_id", "gw"}.issubset(cols):
            return []

        try:
            raw_rows = conn.execute(
                f"SELECT * FROM element_summary WHERE {where_sql} ORDER BY gw, player_id",
                tuple(params),
            ).fetchall()
        except sqlite3.Error:
            return []

        bootstrap_positions: Dict[int, int] = {}
        if self._table_exists(conn, "bootstrap_static"):
            boot_cols = self._table_columns(conn, "bootstrap_static")
            if {"id", "web_element_type"}.issubset(boot_cols):
                try:
                    for row in conn.execute(
                        "SELECT id, web_element_type FROM bootstrap_static "
                        "WHERE is_player = 1 AND web_element_type IS NOT NULL"
                    ).fetchall():
                        pid = _as_int(row["id"])
                        if pid is not None:
                            bootstrap_positions[pid] = _normalise_position(
                                row["web_element_type"]
                            )
                except sqlite3.Error:
                    pass

        results: List[Dict[str, Any]] = []
        for raw in raw_rows:
            row = dict(raw)
            pid = _as_int(row.get("player_id"))
            gw = _as_int(row.get("gw"))
            if pid is None or gw is None:
                continue
            source_url = row.get("source_url")
            kind = _source_kind(source_url)
            results.append(
                {
                    "player_id": pid,
                    "gw": gw,
                    "total_points": _as_float(row.get("total_points")),
                    "minutes": _as_float(row.get("minutes")),
                    "goals_scored": _as_float(row.get("goals_scored")),
                    "assists": _as_float(row.get("assists")),
                    "bps": _as_float(row.get("bps")),
                    "bonus": _as_float(row.get("bonus")),
                    "tackles": _as_float(row.get("tackles")),
                    "interceptions": _as_float(row.get("interceptions")),
                    "blocks": _as_float(row.get("blocks")),
                    "expected_goals": _as_float(row.get("expected_goals")),
                    "expected_assists": _as_float(row.get("expected_assists")),
                    "expected_goal_involvements": _as_float(
                        row.get("expected_goal_involvements")
                    ),
                    "element_type": _normalise_position(
                        row.get("element_type")
                        if row.get("element_type") is not None
                        else bootstrap_positions.get(pid, 3)
                    ),
                    "xg_source": row.get("xg_source"),
                    "xa_source": row.get("xa_source"),
                    "source_url": source_url,
                    "fetched_at": row.get("fetched_at"),
                    "ttl_seconds": row.get("ttl_seconds"),
                    "is_synthetic": kind == "synthetic",
                    "data_kind": kind,
                }
            )
        return results

    def _read_snapshot_rows(
        self,
        conn: sqlite3.Connection,
        where_sql: str,
        params: Sequence[Any],
    ) -> List[Dict[str, Any]]:
        if not self._table_exists(conn, "predeadline_snapshots"):
            return []
        cols = self._table_columns(conn, "predeadline_snapshots")
        if not {"player_id", "gw"}.issubset(cols):
            return []
        try:
            raw_rows = conn.execute(
                f"SELECT * FROM predeadline_snapshots WHERE {where_sql} "
                "ORDER BY gw, player_id, captured_at DESC",
                tuple(params),
            ).fetchall()
        except sqlite3.Error:
            return []
        return [dict(row) for row in raw_rows]

    # ------------------------------------------------------------------- #
    # Actual results
    # ------------------------------------------------------------------- #

    def sample_gameweek(
        self, gw: int, player_ids: Sequence[int] | None = None
    ) -> List[Dict[str, Any]]:
        """Return actual historical rows for ``gw`` from SQLite.

        Returns an empty list when the database/table/rows are missing.  It
        never invents data.  Use :meth:`synthetic_gameweek` for an explicitly
        labelled synthetic fixture.
        """
        target_gw = _as_int(gw)
        if target_gw is None or not self.db_path.exists():
            return []
        wanted = None
        if player_ids is not None:
            wanted = {_as_int(pid) for pid in player_ids}
            wanted.discard(None)
            if not wanted:
                return []

        conn = self._connect()
        try:
            rows = self._read_actual_rows(conn, "gw = ?", (target_gw,))
        finally:
            conn.close()
        if wanted is not None:
            rows = [row for row in rows if row["player_id"] in wanted]
        rows.sort(key=lambda row: (row["player_id"], row["gw"]))
        return rows

    def sample_player_history(
        self, player_id: int, gw_range: Iterable[int]
    ) -> List[Dict[str, Any]]:
        """Return stored actual rows for one player across ``gw_range``."""
        pid = _as_int(player_id)
        if pid is None:
            return []
        rows: List[Dict[str, Any]] = []
        for gw in sorted({_as_int(g) for g in gw_range if _as_int(g) is not None}):
            rows.extend(self.sample_gameweek(gw, [pid]))
        rows.sort(key=lambda row: (row["gw"], row["player_id"]))
        return rows

    def load_actuals_before(
        self, gw: int, player_ids: Sequence[int] | None = None
    ) -> List[Dict[str, Any]]:
        """Return actual rows from Gameweeks strictly earlier than ``gw``."""
        target_gw = _as_int(gw)
        if target_gw is None or not self.db_path.exists():
            return []
        wanted = None
        if player_ids is not None:
            wanted = {_as_int(pid) for pid in player_ids}
            wanted.discard(None)
            if not wanted:
                return []
        conn = self._connect()
        try:
            rows = self._read_actual_rows(conn, "gw < ?", (target_gw,))
        finally:
            conn.close()
        if wanted is not None:
            rows = [row for row in rows if row["player_id"] in wanted]
        rows.sort(key=lambda row: (row["player_id"], row["gw"]))
        return rows

    # ------------------------------------------------------------------- #
    # Pre-deadline snapshots
    # ------------------------------------------------------------------- #

    def load_predeadline_snapshots(
        self, gw: int, player_ids: Sequence[int] | None = None
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Load validated pre-deadline snapshots for one Gameweek.

        Returns ``(valid_rows, rejected_count)``.  A snapshot is valid only
        when both timestamps exist and ``captured_at < deadline_at``.  If a
        player has several valid captures, the latest pre-deadline capture is
        used.  Any row failing the timestamp check is counted as look-ahead
        leakage and excluded.
        """
        target_gw = _as_int(gw)
        if target_gw is None or not self.db_path.exists():
            return [], 0
        wanted = None
        if player_ids is not None:
            wanted = {_as_int(pid) for pid in player_ids}
            wanted.discard(None)
            if not wanted:
                return [], 0

        conn = self._connect()
        try:
            raw_rows = self._read_snapshot_rows(conn, "gw = ?", (target_gw,))
        finally:
            conn.close()

        rejected = 0
        candidates: Dict[int, Dict[str, Any]] = {}
        for raw in raw_rows:
            pid = _as_int(raw.get("player_id"))
            if pid is None:
                rejected += 1
                continue
            if wanted is not None and pid not in wanted:
                continue
            captured_at = _as_timestamp(
                _first_value(raw, "captured_at", "capture_time", "snapshot_at")
            )
            deadline_at = _as_timestamp(
                _first_value(raw, "deadline_at", "deadline", "deadline_epoch")
            )
            if (
                captured_at is None
                or deadline_at is None
                or captured_at >= deadline_at
            ):
                rejected += 1
                continue

            source_url = raw.get("source_url")
            kind = _source_kind(source_url)
            position = _normalise_position(
                _first_value(raw, "position", "element_type", "web_element_type")
            )
            previous_minutes = _as_float(
                _first_value(raw, "previous_minutes", "minutes", "recent_minutes")
            )
            ep_next = _as_float(
                _first_value(raw, "ep_next", "expected_points", "ep")
            )
            ep_this = _as_float(_first_value(raw, "ep_this", "ep"))
            form = _as_float(_first_value(raw, "form"))
            xg = _as_float(
                _first_value(raw, "xg", "expected_goals", "expected_goals_per_90")
            )
            normalised = {
                "player_id": pid,
                "gw": target_gw,
                "captured_at": captured_at,
                "deadline_at": deadline_at,
                "ep_next": ep_next,
                "ep_this": ep_this,
                "form": form,
                "xg": xg,
                "previous_minutes": previous_minutes,
                "position": position,
                "fixture_difficulty": _as_float(
                    _first_value(raw, "fixture_difficulty", "difficulty")
                )
                if _first_value(raw, "fixture_difficulty", "difficulty") is not None
                else 3.0,
                "p_playing_any": _as_float(
                    _first_value(raw, "p_playing_any", "chance_of_playing_next_round")
                ),
                "player_name": _first_value(raw, "player_name", "name", "web_name"),
                "source_url": source_url,
                "fetched_at": raw.get("fetched_at"),
                "ttl_seconds": raw.get("ttl_seconds"),
                "is_synthetic": kind == "synthetic",
                "data_kind": kind,
                "has_provenance": bool(source_url),
            }
            existing = candidates.get(pid)
            if existing is None or captured_at > existing["captured_at"]:
                candidates[pid] = normalised

        rows = sorted(candidates.values(), key=lambda row: row["player_id"])
        return rows, rejected

    def sample_predeadline_snapshots(
        self, gw: int, player_ids: Sequence[int] | None = None
    ) -> List[Dict[str, Any]]:
        """Convenience wrapper returning only valid pre-deadline snapshots."""
        rows, _ = self.load_predeadline_snapshots(gw, player_ids)
        return rows

    def load_observations_before(self, gw: int) -> List[Dict[str, Any]]:
        """Build walk-forward baseline observations from Gameweeks < ``gw``.

        Only pre-deadline snapshots joined to actual results are returned.
        """
        target_gw = _as_int(gw)
        if target_gw is None or not self.db_path.exists():
            return []

        conn = self._connect()
        try:
            raw_snapshots = self._read_snapshot_rows(conn, "gw < ?", (target_gw,))
            raw_actuals = self._read_actual_rows(conn, "gw < ?", (target_gw,))
        finally:
            conn.close()

        actual_by_key: Dict[Tuple[int, int], float] = {}
        for actual in raw_actuals:
            if actual["total_points"] is None:
                continue
            actual_by_key[(actual["player_id"], actual["gw"])] = float(
                actual["total_points"]
            )

        observations: List[Dict[str, Any]] = []
        for raw in raw_snapshots:
            pid = _as_int(raw.get("player_id"))
            snap_gw = _as_int(raw.get("gw"))
            if pid is None or snap_gw is None:
                continue
            captured_at = _as_timestamp(
                _first_value(raw, "captured_at", "capture_time", "snapshot_at")
            )
            deadline_at = _as_timestamp(
                _first_value(raw, "deadline_at", "deadline", "deadline_epoch")
            )
            if (
                captured_at is None
                or deadline_at is None
                or captured_at >= deadline_at
            ):
                continue
            actual_points = actual_by_key.get((pid, snap_gw))
            ep_next = _as_float(_first_value(raw, "ep_next", "expected_points", "ep"))
            if actual_points is None or ep_next is None:
                continue
            observations.append(
                {
                    "player_id": pid,
                    "gw": snap_gw,
                    "ep_next": ep_next,
                    "actual_points": actual_points,
                    "source_url": raw.get("source_url"),
                    "fetched_at": raw.get("fetched_at"),
                    "ttl_seconds": raw.get("ttl_seconds"),
                    "captured_at": captured_at,
                    "deadline_at": deadline_at,
                }
            )
        observations.sort(key=lambda row: (row["gw"], row["player_id"]))
        return observations

    def available_gameweeks(self) -> List[int]:
        """Return sorted Gameweeks present in actuals or snapshot tables."""
        if not self.db_path.exists():
            return []
        conn = self._connect()
        try:
            gws: set[int] = set()
            for table in ("element_summary", "predeadline_snapshots"):
                if not self._table_exists(conn, table):
                    continue
                cols = self._table_columns(conn, table)
                if "gw" not in cols:
                    continue
                try:
                    for row in conn.execute(f"SELECT DISTINCT gw FROM {table}"):
                        gw = _as_int(row[0])
                        if gw is not None:
                            gws.add(gw)
                except sqlite3.Error:
                    continue
            return sorted(gws)
        finally:
            conn.close()

    # ------------------------------------------------------------------- #
    # Explicitly labelled synthetic fixture generator
    # ------------------------------------------------------------------- #

    def _synthetic_gameweek_data(
        self, gw: int, player_ids: Sequence[int] | None = None
    ) -> List[Dict[str, Any]]:
        """Deterministic synthetic fixture rows, explicitly labelled.

        This helper is *never* used by ``sample_gameweek`` or backtest metrics
        unless a caller explicitly asks for synthetic test data and writes it
        to SQLite with the returned ``synthetic://`` provenance.
        """
        target_gw = _as_int(gw) or 1
        ids = (
            [_as_int(pid) for pid in player_ids if _as_int(pid) is not None]
            if player_ids is not None
            else [1, 2, 3, 4, 5]
        )
        if not ids:
            ids = [1, 2, 3, 4, 5]
        rng = np.random.default_rng(42 + target_gw)
        rows: List[Dict[str, Any]] = []
        for index, pid in enumerate(ids):
            form = 3.0 + 0.5 * math.sin(2.0 * math.pi * target_gw / 38.0 + index)
            minutes = int(np.clip(rng.normal(70.0, 15.0), 0, 90))
            expected_goals = max(0.0, rng.normal(0.2, 0.1) * minutes / 90.0)
            expected_assists = max(0.0, rng.normal(0.1, 0.05) * minutes / 90.0)
            total_points = int(
                round(max(0.0, rng.normal(max(0.0, form * minutes / 90.0), 2.0)))
            )
            rows.append(
                {
                    "player_id": int(pid),
                    "gw": int(target_gw),
                    "form": round(float(form), 3),
                    "minutes": minutes,
                    "goals_scored": int(round(max(0.0, expected_goals))),
                    "assists": int(round(max(0.0, expected_assists))),
                    "bps": int(round(max(0.0, rng.normal(5.0, 2.0)))),
                    "bonus": int(round(max(0.0, rng.normal(1.0, 0.5)))),
                    "tackles": int(round(max(0.0, rng.normal(1.0, 0.5)))),
                    "interceptions": int(round(max(0.0, rng.normal(0.5, 0.2)))),
                    "blocks": int(round(max(0.0, rng.normal(0.0, 0.2)))),
                    "total_points": total_points,
                    "ep_next": round(max(0.0, form * 0.8 + 0.5), 3),
                    "ep_this": round(max(0.0, form * 0.8), 3),
                    "expected_goals": round(float(expected_goals), 3),
                    "expected_assists": round(float(expected_assists), 3),
                    "expected_goal_involvements": round(
                        float(expected_goals + expected_assists), 3
                    ),
                    "xg_source": "synthetic",
                    "xa_source": "synthetic",
                    "source_url": "synthetic://backtesting-fixture",
                    "fetched_at": 0,
                    "ttl_seconds": 0,
                    "is_synthetic": True,
                    "data_kind": "synthetic",
                }
            )
        return rows

    def synthetic_gameweek(
        self, gw: int, player_ids: Sequence[int] | None = None
    ) -> List[Dict[str, Any]]:
        """Explicitly named public wrapper for synthetic test fixtures."""
        return self._synthetic_gameweek_data(gw, player_ids)


# --------------------------------------------------------------------------- #
# Backtest Engine
# --------------------------------------------------------------------------- #


class BacktestEngine:
    """Walk-forward historical backtest engine for FPL predictions."""

    def __init__(
        self,
        settings=None,
        db_path: str | Path | None = None,
        seed: int = 42,
        n_simulations: int = 200,
        baseline_min_points: int = 20,
        optimizer: SquadOptimizer | None = None,
        decision_framework: DecisionFramework | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.db_path = (
            Path(db_path)
            if db_path is not None
            else self.settings.cache_dir / "fpl_history.db"
        )
        self.sampler = HistoricalDataSampler(settings=self.settings, db_path=self.db_path)
        self.seed = int(seed)
        self.n_simulations = max(1, int(n_simulations))
        self.baseline_min_points = max(1, int(baseline_min_points))
        self.optimizer = optimizer or SquadOptimizer()
        self.decision_framework = decision_framework or DecisionFramework(
            optimizer=self.optimizer
        )
        self._trained: bool = False
        self._training_gws: List[int] = []
        self._last_start_gw: int | None = None
        self._last_end_gw: int | None = None
        self._seed = self.seed
        self._state: Dict[str, Any] = {}

    # ------------------------------------------------------------------- #
    # Initialization
    # ------------------------------------------------------------------- #

    def train(self, historical_gws: Sequence[int] | None = None) -> Dict[str, Any]:
        """Validate available historical data without network access.

        This method never fetches data.  It verifies that stored actual results
        and/or pre-deadline snapshots exist for the requested Gameweeks.  Model
        fitting itself is performed walk-forward inside
        :meth:`backtest_player_predictions`, strictly on earlier Gameweeks.
        """
        if historical_gws is None:
            gws = self.sampler.available_gameweeks()
        else:
            gws = sorted(
                {
                    int(gw)
                    for gw in historical_gws
                    if isinstance(gw, (int, float)) and int(gw) > 0
                }
            )

        actual_rows = 0
        valid_snapshots = 0
        leakage_rejected = 0
        players: set[int] = set()
        for gw in gws:
            actuals = self.sampler.sample_gameweek(gw)
            snapshots, rejected = self.sampler.load_predeadline_snapshots(gw)
            actual_rows += len(actuals)
            valid_snapshots += len(snapshots)
            leakage_rejected += rejected
            players.update(row["player_id"] for row in actuals)
            players.update(row["player_id"] for row in snapshots)

        self._training_gws = gws
        self._trained = bool(gws and (actual_rows or valid_snapshots))
        detail = (
            f"Validated {len(gws)} Gameweek(s): {actual_rows} actual row(s), "
            f"{valid_snapshots} pre-deadline snapshot(s), "
            f"{leakage_rejected} look-ahead row(s) rejected."
        )
        if not self._trained:
            detail = (
                "No stored actual results or pre-deadline snapshots found; "
                "call the data loader with historical data first."
            )
        return {
            "trained": self._trained,
            "trained_gws": list(gws),
            "n_players_sampled": len(players),
            "actual_rows": actual_rows,
            "valid_predeadline_snapshots": valid_snapshots,
            "leakage_rejected": leakage_rejected,
            "trained_at": _utc_ts(),
            "detail": detail,
        }

    # ------------------------------------------------------------------- #
    # Walk-forward backtest
    # ------------------------------------------------------------------- #

    def backtest_player_predictions(
        self,
        start_gw: int,
        end_gw: int,
        player_ids: Sequence[int] | None = None,
        strategy: str = "BALANCED",
    ) -> BacktestResult:
        """Backtest predictions using only pre-deadline features per GW.

        ``player_ids=None`` evaluates every player with both a valid
        pre-deadline snapshot and an actual result in each Gameweek.
        """
        if not self._trained:
            raise ValueError("Backtest engine not trained. Call train() first.")
        start = _as_int(start_gw)
        end = _as_int(end_gw)
        if start is None or end is None or start < 1 or end < start:
            raise ValueError("Invalid Gameweek range")

        wanted: set[int] | None = None
        if player_ids is not None:
            wanted = {_as_int(pid) for pid in player_ids}
            wanted.discard(None)
            if not wanted:
                wanted = set()

        rows: List[Dict[str, Any]] = []
        gameweek_details: List[Dict[str, Any]] = []
        leakage_total = 0
        missing_snapshots = 0
        missing_actuals = 0
        missing_features = 0
        prior_training_summary: List[Dict[str, Any]] = []

        for gw in range(start, end + 1):
            snapshots, rejected = self.sampler.load_predeadline_snapshots(gw, wanted)
            leakage_total += rejected

            actuals = self.sampler.sample_gameweek(gw, wanted)
            actual_by_pid = {
                row["player_id"]: row
                for row in actuals
                if row["total_points"] is not None
            }
            snapshot_ids = {row["player_id"] for row in snapshots}

            # Count unmatched rows honestly.  If player_ids is specified, only
            # count players inside the requested set.
            if wanted is None:
                missing_snapshots += len(set(actual_by_pid) - snapshot_ids)
                missing_actuals += len(snapshot_ids - set(actual_by_pid))
            else:
                missing_snapshots += len(set(actual_by_pid) & wanted - snapshot_ids)
                missing_actuals += len(snapshot_ids & wanted - set(actual_by_pid))

            gw_rows: List[Dict[str, Any]] = []
            if snapshots and actual_by_pid:
                # Walk-forward fit: only Gameweeks strictly earlier than gw.
                prior_actuals = self.sampler.load_actuals_before(gw)
                prior_observations = self.sampler.load_observations_before(gw)
                baseline = ExpectedPointsBaseline(
                    settings=self.settings, db_path=self.db_path
                )
                baseline_result = baseline.train(
                    min_points=self.baseline_min_points,
                    observations=prior_observations,
                )
                minutes_model = MinutesModel(baseline=baseline)
                if prior_actuals:
                    minutes_model.train(prior_actuals)

                # Pre-compute prior minutes per player (lagged, no leakage).
                prior_minutes: Dict[int, List[float]] = {}
                for actual in prior_actuals:
                    minutes = actual.get("minutes")
                    if minutes is not None:
                        prior_minutes.setdefault(actual["player_id"], []).append(
                            float(minutes)
                        )

                engine = PredictionEngine(
                    baseline=baseline,
                    minutes_model=minutes_model,
                    seed=self.seed + gw * 100003,
                )
                prior_training_summary.append(
                    {
                        "gw": gw,
                        "baseline_trained": bool(baseline_result.get("trained")),
                        "baseline_observations": int(
                            baseline_result.get("total_episodes", 0) or 0
                        ),
                        "minutes_trained": bool(minutes_model._trained),
                    }
                )

                for snapshot in snapshots:
                    pid = snapshot["player_id"]
                    actual = actual_by_pid.get(pid)
                    if actual is None:
                        continue
                    ep_next = snapshot.get("ep_next")
                    form = snapshot.get("form")
                    if ep_next is None and form is None:
                        missing_features += 1
                        continue
                    previous_minutes = snapshot.get("previous_minutes")
                    if previous_minutes is None:
                        history_minutes = prior_minutes.get(pid, [])[-5:]
                        previous_minutes = (
                            float(np.mean(history_minutes))
                            if history_minutes
                            else 0.0
                        )
                    try:
                        prediction = engine.predict_player(
                            player_id=pid,
                            form=float(form or 0.0),
                            xg=float(snapshot.get("xg") or 0.0),
                            position=_normalise_position(snapshot.get("position")),
                            previous_minutes=float(previous_minutes),
                            fixture_difficulty=float(
                                snapshot.get("fixture_difficulty") or 3.0
                            ),
                            n_simulations=self.n_simulations,
                            ep_next=float(ep_next)
                            if ep_next is not None
                            else None,
                            player_name=snapshot.get("player_name"),
                        )
                    except (TypeError, ValueError):
                        missing_features += 1
                        continue
                    predicted = _as_float(prediction.mean_points_per_gw[0])
                    actual_points = _as_float(actual.get("total_points"))
                    if predicted is None or actual_points is None:
                        missing_features += 1
                        continue

                    snap_kind = snapshot.get("data_kind", "unknown")
                    actual_kind = actual.get("data_kind", "unknown")
                    if snap_kind == "synthetic" or actual_kind == "synthetic":
                        data_kind = "synthetic"
                    elif snap_kind == "historical" and actual_kind == "historical":
                        data_kind = "historical"
                    else:
                        data_kind = "mixed"

                    row = {
                        "gw": gw,
                        "player_id": pid,
                        "predicted_points": float(predicted),
                        "actual_points": float(actual_points),
                        "ep_next": ep_next,
                        "form": form,
                        "captured_at": snapshot.get("captured_at"),
                        "deadline_at": snapshot.get("deadline_at"),
                        "snapshot_source_url": snapshot.get("source_url"),
                        "actual_source_url": actual.get("source_url"),
                        "snapshot_fetched_at": snapshot.get("fetched_at"),
                        "actual_fetched_at": actual.get("fetched_at"),
                        "data_kind": data_kind,
                        "has_provenance": bool(
                            snapshot.get("source_url") and actual.get("source_url")
                        ),
                    }
                    rows.append(row)
                    gw_rows.append(row)

            gameweek_details.append(
                {
                    "gw": gw,
                    "valid_snapshots": len(snapshots),
                    "leakage_rejected": rejected,
                    "actual_rows": len(actual_by_pid),
                    "evaluated_predictions": len(gw_rows),
                }
            )

        self._last_start_gw = start
        self._last_end_gw = end
        self._seed = self.seed

        return self._build_result(
            start=start,
            end=end,
            rows=rows,
            gameweek_details=gameweek_details,
            leakage_rejected=leakage_total,
            missing_actuals=missing_actuals,
            missing_snapshots=missing_snapshots,
            missing_features=missing_features,
            prior_training_summary=prior_training_summary,
            strategy=strategy,
        )

    # ------------------------------------------------------------------- #
    # Metric computation
    # ------------------------------------------------------------------- #

    def _build_result(
        self,
        start: int,
        end: int,
        rows: List[Dict[str, Any]],
        gameweek_details: List[Dict[str, Any]],
        leakage_rejected: int,
        missing_actuals: int,
        missing_snapshots: int,
        missing_features: int,
        prior_training_summary: List[Dict[str, Any]],
        strategy: str,
    ) -> BacktestResult:
        predicted = [row["predicted_points"] for row in rows]
        actual = [row["actual_points"] for row in rows]
        mae, rmse = _error_metrics(predicted, actual)
        predicted_total = float(sum(predicted)) if predicted else 0.0
        actual_total = float(sum(actual)) if actual else 0.0

        ep_rows = [row for row in rows if row["ep_next"] is not None]
        ep_mae, ep_rmse = _error_metrics(
            [float(row["ep_next"]) for row in ep_rows],
            [row["actual_points"] for row in ep_rows],
        )
        form_rows = [row for row in rows if row["form"] is not None]
        form_mae, form_rmse = _error_metrics(
            [float(row["form"]) for row in form_rows],
            [row["actual_points"] for row in form_rows],
        )
        matched_rows = [
            row for row in rows if row["ep_next"] is not None
        ]
        model_matched_mae, model_matched_rmse = _error_metrics(
            [row["predicted_points"] for row in matched_rows],
            [row["actual_points"] for row in matched_rows],
        )
        ep_matched_mae, ep_matched_rmse = _error_metrics(
            [float(row["ep_next"]) for row in matched_rows],
            [row["actual_points"] for row in matched_rows],
        )
        delta_mae = (
            float(model_matched_mae - ep_matched_mae)
            if model_matched_mae is not None and ep_matched_mae is not None
            else None
        )
        bias = _mean([p - a for p, a in zip(predicted, actual)])
        baseline_comparisons: Dict[str, Any] = {
            "model_mae": mae,
            "model_rmse": rmse,
            "ep_next_mae": ep_mae,
            "ep_next_rmse": ep_rmse,
            "form_mae": form_mae,
            "form_rmse": form_rmse,
            "model_mae_on_ep_next_rows": model_matched_mae,
            "model_rmse_on_ep_next_rows": model_matched_rmse,
            "ep_next_mae_on_same_rows": ep_matched_mae,
            "ep_next_rmse_on_same_rows": ep_matched_rmse,
            "model_minus_ep_next_mae": delta_mae,
            "prediction_bias": bias,
            "n_predictions": len(rows),
            "n_ep_next": len(ep_rows),
            "n_gameweeks_with_predictions": len(
                {row["gw"] for row in rows}
            ),
            "no_transfer_mae": None,
            "no_transfer_note": (
                "Manager squad/transfer history is not present in this dataset; "
                "no-transfer simulation metrics are intentionally not fabricated."
            ),
        }

        captaincy, selection_net_benefit = self._captaincy_metrics(rows)
        baseline_comparisons["selection_net_benefit_vs_ep_next"] = (
            selection_net_benefit
        )

        transfer_performance: Dict[str, Any] = {
            "available": False,
            "evaluated": 0,
            "transfers_made": None,
            "transfer_hits": None,
            "transfer_gain": None,
            "hit_penalty": None,
            "net_transfer_benefit": None,
            "detail": (
                "Transfer decisions are not simulated: squad state and transfer "
                "history are absent. No synthetic transfer metrics are reported."
            ),
        }
        chip_performance: Dict[str, Any] = {
            "available": False,
            "evaluated": 0,
            "wildcard_gain": None,
            "free_hit_gain": None,
            "bench_boost_gain": None,
            "triple_captain_gain": None,
            "n_wildcards": None,
            "n_free_hits": None,
            "n_bench_boosts": None,
            "n_triple_captains": None,
            "detail": (
                "Chip usage/gain requires manager entry chip history and squad "
                "state, which are not present; no synthetic chip metrics are reported."
            ),
        }

        kinds = {row["data_kind"] for row in rows}
        if not rows:
            data_kind = "unavailable"
        elif kinds == {"historical"}:
            data_kind = "historical"
        elif kinds == {"synthetic"}:
            data_kind = "synthetic"
        else:
            data_kind = "mixed"

        warnings: List[str] = []
        if leakage_rejected:
            warnings.append(
                f"Rejected {leakage_rejected} snapshot row(s) with missing or "
                "post-deadline captured_at (captured_at >= deadline_at)."
            )
        if not rows:
            warnings.append(
                "No valid pre-deadline snapshot could be joined to an actual "
                "result; no predictive accuracy is reported."
            )
        else:
            if data_kind == "synthetic":
                warnings.append(
                    "Synthetic test fixture rows were used; metrics validate "
                    "code behaviour only and are NOT evidence of real FPL accuracy."
                )
            elif data_kind == "mixed":
                warnings.append(
                    "Mixed synthetic/historical rows were used; metrics mix "
                    "fixture validation with historical data and are not pure "
                    "real-world accuracy."
                )
            if not all(row["has_provenance"] for row in rows):
                warnings.append(
                    "Some evaluated rows lack complete snapshot/actual source "
                    "provenance metadata."
                )
            if len(rows) < 30:
                warnings.append(
                    f"Small sample (n={len(rows)}); error estimates have high "
                    "uncertainty."
                )
        if missing_snapshots:
            warnings.append(
                f"{missing_snapshots} actual row(s) had no valid pre-deadline snapshot."
            )
        if missing_actuals:
            warnings.append(
                f"{missing_actuals} valid pre-deadline snapshot row(s) had no actual result."
            )
        if missing_features:
            warnings.append(
                f"{missing_features} snapshot row(s) lacked sufficient features for prediction."
            )

        source_urls = sorted(
            {
                url
                for row in rows
                for url in (row["snapshot_source_url"], row["actual_source_url"])
                if isinstance(url, str) and url
            }
        )
        provenance: Dict[str, Any] = {
            "db_path": str(self.db_path),
            "data_kind": data_kind,
            "walk_forward": True,
            "model_training_scope": "strictly earlier Gameweeks only (gw < target_gw)",
            "prediction_feature_source": "predeadline_snapshots with captured_at < deadline_at",
            "actual_result_source": "element_summary",
            "n_valid_predictions": len(rows),
            "leakage_rejected": leakage_rejected,
            "missing_actuals": missing_actuals,
            "missing_snapshots": missing_snapshots,
            "missing_features": missing_features,
            "provenance_complete": bool(rows)
            and all(row["has_provenance"] for row in rows),
            "source_urls": source_urls,
            "seed": self.seed,
            "n_simulations": self.n_simulations,
            "strategy": strategy,
            "prior_training_summary": prior_training_summary,
            "limitations": [
                "No transfer or chip simulation: manager squad/transfer/chip state absent.",
                "Real-world predictive accuracy cannot be claimed from synthetic fixtures.",
                "Walk-forward predictions depend on stored pre-deadline snapshots; "
                "post-deadline snapshots are rejected as look-ahead leakage.",
            ],
        }

        return BacktestResult(
            start_gameweek=start,
            end_gameweek=end,
            n_gameweeks=end - start + 1,
            predicted_points=predicted_total,
            actual_points=actual_total,
            mae=mae,
            rmse=rmse,
            baseline_comparisons=baseline_comparisons,
            captaincy_performance=captaincy,
            transfer_performance=transfer_performance,
            chip_performance=chip_performance,
            total_simulated_points=predicted_total,
            actual_total_points=actual_total,
            net_benefit=selection_net_benefit,
            random_seed=self.seed,
            trained_at=_utc_ts(),
            n_predictions=len(rows),
            data_kind=data_kind,
            leakage_rejected=leakage_rejected,
            missing_actuals=missing_actuals,
            missing_snapshots=missing_snapshots,
            warnings=warnings,
            provenance=provenance,
            gameweek_details=gameweek_details,
        )

    @staticmethod
    def _captaincy_metrics(
        rows: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], float | None]:
        """Compute real captaincy selection metrics from predictions vs actuals."""
        by_gw: Dict[int, List[Dict[str, Any]]] = {}
        for row in rows:
            by_gw.setdefault(row["gw"], []).append(row)

        correct = 0
        model_actuals: List[float] = []
        oracle_actuals: List[float] = []
        ep_actuals: List[float] = []
        gw_differences: List[float] = []
        for gw in sorted(by_gw):
            gw_rows = by_gw[gw]
            top_model = max(
                gw_rows,
                key=lambda row: (row["predicted_points"], -row["player_id"]),
            )
            oracle_value = max(row["actual_points"] for row in gw_rows)
            model_value = top_model["actual_points"]
            model_actuals.append(model_value)
            oracle_actuals.append(oracle_value)
            if abs(model_value - oracle_value) < 1e-9:
                correct += 1
            ep_candidates = [row for row in gw_rows if row["ep_next"] is not None]
            if ep_candidates:
                top_ep = max(
                    ep_candidates,
                    key=lambda row: (float(row["ep_next"]), -row["player_id"]),
                )
                ep_actuals.append(top_ep["actual_points"])
                gw_differences.append(model_value - top_ep["actual_points"])

        n_gws = len(by_gw)
        if n_gws == 0:
            return (
                {
                    "available": False,
                    "n_gameweeks": 0,
                    "correct_captaincies": 0.0,
                    "missed_captaincies": 0.0,
                    "captain_hit_rate": None,
                    "captain_mean_actual": None,
                    "oracle_mean_actual": None,
                    "captain_regret_mean": None,
                    "ep_next_captain_mean_actual": None,
                },
                None,
            )
        model_mean = float(np.mean(model_actuals))
        oracle_mean = float(np.mean(oracle_actuals))
        selection_net = float(sum(gw_differences)) if gw_differences else None
        return (
            {
                "available": True,
                "n_gameweeks": n_gws,
                "correct_captaincies": float(correct),
                "missed_captaincies": float(n_gws - correct),
                "captain_hit_rate": float(correct / n_gws),
                "captain_mean_actual": model_mean,
                "oracle_mean_actual": oracle_mean,
                "captain_regret_mean": float(oracle_mean - model_mean),
                "ep_next_captain_mean_actual": (
                    float(np.mean(ep_actuals)) if ep_actuals else None
                ),
            },
            selection_net,
        )

    # ------------------------------------------------------------------- #
    # Reproducibility / state
    # ------------------------------------------------------------------- #

    def set_seed(self, seed: int) -> None:
        """Set random seed used for deterministic Monte Carlo draws."""
        self.seed = int(seed)
        self._seed = self.seed
        np.random.seed(self.seed)

    def save_state(self, path: str | Path) -> None:
        """Persist last-run metadata (no fabricated metrics)."""
        state = {
            "start_gameweek": self._last_start_gw,
            "end_gameweek": self._last_end_gw,
            "random_seed": self._seed,
            "trained": self._trained,
            "training_gws": list(self._training_gws),
            "db_path": str(self.db_path),
            "saved_at": _utc_ts(),
        }
        Path(path).write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

    def load_state(self, path: str | Path) -> Dict[str, Any]:
        """Load persisted metadata and restore compatible fields."""
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        self._last_start_gw = state.get("start_gameweek")
        self._last_end_gw = state.get("end_gameweek")
        if isinstance(state.get("random_seed"), int):
            self.seed = int(state["random_seed"])
            self._seed = self.seed
        if isinstance(state.get("training_gws"), list):
            self._training_gws = [
                int(gw) for gw in state["training_gws"] if isinstance(gw, int)
            ]
        self._state = state
        return state

    @staticmethod
    def _compare_metrics(actual: float, predicted: float) -> Dict[str, float]:
        """Compare one predicted/actual pair (MAE and RMSE coincide)."""
        error = abs(float(actual) - float(predicted))
        return {"mae": error, "rmse": error}


# --------------------------------------------------------------------------- #
# Convenience Functions
# --------------------------------------------------------------------------- #


def backtest_player_predictions(
    start_gw: int,
    end_gw: int,
    player_ids: Sequence[int] | None = None,
    strategy: str = "BALANCED",
    db_path: str | Path | None = None,
    seed: int = 42,
    n_simulations: int = 200,
) -> BacktestResult:
    """Train on stored data and run a walk-forward backtest."""
    engine = BacktestEngine(
        db_path=db_path, seed=seed, n_simulations=n_simulations
    )
    training = engine.train()
    if not training.get("trained"):
        raise RuntimeError(training.get("detail", "No historical data available"))
    return engine.backtest_player_predictions(
        start_gw, end_gw, player_ids, strategy
    )


__all__ = [
    "BacktestResult",
    "BacktestEngine",
    "HistoricalDataSampler",
    "backtest_player_predictions",
]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m fpl_super_agent.backtesting <train|backtest> [args]")
        sys.exit(1)
    cmd = sys.argv[1]
    engine = BacktestEngine()
    if cmd == "train":
        print(engine.train())
    elif cmd == "backtest":
        start = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        end = int(sys.argv[3]) if len(sys.argv) > 3 else start
        player_ids = [int(x) for x in sys.argv[4:]] if len(sys.argv) > 4 else None
        print(engine.train())
        result = engine.backtest_player_predictions(start, end, player_ids)
        print(result)
    else:
        print(f"Unknown command: {cmd}")
