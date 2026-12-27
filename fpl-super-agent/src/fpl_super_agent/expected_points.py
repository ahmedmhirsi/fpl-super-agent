"""Expected-points statistical baseline calibrated against historical actuals.

Responsibilities:
- Load historical actual results and *pre-deadline* snapshots from SQLite.
- Calibrate FPL's pre-deadline ``ep`` against actual points using a strict
  temporal train/validation split (earlier Gameweeks train, later validate).
- Compute MAE for raw and calibrated predictions.
- Persist calibration parameters as JSON with provenance in SQLite.

Data-integrity rules:
- Actual results (``element_summary``) are never used as model inputs for the
  same Gameweek. Only snapshots captured strictly before the Gameweek deadline
  (``captured_at < deadline_at``) are eligible features.
- If no valid pre-deadline snapshots exist, the baseline reports itself as
  untrained rather than leaking post-hoc FPL expected points into training.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from .config import load_settings
from .data_loader import _utc_ts

# Default weight on FPL's pre-deadline ep when no historical data is available
DEFAULT_EP_WEIGHT = 0.6

# Minimum number of observations required to calibrate
MIN_CALIBRATION_POINTS = 50

# Grid of candidate weights on FPL ep (remainder goes to historical mean)
WEIGHT_GRID = [round(i / 10.0, 1) for i in range(11)]


class ExpectedPointsBaseline:
    """Calibrate FPL expected points against historical actuals.

    The calibration is a weighted average of the pre-deadline FPL expected
    points value and the historical mean actual points per player-Gameweek.
    Both the weight and the historical mean are learned on earlier Gameweeks
    and evaluated on later Gameweeks only.
    """

    def __init__(self, settings=None, db_path=None) -> None:
        self.settings = settings or load_settings()
        self.db_path = Path(db_path) if db_path else (
            self.settings.cache_dir / "fpl_history.db"
        )
        self._calibration_params: dict[str, Any] | None = None
        self._trained: bool = False

    # ------------------------------------------------------------------- #
    # Training / calibration
    # ------------------------------------------------------------------- #

    @staticmethod
    def _untrained_result(n_rows: int, detail: str, **extra: Any) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ep_weight": DEFAULT_EP_WEIGHT,
            "historical_mean": None,
            "mae": None,
            "mae_training": None,
            "mae_validation": None,
            "calibration_episodes": n_rows,
            "validation_episodes": 0,
            "trained": False,
            "detail": detail,
        }
        result.update(extra)
        return result

    def _load_observations_from_db(self) -> tuple[list[dict[str, Any]], int, str]:
        """Return (valid rows, rejected leakage count, source description)."""
        if not self.db_path.exists():
            return [], 0, f"database not found: {self.db_path}"

        conn = sqlite3.connect(str(self.db_path))
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            required = {"predeadline_snapshots", "element_summary"}
            if not required.issubset(tables):
                missing = ", ".join(sorted(required - tables))
                return [], 0, f"missing required tables: {missing}"

            rows = conn.execute(
                """SELECT s.player_id, s.gw, s.ep_next, a.total_points,
                          s.source_url, s.fetched_at, s.ttl_seconds,
                          s.captured_at, s.deadline_at
                   FROM predeadline_snapshots AS s
                   JOIN element_summary AS a
                     ON a.player_id = s.player_id AND a.gw = s.gw
                   WHERE a.total_points IS NOT NULL
                     AND s.ep_next IS NOT NULL
                   ORDER BY s.gw, s.player_id"""
            ).fetchall()
        finally:
            conn.close()

        observations: list[dict[str, Any]] = []
        rejected = 0
        for (
            player_id,
            gw,
            ep_next,
            actual_points,
            source_url,
            fetched_at,
            ttl_seconds,
            captured_at,
            deadline_at,
        ) in rows:
            try:
                ep_value = float(ep_next)
                actual_value = float(actual_points)
                gw_value = int(gw)
                captured_ts = int(captured_at)
                deadline_ts = int(deadline_at)
            except (TypeError, ValueError, OverflowError):
                rejected += 1
                continue
            if not (math.isfinite(ep_value) and math.isfinite(actual_value)):
                rejected += 1
                continue
            if captured_ts >= deadline_ts:
                rejected += 1
                continue
            observations.append(
                {
                    "player_id": player_id,
                    "gw": gw_value,
                    "ep_next": ep_value,
                    "actual_points": actual_value,
                    "source_url": source_url,
                    "fetched_at": fetched_at,
                    "ttl_seconds": ttl_seconds,
                    "captured_at": captured_ts,
                    "deadline_at": deadline_ts,
                }
            )
        return observations, rejected, str(self.db_path)

    @staticmethod
    def _normalise_observations(
        observations: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int]:
        """Validate caller-supplied observations, rejecting look-ahead rows."""
        valid: list[dict[str, Any]] = []
        rejected = 0
        for row in observations:
            if not isinstance(row, dict):
                rejected += 1
                continue
            try:
                ep = float(row["ep_next"])
                actual = float(row["actual_points"])
                gw = int(row["gw"])
                captured_at = int(row["captured_at"])
                deadline_at = int(row["deadline_at"])
            except (KeyError, TypeError, ValueError, OverflowError):
                rejected += 1
                continue
            if not (math.isfinite(ep) and math.isfinite(actual)):
                rejected += 1
                continue
            if captured_at >= deadline_at:
                rejected += 1
                continue
            valid.append(
                {
                    "player_id": row.get("player_id"),
                    "gw": gw,
                    "ep_next": ep,
                    "actual_points": actual,
                    "source_url": row.get("source_url"),
                    "fetched_at": row.get("fetched_at"),
                    "ttl_seconds": row.get("ttl_seconds"),
                    "captured_at": captured_at,
                    "deadline_at": deadline_at,
                }
            )
        valid.sort(key=lambda r: (r["gw"], str(r.get("player_id"))))
        return valid, rejected

    def train(
        self,
        min_points: int = MIN_CALIBRATION_POINTS,
        observations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Calibrate expected points using temporally split observations.

        Parameters:
            min_points: minimum number of valid pre-deadline player-GW pairs.
            observations: optional explicit observations; each must include
                ``player_id``, ``gw``, ``ep_next``, ``actual_points``,
                ``captured_at`` and ``deadline_at`` (epoch seconds).

        Returns:
            Calibration summary including train/validation MAE and provenance.
        """
        leakage_rejected = 0
        if observations is not None:
            rows, leakage_rejected = self._normalise_observations(observations)
            source_description = "caller-supplied observations"
        else:
            rows, leakage_rejected, source_description = self._load_observations_from_db()

        n_rows = len(rows)
        if n_rows < min_points:
            self._trained = False
            self._calibration_params = None
            return self._untrained_result(
                n_rows,
                f"Only {n_rows} valid pre-deadline observations; need at least {min_points}",
                leakage_rejected=leakage_rejected,
                source=source_description,
            )

        # Strict temporal split by unique Gameweek: earlier GWs train, later GWs validate.
        unique_gws = sorted({row["gw"] for row in rows})
        if len(unique_gws) >= 2:
            n_val_gws = max(1, len(unique_gws) // 10)
            validation_gws = set(unique_gws[-n_val_gws:])
            train_rows = [r for r in rows if r["gw"] not in validation_gws]
            val_rows = [r for r in rows if r["gw"] in validation_gws]
        else:
            validation_gws = set()
            train_rows = rows
            val_rows = []

        if not train_rows:
            self._trained = False
            self._calibration_params = None
            return self._untrained_result(
                n_rows,
                "Temporal split produced no training rows",
                leakage_rejected=leakage_rejected,
                source=source_description,
            )

        train_ep = [r["ep_next"] for r in train_rows]
        train_actual = [r["actual_points"] for r in train_rows]
        n_train = len(train_rows)
        historical_mean = sum(train_actual) / n_train
        raw_train_mae = sum(
            abs(ep - actual) for ep, actual in zip(train_ep, train_actual)
        ) / n_train

        best_weight = DEFAULT_EP_WEIGHT
        best_mae = float("inf")
        for weight in WEIGHT_GRID:
            mae_weighted = sum(
                abs(weight * ep + (1.0 - weight) * historical_mean - actual)
                for ep, actual in zip(train_ep, train_actual)
            ) / n_train
            if mae_weighted < best_mae:
                best_mae = mae_weighted
                best_weight = weight

        # Validation uses the frozen training parameters (weight + mean).
        mae_validation: float | None = None
        raw_validation_mae: float | None = None
        n_val = len(val_rows)
        if n_val > 0:
            val_ep = [r["ep_next"] for r in val_rows]
            val_actual = [r["actual_points"] for r in val_rows]
            raw_validation_mae = sum(
                abs(ep - actual) for ep, actual in zip(val_ep, val_actual)
            ) / n_val
            mae_validation = sum(
                abs(best_weight * ep + (1.0 - best_weight) * historical_mean - actual)
                for ep, actual in zip(val_ep, val_actual)
            ) / n_val

        source_urls = sorted(
            {r["source_url"] for r in rows if r.get("source_url") is not None}
        )
        fetched_times = [r["fetched_at"] for r in rows if isinstance(r.get("fetched_at"), (int, float))]
        trained_at = _utc_ts()

        self._calibration_params = {
            "ep_weight": float(best_weight),
            "historical_mean": float(historical_mean),
            "mae_training": float(best_mae),
            "mae_raw_training": float(raw_train_mae),
            "mae_validation": float(mae_validation) if mae_validation is not None else None,
            "mae_raw_validation": float(raw_validation_mae) if raw_validation_mae is not None else None,
            "calibration_episodes": int(n_train),
            "validation_episodes": int(n_val),
            "total_episodes": int(n_rows),
            "leakage_rejected": int(leakage_rejected),
            "training_gws": sorted({r["gw"] for r in train_rows}),
            "validation_gws": sorted(validation_gws),
            "trained": True,
            "trained_at": trained_at,
            "source_urls": source_urls,
            "fetched_at_range": [
                min(fetched_times) if fetched_times else None,
                max(fetched_times) if fetched_times else None,
            ],
            "source": source_description,
        }
        self._trained = True

        result = {
            "ep_weight": float(best_weight),
            "historical_mean": round(historical_mean, 3),
            "mae": round(best_mae, 3),
            "mae_training": round(best_mae, 3),
            "mae_raw_training": round(raw_train_mae, 3),
            "mae_validation": round(mae_validation, 3) if mae_validation is not None else None,
            "mae_raw_validation": round(raw_validation_mae, 3) if raw_validation_mae is not None else None,
            "calibration_episodes": n_train,
            "validation_episodes": n_val,
            "total_episodes": n_rows,
            "leakage_rejected": leakage_rejected,
            "training_gws": sorted({r["gw"] for r in train_rows}),
            "validation_gws": sorted(validation_gws),
            "trained": True,
            "detail": (
                f"FPL ep weight: {best_weight:.2f} ({(1 - best_weight):.2f} historical mean), "
                f"train MAE: {best_mae:.2f}, validation MAE: "
                f"{mae_validation:.2f}" if mae_validation is not None else
                f"FPL ep weight: {best_weight:.2f}, train MAE: {best_mae:.2f}, "
                "no later Gameweeks available for validation"
            ),
        }
        return result

    # ------------------------------------------------------------------- #
    # Validation
    # ------------------------------------------------------------------- #

    def validate(self) -> dict[str, Any] | None:
        """Return the held-out temporal validation results, if available."""
        if self._calibration_params is None:
            return None
        params = self._calibration_params
        if params.get("mae_validation") is None:
            return None
        return {
            "mae_validation": params["mae_validation"],
            "mae_raw_validation": params.get("mae_raw_validation"),
            "validation_episodes": params.get("validation_episodes"),
            "validation_gws": params.get("validation_gws", []),
            "detail": "Validation MAE on later Gameweeks held out from training",
        }

    # ------------------------------------------------------------------- #
    # Prediction
    # ------------------------------------------------------------------- #

    def predict_expected_points(
        self,
        ep_next: float | None,
        player_id: int | None = None,
        gw: int | None = None,
    ) -> dict[str, Any]:
        """Return calibrated expected points for a player."""
        if ep_next is None:
            return {
                "raw_ep": None,
                "calibrated_ep": None,
                "ep_weight": DEFAULT_EP_WEIGHT,
                "historical_mean": None,
                "confidence": 0,
                "label": "no_data",
                "detail": "FPL ep_next is None",
            }

        ep_value = float(ep_next)
        if not self._trained or self._calibration_params is None:
            return {
                "raw_ep": ep_value,
                "calibrated_ep": round(ep_value, 3),
                "ep_weight": DEFAULT_EP_WEIGHT,
                "historical_mean": None,
                "confidence": 0,
                "label": "baseline",
                "detail": "Using raw FPL ep_next (model not trained)",
            }

        weight = float(self._calibration_params["ep_weight"])
        historical_mean = float(self._calibration_params["historical_mean"])
        calibrated = weight * ep_value + (1.0 - weight) * historical_mean
        n_obs = int(self._calibration_params.get("calibration_episodes", 0))
        return {
            "raw_ep": ep_value,
            "calibrated_ep": round(calibrated, 3),
            "ep_weight": weight,
            "historical_mean": historical_mean,
            "confidence": n_obs,
            "label": "calibrated",
            "detail": (
                f"Calibrated on {n_obs} pre-deadline observations "
                f"(trained_at={self._calibration_params.get('trained_at')})"
            ),
        }

    # ------------------------------------------------------------------- #
    # Persistence
    # ------------------------------------------------------------------- #

    def save_calibration(self, conn: sqlite3.Connection | None = None) -> None:
        """Persist calibration parameters as JSON in ``schema_meta``."""
        if not self._calibration_params or not self._trained:
            return
        target_conn = conn or sqlite3.connect(str(self.db_path))
        try:
            target_conn.execute(
                """CREATE TABLE IF NOT EXISTS schema_meta (
                       key TEXT PRIMARY KEY,
                       value TEXT NOT NULL
                   )"""
            )
            params_json = json.dumps(self._calibration_params, sort_keys=True)
            target_conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('calibration_params', ?)",
                (params_json,),
            )
            target_conn.commit()
        finally:
            if conn is None:
                target_conn.close()

    @staticmethod
    def load_from_db(db_path: str | Path) -> "ExpectedPointsBaseline | None":
        """Load persisted calibration parameters from SQLite if present."""
        path = Path(db_path)
        if not path.exists():
            return None
        conn = sqlite3.connect(str(path))
        try:
            table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_meta'"
            ).fetchone()
            if table is None:
                return None
            row = conn.execute(
                "SELECT value FROM schema_meta WHERE key='calibration_params'"
            ).fetchone()
            if row is None:
                return None
            try:
                params = json.loads(row[0])
            except (TypeError, ValueError):
                return None
        finally:
            conn.close()
        if not isinstance(params, dict):
            return None
        if params.get("trained") and not {
            "ep_weight",
            "historical_mean",
        }.issubset(params):
            return None

        baseline = ExpectedPointsBaseline(db_path=path)
        baseline._calibration_params = params
        baseline._trained = bool(params.get("trained", False))
        return baseline


# --------------------------------------------------------------------------- #
# Convenience CLI when run directly
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys

    baseline = ExpectedPointsBaseline()

    if len(sys.argv) < 2:
        print("Usage: python -m fpl_super_agent.expected_points <command> [args]")
        print("Commands: train, predict [ep_next]")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "train":
        result = baseline.train()
        print("Training result:")
        for k, v in result.items():
            print(f"  {k}: {v}")
        if result.get("trained"):
            baseline.save_calibration()
    elif cmd == "predict":
        ep_next = float(sys.argv[2]) if len(sys.argv) > 2 else None
        result = baseline.predict_expected_points(ep_next)
        print("Prediction result:")
        for k, v in result.items():
            print(f"  {k}: {v}")
    else:
        print(f"Unknown command: {cmd}")
