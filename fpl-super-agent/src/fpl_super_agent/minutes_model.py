"""Minutes and availability probability model.

Responsibilities:
- Estimate P(minutes > 0), P(minutes >= 60), P(minutes >= 90 = full match),
  and expected minutes.
- Fit a beta distribution to minutes share, regularized logistic models for
  availability thresholds, and a ridge regression for expected minutes.
- Use strictly chronological, lagged features to avoid leakage: features for a
  player-Gameweek are derived only from that player's *earlier* Gameweeks.
- Report low confidence and prior-only outputs when untrained.

Notes:
- ``p_playing_any = P(minutes > 0)`` is the probability a player appears.
  Consequently ``P(minutes == 0) = 1 - p_playing_90``? No -- it equals
  ``1 - p_playing_any``.  Captaincy uses that exact probability for the
  vice-captain rule.
- ``p_playing_90`` and ``p_full_match`` both represent P(minutes >= 90),
  labelled as such because 90 is the maximum regulation-time minutes.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats

from .expected_points import ExpectedPointsBaseline

# Minimum data points required before considering LightGBM/ML enhancement
MIN_DATA_FOR_ML = 500

DEFAULT_MODEL = "beta_binomial_logistic"

# Smoothing priors for the beta distribution
BETA_ALPHA_PRIOR = 1.0
BETA_BETA_PRIOR = 1.0

FEATURE_NAMES = ["previous_minutes", "form", "xg", "position", "fixture_difficulty"]


@dataclass
class MinutesResult:
    """Result from the minutes probability model."""

    player_id: int = 0
    p_playing_60: float = 0.0  # P(minutes >= 60)
    p_playing_90: float = 0.0  # P(minutes >= 90, full match)
    p_full_match: float = 0.0  # P(minutes >= 90) approx
    expected_minutes: float = 0.0  # E[minutes]
    confidence: float = 0.0  # 0-1, higher = more certain
    model_name: str = DEFAULT_MODEL
    data_points: int = 0
    form_contribution: float = 0.0
    xg_contribution: float = 0.0
    observed_minutes: float | None = None
    p_playing_any: float | None = None  # P(minutes > 0)

    @property
    def p_zero_minutes(self) -> float:
        """Probability the player plays zero minutes."""
        if self.p_playing_any is not None:
            return float(min(1.0, max(0.0, 1.0 - self.p_playing_any)))
        # Conservative fallback for manually constructed results.
        return float(min(1.0, max(0.0, 1.0 - max(self.p_playing_60, self.p_playing_90))))


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Fit L2-regularized logistic regression with an intercept column.

    ``X`` must already include the intercept column as column 0.
    """
    n, d = X.shape
    positive = float(np.sum(y))
    p0 = (positive + 0.5) / (n + 1.0)
    w0 = np.zeros(d)
    w0[0] = math.log(p0 / (1.0 - p0))

    if positive == 0.0 or positive == n:
        return w0

    def objective(w: np.ndarray) -> float:
        z = X @ w
        loss = np.mean(np.logaddexp(0.0, z) - y * z)
        return float(loss + 0.5 * l2 * np.sum(w[1:] ** 2) / max(n, 1))

    def gradient(w: np.ndarray) -> np.ndarray:
        z = X @ w
        p = _sigmoid(z)
        grad = (X.T @ (p - y)) / n
        reg = np.zeros(d)
        reg[1:] = l2 * w[1:] / max(n, 1)
        return grad + reg

    result = optimize.minimize(
        objective,
        w0,
        jac=gradient,
        method="L-BFGS-B",
        options={"maxiter": 500},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return w0
    return np.asarray(result.x, dtype=float)


def _fit_ridge(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Fit ridge regression with unpenalized intercept (column 0)."""
    d = X.shape[1]
    penalty = np.eye(d) * l2
    penalty[0, 0] = 0.0
    try:
        return np.linalg.solve(X.T @ X + penalty, X.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(X.T @ X + penalty, X.T @ y, rcond=None)[0]


class MinutesModel:
    """Minutes model combining beta share statistics with logistic thresholds."""

    def __init__(self, baseline: ExpectedPointsBaseline | None = None) -> None:
        self.baseline = baseline or ExpectedPointsBaseline()
        self.model_name = DEFAULT_MODEL
        self._trained: bool = False
        self._feature_means: dict[str, float] = {}
        self._feature_stds: dict[str, float] = {}
        self._alpha: float = BETA_ALPHA_PRIOR
        self._beta: float = BETA_BETA_PRIOR
        self._n_observations: int = 0
        self._coef_any: np.ndarray | None = None
        self._coef_60: np.ndarray | None = None
        self._coef_90: np.ndarray | None = None
        self._coef_minutes: np.ndarray | None = None

    # ------------------------------------------------------------------- #
    # Training
    # ------------------------------------------------------------------- #

    def _load_training_data_from_db(self) -> list[dict[str, Any]] | None:
        """Load actual per-Gameweek rows from ``element_summary``.

        Only actual historical rows are returned; lagged features are built in
        ``train()`` so no same-Gameweek outcome is used as a feature.
        """
        db_path = Path(self.baseline.db_path)
        if not db_path.exists():
            return None
        try:
            conn = sqlite3.connect(str(db_path))
            try:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "element_summary" not in tables:
                    return None
                cols = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(element_summary)").fetchall()
                }
                if not {"player_id", "gw", "minutes"}.issubset(cols):
                    return None
                select_cols = ["player_id", "gw", "minutes"]
                optional = [
                    "total_points",
                    "expected_goals",
                    "element_type",
                    "fixture_difficulty",
                ]
                for col in optional:
                    if col in cols:
                        select_cols.append(col)
                query = (
                    f"SELECT {', '.join(select_cols)} FROM element_summary "
                    "WHERE minutes IS NOT NULL ORDER BY player_id, gw"
                )
                result = conn.execute(query).fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            return None

        rows: list[dict[str, Any]] = []
        for raw in result:
            row = dict(zip(select_cols, raw))
            rows.append(
                {
                    "player_id": row.get("player_id"),
                    "gw": row.get("gw"),
                    "minutes": row.get("minutes"),
                    "total_points": row.get("total_points") or 0,
                    "expected_goals": row.get("expected_goals") or 0.0,
                    "element_type": row.get("element_type") or 3,
                    "fixture_difficulty": row.get("fixture_difficulty") or 3.0,
                }
            )
        return rows

    @staticmethod
    def _prepare_lagged_rows(historical_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Build strictly lagged feature rows from chronological actuals."""
        prepared: list[dict[str, Any]] = []
        by_player: dict[Any, list[tuple[int, int, dict[str, Any]]]] = {}
        for idx, row in enumerate(historical_data):
            if not isinstance(row, dict):
                continue
            if row.get("minutes") is None:
                continue
            try:
                minutes = float(row.get("minutes"))
                pos = int(row.get("element_type", row.get("position", 3)) or 3)
            except (TypeError, ValueError):
                continue
            if pos not in (1, 2, 3, 4):
                pos = 3
            gw_raw = row.get("gw")
            try:
                gw_order = int(gw_raw) if gw_raw is not None else idx
            except (TypeError, ValueError):
                gw_order = idx
            pid = row.get("player_id", f"anon_{idx}")
            entry = {
                "player_id": pid,
                "gw": gw_order,
                "minutes": min(90.0, max(0.0, minutes)),
                "total_points": float(row.get("total_points", row.get("points", 0.0)) or 0.0),
                "expected_goals": float(
                    row.get("expected_goals", row.get("xg", 0.0)) or 0.0
                ),
                "element_type": pos,
                "fixture_difficulty": float(row.get("fixture_difficulty", 3.0) or 3.0),
                "_order": idx,
            }
            by_player.setdefault(pid, []).append((gw_order, idx, entry))

        for entries in by_player.values():
            entries.sort(key=lambda item: (item[0], item[1]))
            prev_minutes: list[float] = []
            prev_points: list[float] = []
            prev_xg: list[float] = []
            pending_minutes: list[float] = []
            pending_points: list[float] = []
            pending_xg: list[float] = []
            current_gw: int | None = None
            for gw_order, _idx, entry in entries:
                if current_gw is None:
                    current_gw = gw_order
                elif gw_order != current_gw:
                    # Commit every outcome from the previous Gameweek only after
                    # all rows for that Gameweek have been featurised. This keeps
                    # features strictly lagged even if duplicate rows exist for a
                    # player-Gameweek.
                    prev_minutes = (prev_minutes + pending_minutes)[-5:]
                    prev_points = (prev_points + pending_points)[-5:]
                    prev_xg = (prev_xg + pending_xg)[-5:]
                    pending_minutes = []
                    pending_points = []
                    pending_xg = []
                    current_gw = gw_order
                opm = float(np.mean(prev_minutes)) if prev_minutes else 0.0
                ppg = float(np.mean(prev_points)) if prev_points else 0.0
                pxg = float(np.mean(prev_xg)) if prev_xg else 0.0
                prepared.append(
                    {
                        "minutes": entry["minutes"],
                        "previous_minutes": opm,
                        "form": ppg,
                        "xg": pxg,
                        "position": float(entry["element_type"]),
                        "fixture_difficulty": entry["fixture_difficulty"],
                    }
                )
                # Outcomes are staged until the next (strictly later) Gameweek.
                pending_minutes.append(entry["minutes"])
                pending_points.append(entry["total_points"])
                pending_xg.append(entry["expected_goals"])
        return prepared

    @staticmethod
    def _safe_corr(a: list[float], b: list[float]) -> float:
        if len(a) < 2 or len(b) < 2:
            return 0.0
        arr_a = np.asarray(a, dtype=float)
        arr_b = np.asarray(b, dtype=float)
        if np.std(arr_a) <= 1e-12 or np.std(arr_b) <= 1e-12:
            return 0.0
        value = float(np.corrcoef(arr_a, arr_b)[0, 1])
        return value if math.isfinite(value) else 0.0

    def train(self, historical_data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Train the minutes model from chronological historical actuals."""
        if historical_data is None:
            historical_data = self._load_training_data_from_db()

        prior_p_gt_60 = float(
            stats.beta.sf(60.0 / 90.0, BETA_ALPHA_PRIOR, BETA_BETA_PRIOR)
        )
        if not historical_data:
            self._trained = False
            self._n_observations = 0
            return {
                "trained": False,
                "n_observations": 0,
                "model_name": self.model_name,
                "baseline_alpha": round(BETA_ALPHA_PRIOR, 3),
                "baseline_beta": round(BETA_BETA_PRIOR, 3),
                "feature_means": {},
                "feature_stds": {},
                "empirical_p_gt_60": round(prior_p_gt_60, 3),
                "empirical_p_gt_90": 0.0,
                "form_correlation": 0.0,
                "xg_correlation": 0.0,
                "detail": "No training data available; using prior only",
            }

        rows = self._prepare_lagged_rows(historical_data)
        n_obs = len(rows)
        if n_obs == 0:
            self._trained = False
            self._n_observations = 0
            return {
                "trained": False,
                "n_observations": 0,
                "model_name": self.model_name,
                "baseline_alpha": round(BETA_ALPHA_PRIOR, 3),
                "baseline_beta": round(BETA_BETA_PRIOR, 3),
                "feature_means": {},
                "feature_stds": {},
                "empirical_p_gt_60": round(prior_p_gt_60, 3),
                "empirical_p_gt_90": 0.0,
                "form_correlation": 0.0,
                "xg_correlation": 0.0,
                "detail": "No valid rows after filtering; using prior only",
            }

        feature_matrix = np.asarray(
            [[r[name] for name in FEATURE_NAMES] for r in rows], dtype=float
        )
        minutes = np.asarray([r["minutes"] for r in rows], dtype=float)

        means = feature_matrix.mean(axis=0)
        stds = feature_matrix.std(axis=0)
        stds = np.where(stds < 1e-6, 1.0, stds)
        Z = (feature_matrix - means) / stds
        X = np.column_stack([np.ones(n_obs), Z])

        y_any = (minutes > 0).astype(float)
        y60 = (minutes >= 60).astype(float)
        y90 = (minutes >= 90).astype(float)

        self._coef_any = _fit_logistic(X, y_any)
        self._coef_60 = _fit_logistic(X, y60)
        self._coef_90 = _fit_logistic(X, y90)
        self._coef_minutes = _fit_ridge(X, minutes, l2=1.0)

        self._feature_means = {name: float(v) for name, v in zip(FEATURE_NAMES, means)}
        self._feature_stds = {name: float(v) for name, v in zip(FEATURE_NAMES, stds)}
        self._feature_means["actual_minutes"] = float(minutes.mean())
        self._feature_stds["actual_minutes"] = float(max(stats.tstd(minutes), 1e-6))

        # Beta parameters from minutes share via method of moments.
        shares = minutes / 90.0
        share_mean = float(shares.mean())
        share_var = float(shares.var())
        if 1e-10 < share_var < 0.25:
            common = (share_mean * (1.0 - share_mean) / share_var) - 1.0
            alpha_mom = share_mean * common
            beta_mom = (1.0 - share_mean) * common
            alpha = max(alpha_mom, BETA_ALPHA_PRIOR)
            beta = max(beta_mom, BETA_BETA_PRIOR)
        else:
            alpha, beta = BETA_ALPHA_PRIOR, BETA_BETA_PRIOR
        self._alpha = float(alpha)
        self._beta = float(beta)
        self._n_observations = n_obs
        self._trained = True

        p60_emp = float(y60.mean())
        p90_emp = float(y90.mean())
        forms = [r["form"] for r in rows]
        xgs = [r["xg"] for r in rows]
        correlations = {
            "form": self._safe_corr(forms, y60.tolist()),
            "xg": self._safe_corr(xgs, y60.tolist()),
        }

        return {
            "trained": True,
            "n_observations": n_obs,
            "model_name": self.model_name,
            "baseline_alpha": round(self._alpha, 3),
            "baseline_beta": round(self._beta, 3),
            "feature_means": {k: round(v, 4) for k, v in self._feature_means.items()},
            "feature_stds": {k: round(v, 4) for k, v in self._feature_stds.items()},
            "empirical_p_gt_60": round(p60_emp, 3),
            "empirical_p_gt_90": round(p90_emp, 3),
            "empirical_p_playing_any": round(float(y_any.mean()), 3),
            "form_correlation": round(correlations["form"], 3),
            "xg_correlation": round(correlations["xg"], 3),
            "detail": (
                f"Trained on {n_obs} lagged observations; "
                f"beta(alpha={self._alpha:.2f}, beta={self._beta:.2f}); "
                f"P(>=60)={p60_emp:.2f}, P(>=90)={p90_emp:.2f}"
            ),
        }

    # ------------------------------------------------------------------- #
    # Prediction
    # ------------------------------------------------------------------- #

    def predict(
        self,
        form: float,
        xg: float,
        position: int,
        previous_minutes: float = 0.0,
        fixture_difficulty: float = 3.0,
        player_id: int = 0,
    ) -> MinutesResult:
        """Predict minutes probabilities for one player.

        All probability outputs are in [0, 1]. When the model is untrained,
        an uninformative Beta(1, 1) / 50% availability prior is returned with
        low confidence.
        """
        pos = int(position) if int(position) in (1, 2, 3, 4) else 3
        fixture = min(5.0, max(1.0, float(fixture_difficulty)))
        form_val = max(0.0, float(form))
        xg_val = max(0.0, float(xg))
        prev_val = min(90.0, max(0.0, float(previous_minutes)))

        if not self._trained or self._coef_60 is None:
            share = BETA_ALPHA_PRIOR / (BETA_ALPHA_PRIOR + BETA_BETA_PRIOR)
            expected_minutes = 90.0 * share
            p_any = 0.5
            p60 = float(stats.beta.sf(60.0 / 90.0, BETA_ALPHA_PRIOR, BETA_BETA_PRIOR))
            return MinutesResult(
                player_id=player_id,
                p_playing_60=round(p60, 3),
                p_playing_90=0.0,
                p_full_match=0.0,
                expected_minutes=round(expected_minutes, 1),
                confidence=0.1,
                model_name="prior_beta_uniform",
                data_points=0,
                form_contribution=0.0,
                xg_contribution=0.0,
                p_playing_any=p_any,
            )

        raw = {
            "previous_minutes": prev_val,
            "form": form_val,
            "xg": xg_val,
            "position": float(pos),
            "fixture_difficulty": fixture,
        }
        z = np.asarray(
            [
                (raw[name] - self._feature_means[name]) / self._feature_stds[name]
                for name in FEATURE_NAMES
            ],
            dtype=float,
        )
        design = np.concatenate([[1.0], z])

        p_any = float(_sigmoid(float(design @ self._coef_any)))
        p60 = float(_sigmoid(float(design @ self._coef_60)))
        p90 = float(_sigmoid(float(design @ self._coef_90)))
        expected_minutes = float(design @ self._coef_minutes)

        expected_minutes = min(90.0, max(0.0, expected_minutes))
        p90 = min(1.0, max(0.0, p90))
        p60 = min(1.0, max(p90, p60))
        p_any = min(1.0, max(p60, p_any))

        form_idx = 0 if FEATURE_NAMES[0] == "form" else FEATURE_NAMES.index("form")
        xg_idx = FEATURE_NAMES.index("xg")
        form_contribution = float(self._coef_60[1 + form_idx] * z[form_idx])
        xg_contribution = float(self._coef_60[1 + xg_idx] * z[xg_idx])

        n_obs = self._n_observations
        confidence = min(0.95, max(0.1, 0.1 + 0.85 * min(1.0, n_obs / float(MIN_DATA_FOR_ML))))

        return MinutesResult(
            player_id=player_id,
            p_playing_60=round(p60, 3),
            p_playing_90=round(p90, 3),
            p_full_match=round(p90, 3),
            expected_minutes=round(expected_minutes, 1),
            confidence=round(confidence, 2),
            model_name=self.model_name,
            data_points=n_obs,
            form_contribution=round(form_contribution, 3),
            xg_contribution=round(xg_contribution, 3),
            p_playing_any=round(p_any, 3),
        )

    def predict_from_players_view(self, player_view: dict[str, Any]) -> MinutesResult:
        """Predict minutes from a player_intelligence.build_player_view dict."""
        if not isinstance(player_view, dict):
            return self.predict(form=0.0, xg=0.0, position=3)
        obs = player_view.get("observed", {}) or {}
        est = player_view.get("estimated", {}) or {}

        form = float(obs.get("form") or 0.0)
        xg = float(est.get("xg") or est.get("xg90") or 0.0)

        pos_raw = player_view.get("position") or obs.get("position")
        pos_map = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
        if isinstance(pos_raw, str):
            position = pos_map.get(pos_raw.upper(), 3)
        elif isinstance(pos_raw, (int, float)) and int(pos_raw) in (1, 2, 3, 4):
            position = int(pos_raw)
        else:
            position = 3

        if obs.get("recent_minutes") is not None:
            prev_min = float(obs["recent_minutes"])
        else:
            minutes_total = float(obs.get("minutes") or 0.0)
            starts = float(obs.get("starts") or 0.0)
            if starts > 0:
                prev_min = minutes_total / starts
            elif 0.0 <= minutes_total <= 90.0:
                prev_min = minutes_total
            else:
                prev_min = 0.0

        fixture = float(player_view.get("fixture_difficulty", 3.0) or 3.0)
        return self.predict(
            form=form,
            xg=xg,
            position=position,
            previous_minutes=prev_min,
            fixture_difficulty=fixture,
            player_id=int(player_view.get("id") or 0),
        )


if __name__ == "__main__":
    import sys

    model = MinutesModel()
    if len(sys.argv) < 2:
        print("Usage: python -m fpl_super_agent.minutes_model <train|predict>")
        sys.exit(1)
    if sys.argv[1] == "train":
        result = model.train()
        for k, v in result.items():
            print(f"  {k}: {v}")
    elif sys.argv[1] == "predict":
        form = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
        xg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
        pos_str = sys.argv[4].upper() if len(sys.argv) > 4 else "MID"
        pos = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}.get(pos_str, 3)
        prev = float(sys.argv[5]) if len(sys.argv) > 5 else 45.0
        res = model.predict(form=form, xg=xg, position=pos, previous_minutes=prev)
        print(res)
    else:
        print("Unknown command")
