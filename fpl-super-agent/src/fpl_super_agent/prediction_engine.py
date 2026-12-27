"""Monte Carlo five-Gameweek prediction engine for FPL players.

Responsibilities:
- Generate probabilistic forecasts for 5 Gameweeks.
- Propagate minutes uncertainty, fixture difficulty, form variance.
- Simulate goal, assist, clean-sheet and bonus outcomes.
- Output confidence intervals (percentiles) on all scores.
- Reproducible simulations via configurable random seeds.
- Historical calibration baselines.

Design notes:
- Integrates with ExpectedPointsBaseline (calibrated ep) and MinutesModel.
- Uses chronological / pre-deadline inputs only; no look-ahead data.
- Every call draws independent per-simulation, per-Gameweek outcomes.
- All outputs carry explicit uncertainty estimates and probabilities are in
  [0, 1]. ``prob_exceeds_*`` are per-Gameweek probabilities (averaged over
  the five simulated Gameweeks), not probabilities on the 5-GW total.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from .expected_points import ExpectedPointsBaseline
from .minutes_model import MinutesModel, MinutesResult


# --------------------------------------------------------------------------- #
# Prediction Engine Configuration
# --------------------------------------------------------------------------- #

# Number of Monte Carlo simulations per player
N_SIMULATIONS = 10_000

# Minimum data points required before ML enhancement
MIN_ML_DATA_POINTS = 500

# Default random seed for reproducibility
DEFAULT_SEED = 42

# Gameweeks covered by the prediction engine
PREDICTION_HORIZON = 5  # Gameweeks GW+1 through GW+5

POSITION_NAMES = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POSITION_CODES = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}

# Points awarded per event in FPL (2026/27)
GOAL_POINTS = {1: 6, 2: 6, 3: 5, 4: 4}
ASSIST_POINTS = 3
CLEAN_SHEET_POINTS = {1: 4, 2: 4, 3: 1, 4: 0}

# Share of event expected points allocated by position:
# goals, assists, clean sheets, bonus/other (sums to 1.0)
EVENT_WEIGHTS = {
    1: {"goals": 0.00, "assists": 0.00, "cs": 0.70, "bonus": 0.30},
    2: {"goals": 0.15, "assists": 0.10, "cs": 0.50, "bonus": 0.25},
    3: {"goals": 0.35, "assists": 0.30, "cs": 0.10, "bonus": 0.25},
    4: {"goals": 0.55, "assists": 0.20, "cs": 0.00, "bonus": 0.25},
}


# --------------------------------------------------------------------------- #
# Player Prediction Result
# --------------------------------------------------------------------------- #


@dataclass
class PlayerPrediction:
    """Monte Carlo prediction for a single player over 5 Gameweeks."""

    player_id: int
    player_name: str
    position: str

    # 5 Gameweek expected points distribution, shape (5, n_simulations)
    expected_points: np.ndarray
    mean_points_per_gw: np.ndarray
    std_points_per_gw: np.ndarray

    # Per-Gameweek percentiles
    p5_points_per_gw: np.ndarray
    p50_points_per_gw: np.ndarray
    p95_points_per_gw: np.ndarray

    # Cumulative 5 GW total
    total_expected_points: float
    total_mean: float
    total_std: float
    p5_total: float
    p50_total: float
    p95_total: float

    # Minutes and starting probability
    minutes_distribution: MinutesResult

    # Uncertainty metrics
    form_uncertainty: float = 0.0  # 0-1, higher = more uncertain
    fixture_difficulty_impact: float = 0.0  # +1 (easy) to -1 (hard)
    injury_risk: float = 0.0  # 0-1, probability of no appearance

    # Reproducibility
    seed: int = DEFAULT_SEED
    n_simulations: int = N_SIMULATIONS

    # Per-Gameweek tail probabilities
    prob_exceeds_10: float = 0.0  # P(points > 10 in a GW)
    prob_exceeds_15: float = 0.0  # P(points > 15 in a GW)
    prob_exceeds_20: float = 0.0  # P(points > 20 in a GW)


# --------------------------------------------------------------------------- #
# Prediction Engine Class
# --------------------------------------------------------------------------- #


class PredictionEngine:
    """Monte Carlo five-Gameweek prediction engine."""

    def __init__(
        self,
        baseline: ExpectedPointsBaseline | None = None,
        minutes_model: MinutesModel | None = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.seed = int(seed)
        self.np_random = np.random.default_rng(self.seed)
        self.baseline = baseline or ExpectedPointsBaseline()
        self.minutes_model = minutes_model or MinutesModel(baseline)
        self.calibration_episodes: int | None = None

    # ------------------------------------------------------------------- #
    # Core Prediction: 5 Gameweeks
    # ------------------------------------------------------------------- #

    def predict_player(
        self,
        player_id: int,
        form: float,
        xg: float,
        position: int,  # 1=GKP, 2=DEF, 3=MID, 4=FWD
        previous_minutes: float = 0.0,
        fixture_difficulty: float = 3.0,  # 1=easy, 5=hard
        n_simulations: int = N_SIMULATIONS,
        ep_next: float | None = None,
        player_name: str | None = None,
    ) -> PlayerPrediction:
        """Generate a 5 Gameweek Monte Carlo prediction for a player.

        Parameters
        ----------
        player_id:
            FPL player identifier.
        form:
            Recent points per game (used as raw expected-points fallback when
            ``ep_next`` is not supplied).
        xg:
            Expected goals input for the player (non-negative).
        position:
            FPL position code (1=GKP, 2=DEF, 3=MID, 4=FWD).
        previous_minutes:
            Average minutes played in recent games.
        fixture_difficulty:
            1 (easy) to 5 (hard).
        n_simulations:
            Number of independent Monte Carlo simulations (must be >= 1).
        ep_next:
            Optional pre-deadline FPL expected-points value. When provided it
            is calibrated through :class:`ExpectedPointsBaseline`; otherwise
            ``form`` is used as the raw expected-points input.
        player_name:
            Optional display name; defaults to a position label.
        """
        if n_simulations < 1:
            raise ValueError("n_simulations must be >= 1")
        position = int(position) if int(position) in POSITION_NAMES else 3
        fixture_difficulty = float(max(1.0, min(5.0, float(fixture_difficulty))))

        # 1. Predict minutes for this player (deterministic model output)
        minutes_result = self.minutes_model.predict(
            form=float(form or 0.0),
            xg=float(xg or 0.0),
            position=position,
            previous_minutes=float(previous_minutes or 0.0),
            fixture_difficulty=fixture_difficulty,
            player_id=int(player_id or 0),
        )

        # 2. Compute the per-Gameweek expected-points target.
        #    Prefer the pre-deadline FPL ep_next when supplied; otherwise use
        #    recent points per game (form) as a transparent fallback.
        raw_ep_source = ep_next if ep_next is not None else form
        try:
            raw_ep = max(0.0, float(raw_ep_source or 0.0))
        except (TypeError, ValueError):
            raw_ep = 0.0
        calibrated_ep = self.baseline.predict_expected_points(raw_ep).get(
            "calibrated_ep"
        )
        calibrated_ep = max(0.0, float(calibrated_ep or 0.0))

        fixture_impact = self._difficulty_adjustment(fixture_difficulty)
        fixture_multiplier = 1.0 + 0.15 * fixture_impact
        minutes_share = min(1.0, max(0.0, minutes_result.expected_minutes / 90.0))
        target_gw_mean = calibrated_ep * fixture_multiplier * minutes_share

        # 3. Generate genuine per-simulation Monte Carlo draws.
        simulations = self._monte_carlo_simulations(
            base_ep=target_gw_mean,
            xg=float(xg or 0.0),
            position=position,
            fixture_difficulty=fixture_difficulty,
            minutes_result=minutes_result,
            n_simulations=int(n_simulations),
        )

        # 4. Summary statistics
        mean_points_per_gw = np.mean(simulations, axis=1)
        std_points_per_gw = (
            np.std(simulations, axis=1, ddof=0)
            if n_simulations > 1
            else np.zeros(PREDICTION_HORIZON)
        )
        p5_points_per_gw = np.percentile(simulations, 5, axis=1)
        p50_points_per_gw = np.percentile(simulations, 50, axis=1)
        p95_points_per_gw = np.percentile(simulations, 95, axis=1)

        total_simulations = np.sum(simulations, axis=0)
        total_mean = float(np.mean(total_simulations))
        total_std = (
            float(np.std(total_simulations, ddof=0))
            if n_simulations > 1
            else 0.0
        )
        p5_total = float(np.percentile(total_simulations, 5))
        p50_total = float(np.percentile(total_simulations, 50))
        p95_total = float(np.percentile(total_simulations, 95))

        # Per-Gameweek exceedance probabilities (averaged across 5 GWs).
        prob_exceeds_10 = float(np.mean(simulations > 10.0))
        prob_exceeds_15 = float(np.mean(simulations > 15.0))
        prob_exceeds_20 = float(np.mean(simulations > 20.0))

        form_uncertainty = min(
            1.0, max(0.0, total_std / max(abs(total_mean), 1e-3))
        )

        p_any = minutes_result.p_playing_any
        if p_any is None:
            p_any = max(minutes_result.p_playing_60, minutes_result.p_playing_90)
        injury_risk = min(1.0, max(0.0, 1.0 - float(p_any)))

        return PlayerPrediction(
            player_id=int(player_id),
            player_name=player_name or self._player_name_from_position(position),
            position=self._position_name(position),
            expected_points=simulations,
            mean_points_per_gw=mean_points_per_gw,
            std_points_per_gw=std_points_per_gw,
            p5_points_per_gw=p5_points_per_gw,
            p50_points_per_gw=p50_points_per_gw,
            p95_points_per_gw=p95_points_per_gw,
            total_expected_points=total_mean,
            total_mean=total_mean,
            total_std=total_std,
            p5_total=p5_total,
            p50_total=p50_total,
            p95_total=p95_total,
            minutes_distribution=minutes_result,
            form_uncertainty=form_uncertainty,
            fixture_difficulty_impact=fixture_impact,
            injury_risk=injury_risk,
            seed=self.seed,
            n_simulations=int(n_simulations),
            prob_exceeds_10=prob_exceeds_10,
            prob_exceeds_15=prob_exceeds_15,
            prob_exceeds_20=prob_exceeds_20,
        )

    # ------------------------------------------------------------------- #
    # Internal: Monte Carlo Simulation Logic
    # ------------------------------------------------------------------- #

    def _monte_carlo_simulations(
        self,
        base_ep: float,
        xg: float,
        position: int,
        fixture_difficulty: float,
        minutes_result: MinutesResult,
        n_simulations: int,
    ) -> np.ndarray:
        """Generate per-simulation, per-Gameweek FPL points.

        Returns an array of shape ``(PREDICTION_HORIZON, n_simulations)``.

        The simulation draws:
        1. Appearance and minutes share consistent with the minutes model.
        2. Appearance points (1 for any appearance, 2 for 60+ minutes).
        3. Goal, assist, clean-sheet, and bonus event outcomes calibrated so
           their unconditional expected contribution matches the adjusted
           expected-points target.
        """
        n_gw = PREDICTION_HORIZON
        rng = self.np_random

        if n_simulations < 1 or not np.isfinite(base_ep) or base_ep <= 0.0:
            return np.zeros((n_gw, n_simulations), dtype=float)

        p_any = minutes_result.p_playing_any
        if p_any is None:
            p_any = max(minutes_result.p_playing_60, minutes_result.p_playing_90)
        p_any = float(min(1.0, max(0.0, p_any)))
        p60 = float(min(1.0, max(0.0, minutes_result.p_playing_60)))
        expected_minutes = float(min(90.0, max(0.0, minutes_result.expected_minutes)))

        if p_any <= 0.0 or expected_minutes <= 0.0:
            return np.zeros((n_gw, n_simulations), dtype=float)

        # Draw appearance and conditional minutes share for each sim/GW.
        played = rng.random((n_gw, n_simulations)) < p_any
        expected_share = expected_minutes / 90.0
        conditional_share = float(
            np.clip(expected_share / max(p_any, 1e-9), 0.05, 1.0)
        )
        share_draw = rng.normal(
            conditional_share, 0.18, size=(n_gw, n_simulations)
        )
        share = np.where(played, np.clip(share_draw, 0.05, 1.0), 0.0)
        minutes_approx = share * 90.0

        # Appearance points: 1 point for playing, extra 1 for 60+ minutes.
        appearance_points = np.where(
            played, 1.0 + (minutes_approx >= 60.0).astype(float), 0.0
        )
        appearance_expected = p_any * (1.0 + min(1.0, p60 / max(p_any, 1e-9)))

        # Remaining expected points are allocated to event outcomes.
        event_target = max(0.0, float(base_ep) - appearance_expected)
        weights = EVENT_WEIGHTS.get(position, EVENT_WEIGHTS[3])
        goal_pts = GOAL_POINTS.get(position, 5)
        cs_pts = CLEAN_SHEET_POINTS.get(position, 0)
        denominator = max(expected_share, 1e-6)

        # Goal and assist counts scale with the drawn minutes share. A player
        # with share 0 (did not play) has Poisson(0) and scores no events.
        goal_lambda_per_share = (
            event_target * weights["goals"] / (goal_pts * denominator)
            if weights["goals"] > 0.0
            else 0.0
        )
        assist_lambda_per_share = (
            event_target * weights["assists"] / (ASSIST_POINTS * denominator)
            if weights["assists"] > 0.0
            else 0.0
        )
        bonus_lambda_per_share = (
            event_target * weights["bonus"] / max(denominator, 1e-6)
            if weights["bonus"] > 0.0
            else 0.0
        )

        goals = (
            rng.poisson(goal_lambda_per_share * share)
            if goal_lambda_per_share > 0.0
            else np.zeros((n_gw, n_simulations), dtype=float)
        )
        assists = (
            rng.poisson(assist_lambda_per_share * share)
            if assist_lambda_per_share > 0.0
            else np.zeros((n_gw, n_simulations), dtype=float)
        )
        bonus_points = (
            rng.poisson(bonus_lambda_per_share * share)
            if bonus_lambda_per_share > 0.0
            else np.zeros((n_gw, n_simulations), dtype=float)
        )

        # Clean sheets require at least 60 minutes. The draw is calibrated
        # against the unconditional probability of reaching 60 minutes.
        clean_sheets = np.zeros((n_gw, n_simulations), dtype=float)
        if cs_pts > 0 and weights["cs"] > 0.0 and p60 > 0.0:
            cs_prob = event_target * weights["cs"] / (cs_pts * max(p60, 1e-9))
            cs_prob = float(np.clip(cs_prob, 0.0, 1.0))
            clean_sheet_hit = (
                (rng.random((n_gw, n_simulations)) < cs_prob)
                & (minutes_approx >= 60.0)
            )
            clean_sheets = clean_sheet_hit.astype(float) * cs_pts

        points = (
            appearance_points
            + goals * goal_pts
            + assists * ASSIST_POINTS
            + clean_sheets
            + bonus_points
        )

        # If the raw expected target is below the appearance-point baseline,
        # scale the whole distribution proportionally so its mean does not
        # exceed the supplied expected-points target.
        raw_mean = float(np.mean(points))
        if raw_mean > 0.0 and base_ep < raw_mean:
            points *= float(base_ep) / raw_mean

        return np.maximum(0.0, points)

    def _difficulty_adjustment(self, fixture_difficulty: float) -> float:
        """Convert fixture difficulty 1-5 to impact factor +1 (easy)..-1 (hard).

        Difficulty 1 -> +1.0, difficulty 3 -> 0.0, difficulty 5 -> -1.0.
        """
        adjustment = (3.0 - float(fixture_difficulty)) / 2.0
        return max(-1.0, min(1.0, adjustment))

    # ------------------------------------------------------------------- #
    # Convenience Methods
    # ------------------------------------------------------------------- #

    def _player_name_from_position(self, position: int) -> str:
        names = {1: "Goalkeeper", 2: "Defender", 3: "Midfielder", 4: "Forward"}
        return names.get(position, "Player")

    def _position_name(self, position: int) -> str:
        return POSITION_NAMES.get(position, "?")

    # ------------------------------------------------------------------- #
    # Engine-Level: 5 Gameweek Predictions for Whole Squad
    # ------------------------------------------------------------------- #

    def predict_squad(
        self,
        squad_data: List[Dict[str, Any]],
        n_simulations: int = N_SIMULATIONS,
    ) -> Dict[str, PlayerPrediction]:
        """Predict for all players in a squad.

        Parameters
        ----------
        squad_data:
            List of dicts with keys: player_id, form, xg, position,
            previous_minutes, fixture_difficulty and optional player_name,
            ep_next.
        n_simulations:
            Number of Monte Carlo simulations per player.
        """
        predictions: dict[int, PlayerPrediction] = {}
        for player_info in squad_data:
            raw_pos = player_info.get("position", 3)
            if isinstance(raw_pos, str):
                pos = POSITION_CODES.get(raw_pos.upper(), 3)
            else:
                pos = int(raw_pos) if int(raw_pos) in POSITION_NAMES else 3
            pred = self.predict_player(
                player_id=player_info["player_id"],
                form=player_info.get("form", 0.0),
                xg=player_info.get("xg", 0.0),
                position=pos,
                previous_minutes=player_info.get("previous_minutes", 0.0),
                fixture_difficulty=player_info.get("fixture_difficulty", 3.0),
                n_simulations=n_simulations,
                ep_next=player_info.get("ep_next"),
                player_name=player_info.get("player_name")
                or player_info.get("name"),
            )
            predictions[pred.player_id] = pred
        return predictions

    # ------------------------------------------------------------------- #
    # Engine-Level: Historical Calibration
    # ------------------------------------------------------------------- #

    @staticmethod
    def _safe_corr(a: List[float], b: List[float]) -> float:
        if len(a) < 2 or len(b) < 2:
            return 0.0
        arr_a = np.asarray(a, dtype=float)
        arr_b = np.asarray(b, dtype=float)
        if np.std(arr_a) <= 1e-12 or np.std(arr_b) <= 1e-12:
            return 0.0
        value = float(np.corrcoef(arr_a, arr_b)[0, 1])
        return value if np.isfinite(value) else 0.0

    def calibrate(self, historical_data: List[Dict[str, Any]]) -> dict[str, Any]:
        """Compute descriptive calibration statistics on historical rows.

        ``historical_data`` rows should contain ``form``, ``xg`` and
        ``actual_points``. This method records empirical relationships only;
        it does not claim predictive accuracy unless the caller supplies a
        validated, leakage-free historical dataset.
        """
        n = len(historical_data)
        actual_points = [float(d.get("actual_points", 0.0) or 0.0) for d in historical_data]
        forms = [float(d.get("form", 0.0) or 0.0) for d in historical_data]
        xgs = [float(d.get("xg", 0.0) or 0.0) for d in historical_data]
        empirical_mean = sum(actual_points) / n if n > 0 else 0.0
        self.calibration_episodes = n
        form_corr = self._safe_corr(forms, actual_points)
        xg_corr = self._safe_corr(xgs, actual_points)

        return {
            "calibrated": n >= MIN_ML_DATA_POINTS,
            "n_observations": n,
            "empirical_mean_points": round(empirical_mean, 3),
            "form_correlation": round(form_corr, 3),
            "xg_correlation": round(xg_corr, 3),
            "detail": (
                f"Descriptive calibration on {n} observations; "
                f"form r={form_corr:.2f}, xG r={xg_corr:.2f}"
            ),
        }

    # ------------------------------------------------------------------- #
    # Convenience: from player intelligence output
    # ------------------------------------------------------------------- #

    def predict_from_players_view(
        self,
        player_views: List[Dict[str, Any]],
    ) -> List[PlayerPrediction]:
        """Predict for a list of player views (player_intelligence.py output)."""
        predictions: List[PlayerPrediction] = []
        for pv in player_views:
            obs = pv.get("observed", {}) or {}
            est = pv.get("estimated", {}) or {}

            form = float(obs.get("form") or 0.0)
            xg = float(est.get("xg") or est.get("xg90") or 0.0)
            pos_raw = pv.get("position") or obs.get("position") or "MID"
            if isinstance(pos_raw, str):
                position = POSITION_CODES.get(pos_raw.upper(), 3)
            elif isinstance(pos_raw, (int, float)) and int(pos_raw) in POSITION_NAMES:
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

            fixture = float(pv.get("fixture_difficulty", 3.0) or 3.0)
            name = pv.get("name") or obs.get("web_name") or f"Player {pv.get('id', 0)}"
            pred = self.predict_player(
                player_id=int(pv.get("id", 0) or 0),
                form=form,
                xg=xg,
                position=position,
                previous_minutes=prev_min,
                fixture_difficulty=fixture,
                ep_next=obs.get("ep_next"),
                player_name=name,
            )
            predictions.append(pred)
        return predictions


# --------------------------------------------------------------------------- #
# Convenience CLI when run directly
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys

    engine = PredictionEngine()

    if len(sys.argv) < 2:
        print("Usage: python -m fpl_super_agent.prediction_engine <command> [args]")
        print(
            "Commands: predict [player_id] [form] [xg] [position] "
            "[prev_min] [difficulty]"
        )
        sys.exit(1)

    cmd = sys.argv[1]
    try:
        if cmd == "predict":
            player_id = int(sys.argv[2]) if len(sys.argv) > 2 else 1
            form = float(sys.argv[3]) if len(sys.argv) > 3 else 2.5
            xg = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
            pos_str = sys.argv[5].upper() if len(sys.argv) > 5 else "MID"
            position = POSITION_CODES.get(pos_str, 3)
            prev_min = float(sys.argv[6]) if len(sys.argv) > 6 else 45.0
            difficulty = float(sys.argv[7]) if len(sys.argv) > 7 else 3.0

            pred = engine.predict_player(
                player_id=player_id,
                form=form,
                xg=xg,
                position=position,
                previous_minutes=prev_min,
                fixture_difficulty=difficulty,
            )

            print(f"\nMonte Carlo Prediction for Player {player_id}:")
            print(f"  Position: {pred.position}")
            print(
                "  5 GW mean points per GW: "
                f"{np.mean(pred.expected_points, axis=1)}"
            )
            percentiles = np.column_stack(
                [
                    pred.p5_points_per_gw,
                    pred.p50_points_per_gw,
                    pred.p95_points_per_gw,
                ]
            )
            print(f"  P5-P50-P95 per GW: {percentiles.tolist()}")
            print(
                f"  Total 5 GW - Mean/P50/P95: {pred.total_mean:.2f}/"
                f"{pred.p50_total:.2f}/{pred.p95_total:.2f}"
            )
            print(f"  Per-GW P(>10): {pred.prob_exceeds_10:.3f}")
            print(f"  Per-GW P(>15): {pred.prob_exceeds_15:.3f}")
            print(f"  Per-GW P(>20): {pred.prob_exceeds_20:.3f}")
            print(
                f"  Minutes P(>=60): "
                f"{pred.minutes_distribution.p_playing_60:.3f}"
            )
            print(
                f"  Minutes P(>=90): "
                f"{pred.minutes_distribution.p_playing_90:.3f}"
            )
            print(
                f"  Expected minutes: "
                f"{pred.minutes_distribution.expected_minutes:.1f}"
            )
            print(
                f"  Confidence: {pred.minutes_distribution.confidence:.2f}"
            )
            print(f"  Form uncertainty: {pred.form_uncertainty:.3f}")
            print(f"  Injury/absence risk: {pred.injury_risk:.3f}")
        else:
            print(f"Unknown command: {cmd}")
    except ValueError as exc:
        print(f"Error: {exc}")
        print(
            "Usage: python -m fpl_super_agent.prediction_engine predict "
            "<player_id> <form> <xg> <position> <prev_min> <difficulty>"
        )
