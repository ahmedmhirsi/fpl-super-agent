"""Captaincy Intelligence Engine: selects optimal Captain and Vice-Captain.

Responsibilities:
- Select the best Captain and Vice-Captain from the squad.
- Use Monte Carlo player predictions for expected points distributions.
- Evaluate P5/P50/P95 outcomes, minutes probability, fixture quality.
- Support SAFE, BALANCED and AGGRESSIVE strategies via DecisionFramework.
- Evaluate captaincy choices across the available Gameweek horizon.
- Account for FPL captain and vice-captain rules:
  - Captain receives 2× their normal points.
  - Vice-Captain receives 2× only if the Captain plays zero minutes.
  - Otherwise, Vice-Captain receives normal points (1×).
- Explain why each candidate is recommended.
- Handle missing predictions and unavailable players safely.
- Never automatically submit captaincy changes.

Design notes:
- Integrates with PredictionEngine and DecisionFramework modules.
- No duplication of prediction/decision logic.
- All calculations use existing Monte Carlo distributions.
- Confidence distinguished from expected points/probability.
- Formally accounts for FPL captain (×2) and vice-captain (×2 if captain
  plays zero minutes, ×1 otherwise).
- Captain and vice-captain are distinct when at least two valid candidates exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .prediction_engine import PredictionEngine, PlayerPrediction
from .decision_framework import DecisionFramework, StrategyEvaluation


# --------------------------------------------------------------------------- #
# Captaincy Evaluation Result
# --------------------------------------------------------------------------- #


@dataclass
class CaptaincyEvaluation:
    """Result of captaincy evaluation for a single player."""

    player_id: int
    player_name: str
    position: str

    # Captain evaluation
    is_captain: bool
    captain_expected_points: float  # Points if made captain (×2 multiplier applied)
    captain_p5: float  # 5th percentile of captain points
    captain_p50: float  # 50th percentile (median) of captain points
    captain_p95: float  # 95th percentile of captain points
    captain_upside: float  # captain_p95 - captain_p50
    captain_downside: float  # captain_p50 - captain_p5

    # Vice-captain evaluation
    is_vice: bool
    vice_expected_points: float  # Points if made vice-captain (×2 if captain absent, ×1 otherwise)
    vice_p5: float
    vice_p50: float
    vice_p95: float
    vice_upside: float
    vice_downside: float

    # Combined evaluation
    combined_expected_points: float  # base points + captain/vice multipliers
    combined_p5: float
    combined_p50: float
    combined_p95: float

    # Minutes and risk
    minutes_prob_60: float  # P(playing >= 60 mins)
    minutes_prob_90: float  # P(playing >= 90 mins)
    minutes_expected: float  # E[minutes]
    minutes_confidence: float  # 0-1

    # Fixture and risk
    fixture_quality: float  # -1 (hard) to +1 (easy)
    injury_risk: float  # 0-1
    upside_potential: float  # expected extra points from captaincy role
    downside_risk: float  # expected point loss if role fails

    # Strategy alignment
    strategy: str  # "SAFE", "BALANCED", "AGGRESSIVE"
    strategy_weight_emphasis: float  # how much strategy weights affect evaluation
    rationale: str  # explanation of main factors
    confidence: float  # 0-1 confidence in the evaluation

    # Additional transparency (optional for backwards compatibility)
    zero_minutes_probability: float | None = None  # this player's P(0 minutes)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _clamp(value: Any, low: float = 0.0, high: float = 1.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return low
    if not np.isfinite(v):
        return low
    return max(low, min(high, v))


def _zero_minutes_probability(prediction: PlayerPrediction) -> float:
    """Return P(this player plays zero minutes) from the minutes model output."""
    minutes_dist = getattr(prediction, "minutes_distribution", None)
    if minutes_dist is None:
        # Fall back to injury risk only when minutes data is absent.
        return _clamp(getattr(prediction, "injury_risk", 0.0))

    # Prefer explicit p_zero_minutes property (derived from p_playing_any by
    # MinutesResult). This is the exact FPL condition for vice-captain doubling.
    p_zero = getattr(minutes_dist, "p_zero_minutes", None)
    if p_zero is not None:
        try:
            return _clamp(p_zero)
        except (TypeError, ValueError):
            pass
    p_any = getattr(minutes_dist, "p_playing_any", None)
    if p_any is not None:
        return 1.0 - _clamp(p_any)
    # Conservative fallback for manually constructed result objects.
    p60 = _clamp(getattr(minutes_dist, "p_playing_60", 0.0))
    p90 = _clamp(getattr(minutes_dist, "p_playing_90", 0.0))
    return 1.0 - max(p60, p90)


def _simulation_totals(prediction: PlayerPrediction) -> np.ndarray:
    """Extract total-horizon samples from ``expected_points`` robustly."""
    raw = np.asarray(prediction.expected_points, dtype=float)
    if raw.size == 0:
        return np.zeros(1, dtype=float)
    # Replace non-finite entries without flattening the array shape.
    raw = np.where(np.isfinite(raw), raw, 0.0)
    if raw.ndim >= 2:
        # Shape (n_gw, n_simulations) -> total per simulation.
        return raw.sum(axis=0).reshape(-1)
    return raw.reshape(-1)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile of finite sample values."""
    values = np.asarray(values, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[mask]
    weights = weights[mask]
    if values.size == 0:
        return 0.0
    order = np.argsort(values, kind="mergesort")
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    total = float(cumulative[-1])
    if total <= 0:
        return float(np.percentile(values, q * 100.0))
    cutoff = q * total
    idx = int(np.searchsorted(cumulative, cutoff, side="left"))
    idx = min(max(idx, 0), values.size - 1)
    return float(values[idx])


def _clamp_abs(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(v):
        return 0.0
    return max(-1.0, min(1.0, v))


# --------------------------------------------------------------------------- #
# Captaincy Intelligence Engine
# --------------------------------------------------------------------------- #


class CaptaincyIntelligenceEngine:
    """Engine to select optimal Captain and Vice-Captain for a Gameweek."""

    def __init__(self, decision_framework: DecisionFramework | None = None) -> None:
        self.decision_framework = decision_framework or DecisionFramework()

    @staticmethod
    def _normalise_strategy(strategy: str) -> str:
        if not isinstance(strategy, str):
            return "BALANCED"
        key = strategy.strip().upper()
        return key if key in ("SAFE", "BALANCED", "AGGRESSIVE") else "BALANCED"

    def _weights(self, strategy: str) -> Dict[str, float]:
        key = self._normalise_strategy(strategy)
        return self.decision_framework._strategy_weights.get(
            key,
            self.decision_framework._strategy_weights.get("BALANCED", {}),
        )

    @staticmethod
    def _empty_evaluation(
        strategy: str, role: str, reason: str
    ) -> CaptaincyEvaluation:
        return CaptaincyEvaluation(
            player_id=0,
            player_name="Unknown",
            position="?",
            is_captain=role == "captain",
            captain_expected_points=0.0,
            captain_p5=0.0,
            captain_p50=0.0,
            captain_p95=0.0,
            captain_upside=0.0,
            captain_downside=0.0,
            is_vice=role == "vice",
            vice_expected_points=0.0,
            vice_p5=0.0,
            vice_p50=0.0,
            vice_p95=0.0,
            vice_upside=0.0,
            vice_downside=0.0,
            combined_expected_points=0.0,
            combined_p5=0.0,
            combined_p50=0.0,
            combined_p95=0.0,
            minutes_prob_60=0.0,
            minutes_prob_90=0.0,
            minutes_expected=0.0,
            minutes_confidence=0.0,
            fixture_quality=0.0,
            injury_risk=1.0,
            upside_potential=0.0,
            downside_risk=0.0,
            strategy=strategy,
            strategy_weight_emphasis=0.0,
            rationale=reason,
            confidence=0.0,
            zero_minutes_probability=1.0,
        )

    # ------------------------------------------------------------------- #
    # Core: Evaluate a single player as Captain
    # ------------------------------------------------------------------- #

    def evaluate_captain(
        self,
        player_prediction: PlayerPrediction | None,
        strategy: str = "BALANCED",
    ) -> CaptaincyEvaluation:
        """Evaluate a player as Captain candidate.

        FPL rule: the captain receives 2× their normal points.
        """
        strategy_key = self._normalise_strategy(strategy)
        if player_prediction is None:
            return self._empty_evaluation(
                strategy_key, "captain", "No player prediction available."
            )

        weights = self._weights(strategy_key)

        # Base 5GW totals / percentiles from the supplied Monte Carlo prediction.
        base_expected = float(getattr(player_prediction, "total_expected_points", 0.0) or 0.0)
        base_p5 = float(getattr(player_prediction, "p5_total", 0.0) or 0.0)
        base_p50 = float(getattr(player_prediction, "p50_total", 0.0) or 0.0)
        base_p95 = float(getattr(player_prediction, "p95_total", 0.0) or 0.0)
        if not np.isfinite(base_expected):
            base_expected = 0.0

        # Captain multiplier is strictly 2× (normal points + 1× bonus).
        captain_expected = 2.0 * base_expected
        captain_p5 = 2.0 * base_p5
        captain_p50 = 2.0 * base_p50
        captain_p95 = 2.0 * base_p95
        captain_upside = max(0.0, captain_p95 - captain_p50)
        captain_downside = max(0.0, captain_p50 - captain_p5)

        minutes_dist = getattr(player_prediction, "minutes_distribution", None)
        minutes_prob_60 = _clamp(getattr(minutes_dist, "p_playing_60", 0.0))
        minutes_prob_90 = _clamp(getattr(minutes_dist, "p_playing_90", 0.0))
        minutes_expected = max(
            0.0, min(90.0, float(getattr(minutes_dist, "expected_minutes", 0.0) or 0.0))
        )
        minutes_confidence = _clamp(getattr(minutes_dist, "confidence", 0.0))
        zero_min_prob = _zero_minutes_probability(player_prediction)

        fixture_quality = _clamp_abs(
            getattr(player_prediction, "fixture_difficulty_impact", 0.0)
        )
        injury_risk = _clamp(getattr(player_prediction, "injury_risk", 0.0))
        form_uncertainty = _clamp(
            getattr(player_prediction, "form_uncertainty", 0.0)
        )

        # Expected extra points from the captaincy role vs normal points.
        upside_potential = max(0.0, captain_expected - base_expected)
        downside_risk = captain_downside

        confidence = _clamp(
            minutes_confidence * (1.0 - 0.5 * form_uncertainty) * (1.0 - 0.25 * injury_risk)
        )

        ew = weights.get("expected_points_weight", 0.35)
        dw = weights.get("downside_weight", 0.25)
        mw = weights.get("minutes_weight", 0.20)
        fw = weights.get("fixture_weight", 0.10)
        uw = weights.get("upside_weight", 0.05)
        confidence_factor = _clamp(confidence, 0.25, 1.0)
        rationale_bits = [
            f"Captain ×2 expected {captain_expected:.2f} over 5 GW",
            f"P(0 minutes)={zero_min_prob:.2f}",
            f"minutes confidence={minutes_confidence:.2f}",
        ]
        if ew > 0.3:
            rationale_bits.append("expected points priority")
        if dw > 0.2:
            rationale_bits.append("downside risk mitigation")
        if uw > 0.1:
            rationale_bits.append("upside potential emphasis")
        if mw > 0.15:
            rationale_bits.append("minutes reliability emphasis")
        if fw > 0.1:
            rationale_bits.append("fixture quality emphasis")
        rationale = "; ".join(rationale_bits)

        return CaptaincyEvaluation(
            player_id=int(getattr(player_prediction, "player_id", 0) or 0),
            player_name=str(getattr(player_prediction, "player_name", "Unknown")),
            position=str(getattr(player_prediction, "position", "?")),
            is_captain=True,
            captain_expected_points=captain_expected,
            captain_p5=captain_p5,
            captain_p50=captain_p50,
            captain_p95=captain_p95,
            captain_upside=captain_upside,
            captain_downside=captain_downside,
            is_vice=False,
            vice_expected_points=0.0,
            vice_p5=0.0,
            vice_p50=0.0,
            vice_p95=0.0,
            vice_upside=0.0,
            vice_downside=0.0,
            combined_expected_points=captain_expected,
            combined_p5=captain_p5,
            combined_p50=captain_p50,
            combined_p95=captain_p95,
            minutes_prob_60=minutes_prob_60,
            minutes_prob_90=minutes_prob_90,
            minutes_expected=minutes_expected,
            minutes_confidence=minutes_confidence,
            fixture_quality=fixture_quality,
            injury_risk=injury_risk,
            upside_potential=upside_potential,
            downside_risk=downside_risk,
            strategy=strategy_key,
            strategy_weight_emphasis=float(ew),
            rationale=rationale,
            confidence=confidence,
            zero_minutes_probability=zero_min_prob,
        )

    # ------------------------------------------------------------------- #
    # Evaluate a player as Vice-Captain
    # ------------------------------------------------------------------- #

    def evaluate_vice(
        self,
        player_prediction: PlayerPrediction | None,
        captain_prediction: CaptaincyEvaluation | PlayerPrediction | None,
        strategy: str = "BALANCED",
    ) -> CaptaincyEvaluation:
        """Evaluate a player as Vice-Captain candidate.

        FPL rule: the vice-captain gets 2× points if and only if the captain
        plays zero minutes in that Gameweek; otherwise the vice-captain gets
        normal 1× points. The probability is taken from the captain's minutes
        model, never from the vice candidate's own minutes.
        """
        strategy_key = self._normalise_strategy(strategy)
        if player_prediction is None:
            return self._empty_evaluation(
                strategy_key, "vice", "No player prediction available."
            )

        weights = self._weights(strategy_key)

        # Determine P(captain plays zero minutes) strictly from captain data.
        if captain_prediction is None:
            captain_zero_prob = 0.0
            captain_eval: Optional[CaptaincyEvaluation] = None
        elif isinstance(captain_prediction, CaptaincyEvaluation):
            captain_eval = captain_prediction
            if captain_prediction.zero_minutes_probability is not None:
                captain_zero_prob = _clamp(
                    captain_prediction.zero_minutes_probability
                )
            else:
                captain_zero_prob = 1.0 - max(
                    _clamp(captain_prediction.minutes_prob_60),
                    _clamp(captain_prediction.minutes_prob_90),
                )
        else:
            # Be tolerant if a PlayerPrediction was supplied directly.
            captain_eval = self.evaluate_captain(captain_prediction, strategy_key)
            captain_zero_prob = _clamp(
                captain_eval.zero_minutes_probability
                if captain_eval.zero_minutes_probability is not None
                else 0.0
            )

        base_expected = float(getattr(player_prediction, "total_expected_points", 0.0) or 0.0)
        if not np.isfinite(base_expected):
            base_expected = 0.0
        base_p5 = float(getattr(player_prediction, "p5_total", 0.0) or 0.0)
        base_p50 = float(getattr(player_prediction, "p50_total", 0.0) or 0.0)
        base_p95 = float(getattr(player_prediction, "p95_total", 0.0) or 0.0)

        # E[vice] = (1 - P) * base + P * (2 * base) = base * (1 + P)
        vice_expected = base_expected * (1.0 + captain_zero_prob)

        # Percentile mixture: with probability (1 - P) the base distribution
        # applies; with probability P the doubled distribution applies.
        if captain_zero_prob <= 1e-12:
            vice_p5, vice_p50, vice_p95 = base_p5, base_p50, base_p95
        elif captain_zero_prob >= 1.0 - 1e-12:
            vice_p5, vice_p50, vice_p95 = (
                2.0 * base_p5,
                2.0 * base_p50,
                2.0 * base_p95,
            )
        else:
            sample_totals = _simulation_totals(player_prediction)
            base_values = sample_totals
            doubled_values = 2.0 * sample_totals
            values = np.concatenate([base_values, doubled_values])
            weights_arr = np.concatenate(
                [
                    np.full(base_values.shape, 1.0 - captain_zero_prob),
                    np.full(doubled_values.shape, captain_zero_prob),
                ]
            )
            vice_p5 = _weighted_quantile(values, weights_arr, 0.05)
            vice_p50 = _weighted_quantile(values, weights_arr, 0.50)
            vice_p95 = _weighted_quantile(values, weights_arr, 0.95)

        vice_upside = max(0.0, vice_p95 - vice_p50)
        vice_downside = max(0.0, vice_p50 - vice_p5)

        # Combined captain + vice role value. The vice's normal points are part
        # of the squad baseline; only the extra ×1 bonus applies when the
        # captain is absent and the vice's own base is counted once for the
        # vice role evaluation.
        vice_expected_extra = vice_expected - base_expected
        if captain_eval is not None:
            combined_expected = (
                captain_eval.captain_expected_points + vice_expected_extra
            )
            combined_p5 = captain_eval.captain_p5 + max(0.0, vice_p5 - base_p5)
            combined_p50 = captain_eval.captain_p50 + max(0.0, vice_p50 - base_p50)
            combined_p95 = captain_eval.captain_p95 + max(0.0, vice_p95 - base_p95)
        else:
            combined_expected = vice_expected
            combined_p5 = vice_p5
            combined_p50 = vice_p50
            combined_p95 = vice_p95
        combined_p5 = min(combined_p5, combined_p50)
        combined_p95 = max(combined_p95, combined_p50)

        minutes_dist = getattr(player_prediction, "minutes_distribution", None)
        minutes_prob_60 = _clamp(getattr(minutes_dist, "p_playing_60", 0.0))
        minutes_prob_90 = _clamp(getattr(minutes_dist, "p_playing_90", 0.0))
        minutes_expected = max(
            0.0, min(90.0, float(getattr(minutes_dist, "expected_minutes", 0.0) or 0.0))
        )
        minutes_confidence = _clamp(getattr(minutes_dist, "confidence", 0.0))

        fixture_quality = _clamp_abs(
            getattr(player_prediction, "fixture_difficulty_impact", 0.0)
        )
        injury_risk = _clamp(getattr(player_prediction, "injury_risk", 0.0))
        form_uncertainty = _clamp(
            getattr(player_prediction, "form_uncertainty", 0.0)
        )
        zero_min_prob = _zero_minutes_probability(player_prediction)

        upside_potential = max(0.0, vice_expected_extra)
        downside_risk = vice_downside
        confidence = _clamp(
            minutes_confidence * (1.0 - 0.5 * form_uncertainty) * (1.0 - 0.25 * injury_risk)
        )

        ew = weights.get("expected_points_weight", 0.35)
        dw = weights.get("downside_weight", 0.25)
        mw = weights.get("minutes_weight", 0.20)
        fw = weights.get("fixture_weight", 0.10)
        uw = weights.get("upside_weight", 0.05)
        rationale_bits = [
            f"Vice expected {vice_expected:.2f} (base {base_expected:.2f}",
            f"captain P(0 minutes)={captain_zero_prob:.2f})",
            f"own P(0 minutes)={zero_min_prob:.2f}",
        ]
        if ew > 0.3:
            rationale_bits.append("expected points priority")
        if dw > 0.2:
            rationale_bits.append("downside risk mitigation")
        if uw > 0.1:
            rationale_bits.append("upside potential emphasis")
        rationale = "; ".join(rationale_bits)

        return CaptaincyEvaluation(
            player_id=int(getattr(player_prediction, "player_id", 0) or 0),
            player_name=str(getattr(player_prediction, "player_name", "Unknown")),
            position=str(getattr(player_prediction, "position", "?")),
            is_captain=False,
            captain_expected_points=0.0,
            captain_p5=0.0,
            captain_p50=0.0,
            captain_p95=0.0,
            captain_upside=0.0,
            captain_downside=0.0,
            is_vice=True,
            vice_expected_points=vice_expected,
            vice_p5=vice_p5,
            vice_p50=vice_p50,
            vice_p95=vice_p95,
            vice_upside=vice_upside,
            vice_downside=vice_downside,
            combined_expected_points=combined_expected,
            combined_p5=combined_p5,
            combined_p50=combined_p50,
            combined_p95=combined_p95,
            minutes_prob_60=minutes_prob_60,
            minutes_prob_90=minutes_prob_90,
            minutes_expected=minutes_expected,
            minutes_confidence=minutes_confidence,
            fixture_quality=fixture_quality,
            injury_risk=injury_risk,
            upside_potential=upside_potential,
            downside_risk=downside_risk,
            strategy=strategy_key,
            strategy_weight_emphasis=float(ew),
            rationale=rationale,
            confidence=confidence,
            zero_minutes_probability=zero_min_prob,
        )

    # ------------------------------------------------------------------- #
    # Evaluate Squad for Captaincy
    # ------------------------------------------------------------------- #

    def evaluate_squad(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        strategy: str = "BALANCED",
    ) -> Dict[str, Any]:
        """Evaluate captaincy options for a squad (starting XI candidates).

        Ranking uses the selected DecisionFramework strategy's decision score
        so SAFE/BALANCED/AGGRESSIVE can prefer different candidates.
        """
        strategy_key = self._normalise_strategy(strategy)
        valid_players: List[Tuple[Any, PlayerPrediction]] = []
        for idx in selected_indices or []:
            pred = None
            if player_predictions:
                pred = player_predictions.get(idx)
                if pred is None:
                    for candidate_key in (str(idx),):
                        if candidate_key in player_predictions:
                            pred = player_predictions[candidate_key]
                            break
            if pred is not None:
                valid_players.append((idx, pred))

        if not valid_players:
            return {
                "captain": None,
                "vice_captain": None,
                "rationale": "No valid predictions available.",
                "strategy_used": strategy_key,
                "candidates": [],
            }

        # Evaluate every valid player as a captain candidate.
        captain_evals: List[Tuple[Any, PlayerPrediction, CaptaincyEvaluation, float]] = []
        for idx, pred in valid_players:
            ce = self.evaluate_captain(pred, strategy_key)
            decision_score = self.decision_framework.evaluate_player(
                pred, strategy_key
            ).decision_score
            captain_evals.append((idx, pred, ce, decision_score))

        # Highest strategy decision score; deterministic first-on-tie.
        best_cap_pos = 0
        for i in range(1, len(captain_evals)):
            if captain_evals[i][3] > captain_evals[best_cap_pos][3] + 1e-12:
                best_cap_pos = i
        cap_idx, cap_pred, cap_eval, _ = captain_evals[best_cap_pos]

        # Evaluate remaining players as vice-captain with the chosen captain.
        vice_evals: List[Tuple[Any, PlayerPrediction, CaptaincyEvaluation, float]] = []
        for idx, pred in valid_players:
            if idx == cap_idx and pred is cap_pred:
                continue
            ve = self.evaluate_vice(pred, cap_eval, strategy_key)
            base_score = self.decision_framework.evaluate_player(
                pred, strategy_key
            ).decision_score
            # Prefer candidates who deliver more expected vice value and are
            # reliable when the captain is absent.
            vice_score = base_score + 0.05 * ve.vice_expected_points
            vice_evals.append((idx, pred, ve, vice_score))

        if not vice_evals:
            vice_idx = None
            vice_pred = None
            vice_eval = None
            rationale = (
                f"Captain: {cap_pred.player_name} (×2 expected "
                f"{cap_eval.captain_expected_points:.2f}). No distinct "
                "vice-captain candidate available."
            )
        else:
            best_vice_pos = 0
            for i in range(1, len(vice_evals)):
                if vice_evals[i][3] > vice_evals[best_vice_pos][3] + 1e-12:
                    best_vice_pos = i
            vice_idx, vice_pred, vice_eval, _ = vice_evals[best_vice_pos]
            cap_zero = cap_eval.zero_minutes_probability or 0.0
            rationale = (
                f"Captain: {cap_pred.player_name} (×2 expected "
                f"{cap_eval.captain_expected_points:.2f}). "
                f"Vice: {vice_pred.player_name} (1× normally, 2× if captain "
                f"plays zero minutes; captain P(0 min)={cap_zero:.2f}, vice "
                f"expected {vice_eval.vice_expected_points:.2f}). "
                f"Strategy: {strategy_key}."
            )

        return {
            "captain": {
                "player_id": getattr(cap_pred, "player_id", cap_idx),
                "player_name": cap_pred.player_name,
                "position": cap_pred.position,
                "evaluation": cap_eval,
            },
            "vice_captain": (
                {
                    "player_id": getattr(vice_pred, "player_id", vice_idx),
                    "player_name": vice_pred.player_name,
                    "position": vice_pred.position,
                    "evaluation": vice_eval,
                }
                if vice_pred is not None and vice_eval is not None
                else None
            ),
            "rationale": rationale,
            "strategy_used": strategy_key,
            "candidates": captain_evals,
        }

    # ------------------------------------------------------------------- #
    # Deterministic Test Data Generation
    # ------------------------------------------------------------------- #

    @staticmethod
    def _create_deterministic_prediction(
        player_id: int,
        player_name: str,
        position: str,
        gw_points: List[float],
        minutes_60: float,
        minutes_90: float,
        expected_total: float,
        injury_risk: float = 0.1,
    ) -> PlayerPrediction:
        """Create a deterministic synthetic PlayerPrediction for testing."""
        from .minutes_model import MinutesResult

        if gw_points and len(gw_points) >= 5:
            mean_per_gw = [float(x) for x in gw_points[:5]]
        elif gw_points:
            mean_per_gw = [float(x) for x in gw_points] + [0.0] * (
                5 - len(gw_points)
            )
        else:
            mean_per_gw = [float(expected_total) / 5.0] * 5

        # Deterministic symmetric spread around each GW mean.
        std_per_gw = [max(0.0, p * 0.3) for p in mean_per_gw]
        p5_per_gw = [max(0.0, p - 1.645 * s) for p, s in zip(mean_per_gw, std_per_gw)]
        p50_per_gw = mean_per_gw[:]
        p95_per_gw = [max(0.0, p + 1.96 * s) for p, s in zip(mean_per_gw, std_per_gw)]

        total_expected = sum(mean_per_gw) if gw_points else float(expected_total)
        total_p5 = sum(p5_per_gw)
        total_p50 = sum(p50_per_gw)
        total_p95 = sum(p95_per_gw)

        # Deterministic sample matrix (5 GW, 100 sims) whose GW means equal
        # mean_per_gw and whose total distribution is non-degenerate.
        grid = np.linspace(-1.0, 1.0, 100)
        samples = np.array(
            [
                np.maximum(0.0, p + g * s)
                for p, s in zip(mean_per_gw, std_per_gw)
                for g in grid
            ],
            dtype=float,
        ).reshape(5, 100)

        minutes_result = MinutesResult(
            player_id=player_id,
            p_playing_60=_clamp(minutes_60),
            p_playing_90=_clamp(minutes_90),
            p_full_match=_clamp(minutes_90),
            expected_minutes=max(
                0.0, min(90.0, max(_clamp(minutes_60), _clamp(minutes_90)) * 90.0)
            ),
            confidence=0.8,
        )

        return PlayerPrediction(
            player_id=player_id,
            player_name=player_name,
            position=position,
            expected_points=samples,
            mean_points_per_gw=np.asarray(mean_per_gw, dtype=float),
            std_points_per_gw=np.asarray(std_per_gw, dtype=float),
            p5_points_per_gw=np.asarray(p5_per_gw, dtype=float),
            p50_points_per_gw=np.asarray(p50_per_gw, dtype=float),
            p95_points_per_gw=np.asarray(p95_per_gw, dtype=float),
            total_expected_points=total_expected,
            total_mean=total_expected,
            total_std=float(
                np.std(np.asarray(samples, dtype=float).sum(axis=0), ddof=0)
            ),
            p5_total=total_p5,
            p50_total=total_p50,
            p95_total=total_p95,
            minutes_distribution=minutes_result,
            form_uncertainty=0.1,
            fixture_difficulty_impact=0.0,
            injury_risk=_clamp(injury_risk),
        )

    @staticmethod
    def run_deterministic_tests() -> Dict[str, Any]:
        """Run deterministic captaincy checks with fixed synthetic data."""
        engine = CaptaincyIntelligenceEngine()
        results: List[Tuple[str, Any]] = []

        high = CaptaincyIntelligenceEngine._create_deterministic_prediction(
            1, "High Reliability", "FWD", [8, 6, 7, 5, 9], 0.95, 0.85, 35.0, 0.05
        )
        low = CaptaincyIntelligenceEngine._create_deterministic_prediction(
            2, "Low Reliability", "MID", [2, 1, 1, 0, 1], 0.3, 0.1, 7.0, 0.6
        )
        medium = CaptaincyIntelligenceEngine._create_deterministic_prediction(
            3, "Medium Reliability", "MID", [6, 4, 5, 3, 7], 0.7, 0.5, 25.0, 0.15
        )

        cap_high = engine.evaluate_captain(high, "BALANCED")
        cap_low = engine.evaluate_captain(low, "SAFE")
        cap_med = engine.evaluate_captain(medium, "AGGRESSIVE")
        results.append(("high_reliability_captain", cap_high.captain_expected_points))
        results.append(("low_reliability_captain", cap_low.captain_expected_points))
        results.append(("medium_reliability_captain", cap_med.captain_expected_points))

        # Vice with a reliable captain: P(captain 0 mins) ~ 0.05
        vice_high = engine.evaluate_vice(medium, cap_high, "BALANCED")
        results.append(("vice_with_reliable_captain", vice_high.vice_expected_points))
        # Vice with an unreliable captain: P(captain 0 mins) ~ 0.7
        vice_low = engine.evaluate_vice(medium, cap_low, "BALANCED")
        results.append(("vice_with_unreliable_captain", vice_low.vice_expected_points))

        squad = engine.evaluate_squad(
            [1, 2, 3],
            {1: high, 2: low, 3: medium},
            "BALANCED",
        )
        results.append(("squad_captain", squad["captain"]["player_id"] if squad["captain"] else None))
        results.append(("squad_vice", squad["vice_captain"]["player_id"] if squad["vice_captain"] else None))

        return {
            "tests_run": len(results),
            "results": results,
            "deterministic": True,
        }


# --------------------------------------------------------------------------- #
# Module-level convenience functions (used by tests and integrations)
# --------------------------------------------------------------------------- #


def evaluate_captain(
    player_prediction: PlayerPrediction | None,
    strategy: str = "BALANCED",
) -> CaptaincyEvaluation:
    """Module-level wrapper for CaptaincyIntelligenceEngine.evaluate_captain."""
    return CaptaincyIntelligenceEngine().evaluate_captain(player_prediction, strategy)


def evaluate_vice(
    player_prediction: PlayerPrediction | None,
    captain_prediction: CaptaincyEvaluation | PlayerPrediction | None,
    strategy: str = "BALANCED",
) -> CaptaincyEvaluation:
    """Module-level wrapper for CaptaincyIntelligenceEngine.evaluate_vice."""
    return CaptaincyIntelligenceEngine().evaluate_vice(
        player_prediction, captain_prediction, strategy
    )


def evaluate_squad(
    selected_indices: List[int],
    player_predictions: Dict[int, PlayerPrediction],
    strategy: str = "BALANCED",
) -> Dict[str, Any]:
    """Module-level wrapper for CaptaincyIntelligenceEngine.evaluate_squad."""
    return CaptaincyIntelligenceEngine().evaluate_squad(
        selected_indices, player_predictions, strategy
    )


def run_deterministic_tests() -> Dict[str, Any]:
    """Module-level wrapper for deterministic captaincy checks."""
    return CaptaincyIntelligenceEngine.run_deterministic_tests()


__all__ = [
    "CaptaincyEvaluation",
    "CaptaincyIntelligenceEngine",
    "evaluate_captain",
    "evaluate_vice",
    "evaluate_squad",
    "run_deterministic_tests",
]
