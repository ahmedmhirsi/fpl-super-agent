"""Balanced Decision Framework for FPL strategy evaluation.

Evaluates and compares SAFE, BALANCED, and AGGRESSIVE strategies
using existing Monte Carlo predictions and squad optimizer output.

Design notes:
- Integrates with PredictionEngine and SquadOptimizer modules
- No duplication of prediction/optimization logic
- All scoring weights configurable and testable and sum to 1.0
- Uses existing Monte Carlo distributions, does not invent estimates
- Confidence distinguished from expected points/probability
- Separates business logic from CLI and external APIs
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from .prediction_engine import PredictionEngine, PlayerPrediction
from .optimizer import SquadOptimizer, OptimizerResult


# --------------------------------------------------------------------------- #
# Strategy Weights (configurable, documented, each dict sums to 1.0)
# --------------------------------------------------------------------------- #

# SAFE strategy weights
SAFE = {
    "expected_points_weight": 0.50,      # Weight on expected points
    "downside_weight": 0.30,             # Weight on downside risk (shortfall)
    "minutes_weight": 0.15,              # Weight on minutes reliability
    "fixture_weight": 0.05,              # Weight on fixture quality
    "upside_weight": 0.00,               # Weight on upside potential
    "uncertainty_weight": 0.00,          # Weight on uncertainty (penalized)
}

# BALANCED strategy weights
BALANCED = {
    "expected_points_weight": 0.35,      # Weight on expected points
    "downside_weight": 0.25,             # Weight on downside risk (shortfall)
    "minutes_weight": 0.20,              # Weight on minutes reliability
    "fixture_weight": 0.10,              # Weight on fixture quality
    "upside_weight": 0.05,               # Weight on upside potential
    "uncertainty_weight": 0.05,          # Weight on uncertainty (penalized)
}

# AGGRESSIVE strategy weights
AGGRESSIVE = {
    "expected_points_weight": 0.30,      # Weight on expected points
    "downside_weight": 0.15,             # Weight on downside risk (shortfall)
    "minutes_weight": 0.10,              # Weight on minutes reliability
    "fixture_weight": 0.10,              # Weight on fixture quality
    "upside_weight": 0.30,               # Weight on upside potential
    "uncertainty_weight": 0.05,          # Weight on uncertainty (penalized less)
}

STRATEGY_WEIGHTS: Dict[str, Dict[str, float]] = {
    "SAFE": SAFE,
    "BALANCED": BALANCED,
    "AGGRESSIVE": AGGRESSIVE,
}

STRATEGY_NAMES = ("SAFE", "BALANCED", "AGGRESSIVE")


# --------------------------------------------------------------------------- #
# Strategy Evaluation Result
# --------------------------------------------------------------------------- #


@dataclass
class StrategyEvaluation:
    """Result of evaluating a single strategy."""

    strategy_name: str
    # Core metrics (per-player, or per-Gameweek squad total for squad mode)
    expected_points: float
    p5_points: float
    p50_points: float
    p95_points: float
    downside_risk: float  # expected - p5 (shortfall; higher = riskier)
    upside_potential: float  # P95 minus P50
    minutes_reliability: float  # 0-1, higher = more reliable
    uncertainty: float  # 0-1, higher = more uncertain
    fixture_impact: float  # -1 (hard) to +1 (easy), weighted
    decision_score: float  # Composite score for ranking

    # Strategy-specific factors
    form_emphasis: float  # How much form/expected points matters for this strategy
    risk_emphasis: float  # How much risk matters for this strategy

    # Recommendation support
    rationale: str  # Human-readable explanation of main factors
    confidence: float  # 0-1, how confident we are in this evaluation


# --------------------------------------------------------------------------- #
# Decision Framework Class
# --------------------------------------------------------------------------- #


class DecisionFramework:
    """Evaluates SAFE, BALANCED, and AGGRESSIVE strategies for FPL squad decisions."""

    def __init__(
        self,
        engine: PredictionEngine | None = None,
        optimizer: SquadOptimizer | None = None,
    ) -> None:
        self.engine = engine or PredictionEngine()
        self.optimizer = optimizer
        self._strategy_weights: Dict[str, Dict[str, float]] = {
            name: dict(weights) for name, weights in STRATEGY_WEIGHTS.items()
        }

    # ------------------------------------------------------------------- #
    # Internal helpers
    # ------------------------------------------------------------------- #

    @staticmethod
    def _normalise_strategy(strategy: str) -> str:
        if not isinstance(strategy, str):
            return "BALANCED"
        key = strategy.strip().upper()
        return key if key in STRATEGY_WEIGHTS else "BALANCED"

    def _weights_for(self, strategy: str) -> Dict[str, float]:
        return self._strategy_weights.get(
            self._normalise_strategy(strategy), self._strategy_weights["BALANCED"]
        )

    @staticmethod
    def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return low
        if not np.isfinite(v):
            return low
        return max(low, min(high, v))

    @classmethod
    def _player_metrics(cls, pred: PlayerPrediction) -> Dict[str, float]:
        """Compute per-Gameweek summary metrics for one player prediction."""
        raw = np.asarray(pred.expected_points, dtype=float)
        if raw.size == 0:
            return {
                "expected_points": 0.0,
                "p5_points": 0.0,
                "p50_points": 0.0,
                "p95_points": 0.0,
                "downside_risk": 0.0,
                "upside_potential": 0.0,
                "minutes_reliability": 0.0,
                "uncertainty": 1.0,
                "fixture_impact": 0.0,
                "confidence": 0.0,
            }

        # Flatten across the 5 GW horizon and simulations so each observation is
        # one simulated player-Gameweek outcome.
        flat = raw.reshape(-1)
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            flat = np.zeros(1, dtype=float)

        expected_points = float(np.mean(flat))
        p5_points = float(np.percentile(flat, 5))
        p50_points = float(np.percentile(flat, 50))
        p95_points = float(np.percentile(flat, 95))
        downside_risk = max(0.0, expected_points - p5_points)
        upside_potential = max(0.0, p95_points - p50_points)

        minutes_dist = getattr(pred, "minutes_distribution", None)
        minutes_reliability = cls._clamp(
            getattr(minutes_dist, "confidence", 0.0)
        )
        uncertainty = cls._clamp(
            (p95_points - p5_points) / max(expected_points, 1e-3)
        )
        fixture_impact = cls._clamp(
            getattr(pred, "fixture_difficulty_impact", 0.0), -1.0, 1.0
        )
        return {
            "expected_points": expected_points,
            "p5_points": p5_points,
            "p50_points": p50_points,
            "p95_points": p95_points,
            "downside_risk": downside_risk,
            "upside_potential": upside_potential,
            "minutes_reliability": minutes_reliability,
            "uncertainty": uncertainty,
            "fixture_impact": fixture_impact,
            "confidence": minutes_reliability,
        }

    @staticmethod
    def _score(metrics: Dict[str, float], weights: Dict[str, float]) -> float:
        return float(
            weights.get("expected_points_weight", 0.35)
            * metrics["expected_points"]
            - weights.get("downside_weight", 0.25) * metrics["downside_risk"]
            + weights.get("minutes_weight", 0.20) * metrics["minutes_reliability"]
            + weights.get("fixture_weight", 0.10) * metrics["fixture_impact"]
            + weights.get("upside_weight", 0.05) * metrics["upside_potential"]
            - weights.get("uncertainty_weight", 0.05) * metrics["uncertainty"]
        )

    @staticmethod
    def _rationale(metrics: Dict[str, float], weights: Dict[str, float]) -> str:
        factors: List[str] = []
        if weights.get("expected_points_weight", 0.0) > 0.25:
            factors.append(
                f"expected points weight={weights['expected_points_weight']:.2f}"
            )
        if weights.get("downside_weight", 0.0) > 0.15:
            factors.append(
                f"downside risk weight={weights['downside_weight']:.2f}"
            )
        if weights.get("minutes_weight", 0.0) > 0.10:
            factors.append(
                f"minutes reliability weight={weights['minutes_weight']:.2f}"
            )
        if weights.get("fixture_weight", 0.0) > 0.05:
            factors.append(f"fixture weight={weights['fixture_weight']:.2f}")
        if weights.get("upside_weight", 0.0) > 0.10:
            factors.append(f"upside weight={weights['upside_weight']:.2f}")
        if not factors:
            factors.append("balanced assessment")
        return (
            "; ".join(factors)
            + f" (E={metrics['expected_points']:.2f}, "
            f"downside={metrics['downside_risk']:.2f})"
        )

    # ------------------------------------------------------------------- #
    # Core Evaluation: Single Player
    # ------------------------------------------------------------------- #

    def evaluate_player(
        self,
        player_prediction: PlayerPrediction,
        strategy: str = "BALANCED",
    ) -> StrategyEvaluation:
        """Evaluate a single player under a given strategy.

        Parameters:
            player_prediction: Monte Carlo prediction for the player
            strategy: "SAFE", "BALANCED", or "AGGRESSIVE"

        Returns:
            StrategyEvaluation with per-Gameweek metrics and rationale
        """
        strategy_key = self._normalise_strategy(strategy)
        weights = self._weights_for(strategy_key)

        if player_prediction is None:
            return self._empty_evaluation(strategy_key, "no player prediction")

        metrics = self._player_metrics(player_prediction)
        score = self._score(metrics, weights)

        return StrategyEvaluation(
            strategy_name=strategy_key,
            expected_points=metrics["expected_points"],
            p5_points=metrics["p5_points"],
            p50_points=metrics["p50_points"],
            p95_points=metrics["p95_points"],
            downside_risk=metrics["downside_risk"],
            upside_potential=metrics["upside_potential"],
            minutes_reliability=metrics["minutes_reliability"],
            uncertainty=metrics["uncertainty"],
            fixture_impact=metrics["fixture_impact"],
            decision_score=score,
            rationale=self._rationale(metrics, weights),
            confidence=metrics["confidence"],
            form_emphasis=weights.get("expected_points_weight", 0.35),
            risk_emphasis=weights.get("downside_weight", 0.25),
        )

    # ------------------------------------------------------------------- #
    # Strategy Evaluation: Squad-Level
    # ------------------------------------------------------------------- #

    def evaluate_squad(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        strategy: str = "BALANCED",
    ) -> StrategyEvaluation:
        """Evaluate a full squad under a given strategy.

        Parameters:
            selected_indices: Player identifiers/indices selected in the squad
            player_predictions: Dict mapping player_id -> PlayerPrediction
            strategy: "SAFE", "BALANCED", or "AGGRESSIVE"

        Returns:
            StrategyEvaluation with squad-level metrics (expected points are
            sums across the selected players for one Gameweek; reliability,
            uncertainty and fixture impact are player averages).
        """
        strategy_key = self._normalise_strategy(strategy)
        weights = self._weights_for(strategy_key)

        if not selected_indices:
            return self._empty_evaluation(strategy_key, "no squad selected")

        per_player: List[Dict[str, float]] = []
        for pid in selected_indices:
            pred = player_predictions.get(pid) if player_predictions else None
            if pred is not None:
                per_player.append(self._player_metrics(pred))

        if not per_player:
            return self._empty_evaluation(strategy_key, "no valid predictions")

        n = len(per_player)
        metrics = {
            "expected_points": sum(m["expected_points"] for m in per_player),
            "p5_points": sum(m["p5_points"] for m in per_player),
            "p50_points": sum(m["p50_points"] for m in per_player),
            "p95_points": sum(m["p95_points"] for m in per_player),
            "downside_risk": sum(m["downside_risk"] for m in per_player),
            "upside_potential": sum(m["upside_potential"] for m in per_player),
            "minutes_reliability": sum(m["minutes_reliability"] for m in per_player) / n,
            "uncertainty": min(
                1.0, sum(m["uncertainty"] for m in per_player) / n
            ),
            "fixture_impact": sum(m["fixture_impact"] for m in per_player) / n,
            "confidence": sum(m["confidence"] for m in per_player) / n,
        }
        score = self._score(metrics, weights)

        return StrategyEvaluation(
            strategy_name=strategy_key,
            expected_points=metrics["expected_points"],
            p5_points=metrics["p5_points"],
            p50_points=metrics["p50_points"],
            p95_points=metrics["p95_points"],
            downside_risk=metrics["downside_risk"],
            upside_potential=metrics["upside_potential"],
            minutes_reliability=metrics["minutes_reliability"],
            uncertainty=metrics["uncertainty"],
            fixture_impact=metrics["fixture_impact"],
            decision_score=score,
            rationale=self._rationale(metrics, weights),
            confidence=metrics["confidence"],
            form_emphasis=weights.get("expected_points_weight", 0.35),
            risk_emphasis=weights.get("downside_weight", 0.25),
        )

    def _empty_evaluation(
        self, strategy: str, reason: str = "no data available"
    ) -> StrategyEvaluation:
        """Return an empty evaluation for no-data cases."""
        strategy_key = self._normalise_strategy(strategy)
        weights = self._weights_for(strategy_key)
        return StrategyEvaluation(
            strategy_name=strategy_key,
            expected_points=0.0,
            p5_points=0.0,
            p50_points=0.0,
            p95_points=0.0,
            downside_risk=0.0,
            upside_potential=0.0,
            minutes_reliability=0.0,
            uncertainty=1.0,  # maximally uncertain with no data
            fixture_impact=0.0,
            decision_score=0.0,
            rationale=reason,
            confidence=0.0,
            form_emphasis=weights.get("expected_points_weight", 0.35),
            risk_emphasis=weights.get("downside_weight", 0.25),
        )


# ------------------------------------------------------------------- #
# Convenience Functions
# ------------------------------------------------------------------- #


def evaluate_strategies(
    engine: PredictionEngine | None,
    optimizer: SquadOptimizer | None,
    selected_indices: List[int],
    player_predictions: Dict[int, PlayerPrediction],
    strategy: str | None = None,
    decision_framework: DecisionFramework | None = None,
) -> Dict[str, StrategyEvaluation]:
    """Evaluate all three strategies and return results keyed by name.

    ``strategy`` is retained for backwards compatibility and is ignored: all
    three strategies are always evaluated so they can be compared.
    """
    framework = decision_framework or DecisionFramework(
        engine=engine, optimizer=optimizer
    )
    results: Dict[str, StrategyEvaluation] = {}
    for name in STRATEGY_NAMES:
        results[name] = framework.evaluate_squad(
            selected_indices, player_predictions or {}, name
        )
    return results


def recommend_strategy(
    engine: PredictionEngine | None,
    optimizer: SquadOptimizer | None,
    selected_indices: List[int],
    player_predictions: Dict[int, PlayerPrediction],
    decision_framework: DecisionFramework | None = None,
) -> Dict[str, Any]:
    """Recommend the best strategy with full comparison.

    Returns:
        Dict with SAFE, BALANCED, AGGRESSIVE evaluations and a recommended
        strategy ranked by decision_score (higher is better).
    """
    results = evaluate_strategies(
        engine,
        optimizer,
        selected_indices,
        player_predictions,
        decision_framework=decision_framework,
    )

    ranked = sorted(
        results.items(),
        key=lambda item: item[1].decision_score,
        reverse=True,
    )
    recommended = ranked[0][0] if ranked else "BALANCED"

    comparison = [
        {
            "strategy": name,
            "score": result.decision_score,
            "expected_points": result.expected_points,
            "downside_risk": result.downside_risk,
            "upside_potential": result.upside_potential,
            "minutes_reliability": result.minutes_reliability,
            "uncertainty": result.uncertainty,
        }
        for name, result in ranked
    ]

    return {
        "recommended": recommended,
        "comparison": comparison,
        "all_evaluations": results,
    }


# ------------------------------------------------------------------- #
# Module-level utility functions
# ------------------------------------------------------------------- #


def get_strategy_weights(strategy: str) -> Dict[str, float]:
    """Return a copy of the weight configuration for a given strategy."""
    key = strategy.strip().upper() if isinstance(strategy, str) else "BALANCED"
    return dict(STRATEGY_WEIGHTS.get(key, BALANCED))


# ------------------------------------------------------------------- #
# Module export
# ------------------------------------------------------------------- #

__all__ = [
    "DecisionFramework",
    "StrategyEvaluation",
    "evaluate_strategies",
    "recommend_strategy",
    "get_strategy_weights",
    "SAFE",
    "BALANCED",
    "AGGRESSIVE",
    "STRATEGY_WEIGHTS",
    "STRATEGY_NAMES",
]
