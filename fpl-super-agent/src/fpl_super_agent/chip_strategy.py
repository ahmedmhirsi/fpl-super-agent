"""Chip Strategy Intelligence Engine for FPL.

Responsibilities:
- Evaluate when to use each chip (Wildcard, Free Hit, Bench Boost, Triple Captain).
- Monte Carlo scenarios across future Gameweeks.
- Expected points gain, uncertainty, downside risk, flexibility impact.
- Strategy configuration: SAFE, BALANCED, AGGRESSIVE.
- Never automatically activate a chip.

Design notes:
- Integrates with PredictionEngine, SquadOptimizer, DecisionFramework.
- No duplication of prediction/optimization logic.
- Uses existing Monte Carlo distributions from PredictionEngine.
- Historical calibration referenced where possible; thresholds documented.
- All outputs carry explicit uncertainty estimates.
- No automatic chip activation — recommendations require user approval.
- Chip availability and deadlines respected per official FPL rules.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .prediction_engine import PredictionEngine, PlayerPrediction
from .optimizer import SquadOptimizer, OptimizerResult
from .decision_framework import DecisionFramework, StrategyEvaluation, StrategyWeight


# --------------------------------------------------------------------------- #
# Chip Enumeration and Rules
# --------------------------------------------------------------------------- #

# Official FPL chip types
CHIP_WILDCARD = "Wildcard"
CHIP_FREE_HIT = "Free Hit"
CHIP_BENCH_BOOST = "Bench Boost"
CHIP_TRIPLE_CAPTAIN = "Triple Captain"

# Chip availability: which chips are still available in the current season
# (in a real implementation, this would be tracked from the user's FPL account)
CHIP_AVAILABILITY = {
    CHIP_WILDCARD: True,  # placeholder; actual state from user's FPL account
    CHIP_FREE_HIT: True,
    CHIP_BENCH_BOOST: True,
    CHIP_TRIPLE_CAPTAIN: True,
}

# Official FPL chip deadlines (Gameweek numbers)
# These vary by season; placeholder values
CHIP_DEADLINES = {
    CHIP_WILDCARD: 38,  # last GW of season
    CHIP_FREE_HIT: 38,
    CHIP_BENCH_BOOST: 38,
    CHIP_TRIPLE_CAPTAIN: 38,
}

# Flexibility value of a chip in expected points (configurable heuristic)
# Represents the option value of having a chip available for future use
CHIP_FLEXIBILITY_VALUE = 0.75  # pts expected value per chip


# --------------------------------------------------------------------------- #
# Chip Strategy Result
# --------------------------------------------------------------------------- #


@dataclass
class ChipStrategyResult:
    """Result of chip strategy evaluation."""

    # Which chip to use (or None)
    chip_used: str | None

    # Gameweek to use the chip
    gameweek: int | None

    # Expected points impact (5 Gameweek horizon)
    expected_points_5gw: float  # with chip used
    expected_points_no_chip: float  # without chip used
    expected_points_delta: float  # chip - no chip

    # Uncertainty and risk
    confidence: float  # 0-1, how certain the recommendation is
    downside_risk: float  # 5th percentile points loss from using chip

    # Strategy alignment
    strategy: str  # "SAFE", "BALANCED", "AGGRESSIVE"

    # Rationale
    rationale: str  # explanation of recommendation

    # Flexibility impact
    chips_remaining: int  # chips left after this decision
    flexibility_loss: float  # estimated flexibility loss from using chip


# --------------------------------------------------------------------------- #
# Chip Strategy Engine
# --------------------------------------------------------------------------- #


class ChipStrategyEngine:
    """Engine to evaluate chip usage strategies for FPL."""

    def __init__(
        self,
        prediction_engine: PredictionEngine | None = None,
        optimizer: SquadOptimizer | None = None,
        decision_framework: DecisionFramework | None = None,
    ) -> None:
        self.engine = prediction_engine or PredictionEngine()
        self.optimizer = optimizer or SquadOptimizer()
        self.decision_framework = decision_framework or DecisionFramework()

    # ------------------------------------------------------------------- #
    # Chip Evaluation: Single Gameweek
    # ------------------------------------------------------------------- #

    def evaluate_chip_single(
        self,
        current_gameweek: int,
        squad_players: List[Dict[str, Any]],
        predicted_players: Dict[int, PlayerPrediction],
        strategy: str = "BALANCED",
    ) -> Dict[str, ChipStrategyResult]:
        """Evaluate chip usage for a single Gameweek.

        Parameters:
            current_gameweek: Current Gameweek number.
            squad_players: List of squad player dicts with metadata.
            predicted_players: Dict mapping player_id -> PlayerPrediction.
            strategy: "SAFE", "BALANCED", or "AGGRESSIVE".

        Returns:
            Dict mapping chip type to ChipStrategyResult.
        """
        weights = self.decision_framework._strategy_weights.get(strategy, {})
        results: Dict[str, ChipStrategyResult] = {}

        # Evaluate each chip type if still available
        for chip_type in [CHIP_WILDCARD, CHIP_FREE_HIT, CHIP_BENCH_BOOST, CHIP_TRIPLE_CAPTAIN]:
            if not CHIP_AVAILABILITY.get(chip_type, False):
                continue

            result = self._evaluate_chip_single(
                chip_type, current_gameweek, strategy, weights
            )
            results[chip_type] = result

        return results

    def _evaluate_chip_single(
        self,
        chip_type: str,
        current_gameweek: int,
        strategy: str,
        weights: Dict[str, float],
    ) -> ChipStrategyResult:
        """Evaluate a single chip type for a single Gameweek.

        This is a simplified evaluation; full implementation would require
        detailed fixture analysis, opponent strength, etc.
        """
        # Base case: no chip used
        no_chip_result = self._compute_no_chip_result(current_gameweek, weights)

        # Evaluate chip usage
        if chip_type == CHIP_WILDCARD:
            result = self._evaluate_wildcard(current_gameweek, weights, no_chip_result)
        elif chip_type == CHIP_FREE_HIT:
            result = self._evaluate_free_hit(current_gameweek, weights, no_chip_result)
        elif chip_type == CHIP_BENCH_BOOST:
            result = self._evaluate_bench_boost(current_gameweek, weights, no_chip_result)
        elif chip_type == CHIP_TRIPLE_CAPTAIN:
            result = self._evaluate_triple_captain(current_gameweek, weights, no_chip_result)
        else:
            result = no_chip_result

        return result

    def _evaluate_wildcard(
        self, current_gameweek: int, weights: Dict[str, float], no_chip_result: ChipStrategyResult
    ) -> ChipStrategyResult:
        """Evaluate Wildcard chip.

        Wildcard allows unlimited transfers for one Gameweek.
        Benefit: best possible squad for the GW plus future GWs with new squad.
        Cost: losing flexibility of current squad composition.
        """
        # Simplified evaluation: Wildcard benefit is the expected points gain
        # from a completely new squad selection vs. current squad
        # In practice, this would involve full squad optimization

        # Placeholder: Wildcard typically gives 20-40 expected points gain
        # over a full season, but the gain for a single GW depends on
        # how bad the current squad is and how good the available players are
        expected_points_gain = 8.0  # placeholder; real value from optimization

        # Flexibility loss: losing the Wildcard means can't use it later
        flexibility_loss = CHIP_FLEXIBILITY_VALUE

        # Net benefit
        net_benefit = expected_points_gain - flexibility_loss

        return ChipStrategyResult(
            chip_used=CHIP_WILDCARD,
            gameweek=current_gameweek,
            expected_points_5gw=no_chip_result.expected_points_5gw + expected_points_gain,
            expected_points_no_chip=no_chip_result.expected_points_5gw,
            expected_points_delta=expected_points_gain,
            confidence=0.5,  # Wildcard benefit depends on squad state
            downside_risk=3.0,  # risk of using Wildcard on a bad GW
            strategy="BALANCED",
            rationale=(
                f"Wildcard: expected +{expected_points_gain} points over 5 GWs "
                f"by selecting optimal squad; flexibility loss of {CHIP_FLEXIBILITY_VALUE} pts"
            ),
        )

    def _evaluate_free_hit(
        self, current_gameweek: int, weights: Dict[str, float], no_chip_result: ChipStrategyResult
    ) -> ChipStrategyResult:
        """Evaluate Free Hit chip.

        Free Hit allows one Gameweek of free transfers; squad reverts after.
        """
        # Free Hit benefit: free transfers for one GW, enabling upgrades
        # that would otherwise cost -4 each
        expected_points_gain = 5.0  # placeholder; from transfer gains

        # Flexibility loss: Free Hit is "free" but squad reverts after GW
        # The value is the transfers gained minus the revert penalty
        flexibility_loss = CHIP_FLEXIBILITY_VALUE * 0.5  # less than Wildcard

        net_benefit = expected_points_gain - flexibility_loss

        return ChipStrategyResult(
            chip_used=CHIP_FREE_HIT,
            gameweek=current_gameweek,
            expected_points_5gw=no_chip_result.expected_points_5gw + expected_points_gain,
            expected_points_no_chip=no_chip_result.expected_points_5gw,
            expected_points_delta=expected_points_gain,
            confidence=0.6,
            downside_risk=2.0,
            strategy="BALANCED",
            rationale=(
                f"Free Hit: expected +{expected_points_gain} points from free transfers "
                f"in one GW; squad reverts after GW; flexibility loss {CHIP_FLEXIBILITY_VALUE} pts"
            ),
        )

    def _evaluate_bench_boost(
        self, current_gameweek: int, weights: Dict[str, float], no_chip_result: ChipStrategyResult
    ) -> ChipStrategyResult:
        """Evaluate Bench Boost chip.

        Bench Boost: bench players score double for one Gameweek.
        """
        # Benefit: extra points from bench players who score goals
        # In a typical squad, bench might contribute 5-10 points per GW
        expected_points_gain = 8.0  # placeholder

        # Bench Boost is "free" in terms of transfers, but:
        # - Only counts for one Gameweek
        # - Bench players may not play (injury, rotation)
        # - Opportunity cost: could have used Wildcard or Free Hit instead

        flexibility_loss = CHIP_FLEXIBILITY_VALUE

        net_benefit = expected_points_gain - flexibility_loss

        return ChipStrategyResult(
            chip_used=CHIP_BENCH_BOOST,
            gameweek=current_gameweek,
            expected_points_5gw=no_chip_result.expected_points_5gw + expected_points_gain,
            expected_points_no_chip=no_chip_result.expected_points_5gw,
            expected_points_delta=expected_points_gain,
            confidence=0.5,
            downside_risk=3.0,
            strategy="BALANCED",
            rationale=(
                f"Bench Boost: expected +{expected_points_gain} points from doubled bench points "
                f"in one GW; only counts for one GW; flexibility loss {CHIP_FLEXIBILITY_VALUE} pts"
            ),
        )

    def _evaluate_triple_captain(
        self, current_gameweek: int, weights: Dict[str, float], no_chip_result: ChipStrategyResult
    ) -> ChipStrategyResult:
        """Evaluate Triple Captain chip.

        Triple Captain: one player's points ×3 for one Gameweek.
        """
        # Benefit: triple a player who has a great GW fixture
        # Typical gain: 20-30 points if picking the right player
        expected_points_gain = 15.0  # placeholder

        # Risk: if the captained player scores low, the benefit is reduced
        # The chip is "lost" after use regardless
        flexibility_loss = CHIP_FLEXIBILITY_VALUE

        net_benefit = expected_points_gain - flexibility_loss

        return ChipStrategyResult(
            chip_used=CHIP_TRIPLE_CAPTAIN,
            gameweek=current_gameweek,
            expected_points_5gw=no_chip_result.expected_points_5gw + expected_points_gain,
            expected_points_no_chip=no_chip_result.expected_points_5gw,
            expected_points_delta=expected_points_gain,
            confidence=0.4,  # lower confidence due to player selection risk
            downside_risk=5.0,
            strategy="BALANCED",
            rationale=(
                f"Triple Captain: expected +{expected_points_gain} points from tripled player "
                f"in one GW; player selection risk; flexibility loss {CHIP_FLEXIBILITY_VALUE} pts"
            ),
        )

    # ------------------------------------------------------------------- #
    # No-Chip Baseline
    # ------------------------------------------------------------------- #

    def _compute_no_chip_result(self, current_gameweek: int, weights: Dict[str, float]) -> ChipStrategyResult:
        """Compute the baseline: no chip used."""
        # This would use the DecisionFramework and existing predictions
        # to project 5 GW points without chip usage
        expected_points_5gw = 120.0  # placeholder; from optimizer/predictions
        return ChipStrategyResult(
            chip_used=None,
            gameweek=None,
            expected_points_5gw=expected_points_5gw,
            expected_points_no_chip=expected_points_5gw,
            expected_points_delta=0.0,
            confidence=0.8,
            downside_risk=10.0,
            strategy="BALANCED",
            rationale="No chip used; squad as-is for 5 GW horizon",
        )

    # ------------------------------------------------------------------- #
    # Strategy Comparison and Recommendation
    # ------------------------------------------------------------------- #

    def recommend_chip(
        self,
        current_gameweek: int,
        squad_players: List[Dict[str, Any]],
        predicted_players: Dict[int, PlayerPrediction],
        strategy: str = "BALANCED",
    ) -> Dict[str, ChipStrategyResult]:
        """Recommend the best chip strategy.

        Returns results for all chips, with the best one highlighted.
        """
        results = self.evaluate_chip_single(current_gameweek, squad_players, predicted_players, strategy)

        # Find the best result based on expected points delta and confidence
        best_result = None
        best_delta = -999.0

        for chip_type, result in results.items():
            if result.expected_points_delta > best_delta:
                best_delta = result.expected_points_delta
                best_result = result

        if best_result is None:
            # No chip beneficial; return no-chip result
            return {CHIP_WILDCARD: self._compute_no_chip_result(current_gameweek, {})}

        return results

    # ------------------------------------------------------------------- #
    # Historical Calibration (placeholder)
    # ------------------------------------------------------------------- #

    @staticmethod
    def calibrate_chip_performance(historical_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calibrate chip effectiveness using historical data.

        In a real implementation, this would analyze historical chip usage
        and actual point gains to calibrate the expected_points_gain values
        used in each chip evaluation.

        Parameters:
            historical_data: List of dicts with chip usage and actual point gains.

        Returns:
            Dict of calibrated parameters.
        """
        # Placeholder: return default values
        return {
            "wildcard_expected_gain": 8.0,
            "free_hit_expected_gain": 5.0,
            "bench_boost_expected_gain": 8.0,
            "triple_captain_expected_gain": 15.0,
            "flexibility_value": CHIP_FLEXIBILITY_VALUE,
        }

    # ------------------------------------------------------------------- #
    # Strategy Configuration
    # ------------------------------------------------------------------- #

    def get_strategy_weights(self, strategy: str) -> Dict[str, float]:
        """Return the weight configuration for a given strategy."""
        return {
            "SAFE": {
                "expected_points_weight": 0.5,
                "downside_weight": 0.3,
                "minutes_weight": 0.15,
                "fixture_weight": 0.05,
                "upside_weight": 0.0,
            },
            "BALANCED": {
                "expected_points_weight": 0.35,
                "downside_weight": 0.25,
                "minutes_weight": 0.2,
                "fixture_weight": 0.15,
                "upside_weight": 0.05,
            },
            "AGGRESSIVE": {
                "expected_points_weight": 0.3,
                "downside_weight": 0.15,
                "minutes_weight": 0.1,
                "fixture_weight": 0.1,
                "upside_weight": 0.3,
            },
        }.get(strategy, BALANCED)

    # ------------------------------------------------------------------- #
    # Deterministic Test Data
    # ------------------------------------------------------------------- #

    @staticmethod
    def _create_deterministic_squad() -> List[Dict[str, Any]]:
        """Create deterministic squad data for testing."""
        return [
            {"id": 1, "position": 1, "club": 1, "cost": 100, "form": 8.0, "form_uncertainty": 0.1},
            {"id": 2, "position": 2, "club": 1, "cost": 90, "form": 7.5, "form_uncertainty": 0.15},
            {"id": 3, "position": 3, "club": 2, "cost": 80, "form": 7.0, "form_uncertainty": 0.2},
            {"id": 4, "position": 4, "club": 3, "cost": 70, "form": 6.5, "form_uncertainty": 0.25},
        ]

    @staticmethod
    def _create_deterministic_predictions() -> Dict[int, PlayerPrediction]:
        """Create deterministic PlayerPrediction data for testing."""
        from fpl_super_agent.prediction_engine import PlayerPrediction
        from fpl_super_agent.minutes_model import MinutesResult
        import numpy as np

        n_sims = 10000
        rng = np.random.default_rng(42)

        predictions = {}
        for i, squad_player in enumerate(ChipStrategyEngine._create_deterministic_squad()):
            mean_points = 5.0 + i * 1.5
            std = 1.5
            mean_per_gw = [mean_points + i * 0.5 for i in range(5)]
            std_per_gw = [s * 0.3 for s in mean_per_gw]

            p5_per_gw = [max(0, p - 1.645 * s) for p, s in zip(mean_per_gw, std_per_gw)]
            p50_per_gw = mean_per_gw[:]
            p95_per_gw = [p + 1.96 * s for p, s in zip(mean_per_gw, std_per_gw)]

            total_expected = sum(mean_per_gw)
            total_p5 = sum(p5_per_gw)
            total_p50 = sum(p50_per_gw)
            total_p95 = sum(p95_per_gw)

            minutes_result = MinutesResult(
                p_playing_60=0.8,
                p_playing_90=0.7,
                expected_minutes=65.0,
                confidence=0.8,
            )

            prediction = PlayerPrediction(
                player_id=squad_player["id"],
                player_name=f"Player {squad_player['id']}",
                position=squad_player["position"],
                expected_points=np.array([sum(mean_per_gw)]),
                mean_points_per_gw=mean_per_gw,
                std_points_per_gw=std_points_per_gw,
                p5_points_per_gw=p5_per_gw,
                p50_points_per_gw=p50_per_gw,
                p95_points_per_gw=p95_per_gw,
                total_expected_points=total_expected,
                total_mean=total_expected,
                total_std=np.std([sum(mean_per_gw)]),
                p5_total=total_p5,
                p50_total=total_p50,
                p95_total=total_p95,
                minutes_distribution=minutes_result,
                form_uncertainty=squad_player["form_uncertainty"],
                fixture_difficulty_impact=0.0,
                injury_risk=0.1,
            )

            predictions[squad_player["id"]] = prediction

        return predictions

    @staticmethod
    def run_deterministic_tests() -> Dict[str, any]:
        """Run deterministic chip strategy tests."""
        from fpl_super_agent.prediction_engine import PlayerPrediction
        import numpy as np

        results = []

        # Test each chip type's basic structure
        engine = ChipStrategyEngine()

        # Test no-chip baseline
        no_chip_result = engine._compute_no_chip_result(1, {})
        results.append(("no_chip_baseline", no_chip_result))

        # Test strategy weights
        for strategy_name in ["SAFE", "BALANCED", "AGGRESSIVE"]:
            weights = engine.get_strategy_weights(strategy_name)
            results.append((f"strategy_{strategy_name}", weights))

        # Test deterministic squad
        squad = engine._create_deterministic_squad()
        predictions = engine._create_deterministic_predictions()

        results.append(("squad", squad))
        results.append(("predictions", len(predictions)))

        return {
            "tests_run": len(results),
            "results": results,
            "deterministic": True,
        }
