"""Balanced Decision Framework for FPL strategy evaluation.

Evaluates and compares SAFE, BALANCED, and AGGRESSIVE strategies
using existing Monte Carlo predictions and squad optimizer output.

Design notes:
- Integrates with PredictionEngine and SquadOptimizer modules
- No duplication of prediction/optimization logic
- All scoring weights configurable and testable
- Uses existing Monte Carlo distributions, does not invent estimates
- Confidence distinguished from expected points/probability
- Separates business logic from CLI and external APIs
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .prediction_engine import PredictionEngine, PlayerPrediction
from .optimizer import SquadOptimizer, OptimizerResult


# --------------------------------------------------------------------------- #
# Strategy Weights (configurable, documented)
# --------------------------------------------------------------------------- #

# SAFE strategy weights
SAFE = {
    "expected_points_weight": 0.5,      # Weight on expected points
    "downside_weight": 0.3,              # Weight on downside risk (5th percentile)
    "minutes_weight": 0.15,              # Weight on minutes reliability
    "fixture_weight": 0.05,              # Weight on fixture quality
    "uncertainty_weight": 0.0,           # Weight on uncertainty (minimize)
}

# BALANCED strategy weights
BALANCED = {
    "expected_points_weight": 0.35,      # Weight on expected points
    "downside_weight": 0.25,              # Weight on downside risk
    "minutes_weight": 0.2,               # Weight on minutes reliability
    "fixture_weight": 0.15,              # Weight on fixture quality
    "upside_weight": 0.05,               # Weight on upside potential
    "uncertainty_weight": 0.05,          # Weight on uncertainty (penalized)
}

# AGGRESSIVE strategy weights
AGGRESSIVE = {
    "expected_points_weight": 0.3,       # Weight on expected points
    "downside_weight": 0.15,              # Weight on downside risk
    "minutes_weight": 0.1,               # Weight on minutes reliability
    "fixture_weight": 0.1,               # Weight on fixture quality
    "upside_weight": 0.3,                # Weight on upside potential
    "uncertainty_weight": 0.05,          # Weight on uncertainty (penalized less)
}


# --------------------------------------------------------------------------- #
# Strategy Evaluation Result
# --------------------------------------------------------------------------- #


@dataclass
class StrategyEvaluation:
    """Result of evaluating a single strategy."""
    
    strategy_name: str
    # Core metrics
    expected_points: float
    p5_points: float
    p50_points: float
    p95_points: float
    downside_risk: float  # P5 or equivalent
    upside_potential: float  # P95 minus P50
    minutes_reliability: float  # 0-1, higher = more reliable
    uncertainty: float  # 0-1, higher = more uncertain
    fixture_impact: float  # -1 (hard) to +1 (easy), weighted
    decision_score: float  # Composite score for ranking
    
    # Strategy-specific factors
    form_emphasis: float  # How much form matters for this strategy
    risk_emphasis: float  # How much risk matters for this strategy
    
    # Recommendation support
    rationale: str  # Human-readable explanation of main factors
    confidence: float  # 0-1, how confident we are in this evaluation


# --------------------------------------------------------------------------- #
# Decision Framework Class
# --------------------------------------------------------------------------- #


class DecisionFramework:
    """Evaluates SAFE, BALANCED, and AGGRESSIVE strategies for FPL squad decisions."""
    
    def __init__(self, engine: PredictionEngine | None = None,
                 optimizer: SquadOptimizer | None = None) -> None:
        self.engine = engine or PredictionEngine()
        self.optimizer = optimizer
        self._strategy_weights = {
            "SAFE": SAFE,
            "BALANCED": BALANCED,
            "AGGRESSIVE": AGGRESSIVE,
        }
    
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
            StrategyEvaluation with all metrics and rationale
        """
        weights = self._strategy_weights.get(strategy, BALANCED)
        
        # Core metrics from the prediction
        expected_points = float(np.mean(player_prediction.expected_points))
        p5_points = float(np.percentile(player_prediction.expected_points, 5))
        p50_points = float(np.percentile(player_prediction.expected_points, 50))
        p95_points = float(np.percentile(player_prediction.expected_points, 95))
        
        # Downside risk: use P5 or a custom risk metric
        downside_risk = p5_points  # The 5th percentile = downside
        
        # Upside potential: P95 minus P50
        upside_potential = p95_points - p50_points
        
        # Minutes reliability from the prediction's minutes distribution
        minutes_reliability = player_prediction.minutes_distribution.confidence
        
        # Uncertainty: based on spread of distribution
        uncertainty = min(1.0, (p95_points - p5_points) / max(expected_points, 1e-3))
        uncertainty = min(uncertainty, 1.0)
        
        # Fixture impact: from the prediction's fixture_difficulty_impact
        fixture_impact = player_prediction.fixture_difficulty_impact
        
        # Strategy-specific weighting
        ew = weights["expected_points_weight"]
        dw = weights["downside_weight"]
        mw = weights["minutes_weight"]
        fw = weights["fixture_weight"]
        uw = weights.get("upside_weight", 0.0)
        
        # Composite decision score
        # Higher is better; penalties for downside and uncertainty
        score = (ew * expected_points 
                 - dw * downside_risk 
                 + mw * minutes_reliability 
                 + fw * fixture_impact 
                 + uw * upside_potential)
        
        # Strategy-specific form and risk emphasis
        if strategy == "SAFE":
            form_emphasis = 0.8
            risk_emphasis = 0.9
        elif strategy == "BALANCED":
            form_emphasis = 0.5
            risk_emphasis = 0.5
        else:  # AGGRESSIVE
            form_emphasis = 0.3
            risk_emphasis = 0.2
        
        # Rationale: main factors affecting the evaluation
        main_factors = []
        if ew > 0.3:
            main_factors.append(f"expected points weight={ew:.2f}")
        if dw > 0.2:
            main_factors.append(f"downside risk weight={dw:.2f}")
        if mw > 0.1:
            main_factors.append(f"minutes reliability weight={mw:.2f}")
        if fw > 0.1:
            main_factors.append(f"fixture weight={fw:.2f}")
        if uw > 0.1:
            main_factors.append(f"upside weight={uw:.2f}")
        
        rationale = "; ".join(main_factors) if main_factors else "balanced assessment"
        
        # Confidence: based on minutes reliability and distribution spread
        confidence = player_prediction.minutes_distribution.confidence
        
        return StrategyEvaluation(
            strategy_name=strategy,
            expected_points=expected_points,
            p5_points=p5_points,
            p50_points=p50_points,
            p95_points=p95_points,
            downside_risk=downside_risk,
            upside_potential=upside_potential,
            minutes_reliability=minutes_reliability,
            uncertainty=uncertainty,
            fixture_impact=fixture_impact,
            decision_score=score,
            rationale=rationale,
            confidence=confidence,
            form_emphasis=form_emphasis,
            risk_emphasis=risk_emphasis,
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
            selected_indices: List of player indices selected in the squad
            player_predictions: Dict mapping player_id -> PlayerPrediction
            strategy: "SAFE", "BALANCED", or "AGGRESSIVE"
            
        Returns:
            StrategyEvaluation with squad-level metrics
        """
        weights = self._strategy_weights.get(strategy, BALANCED)
        
        if not selected_indices:
            return self._empty_evaluation(strategy)
        
        # Aggregate metrics across all selected players
        all_expected = []
        all_p5 = []
        all_p95 = []
        total_minutes_reliability = 0.0
        total_uncertainty = 0.0
        total_fixture_impact = 0.0
        total_upside = 0.0
        total_downside = 0.0
        n_players = len(selected_indices)
        
        for pid in selected_indices:
            pred = player_predictions.get(pid)
            if pred is None:
                continue
            
            all_expected.append(float(np.mean(pred.expected_points)))
            all_p5.append(float(np.percentile(pred.expected_points, 5)))
            all_p95.append(float(np.percentile(pred.expected_points, 95)))
            total_minutes_reliability += pred.minutes_distribution.confidence
            total_uncertainty += pred.form_uncertainty
            total_fixture_impact += pred.fixture_difficulty_impact
            total_upside += pred.prob_exceeds_20  # proxy for upside
            total_downside += pred.p5_points  # proxy for downside
        
        n = max(1, len([p for p in [player_predictions[pid] for pid in selected_indices] if p is not None]))
        
        expected_points = sum(all_expected) / n if all_expected else 0.0
        p5_points = sum(all_p5) / n if all_p5 else 0.0
        p50_points = sum([float(np.percentile(player_predictions[pid].expected_points, 50)) 
                          for pid in selected_indices if player_predictions.get(pid) is not None]) / n if n > 0 else 0.0
        p95_points = sum([float(np.percentile(player_predictions[pid].expected_points, 95)) 
                          for pid in selected_indices if player_predictions.get(pid) is not None]) / n if n > 0 else 0.0
        
        downside_risk = sum(total_downside) / n if n > 0 else 0.0
        upside_potential = sum(total_upside) / n if n > 0 else 0.0
        minutes_reliability = total_minutes_reliability / n if n > 0 else 0.0
        uncertainty = sum(total_uncertainty) / n if n > 0 else 0.0
        fixture_impact = sum(total_fixture_impact) / n if n > 0 else 0.0
        
        # Composite decision score
        ew = weights["expected_points_weight"]
        dw = weights["downside_weight"]
        mw = weights["minutes_weight"]
        fw = weights["fixture_weight"]
        uw = weights.get("upside_weight", 0.0)
        
        score = (ew * expected_points 
                 - dw * downside_risk 
                 + mw * minutes_reliability 
                 + fw * fixture_impact 
                 + uw * upside_potential)
        
        # Rationale
        main_factors = []
        if ew > 0.3:
            main_factors.append(f"expected points weight={ew:.2f}")
        if dw > 0.2:
            main_factors.append(f"downside risk weight={dw:.2f}")
        if mw > 0.1:
            main_factors.append(f"minutes reliability weight={mw:.2f}")
        if fw > 0.1:
            main_factors.append(f"fixture quality weight={fw:.2f}")
        if uw > 0.1:
            main_factors.append(f"upside potential weight={uw:.2f}")
        
        rationale = "; ".join(main_factors) if main_factors else "balanced assessment"
        
        confidence = minutes_reliability  # based on aggregate minutes confidence
        
        return StrategyEvaluation(
            strategy_name=strategy,
            expected_points=expected_points,
            p5_points=p5_points,
            p50_points=p50_points,
            p95_points=p95_points,
            downside_risk=downside_risk,
            upside_potential=upside_potential,
            minutes_reliability=minutes_reliability,
            uncertainty=uncertainty,
            fixture_impact=fixture_impact,
            decision_score=score,
            rationale=rationale,
            confidence=confidence,
            form_emphasis=weights.get("form_emphasis", 0.5),
            risk_emphasis=weights.get("risk_emphasis", 0.5),
        )
    
    def _empty_evaluation(self, strategy: str) -> StrategyEvaluation:
        """Return an empty evaluation for no-selected-squad case."""
        return StrategyEvaluation(
            strategy_name=strategy,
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
            rationale="no squad selected",
            confidence=0.0,
            form_emphasis=0.5,
            risk_emphasis=0.5,
        )


# ------------------------------------------------------------------- #
# Convenience Functions
# ------------------------------------------------------------------- #

def evaluate_strategies(
    engine: PredictionEngine,
    optimizer: SquadOptimizer | None,
    selected_indices: List[int],
    player_predictions: Dict[int, PlayerPrediction],
    strategy: str = "BALANCED",
) -> Dict[str, StrategyEvaluation]:
    """Evaluate all three strategies and return results."""
    results = {}
    for strategy in ["SAFE", "BALANCED", "AGGRESSIVE"]:
        if optimizer and selected_indices:
            results[strategy] = optimizer.evaluate_squad(selected_indices, player_predictions, strategy)
        else:
            # Evaluate using player-level evaluations
            evaluations = []
            for pid in selected_indices:
                pred = player_predictions.get(pid)
                if pred is not None:
                    eval_result = engine.evaluate_player(pred, strategy)
                    evaluations.append(eval_result)
            
            # Aggregate into a single evaluation
            if evaluations:
                # Use the first evaluation as proxy (for player-level mode)
                results[strategy] = evaluations[0]
            else:
                results[strategy] = DecisionFramework._empty_evaluation(strategy)
    
    return results


def recommend_strategy(
    engine: PredictionEngine,
    optimizer: SquadOptimizer | None,
    selected_indices: List[int],
    player_predictions: Dict[int, PlayerPrediction],
) -> Dict[str, any]:
    """Recommend the best strategy with full comparison.
    
    Returns:
        Dict with SAFE, BALANCED, AGGRESSIVE evaluations and a recommended strategy.
    """
    results = evaluate_strategies(engine, optimizer, selected_indices, player_predictions)
    
    # Rank by decision_score (higher is better)
    ranked = sorted(
        [(name, result.decision_score, result) for name, result in results.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    
    recommended = ranked[0][0] if ranked else "BALANCED"
    
    # Build comparison summary
    comparison = []
    for name, score, result in ranked:
        comparison.append({
            "strategy": name,
            "score": result.decision_score,
            "expected_points": result.expected_points,
            "downside_risk": result.downside_risk,
            "upside_potential": result.upside_potential,
            "minutes_reliability": result.minutes_reliability,
            "uncertainty": result.uncertainty,
        })
    
    return {
        "recommended": recommended,
        "comparison": comparison,
        "all_evaluations": results,
    }


# ------------------------------------------------------------------- #
# Module-level utility functions
# ------------------------------------------------------------------- #

def get_strategy_weights(strategy: str) -> Dict[str, float]:
    """Return the weight configuration for a given strategy."""
    return {
        "SAFE": SAFE,
        "BALANCED": BALANCED,
        "AGGRESSIVE": AGGRESSIVE,
    }.get(strategy, BALANCED)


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
]
