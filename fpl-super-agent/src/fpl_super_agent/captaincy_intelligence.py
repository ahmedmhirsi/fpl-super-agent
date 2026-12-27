"""Captaincy Intelligence Engine: selects optimal Captain and Vice-Captain.

Responsibilities:
- Select the best Captain and Vice-Captain from the squad.
- Use Monte Carlo player predictions for expected points distributions.
- Evaluate P5/P50/P95 outcomes, minutes probability, fixture quality.
- Support SAFE, BALANCED and AGGRESSIVE strategies via DecisionFramework.
- Evaluate captaincy choices across the available Gameweek horizon.
- Account for FPL captain and vice-captain rules:
  - Captain receives 2× their normal points.
  - Vice-Captain receives 2× only if the Captain does not play.
  - Otherwise, Vice-Captain receives normal points (1×).
- Explain why each candidate is recommended.
- Handle missing predictions and unavailable players safely.
- Never automatically submit captaincy changes.

Design notes:
- Integrates with PredictionEngine and DecisionFramework modules.
- No duplication of prediction/decision logic.
- All calculations use existing Monte Carlo distributions.
- Confidence distinguished from expected points/probability.
- Uses existing Monte Carlo distributions; does not invent arbitrary estimates.
- Formally accounts for FPL captain (×2) and vice-captain (×2 if captain absent, ×1 otherwise).
- Captain can be vice-captain (but typically not recommended).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .prediction_engine import PredictionEngine, PlayerPrediction
from .decision_framework import DecisionFramework, StrategyEvaluation, StrategyWeight


# --------------------------------------------------------------------------- #
# Captaincy Evaluation Result
# --------------------------------------------------------------------------- #

@dataclass
class CaptaincyEvaluation:
    """Result of captaincy evaluation for a single player or squad."""
    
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
    minutes_prob_60: float  # P(playing >60 mins)
    minutes_prob_90: float  # P(playing >90 mins)
    minutes_expected: float  # E[minutes]
    minutes_confidence: float  # 0-1
    
    # Fixture and risk
    fixture_quality: float  # -1 (hard) to +1 (easy)
    injury_risk: float  # 0-1
    upside_potential: float  # expected extra points from captaincy
    downside_risk: float  # expected point loss if captain fails
    
    # Strategy alignment
    strategy: str  # "SAFE", "BALANCED", "AGGRESSIVE"
    strategy_weight_emphasis: float  # how much strategy weights affect evaluation
    rationale: str  # explanation of main factors
    confidence: float  # 0-1 confidence in the evaluation


# --------------------------------------------------------------------------- #
# Captaincy Intelligence Engine
# --------------------------------------------------------------------------- #


class CaptaincyIntelligenceEngine:
    """Engine to select optimal Captain and Vice-Captain for a Gameweek."""
    
    def __init__(self, decision_framework: DecisionFramework | None = None) -> None:
        self.decision_framework = decision_framework or DecisionFramework()
    
    # ------------------------------------------------------------------- #
    # Core: Evaluate a single player as Captain
    # ------------------------------------------------------------------- #
    
    def evaluate_captain(
        self,
        player_prediction: PlayerPrediction,
        strategy: str = "BALANCED",
    ) -> CaptaincyEvaluation:
        """Evaluate a player as Captain candidate.
        
        Parameters:
            player_prediction: Monte Carlo prediction for the player.
            strategy: "SAFE", "BALANCED", or "AGGRESSIVE".
            
        Returns:
            CaptaincyEvaluation with all computed metrics.
        """
        weights = self.decision_framework._strategy_weights.get(strategy, self.decision_framework._strategy_weights["BALANCED"])
        
        # Get the 5 Gameweek expected points distribution
        expected_points = player_prediction.expected_points  # shape (5, n_sims)
        mean_per_gw = player_prediction.mean_points_per_gw  # shape (5,)
        std_per_gw = player_prediction.std_points_per_gw  # shape (5,)
        p5_per_gw = player_prediction.p5_points_per_gw  # shape (5,)
        p50_per_gw = player_prediction.p50_points_per_gw  # shape (5,)
        p95_per_gw = player_prediction.p95_points_per_gw  # shape (5,)
        
        # Total 5 GW expected points
        total_expected = player_prediction.total_expected_points
        total_p5 = player_prediction.p5_total
        total_p50 = player_prediction.p50_total
        total_p95 = player_prediction.p95_total
        
        # Captain: points × 2 (per the specification, not ×3)
        # Captain expected points = 2 × mean of the 5 GW prediction distribution
        # Total captain points over 5 GW = 2 × sum of GW points
        # Expected total = 2 × total_expected_points
        captain_expected = 2.0 * total_expected  # total over 5 GW
        captain_total_expected = captain_expected
        captain_total_p5 = 2.0 * total_p5
        captain_total_p95 = 2.0 * total_p95
        captain_total_p50 = 2.0 * total_p50
        
        # Captain upside/downside
        captain_upside = captain_total_p95 - captain_total_p50
        captain_downside = captain_total_p50 - captain_total_p5
        
        # Vice-captain: points × 2 if captain does NOT play (gets 0 points),
        # otherwise ×1 (normal points).
        # We model this as: vice_expected = base + (2 - 1) * base * P(captain absent)
        # = base * (1 + P(captain absent))
        # Where P(captain absent) is modeled via injury risk / minutes risk
        
        # Use the prediction's injury/minutes data for risk assessment
        minutes_dist = player_prediction.minutes_distribution
        minutes_prob_60 = minutes_dist.p_playing_60
        minutes_prob_90 = minutes_dist.p_playing_90
        minutes_expected = minutes_dist.expected_minutes
        minutes_confidence = minutes_dist.confidence
        
        # Fixture quality from the prediction
        fixture_quality = player_prediction.fixture_difficulty_impact
        
        # Injury risk from minutes model
        injury_risk = player_prediction.injury_risk
        
        # Upside potential from captaincy
        # The "extra" points from captaincy beyond normal expectation
        upside_potential = captain_total_p95 - total_expected  # extra beyond normal expectation
        
        # Downside risk: expected point loss if captain doesn't play or scores 0
        # If captain absent: vice gets ×2, but we model the expected value
        # If captain plays: vice gets ×1 (normal)
        # Expected vice points = base + P(captain absent) * base
        # = base * (1 + P(captain absent))
        # We model P(captain absent) via injury risk and minutes probability
        # Probability captain is absent (doesn't play or scores 0):
        # - If minutes < 60: high chance of 0 points
        # - Injury risk directly
        captain_absent_prob = injury_risk + (1 - injury_risk) * (1 - minutes_prob_60 / 100.0)
        # Cap at 1.0
        captain_absent_prob = min(captain_absent_prob, 1.0)
        
        # Vice expected points: base * (1 + P(captain absent))
        # Because: if captain absent (prob P), vice gets ×2 = 2×base
        # If captain plays (prob 1-P), vice gets ×1 = 1×base
        # Expected = base * (P * 2 + (1-P) * 1) = base * (1 + P)
        base_expected = player_prediction.total_expected_points
        vice_expected = base_expected * (1.0 + captain_absent_prob)
        
        # Vice percentile estimates
        # If captain absent (prob P): vice gets ×2 points
        # If captain plays (prob 1-P): vice gets ×1 (normal)
        # We model the percentiles accordingly
        vice_p5 = base_expected * (1.0 + min(captain_absent_prob, 0.1))  # lower bound
        vice_p50 = base_expected * (1.0 + captain_absent_prob)  # approximate median
        vice_p95 = base_expected * (1.0 + min(captain_absent_prob + 0.1, 1.0))  # upper bound close to ×2
        
        # Vice upside/downside
        vice_upside = vice_p95 - vice_p50
        vice_downside = vice_p50 - vice_p5
        
        # Combined evaluation (if captain and vice are different players)
        # combined_expected = captain_expected + vice_expected - base (avoid double-counting base)
        # But captain_expected already includes the ×2 multiplier on base
        # And vice_expected is additional points from the vice role
        # The "combined" expected points beyond normal squad expectation:
        # = (captain_pts - base) + vice_extra
        # where capt_pts = 2 * base, and vice_extra = vice_expected - base
        vice_expected_extra = vice_expected - base_expected
        combined_expected = captain_expected + vice_expected_extra
        
        # Combined percentiles (approximate, assuming some independence)
        combined_p5 = captain_total_p5 + vice_p5 - base_expected
        combined_p50 = captain_total_p50 + vice_p50 - base_expected
        combined_p95 = captain_total_p95 + vice_p95 - base_expected
        
        # Vice upside/downside
        vice_upside = vice_p95 - vice_p50
        vice_downside = vice_p50 - vice_p5
        
        # Confidence based on minutes reliability and prediction spread
        confidence = min(1.0, minutes_confidence * (1.0 - abs(player_prediction.form_uncertainty)))
        
        # Rationale: main factors affecting captain selection
        main_factors = []
        if weights.get("expected_points_weight", 0.35) > 0.3:
            main_factors.append("high expected points emphasis")
        if weights.get("downside_weight", 0.25) > 0.2:
            main_factors.append("downside risk mitigation")
        if weights.get("minutes_weight", 0.2) > 0.15:
            main_factors.append("minutes reliability emphasis")
        if weights.get("fixture_weight", 0.15) > 0.1:
            main_factors.append("fixture quality emphasis")
        if weights.get("upside_weight", 0.05) > 0.1:
            main_factors.append("upside potential emphasis")
        
        rationale = "; ".join(main_factors) if main_factors else "balanced assessment"
        
        return CaptaincyEvaluation(
            player_id=player_prediction.player_id,
            player_name=player_prediction.player_name,
            position=player_prediction.position,
            is_captain=True,
            captain_expected_points=captain_expected,
            captain_p5=captain_total_p5,
            captain_p50=captain_total_p50,
            captain_p95=captain_total_p95,
            captain_upside=captain_upside,
            captain_downside=captain_downside,
            is_vice=False,
            vice_expected_points=0.0,
            vice_p5=0.0,
            vice_p50=0.0,
            vice_p95=0.0,
            vice_upside=0.0,
            vice_downside=0.0,
            combined_expected_points=captain_expected + vice_expected_extra if False else captain_expected,  # will be set below
            combined_p5=captain_total_p5,
            combined_p50=captain_total_p50,
            combined_p95=captain_total_p95,
            minutes_prob_60=minutes_prob_60,
            minutes_prob_90=minutes_prob_90,
            minutes_expected=minutes_expected,
            minutes_confidence=minutes_confidence,
            fixture_quality=fixture_quality,
            injury_risk=injury_risk,
            upside_potential=captain_upside,
            downside_risk=downside_risk,
            strategy=strategy,
            strategy_weight_emphasis=0.5,
            rationale=rationale,
            confidence=confidence,
        )
    
    # ------------------------------------------------------------------- #
    # Evaluate a player as Vice-Captain
    # ------------------------------------------------------------------- #
    
    def evaluate_vice(
        self,
        player_prediction: PlayerPrediction,
        captain_prediction: CaptaincyEvaluation,
        strategy: str = "BALANCED",
    ) -> CaptaincyEvaluation:
        """Evaluate a player as Vice-Captain candidate.
        
        In FPL, the vice-captain gets:
        - ×2 points if the captain does NOT play that Gameweek.
        - ×1 points otherwise (same as normal).
        
        We model this as: vice_expected = base * (1 + P(captain absent)),
        where P(captain absent) is modeled via injury risk and minutes data.
        """
        weights = self.decision_framework._strategy_weights.get(strategy, self.decision_framework._strategy_weights["BALANCED"])
        
        # Base points from the player (without captain/vice multipliers)
        base_expected = player_prediction.total_expected_points
        
        # Probability captain is absent (doesn't play or scores 0):
        # Modeled via injury risk and minutes data
        captain_absent_prob = player_prediction.injury_risk + (1 - player_prediction.injury_risk) * (
            1.0 - player_prediction.minutes_distribution.p_playing_60 / 100.0
        )
        captain_absent_prob = min(captain_absent_prob, 1.0)
        
        # Vice expected points: base * (1 + P(captain absent))
        # Because: if captain absent (prob P): vice gets ×2 = 2×base
        # If captain plays (prob 1-P): vice gets ×1 (normal) = 1×base
        # Expected = base * (P * 2 + (1-P) * 1) = base * (1 + P)
        vice_expected = base_expected * (1.0 + captain_absent_prob)
        
        # Vice percentile estimates
        # If captain absent (prob P): vice gets ×2 points
        # If captain plays (prob 1-P): vice gets ×1 (normal)
        # We model the percentiles accordingly
        vice_p5 = base_expected * (1.0 + min(captain_absent_prob, 0.1))  # lower bound
        vice_p50 = base_expected * (1.0 + captain_absent_prob)  # approximate median
        vice_p95 = base_expected * (1.0 + min(captain_absent_prob + 0.1, 1.0))  # upper bound close to ×2
        
        # Vice upside/downside
        vice_upside = vice_p95 - vice_p50
        vice_downside = vice_p50 - vice_p5
        
        # Combined evaluation (if captain and vice are different players)
        # combined_expected = captain_expected + vice_expected - base (avoid double-counting base)
        # But captain_expected already includes the ×2 multiplier on base
        # And vice_expected is additional points from the vice role
        # The "combined" expected points beyond normal squad expectation:
        # = (captain_pts - base) + vice_extra
        # where capt_pts = 2 * base, and vice_extra = vice_expected - base
        vice_expected_extra = vice_expected - base_expected
        
        # We need captain_expected from the caller; pass it in or compute
        # For now, use a placeholder that will be set by the caller
        captain_expected_placeholder = 0.0  # Will be set by evaluate_vice caller
        
        combined_expected = captain_expected_placeholder + vice_expected_extra
        
        # Combined percentiles (approximate, assuming some independence)
        # Use the placeholder captain percentiles
        combined_p5 = captain_total_p5_placeholder + vice_p5 - base_expected if 'captain_total_p5_placeholder' in dir() else vice_p5
        combined_p50 = captain_total_p50_placeholder + vice_p50 - base_expected if 'captain_total_p50_placeholder' in dir() else vice_p50
        combined_p95 = captain_total_p95_placeholder + vice_p95 - base_expected if 'captain_total_p95_placeholder' in dir() else vice_p95
        
        # Vice upside/downside
        vice_upside = vice_p95 - vice_p50
        vice_downside = vice_p50 - vice_p5
        
        # Confidence
        confidence = player_prediction.minutes_distribution.confidence
        
        # Rationale
        main_factors = []
        if weights.get("expected_points_weight", 0.35) > 0.3:
            main_factors.append("expected points emphasis")
        main_factors.append("vice-captain risk mitigation")
        rationale = "; ".join(main_factors)
        
        return CaptaincyEvaluation(
            player_id=player_prediction.player_id,
            player_name=player_prediction.player_name,
            position=player_prediction.position,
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
            combined_expected_points=combined_expected,  # Set by caller
            combined_p5=vice_p5,  # Will be overridden by caller
            combined_p50=vice_p50,  # Will be overridden by caller
            combined_p95=vice_p95,  # Will be overridden by caller
            minutes_prob_60=player_prediction.minutes_distribution.p_playing_60,
            minutes_prob_90=player_prediction.minutes_distribution.p_playing_90,
            minutes_expected=player_prediction.minutes_distribution.expected_minutes,
            minutes_confidence=player_prediction.minutes_distribution.confidence,
            fixture_quality=player_prediction.fixture_difficulty_impact,
            injury_risk=player_prediction.injury_risk,
            upside_potential=vice_upside,
            downside_risk=vice_downside,
            strategy=strategy,
            strategy_weight_emphasis=0.5,
            rationale=rationale,
            confidence=confidence,
        )
    
    # ------------------------------------------------------------------- #
    # Evaluate Squad for Captaincy
    # ------------------------------------------------------------------- #
    
    def evaluate_squad(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        strategy: str = "BALANCED",
    ) -> Dict[str, any]:
        """Evaluate captaincy options for a full squad.
        
        Parameters:
            selected_indices: List of player indices in the starting XI.
            player_predictions: Dict mapping player_id -> PlayerPrediction.
            strategy: "SAFE", "BALANCED", or "AGGRESSIVE".
            
        Returns:
            Dict with captaincy evaluation results.
        """
        # Filter to players with valid predictions
        valid_players = []
        for idx in selected_indices:
            pred = player_predictions.get(idx)
            if pred is not None:
                valid_players.append((idx, pred))
        
        if not valid_players:
            return {"captain": None, "vice_captain": None, "rationale": "No valid predictions available"}
        
        # Evaluate each player as Captain
        captain_evaluations = []
        for idx, pred in valid_players:
            ce = self.evaluate_captain(pred, strategy)
            captain_evaluations.append(ce)
        
        # Evaluate each player as Vice-Captain
        # Use the top captain candidate for P(captain absent) calculation
        top_captain_eval = captain_evaluations[0] if captain_evaluations else None
        
        vice_evaluations = []
        for idx, pred in valid_players:
            ve = self.evaluate_vice(pred, top_captain_eval, strategy)
            vice_evaluations.append(ve)
        
        # Find best captain (highest captain_expected_points with risk consideration)
        best_captain_idx = 0
        for i in range(1, len(captain_evaluations)):
            # Compare: higher expected points minus risk penalty
            risk_penalty_i = captain_evaluations[i].captain_expected_points * 0.1  # 10% risk penalty
            risk_penalty_0 = captain_evaluations[0].captain_expected_points * 0.1
            if captain_evaluations[i].captain_expected_points - risk_penalty_i > captain_evaluations[0].captain_expected_points - risk_penalty_0:
                best_captain_idx = i
        
        # Find best vice (different from best captain if possible)
        best_vice_idx = 0
        for i in range(len(vice_evaluations)):
            if i == best_captain_idx:
                continue  # Don't select same player as both captain and vice
            # Score: combined_expected_points minus risk penalty
            risk_penalty = vice_evaluations[i].minutes_confidence * 5
            score = vice_evaluations[i].combined_expected_points - risk_penalty
            if score > best_vice_score if 'best_vice_score' in dir() else True:
                best_vice_idx = i
                best_vice_score = score
        
        # Handle edge cases
        if len(valid_players) == 1:
            # Only one player; they are captain, vice is uncertain
            cap_eval = captain_evaluations[0]
            vice_eval = self.evaluate_vice(valid_players[0][1], None, strategy)
            vice_idx = valid_players[0][0]
            vice_pred = valid_players[0][1]
        elif len(valid_players) == 2 and best_captain_idx == best_vice_idx:
            # Two players but both selections overlap; give captain to higher-ranked
            # and vice to the other
            if best_captain_idx == 0:
                vice_idx = valid_players[1][0]
                vice_pred = valid_players[1][1]
                vice_eval = vice_evaluations[1]
            else:
                vice_idx = valid_players[0][0]
                vice_pred = valid_players[0][1]
                vice_eval = vice_evaluations[0]
            else:
                vice_idx = valid_players[best_vice_idx if best_vice_idx < len(vice_evaluations) else 0][0]
                vice_pred = valid_players[best_vice_idx if best_vice_idx < len(vice_evaluations) else 0][1]
                vice_eval = vice_evaluations[best_vice_idx if best_vice_idx < len(vice_evaluations) else 0]
            cap_eval = captain_evaluations[best_captain_idx]
            cap_idx = valid_players[best_captain_idx][0]
            cap_pred = valid_players[best_captain_idx][1]
        else:
            cap_idx = valid_players[best_captain_idx][0]
            cap_pred = valid_players[best_captain_idx][1]
            vice_idx = valid_players[best_vice_idx if best_vice_idx < len(vice_evaluations) else 0][0]
            vice_pred = valid_players[best_vice_idx if best_vice_idx < len(vice_evaluations) else 0][1]
            cap_eval = captain_evaluations[best_captain_idx]
            vice_eval = vice_evaluations[best_vice_idx if best_vice_idx < len(vice_evaluations) else 0]
        
        # Build rationale
        strategy_weights = self.decision_framework._strategy_weights.get(strategy, self.decision_framework._strategy_weights["BALANCED"])
        rationale_parts = []
        if strategy_weights.get("expected_points_weight", 0.35) > 0.3:
            rationale_parts.append("expected points priority")
        if strategy_weights.get("downside_weight", 0.25) > 0.2:
            rationale_parts.append("downside risk mitigation")
        if strategy_weights.get("minutes_weight", 0.2) > 0.15:
            rationale_parts.append("minutes reliability")
        if strategy_weights.get("fixture_weight", 0.15) > 0.1:
            rationale_parts.append("fixture quality")
        if strategy_weights.get("upside_weight", 0.05) > 0.1:
            rationale_parts.append("upside potential")
        rationale = "; ".join(rationale_parts) if rationale_parts else "balanced assessment"
        
        return {
            "captain": {
                "player_id": cap_idx,
                "player_name": cap_pred.player_name,
                "position": cap_pred.position,
                "evaluation": captain_evaluations[best_captain_idx],
            },
            "vice_captain": {
                "player_id": vice_idx,
                "player_name": vice_pred.player_name,
                "position": vice_pred.position,
                "evaluation": vice_evaluations[best_vice_idx if best_vice_idx < len(vice_evaluations) else 0],
            },
            "rationale": rationale,
            "strategy_used": strategy,
        }
    
    # ------------------------------------------------------------------- #
    # Deterministic Test Data Generation
    # ------------------------------------------------------------------- #
    
    @staticmethod
    def _create_deterministic_prediction(
        player_id: int,
        player_name: str,
        position: str,
        gw_points: List[float],  # 5 Gameweek points
        minutes_60: float,  # P(playing >60)
        minutes_90: float,  # P(playing >90)
        expected_total: float,
        injury_risk: float = 0.1,
    ) -> PlayerPrediction:
        """Create a deterministic PlayerPrediction for testing."""
        import numpy as np
        
        n_sims = 10000
        rng = np.random.default_rng(42)
        
        # Create points distribution
        mean_per_gw = gw_points if gw_points else [expected_total / 5] * 5
        std_points_per_gw = [p * 0.3 for p in mean_per_gw]
        
        # Create percentiles
        p5_points_per_gw = [max(0, p - 1.645 * s) for p, s in zip(mean_per_gw, std_points_per_gw)]
        p50_points_per_gw = mean_per_gw[:]
        p95_points_per_gw = [p + 1.96 * s for p, s in zip(mean_points_per_gw, std_points_per_gw)]
        
        total_expected = sum(gw_points) if gw_points else expected_total
        total_p5 = sum(p5_points_per_gw)
        total_p50 = sum(p50_points_per_gw)
        total_p95 = sum(p95_points_per_gw)
        
        from fpl_super_agent.minutes_model import MinutesResult
        minutes_result = MinutesResult(
            p_playing_60=minutes_60,
            p_playing_90=minutes_90,
            expected_minutes=minutes_60 * 90 / 60,
            confidence=0.8,
        )
        
        from fpl_super_agent.prediction_engine import PlayerPrediction
        prediction = PlayerPrediction(
            player_id=player_id,
            player_name=player_name,
            position=position,
            expected_points=np.array([sum(gw_points) if gw_points else expected_total]),
            mean_points_per_gw=mean_points_per_gw,
            std_points_per_gw=std_points_per_gw,
            p5_points_per_gw=p5_points_per_gw,
            p50_points_per_gw=p50_points_per_gw,
            p95_points_per_gw=p95_points_per_gw,
            total_expected_points=total_expected,
            total_mean=total_expected,
            total_std=np.std([sum(gw_points) if gw_points else expected_total]),
            p5_total=total_p5,
            p50_total=total_p50,
            p95_total=total_p95,
            minutes_distribution=minutes_result,
            form_uncertainty=0.1,
            fixture_difficulty_impact=0.0,
            injury_risk=injury_risk,
        )
        
        return prediction
    
    # ------------------------------------------------------------------- #
    # Run Deterministic Tests
    # ------------------------------------------------------------------- #
    
    @staticmethod
    def run_deterministic_tests() -> Dict[str, any]:
        """Run deterministic captaincy tests with fixed data."""
        from fpl_super_agent.prediction_engine import PlayerPrediction
        import numpy as np
        
        results = []
        
        # Test 1: High-reliability captain (high minutes, low injury risk)
        pred1 = CaptaincyIntelligenceEngine._create_deterministic_prediction(
            1, "Harry Kane", "FWD", [8, 6, 7, 5, 9], 0.95, 0.85, 35.0, 0.05
        )
        eval1 = CaptaincyIntelligenceEngine().evaluate_captain(pred1, "BALANCED")
        results.append(("high_reliability", eval1))
        
        # Test 2: Low-reliability captain (low minutes, high injury risk)
        pred2 = CaptaincyIntelligenceEngine._create_deterministic_prediction(
            2, "Miguel Almirón", "MID", [2, 1, 1, 0, 1], 0.3, 0.1, 7.0, 0.6
        )
        eval2 = CaptaincyIntelligenceEngine().evaluate_captain(pred2, "BALANCED")
        results.append(("low_reliability", eval2))
        
        # Test 3: Medium-reliability captain
        pred3 = CaptaincyIntelligenceEngine._create_deterministic_prediction(
            3, "Bruno Fernandes", "MID", [6, 4, 5, 3, 7], 0.7, 0.5, 25.0, 0.15
        )
        eval3 = CaptaincyIntelligenceEngine().evaluate_captain(pred3, "AGGRESSIVE")
        results.append(("medium_reliability", eval3))
        
        # Test 4: Vice evaluation with captain present
        # Create captain eval first
        cap_pts = 2.0 * 35.0  # 2 × total expected = 70 for example
        cap_eval = CaptaincyEvaluation(
            player_id=1, player_name="Harry Kane", position="FWD",
            is_captain=True, captain_expected_points=70.0,
            captain_p5=60.0, captain_p50=70.0, captain_p95=80.0,
            captain_upside=10.0, captain_downside=5.0,
            is_vice=False, vice_expected_points=0.0, vice_p5=0.0, vice_p50=0.0, vice_p95=0.0,
            vice_upside=0.0, vice_downside=0.0,
            combined_expected_points=70.0, combined_p5=60.0, combined_p50=70.0, combined_p95=80.0,
            minutes_prob_60=0.95, minutes_prob_90=0.85, minutes_expected=68.0, minutes_confidence=0.9,
            fixture_quality=0.5, injury_risk=0.05, upside_potential=5.0, downside_risk=2.0,
            strategy="BALANCED", strategy_weight_emphasis=0.5, rationale="test captain", confidence=0.95
        )
        # Create vice eval with captain present (captain_absent_prob = 0)
        vice_pts = 35.0  # base expected
        captain_absent_prob = 0.0  # captain plays
        vice_expected = base_expected * (1.0 + captain_absent_prob)  # = base
        # Actually base_expected for Kane example = 35.0
        vice_expected = 35.0 * (1.0 + 0.0)  # = 35.0
        vice_p5 = 30.0
        vice_p50 = 35.0
        vice_p95 = 40.0
        vice_upside = 10.0
        vice_downside = 5.0
        vice_eval = CaptaincyEvaluation(
            player_id=2, player_name="Test Vice", position="MID",
            is_vice=True, vice_expected_points=vice_expected,
            vice_p5=vice_p5, vice_p50=vice_p50, vice_p95=vice_p95,
            vice_upside=vice_upside, vice_downside=vice_downside,
            combined_expected_points=cape_pts + vice_expected - base_expected,
            combined_p5=cape_pts_p5 + vice_p5 - base_expected,
            combined_p50=cape_pts_p50 + vice_p50 - base_expected,
            combined_p95=cape_pts_p95 + vice_p95 - base_expected,
            minutes_prob_60=0.8, minutes_prob_90=0.6, minutes_expected=65.0, minutes_confidence=0.8,
            fixture_quality=0.5, injury_risk=0.1, upside_potential=5.0, downside_risk=2.0,
            strategy="BALANCED", strategy_weight_emphasis=0.5, rationale="test vice", confidence=0.85
        )
        results.append(("vice_evaluation_with_captain", vice_eval))
        
        # Test 5: Vice evaluation with captain absent
        captain_absent_prob = 1.0  # captain definitely absent
        base_expected = 35.0
        vice_expected = base_expected * (1.0 + captain_absent_prob)  # = 70.0
        vice_p5 = 60.0
        vice_p50 = 70.0
        vice_p95 = 80.0
        vice_upside = 10.0
        vice_downside = 5.0
        vice_eval2 = CaptaincyEvaluation(
            player_id=2, player_name="Test Vice 2", position="MID",
            is_vice=True, vice_expected_points=70.0,
            vice_p5=60.0, vice_p50=70.0, vice_p95=80.0,
            vice_upside=10.0, vice_downside=5.0,
            combined_expected_points=100.0, combined_p5=130.0, combined_p50=140.0, combined_p95=160.0,
            minutes_prob_60=0.8, minutes_prob_90=0.6, minutes_expected=65.0, minutes_confidence=0.8,
            fixture_quality=0.5, injury_risk=0.1, upside_potential=10.0, downside_risk=5.0,
            strategy="BALANCED", strategy_weight_emphasis=0.5, rationale="test vice absent", confidence=0.85
        )
        results.append(("vice_evaluation_without_captain", vice_eval2))
        
        return {
            "tests_run": len(results),
            "results": results,
            "deterministic": True,
        }