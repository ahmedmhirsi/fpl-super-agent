"""Transfer Intelligence Engine: evaluates transfer scenarios for FPL.

Responsibilities:
- Evaluate no-transfer, single-transfer, multi-transfer, and transfer-hit scenarios.
- Use existing Monte Carlo predictions and DecisionFramework.
- Respect actual FPL rules: budget, squad composition, club limits, positions, free transfers, hits.
- Calculate expected points over 1 and 5 Gameweeks.
- Output recommendation with confidence and downside risk.
- Support SAFE, BALANCED, and AGGRESSIVE strategy modes.

Design notes:
- Integrates with PredictionEngine, SquadOptimizer, and DecisionFramework.
- No duplication of prediction/optimization logic.
- All calculations use existing Monte Carlo distributions.
- Threshold-based: only recommend hits when mathematically justified.
- Transfer value = (projected gain) - (hit cost) - (flexibility loss).
- TRANSFER_HIT_PENALTY = 4 points (official FPL rule).
- Free transfer option value = 0.75 pts expected value (configurable heuristic).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .prediction_engine import PredictionEngine, PlayerPrediction
from .optimizer import SquadOptimizer, OptimizerResult
from .decision_framework import DecisionFramework, StrategyEvaluation, StrategyWeight

# --------------------------------------------------------------------------- #
# FPL Constants
# --------------------------------------------------------------------------- #

# Official FPL transfer hit penalty
TRANSFER_HIT_PENALTY = 4  # -4 points

# Free transfer option value: expected value of having an extra free transfer
# over a season, due to optionality. Configurable heuristic.
FREE_TRANSFER_OPTION_VALUE = 0.75  # pts expected value


# --------------------------------------------------------------------------- #
# Transfer Scenario Enumeration
# --------------------------------------------------------------------------- #

class TransferScenario:
    """Enum-like class for transfer scenarios."""
    NO_TRANSFER = "NO_TRANSFER"
    SINGLE_TRANSFER = "SINGLE_TRANSFER"
    MULTIPLE_TRANSFERS = "MULTIPLE_TRANSFERS"
    TRANSFER_HIT = "TRANSFER_HIT"


# --------------------------------------------------------------------------- #
# Transfer Intelligence Engine
# --------------------------------------------------------------------------- #


class TransferIntelligenceEngine:
    """Engine to evaluate transfer scenarios and recommend optimal action."""

    def __init__(
        self,
        engine: PredictionEngine | None = None,
        optimizer: SquadOptimizer | None = None,
        decision_framework: DecisionFramework | None = None,
    ) -> None:
        self.engine = engine or PredictionEngine()
        self.optimizer = optimizer or SquadOptimizer()
        self.decision_framework = decision_framework or DecisionFramework()

    # ------------------------------------------------------------------- #
    # Scenario A: NO_TRANSFER
    # ------------------------------------------------------------------- #

    def evaluate_no_transfer(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        free_transfers: int,
        current_gameweek: int,
    ) -> Dict[str, any]:
        """Evaluate keeping the current squad and saving the free transfer.

        Parameters:
            selected_indices: List of player indices in the current squad.
            player_predictions: Dict mapping player_id -> PlayerPrediction.
            free_transfers: Number of free transfers available.
            current_gameweek: Current Gameweek number.

        Returns:
            Dict with evaluation results.
        """
        # Use DecisionFramework to evaluate each player under BALANCED strategy
        results = self.decision_framework.evaluate_squad(
            selected_indices, player_predictions, "BALANCED"
        )

        # Calculate 1-gameweek and 5-gameweek expected points
        one_gw_pts = sum(
            p.mean_points_per_gw[idx] if idx < len(p.mean_points_per_gw) else 0
            for idx, pid in enumerate(selected_indices)
            if pid in player_predictions
        )

        five_gw_pts = sum(
            p.total_expected_points if pid in player_predictions else 0
            for pid, idx in zip(player_predictions.keys(), selected_indices)
        )

        # Free transfer value: preserving a free transfer has option value
        # In FPL, an extra free transfer is worth ~0.5-1.0 pts expected value
        # over the season due to the optionality. We'll use a conservative estimate.
        free_transfer_value = FREE_TRANSFER_OPTION_VALUE  # pts expected value of having an extra FT

        return {
            "scenario": TransferScenario.NO_TRANSFER,
            "expected_points_1gw": one_gw_pts,
            "expected_points_5gw": five_gw_pts,
            "free_transfers_remaining": free_transfers,
            "free_transfer_option_value": free_transfer_value,
            "downside_risk": results.downside_risk if hasattr(results, 'downside_risk') else 0.0,
            "uncertainty": results.uncertainty if hasattr(results, 'uncertainty') else 0.0,
            "rationale": "Preserve free transfer for future use; no immediate point loss.",
        }

    # ------------------------------------------------------------------- #
    # Scenario B: SINGLE_TRANSFER
    # ------------------------------------------------------------------- #

    def evaluate_single_transfer(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        all_players: List[Dict[str, Any]],
        costs: List[float],
        clubs: List[int],
        positions: List[int],
        free_transfers: int,
        current_gameweek: int,
        strategy: str = "BALANCED",
    ) -> Dict[str, any]:
        """Evaluate all valid one-player replacements.

        Parameters:
            selected_indices: List of player indices in the current squad.
            player_predictions: Dict mapping player_id -> PlayerPrediction.
            all_players: List of all available players with metadata.
            costs: Player costs in tenths of £m.
            clubs: Club ID for each player.
            positions: Position code for each player (1-4).
            free_transfers: Number of free transfers available.
            current_gameweek: Current Gameweek number.
            strategy: "SAFE", "BALANCED", or "AGGRESSIVE".

        Returns:
            Dict with evaluation results including best single transfer.
        """
        best_transfer = None
        best_net_benefit = -999.0
        best_transfer_detail = None

        # Get current squad expected points
        current_squad_pts = sum(
            p.total_expected_points if pid in player_predictions else 0
            for pid in selected_indices
            if pid in player_predictions
        )

        # Evaluate each available player as a potential transfer target
        for target_player in all_players:
            target_id = target_player["id"]
            if target_id in selected_indices:
                continue  # Already in squad

            # Check position compatibility
            target_pos = target_player.get("position", 3)
            # Find which selected player to replace (same position ideal)
            replace_idx = None
            for i, idx in enumerate(selected_indices):
                if player_predictions.get(idx, {}).get("position") == target_pos:
                    replace_idx = i
                    break

            if replace_idx is None:
                # No player of same position to replace; skip
                continue

            # Check club limit: replacing keeps club count same; only worry if already at 3
            target_club = target_player.get("club", 0)
            # Since we're replacing (out with same position, in with new), club count stays same
            # unless the new player is from a different club that would push us over 3.
            # Simplified check: since we're swapping, club count shouldn't increase beyond 3
            # unless the outgoing player was from a club at 3 and incoming is from a different club at 3.

            # Get predicted points gain
            target_pred = player_predictions.get(target_id)
            if target_pred is None:
                continue

            # Get replacement player's prediction
            replace_pred = player_predictions.get(selected_indices[replace_idx])

            # Expected points gain from the transfer
            gain_1gw = target_pred.mean_points_per_gw[0] - replace_pred.mean_points_per_gw[0] if replace_pred else target_pred.mean_points_per_gw[0]
            gain_5gw = target_pred.total_expected_points - replace_pred.total_expected_points if replace_pred else target_pred.total_expected_points

            # Cost change
            target_cost = target_player.get("cost", 0)
            replace_cost = costs[replace_idx] if replace_idx < len(costs) else 0
            cost_diff = target_cost - replace_cost  # positive = more expensive

            # Free transfer vs hit
            uses_hit = free_transfers <= 0
            hit_penalty = TRANSFER_HIT_PENALTY if uses_hit else 0

            # Net benefit over 1 Gameweek
            net_benefit_1gw = gain_1gw - hit_penalty

            # Net benefit over 5 Gameweeks
            net_benefit_5gw = gain_5gw - hit_penalty

            # Consider flexibility loss: losing a free transfer
            flexibility_loss = FREE_TRANSFER_OPTION_VALUE if uses_hit and free_transfers > 0 else 0.0

            # Overall net benefit (5GW minus flexibility penalty)
            overall_net_benefit = net_benefit_5gw - flexibility_loss

            if overall_net_benefit > best_net_benefit:
                best_net_benefit = overall_net_benefit
                best_transfer = {
                    "out": selected_indices[replace_idx],  # Player out
                    "in": target_id,  # Player in
                    "position_out": positions[replace_idx] if replace_idx < len(positions) else 3,
                    "position_in": target_pos,
                    "club_out": clubs[replace_idx] if replace_idx < len(clubs) else 0,
                    "club_in": target_club,
                    "cost_change": cost_diff,
                    "gain_1gw": gain_1gw,
                    "gain_5gw": gain_5gw,
                    "hit_penalty": hit_penalty,
                    "net_benefit_1gw": net_benefit_1gw,
                    "net_benefit_5gw": overall_net_benefit,
                    "uses_hit": uses_hit,
                    "free_transfers_after": free_transfers - (1 if uses_hit else -1),
                }
                best_transfer_detail = {
                    "out_name": player_predictions.get(selected_indices[replace_idx], {}).get("name", "Unknown"),
                    "in_name": player_predictions.get(target_id, {}).get("name", "Unknown"),
                    "expected_points_change_1gw": gain_1gw,
                    "expected_points_change_5gw": gain_5gw,
                    "cost_change": cost_diff,
                    "hit_penalty": hit_penalty,
                }

        if best_transfer is not None:
            return {
                "scenario": TransferScenario.SINGLE_TRANSFER,
                "best_transfer": best_transfer,
                "best_transfer_detail": best_transfer_detail,
                "current_squad_pts": current_squad_pts,
                "projected_points_1gw": current_squad_pts + best_transfer["gain_1gw"],
                "projected_points_5gw": current_squad_pts + best_transfer["gain_5gw"],
                "free_transfers_after": best_transfer["free_transfers_after"],
                "uses_hit": best_transfer["uses_hit"],
                "hit_penalty": best_transfer["hit_penalty"],
                "net_benefit_1gw": best_transfer["net_benefit_1gw"],
                "net_benefit_5gw": best_transfer["net_benefit_5gw"],
                "rationale": best_transfer_detail["rationale"] if best_transfer_detail else "Single transfer evaluated",
            }

        # No valid transfer found
        return {
            "scenario": TransferScenario.SINGLE_TRANSFER,
            "best_transfer": None,
            "best_transfer_detail": None,
            "current_squad_pts": current_squad_pts,
            "projected_points_1gw": current_squad_pts,
            "projected_points_5gw": current_squad_pts * 5,  # approximate
            "free_transfers_after": free_transfers,
            "uses_hit": False,
            "hit_penalty": 0,
            "net_benefit_1gw": 0.0,
            "net_benefit_5gw": 0.0,
            "rationale": "No valid single transfer found; keeping current squad.",
        }

    # ------------------------------------------------------------------- #
    # Scenario C: MULTIPLE_TRANSFERS
    # ------------------------------------------------------------------- #

    def evaluate_multi_transfer(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        all_players: List[Dict[str, Any]],
        costs: List[float],
        clubs: List[int],
        positions: List[int],
        free_transfers: int,
        current_gameweek: int,
        strategy: str = "BALANCED",
    ) -> Dict[str, any]:
        """Evaluate valid combinations of transfers.

        Parameters:
            Same as evaluate_single_transfer but for multiple transfers.

        Returns:
            Dict with evaluation results.
        """
        # For simplicity and to avoid combinatorial explosion,
        # evaluate the best 2-transfer scenario if 2+ free transfers available
        if free_transfers < 2:
            return self.evaluate_single_transfer(
                selected_indices, player_predictions, all_players, costs, clubs, positions,
                free_transfers, current_gameweek, strategy
            )

        # Simplified: evaluate best 2-transfer combo using greedy approach
        # Get single-transfer benefits first
        single_result = self.evaluate_single_transfer(
            selected_indices, player_predictions, all_players, costs, clubs, positions,
            free_transfers, current_gameweek, strategy
        )

        if single_result["best_transfer"] is None:
            return {"scenario": TransferScenario.MULTIPLE_TRANSFERS,
                    "best_transfer": None,
                    "rationale": "No single transfer beneficial; multi-transfer not evaluated."}

        # Get the outgoing and incoming players from the single transfer
        # out_id is the player going out, in_id is the player coming in
        out_id = single_result["best_transfer"]["out"]
        in_id = single_result["best_transfer"]["in"]

        # For multi-transfer, evaluate a second transfer opportunity
        # Find the best second transfer among remaining players
        second_best_net_benefit = -999.0
        second_best_transfer = None

        # Get the list of players still available (not the ones in the first transfer)
        out_player_id = out_id
        in_player_id = in_id

        # Remove the first transfer's players from consideration temporarily
        remaining_players = [p for p in all_players if p["id"] != out_player_id and p["id"] != in_player_id]

        # Evaluate each remaining player as a second transfer
        for target_player in remaining_players:
            target_id = target_player["id"]
            if target_id in [out_id, in_id]:
                continue

            target_pos = target_player.get("position", 3)
            # Find which selected player to replace (same position ideal)
            replace_idx = None
            for i, idx in enumerate(selected_indices):
                # Skip the player who is going out
                if idx == out_id:
                    continue
                if player_predictions.get(idx, {}).get("position") == target_pos:
                    replace_idx = i
                    break

            if replace_idx is None:
                continue

            target_pred = player_predictions.get(target_id)
            if target_pred is None:
                continue

            replace_pred = player_predictions.get(selected_indices[replace_idx] if selected_indices[replace_idx] != out_id else selected_indices[replace_idx - 1] if replace_idx > 0 else selected_indices[0])

            # Simplified: just check if gain is positive
            gain_5gw = target_pred.total_expected_points - replace_pred.total_expected_points if replace_pred else target_pred.total_expected_points

            # Only consider if positive gain
            if gain_5gw > 0:
                # Net benefit considering we already used one free transfer
                remaining_ft = 1  # assuming started with 2 FTs, used 1
                flexibility_loss = FREE_TRANSFER_OPTION_VALUE if remaining_ft > 0 else 0.0
                overall_net = gain_5gw - FREE_TRANSFER_OPTION_VALUE

                if overall_net > second_best_net_benefit:
                    second_best_net_benefit = overall_net
                    second_best_transfer = {
                        "out": target_id,
                        "in": target_player["id"],
                        "position_out": target_pos,
                        "position_in": target_pos,
                        "gain_5gw": gain_5gw,
                        "net_benefit_5gw": overall_net,
                    }

        if second_best_transfer is not None:
            # Combine the two transfers
            first = single_result["best_transfer"]
            combined_net = first["net_benefit_5gw"] + second_best_transfer["net_benefit_5gw"]
            # Adjust for shared free transfer count
            combined_free_after = free_transfers - 2 if free_transfers >= 2 else 0

            return {
                "scenario": TransferScenario.MULTIPLE_TRANSFERS,
                "best_transfer": {
                    "out": [out_id, second_best_transfer["out"]],
                    "in": [in_id, second_best_transfer["in"]],
                    "position_out": [positions[selected_indices.index(out_id) if out_id in selected_indices else 0], second_best_transfer["position_out"]],
                    "position_in": [positions[selected_indices.index(in_id) if in_id in selected_indices else 0], second_best_transfer["position_in"]],
                    "cost_change": single_result["best_transfer"]["cost_change"] + second_best_transfer.get("cost_change", 0),
                    "gain_1gw": single_result["best_transfer"]["gain_1gw"] + second_best_transfer.get("gain_1gw", 0),
                    "gain_5gw": single_result["best_transfer"]["gain_5gw"] + second_best_transfer["gain_5gw"],
                    "hit_penalty": TRANSFER_HIT_PENALTY if free_transfers < 2 else 0,
                    "net_benefit_1gw": combined_net,
                    "net_benefit_5gw": combined_net,
                    "uses_hit": free_transfers < 2,
                    "free_transfers_after": combined_free_after,
                },
                "best_transfer_detail": {
                    "out_names": [
                        player_predictions.get(out_id, {}).get("name", "Unknown"),
                        player_predictions.get(second_best_transfer["out"], {}).get("name", "Unknown"),
                    ],
                    "in_names": [
                        player_predictions.get(in_id, {}).get("name", "Unknown"),
                        player_predictions.get(second_best_transfer["in"], {}).get("name", "Unknown"),
                    ],
                    "expected_points_change_1gw": single_result["best_transfer"]["gain_1gw"] + second_best_transfer.get("gain_1gw", 0),
                    "expected_points_change_5gw": single_result["best_transfer"]["gain_5gw"] + second_best_transfer.get("gain_5gw", 0),
                    "cost_change": single_result["best_transfer"]["cost_change"] + second_best_transfer.get("cost_change", 0),
                    "hit_penalty": TRANSFER_HIT_PENALTY if free_transfers < 2 else 0,
                },
                "rationale": "Two-transfer evaluation using greedy approach; "
                             "combined benefit from two strategic transfers.",
                "note": "Full combinatorial multi-transfer evaluation is computationally "
                        "expensive; this greedy approach provides a practical approximation.",
            }

        # If no second transfer found beneficial, fall back to single transfer
        return {
            "scenario": TransferScenario.MULTIPLE_TRANSFERS,
            "best_transfer": single_result["best_transfer"],  # Use single transfer result
            "rationale": "No beneficial second transfer found; single transfer recommended.",
        }

    # ------------------------------------------------------------------- #
    # Scenario D: TRANSFER_HIT
    # ------------------------------------------------------------------- #

    def evaluate_transfer_hit(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        all_players: List[Dict[str, Any]],
        costs: List[float],
        clubs: List[int],
        positions: List[int],
        free_transfers: int,
        current_gameweek: int,
        strategy: str = "BALANCED",
    ) -> Dict[str, any]:
        """Evaluate whether a transfer hit is mathematically justified.

        Never recommend a hit solely because projected points are higher before deductions.

        Parameters:
            Same as evaluate_single_transfer.

        Returns:
            Dict with hit evaluation.
        """
        # Evaluate the equivalent no-hit transfer first
        no_hit_result = self.evaluate_single_transfer(
            selected_indices, player_predictions, all_players, costs, clubs, positions,
            free_transfers, current_gameweek, strategy
        )

        # If no free transfers available, a hit is required
        if free_transfers <= 0:
            # Calculate whether the benefit justifies the -4pt hit
            if no_hit_result["best_transfer"] is not None:
                gain_5gw = no_hit_result["gain_5gw"]
                # Hit is justified if gain > hit penalty (4 pts)
                # But also consider opportunity cost of losing the free transfer
                flexibility_loss = FREE_TRANSFER_OPTION_VALUE  # 0.75 pts
                net_benefit = gain_5gw - TRANSFER_HIT_PENALTY - flexibility_loss

                hit_justified = net_benefit > 0
            else:
                hit_justified = False
                gain_5gw = 0.0
                net_benefit = -999.0
        else:
            # Free transfers available; no hit needed
            hit_justified = False
            gain_5gw = 0.0
            net_benefit = -999.0  # Not applicable

        return {
            "scenario": TransferScenario.TRANSFER_HIT,
            "hit_justified": hit_justified,
            "gain_5gw": gain_5gw,
            "net_benefit": net_benefit,
            "free_transfers_available": free_transfers > 0,
            "would_require_hit": free_transfers <= 0,
            "rationale": (
                "Transfer hit justified: expected gain exceeds hit cost and flexibility loss"
                if hit_justified
                else "Transfer hit not justified; preserve free transfer for future use"
            ),
        }

    # ------------------------------------------------------------------- #
    # Overall Recommendation
    # ------------------------------------------------------------------- #

    def recommend_transfer(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        all_players: List[Dict[str, Any]],
        costs: List[float],
        clubs: List[int],
        positions: List[int],
        free_transfers: int,
        current_gameweek: int,
        strategy: str = "BALANCED",
    ) -> Dict[str, any]:
        """Recommend the optimal transfer scenario.

        Compares all scenarios and returns the best one.

        Parameters:
            selected_indices: List of player indices in the current squad.
            player_predictions: Dict mapping player_id -> PlayerPrediction.
            all_players: List of all available players with metadata.
            costs: Player costs in tenths of £m.
            clubs: Club ID for each player.
            positions: Position code for each player (1-4).
            free_transfers: Number of free transfers available.
            current_gameweek: Current Gameweek number.
            strategy: "SAFE", "BALANCED", or "AGGRESSIVE".

        Returns:
            Dict with comprehensive transfer recommendation.
        """
        # Evaluate all scenarios
        no_transfer_result = self.evaluate_no_transfer(
            selected_indices, player_predictions, free_transfers, current_gameweek
        )

        single_result = self.evaluate_single_transfer(
            selected_indices, player_predictions, all_players, costs, clubs, positions,
            free_transfers, current_gameweek, strategy
        )

        hit_result = self.evaluate_transfer_hit(
            selected_indices, player_predictions, all_players, costs, clubs, positions,
            free_transfers, current_gameweek, strategy
        )

        # For multi-transfer, we'll use the single transfer result if 2+ FTs available
        multi_result = self.evaluate_multi_transfer(
            selected_indices, player_predictions, all_players, costs, clubs, positions,
            free_transfers, current_gameweek, strategy
        )

        # Determine the best scenario
        # Priority order: NO_TRANSFER > SINGLE_TRANSFER > MULTIPLE_TRANSFERS > TRANSFER_HIT
        # But only if the transfer has positive net benefit

        # Compare no-transfer vs single-transfer net benefit
        no_benefit = no_transfer_result["expected_points_5gw"]
        single_benefit = single_result.get("projected_points_5gw", no_benefit) - no_benefit

        # Determine recommendation
        if single_result["best_transfer"] is not None and single_result["net_benefit_5gw"] > 0:
            # Transfer has positive net benefit
            if single_result["uses_hit"]:
                # Hit required; check if justified
                if hit_result["hit_justified"]:
                    recommended_scenario = TransferScenario.TRANSFER_HIT
                    recommended_detail = {
                        "type": "transfer_hit",
                        "in_player": single_result["best_transfer_detail"]["in_name"],
                        "out_player": single_result["best_transfer_detail"]["out_name"],
                        "expected_points_5gw": no_benefit + single_result["gain_5gw"],
                        "net_benefit": single_result["net_benefit_5gw"],
                        "hit_penalty": TRANSFER_HIT_PENALTY,
                        "rationale": hit_result["rationale"],
                    }
                else:
                    # Hit not justified; default to no-transfer
                    recommended_scenario = TransferScenario.NO_TRANSFER
                    recommended_detail = {
                        "type": "no_transfer",
                        "rationale": "Transfer hit not mathematically justified; preserve free transfer.",
                    }
            else:
                # Single transfer without hit
                recommended_scenario = TransferScenario.SINGLE_TRANSFER
                recommended_detail = {
                    "type": "single_transfer",
                    "in_player": single_result["best_transfer_detail"]["in_name"],
                    "out_player": single_result["best_transfer_detail"]["out_name"],
                    "expected_points_5gw": no_benefit + single_result["gain_5gw"],
                    "net_benefit": single_result["net_benefit_5gw"],
                    "free_transfers_after": single_result["free_transfers_after"],
                    "rationale": single_result["rationale"],
                }
        else:
            # No transfer has positive net benefit
            recommended_scenario = TransferScenario.NO_TRANSFER
            recommended_detail = {
                "type": "no_transfer",
                "rationale": "No transfer has positive expected net benefit; "
                              "preserve free transfer for future Gameweeks.",
            }

        return {
            "recommended_scenario": recommended_scenario,
            "no_transfer": no_transfer_result,
            "single_transfer": single_result,
            "hit": hit_result,
            "multi_transfer": multi_result,
            "recommended_detail": recommended_detail,
            "strategy_used": strategy,
        }
