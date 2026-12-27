"""OR-Tools FPL Squad Optimizer.

Implements a genuine FPL squad optimizer respecting all actual FPL 2026/27
squad rules:
- 15-player squad: exactly 2 GKP, 5 DEF, 5 MID, 3 FWD
- 11 starters with 1 GKP and a valid DEF-MID-FWD formation
- 4 bench players
- Budget in tenths of a million (default 1000 = £100.0m)
- Maximum 3 players from any one club
- Captain receives 2x points; vice-captain receives 2x only when the captain
  plays zero minutes (otherwise 1x). The optimizer objective includes the
  captain's standard 2x multiplier and only the probability-weighted vice
  bonus, never an unconditional vice double multiplier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import math

from ortools.linear_solver import pywraplp

from .expected_points import ExpectedPointsBaseline
from .minutes_model import MinutesModel


# --------------------------------------------------------------------------- #
# FPL Constraint Constants (2026/27 Season)
# --------------------------------------------------------------------------- #

# Budget in tenths of £m (100.0m = 1000)
MAX_BUDGET_TENTHS = 1000

# Exact 15-player squad composition: GKP, DEF, MID, FWD
SQUAD_COMPOSITION = {1: 2, 2: 5, 3: 5, 4: 3}
FULL_SQUAD_SIZE = 15

# Starting XI constraints: 1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD, total 11
STARTER_SIZE = 11
BENCH_SIZE = FULL_SQUAD_SIZE - STARTER_SIZE  # 4
STARTER_MIN = {1: 1, 2: 3, 3: 2, 4: 1}
STARTER_MAX = {1: 1, 2: 5, 3: 5, 4: 3}

# Valid FPL formations expressed as DEF-MID-FWD (goalkeeper implicit)
VALID_FORMATIONS = {
    "3-4-3": (3, 4, 3),
    "3-5-2": (3, 5, 2),
    "4-3-3": (4, 3, 3),
    "4-4-2": (4, 4, 2),
    "4-5-1": (4, 5, 1),
    "5-2-3": (5, 2, 3),
    "5-3-2": (5, 3, 2),
    "5-4-1": (5, 4, 1),
}

# Club limit
MAX_PER_CLUB = 3

# Free transfers per Gameweek
FREE_TRANSFERS_PER_GW = 1

# Transfer hit penalty: 4 points per transfer beyond available free transfers
TRANSFER_HIT_PENALTY = 4

POSITION_CODES = {"GKP": 1, "GK": 1, "DEF": 2, "MID": 3, "FWD": 4}
POSITION_NAMES = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


# --------------------------------------------------------------------------- #
# Optimizer Result
# --------------------------------------------------------------------------- #


@dataclass
class OptimizerResult:
    """Result from FPL squad optimization."""

    # Selected 15-player squad (indices into input player list)
    selected_indices: List[int]

    # Captain and vice-captain (indices)
    captain_index: Optional[int]
    vice_captain_index: Optional[int]

    # Starting formation string, e.g. "4-4-2" (DEF-MID-FWD)
    formation: str

    # Financial
    total_cost_tenths: int
    total_cost_millions: float
    budget_remaining_tenths: int

    # Expected points (over the supplied projection horizon)
    base_expected_points: float  # starters only, no captain/vice multipliers
    captain_multiplier: float  # normal captain is 2x
    vice_multiplier: float  # expected multiplier: 1 + P(captain plays 0 mins)
    total_expected_points: float

    # Squad composition (15-player squad)
    gkp_count: int
    def_count: int
    mid_count: int
    fwd_count: int

    # Constraints
    breaks_budget: bool
    breaks_position_min: bool
    breaks_club_limit: bool
    valid_formation: bool

    # Additional info
    bench_players: List[int]
    formation_details: Dict[str, int]  # starters: {"GKP":1,"DEF":4,"MID":4,"FWD":2}

    # Additional transparency fields
    starter_indices: List[int] = field(default_factory=list)
    expected_vice_bonus: float = 0.0
    captain_zero_minutes_probability: float = 0.0


# --------------------------------------------------------------------------- #
# Squad Optimizer Class
# --------------------------------------------------------------------------- #


class SquadOptimizer:
    """OR-Tools-based FPL squad optimizer."""

    def __init__(
        self,
        baseline: ExpectedPointsBaseline | None = None,
        minutes_model: MinutesModel | None = None,
    ) -> None:
        self.baseline = baseline or ExpectedPointsBaseline()
        self.minutes_model = minutes_model or MinutesModel(self.baseline)
        self.solver = None

    # ------------------------------------------------------------------- #
    # Core Optimization
    # ------------------------------------------------------------------- #

    @staticmethod
    def _normalise_position(raw_position: Any) -> int:
        if isinstance(raw_position, str):
            pos = POSITION_CODES.get(raw_position.strip().upper())
            if pos is None:
                raise ValueError(f"Unknown position: {raw_position!r}")
            return pos
        try:
            pos = int(raw_position)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid position: {raw_position!r}") from exc
        if pos not in POSITION_NAMES:
            raise ValueError(f"Position must be one of 1,2,3,4; got {raw_position!r}")
        return pos

    @staticmethod
    def _zero_minutes_probability(player: Dict[str, Any]) -> float:
        """Extract P(minutes == 0) from player metadata when available."""
        if not isinstance(player, dict):
            return 0.0
        for key in (
            "p_zero_minutes",
            "zero_minutes_probability",
            "zero_minutes_prob",
        ):
            value = player.get(key)
            if value is not None:
                try:
                    return float(min(1.0, max(0.0, float(value))))
                except (TypeError, ValueError):
                    pass
        minutes_dist = player.get("minutes_distribution")
        if minutes_dist is not None and hasattr(minutes_dist, "p_zero_minutes"):
            try:
                return float(
                    min(1.0, max(0.0, float(minutes_dist.p_zero_minutes)))
                )
            except (TypeError, ValueError):
                pass
        for key in ("p_playing_any", "playing_probability", "availability"):
            value = player.get(key)
            if value is not None:
                try:
                    return float(min(1.0, max(0.0, 1.0 - float(value))))
                except (TypeError, ValueError):
                    pass
        chance = player.get("chance_of_playing_next_round")
        if chance is not None:
            try:
                chance = float(chance)
                if chance > 1.0:
                    chance /= 100.0
                return float(min(1.0, max(0.0, 1.0 - chance)))
            except (TypeError, ValueError):
                pass
        return 0.0

    def _new_solver(self):
        solver = pywraplp.Solver.CreateSolver("CBC")
        if solver is None:
            raise RuntimeError(
                "Could not create OR-Tools CBC solver. Is ortools installed?"
            )
        return solver

    def optimize(
        self,
        players: List[Dict[str, Any]],
        predicted_points: List[float],
        costs: List[float],
        clubs: List[int],
        positions: List[int],  # 1=GKP, 2=DEF, 3=MID, 4=FWD
    ) -> OptimizerResult:
        """Optimize a valid 15-player FPL squad and starting XI.

        Args:
            players: List of player dicts with metadata. Optional availability
                keys such as ``p_zero_minutes``/``p_playing_any`` are used to
                compute the conditional vice-captain bonus.
            predicted_points: Projected points for the evaluation horizon.
            costs: Player costs in tenths of £m.
            clubs: Club identifier for each player.
            positions: Position code for each player (1-4).

        Returns:
            OptimizerResult with squad, starters, bench, captain, vice-captain,
            formation, costs and constraint validation fields.
        """
        lengths = {
            len(players),
            len(predicted_points),
            len(costs),
            len(clubs),
            len(positions),
        }
        if len(lengths) != 1:
            raise ValueError(
                "players, predicted_points, costs, clubs and positions must "
                "have the same length"
            )
        n = len(players)
        if n == 0:
            return self._empty_result()

        normalised_positions = [self._normalise_position(p) for p in positions]
        try:
            cost_values = [float(c) for c in costs]
            point_values = [float(p) for p in predicted_points]
        except (TypeError, ValueError) as exc:
            raise ValueError("costs and predicted_points must be numeric") from exc
        if any(not math.isfinite(v) or v < 0 for v in point_values):
            raise ValueError("predicted_points must be finite and non-negative")
        if any(not math.isfinite(v) or v < 0 for v in cost_values):
            raise ValueError("costs must be finite and non-negative")

        # A fresh solver is created for every optimize() call so previous
        # variable/constraint state can never leak between optimizations.
        self.solver = self._new_solver()
        solver = self.solver

        x = [solver.IntVar(0, 1, f"x_{i}") for i in range(n)]
        starter = [solver.IntVar(0, 1, f"s_{i}") for i in range(n)]
        captain = [solver.IntVar(0, 1, f"c_{i}") for i in range(n)]
        vice = [solver.IntVar(0, 1, f"v_{i}") for i in range(n)]

        # Budget and full squad size.
        total_cost = solver.Sum(cost_values[i] * x[i] for i in range(n))
        solver.Add(total_cost <= MAX_BUDGET_TENTHS)
        solver.Add(solver.Sum(x[i] for i in range(n)) == FULL_SQUAD_SIZE)

        # Exact 15-player squad composition: 2/5/5/3.
        for pos, required in SQUAD_COMPOSITION.items():
            pos_selected = solver.Sum(
                x[i] for i in range(n) if normalised_positions[i] == pos
            )
            solver.Add(pos_selected == required)

        # Club limit: at most 3 players per club.
        for club in set(clubs):
            club_selected = solver.Sum(
                x[i] for i in range(n) if clubs[i] == club
            )
            solver.Add(club_selected <= MAX_PER_CLUB)

        # Starting XI: 11 starters, each selected, valid formation bounds.
        for i in range(n):
            solver.Add(starter[i] <= x[i])
        solver.Add(solver.Sum(starter[i] for i in range(n)) == STARTER_SIZE)
        for pos in (1, 2, 3, 4):
            pos_starters = solver.Sum(
                starter[i] for i in range(n) if normalised_positions[i] == pos
            )
            solver.Add(pos_starters >= STARTER_MIN[pos])
            solver.Add(pos_starters <= STARTER_MAX[pos])

        # Captain and vice-captain: exactly one each, both starters, distinct.
        solver.Add(solver.Sum(captain[i] for i in range(n)) == 1)
        solver.Add(solver.Sum(vice[i] for i in range(n)) == 1)
        for i in range(n):
            solver.Add(captain[i] <= starter[i])
            solver.Add(vice[i] <= starter[i])
            solver.Add(captain[i] + vice[i] <= 1)

        # Objective:
        # - starter points (each starter counted once)
        # - +1x captain base points (so captain total = 2x base)
        # - tiny tie-break on vice points (actual vice extra is conditional and
        #   probability-weighted in result evaluation)
        starter_objective = solver.Sum(point_values[i] * starter[i] for i in range(n))
        captain_bonus = solver.Sum(point_values[i] * captain[i] for i in range(n))
        vice_tiebreak = solver.Sum(
            1e-6 * point_values[i] * vice[i] for i in range(n)
        )
        solver.Maximize(starter_objective + captain_bonus + vice_tiebreak)

        status = solver.Solve()
        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            return self._parse_optimal_solution(
                x,
                starter,
                captain,
                vice,
                point_values,
                cost_values,
                list(clubs),
                normalised_positions,
                players,
            )
        return self._infeasible_result()

    # ------------------------------------------------------------------- #
    # Result Parsing
    # ------------------------------------------------------------------- #

    def _parse_optimal_solution(
        self,
        x,
        starter,
        captain,
        vice,
        predicted_points,
        costs,
        clubs,
        positions,
        players,
    ) -> OptimizerResult:
        """Parse the optimal solution from the OR-Tools solver."""
        selected_indices = [i for i in range(len(x)) if x[i].solution_value() > 0.5]
        starter_indices = [
            i for i in range(len(starter)) if starter[i].solution_value() > 0.5
        ]
        starter_set = set(starter_indices)
        bench_indices = [i for i in selected_indices if i not in starter_set]

        # Captain from solver; vice is selected among the other starters with
        # the highest projected points (the solver's vice tie-break should
        # normally agree, but this guarantees the best valid vice choice).
        captain_idx = None
        for i in range(len(captain)):
            if captain[i].solution_value() > 0.5:
                captain_idx = i
                break
        if captain_idx is None and starter_indices:
            captain_idx = max(starter_indices, key=lambda i: predicted_points[i])

        vice_candidates = [i for i in starter_indices if i != captain_idx]
        vice_idx = (
            max(vice_candidates, key=lambda i: predicted_points[i])
            if vice_candidates
            else None
        )

        # Financial
        total_cost_tenths = int(round(sum(costs[i] for i in selected_indices)))
        total_cost_millions = total_cost_tenths / 10.0
        budget_remaining_tenths = MAX_BUDGET_TENTHS - total_cost_tenths

        # Squad composition counts (15-player squad)
        gkp_count = sum(1 for i in selected_indices if positions[i] == 1)
        def_count = sum(1 for i in selected_indices if positions[i] == 2)
        mid_count = sum(1 for i in selected_indices if positions[i] == 3)
        fwd_count = sum(1 for i in selected_indices if positions[i] == 4)

        # Formation from starters
        starter_counts = {
            pos: sum(1 for i in starter_indices if positions[i] == pos)
            for pos in (1, 2, 3, 4)
        }
        formation = (
            f"{starter_counts[2]}-{starter_counts[3]}-{starter_counts[4]}"
        )
        valid_formation = (
            starter_counts[1] == 1
            and formation in VALID_FORMATIONS
            and len(starter_indices) == STARTER_SIZE
            and VALID_FORMATIONS[formation]
            == (starter_counts[2], starter_counts[3], starter_counts[4])
        )
        formation_details = {
            POSITION_NAMES[pos]: starter_counts[pos] for pos in (1, 2, 3, 4)
        }

        # Expected points: starters count once in base, captain adds +1x base
        # (total 2x), vice adds +1x base only if the captain plays zero minutes.
        base_points = float(sum(predicted_points[i] for i in starter_indices))
        if captain_idx is not None:
            captain_multiplier = 2.0
            captain_extra = float(predicted_points[captain_idx])
            captain_zero_prob = self._zero_minutes_probability(
                players[captain_idx] if captain_idx < len(players) else {}
            )
        else:
            captain_multiplier = 1.0
            captain_extra = 0.0
            captain_zero_prob = 0.0

        if vice_idx is not None:
            vice_multiplier = 1.0 + captain_zero_prob
            vice_extra = captain_zero_prob * float(predicted_points[vice_idx])
        else:
            vice_multiplier = 1.0
            vice_extra = 0.0

        total_expected = base_points + captain_extra + vice_extra

        club_counts: Dict[Any, int] = {}
        for i in selected_indices:
            club_counts[clubs[i]] = club_counts.get(clubs[i], 0) + 1
        breaks_club_limit = any(c > MAX_PER_CLUB for c in club_counts.values())
        breaks_budget = total_cost_tenths > MAX_BUDGET_TENTHS
        breaks_position_min = (
            gkp_count != SQUAD_COMPOSITION[1]
            or def_count != SQUAD_COMPOSITION[2]
            or mid_count != SQUAD_COMPOSITION[3]
            or fwd_count != SQUAD_COMPOSITION[4]
        )

        return OptimizerResult(
            selected_indices=selected_indices,
            captain_index=captain_idx,
            vice_captain_index=vice_idx,
            formation=formation,
            total_cost_tenths=total_cost_tenths,
            total_cost_millions=total_cost_millions,
            budget_remaining_tenths=budget_remaining_tenths,
            base_expected_points=base_points,
            captain_multiplier=captain_multiplier,
            vice_multiplier=vice_multiplier,
            total_expected_points=total_expected,
            gkp_count=gkp_count,
            def_count=def_count,
            mid_count=mid_count,
            fwd_count=fwd_count,
            breaks_budget=breaks_budget,
            breaks_position_min=breaks_position_min,
            breaks_club_limit=breaks_club_limit,
            valid_formation=valid_formation,
            bench_players=bench_indices,
            formation_details=formation_details,
            starter_indices=starter_indices,
            expected_vice_bonus=float(vice_extra),
            captain_zero_minutes_probability=float(captain_zero_prob),
        )

    def _compute_formation(
        self, selected_indices: List[int], positions: List[int]
    ) -> str:
        """Return the DEF-MID-FWD formation string for the given players."""
        counts = {pos: 0 for pos in (1, 2, 3, 4)}
        for i in selected_indices:
            if 0 <= i < len(positions):
                counts[positions[i]] = counts.get(positions[i], 0) + 1
        return f"{counts[2]}-{counts[3]}-{counts[4]}"

    def _infeasible_result(self) -> OptimizerResult:
        """Return a clearly marked result when no feasible squad exists."""
        return OptimizerResult(
            selected_indices=[],
            captain_index=None,
            vice_captain_index=None,
            formation="0-0-0",
            total_cost_tenths=0,
            total_cost_millions=0.0,
            budget_remaining_tenths=MAX_BUDGET_TENTHS,
            base_expected_points=0.0,
            captain_multiplier=1.0,
            vice_multiplier=1.0,
            total_expected_points=0.0,
            gkp_count=0,
            def_count=0,
            mid_count=0,
            fwd_count=0,
            breaks_budget=True,
            breaks_position_min=True,
            breaks_club_limit=True,
            valid_formation=False,
            bench_players=[],
            formation_details={},
            starter_indices=[],
            expected_vice_bonus=0.0,
            captain_zero_minutes_probability=0.0,
        )

    def _empty_result(self) -> OptimizerResult:
        """Return result for empty input."""
        return OptimizerResult(
            selected_indices=[],
            captain_index=None,
            vice_captain_index=None,
            formation="0-0-0",
            total_cost_tenths=0,
            total_cost_millions=0.0,
            budget_remaining_tenths=MAX_BUDGET_TENTHS,
            base_expected_points=0.0,
            captain_multiplier=1.0,
            vice_multiplier=1.0,
            total_expected_points=0.0,
            gkp_count=0,
            def_count=0,
            mid_count=0,
            fwd_count=0,
            breaks_budget=False,
            breaks_position_min=False,
            breaks_club_limit=False,
            valid_formation=False,
            bench_players=[],
            formation_details={},
            starter_indices=[],
            expected_vice_bonus=0.0,
            captain_zero_minutes_probability=0.0,
        )

    def evaluate_squad(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, Any],
        strategy: str = "BALANCED",
    ):
        """Delegate squad evaluation to DecisionFramework for compatibility."""
        from .decision_framework import DecisionFramework

        return DecisionFramework(optimizer=self).evaluate_squad(
            selected_indices, player_predictions, strategy
        )


# --------------------------------------------------------------------------- #
# Convenience Function
# --------------------------------------------------------------------------- #


def optimize_squad(
    players: List[Dict[str, Any]],
    predicted_points: List[float],
    costs: List[float],
    clubs: List[int],
    positions: List[int],
) -> OptimizerResult:
    """Convenience function to optimize a squad."""
    optimizer = SquadOptimizer()
    return optimizer.optimize(players, predicted_points, costs, clubs, positions)
