"""Transfer Intelligence Engine: evaluates transfer scenarios for FPL.

Responsibilities:
- Evaluate no-transfer, single-transfer, multi-transfer, and transfer-hit scenarios.
- Use existing Monte Carlo predictions and DecisionFramework.
- Respect actual FPL rules: budget, squad composition, club limits, positions,
  free transfers, hits (4 points per transfer beyond available free transfers).
- Calculate expected points over 1 and 5 Gameweeks.
- Output recommendation with confidence and downside risk.
- Support SAFE, BALANCED, and AGGRESSIVE strategy modes.

Design notes:
- Integrates with PredictionEngine, SquadOptimizer, and DecisionFramework.
- No duplication of prediction/optimization logic.
- All calculations use existing Monte Carlo distributions; no fabricated fallbacks.
- Threshold-based: only recommend hits when mathematically justified.
- Transfer value = (projected gain) - (hit cost) - (flexibility loss).
- TRANSFER_HIT_PENALTY = 4 points (official FPL rule).
- Free transfer option value = 0.75 pts expected value (configurable heuristic).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .prediction_engine import PredictionEngine, PlayerPrediction
from .optimizer import SquadOptimizer
from .decision_framework import DecisionFramework, StrategyEvaluation


# --------------------------------------------------------------------------- #
# FPL Constants
# --------------------------------------------------------------------------- #

# Official FPL transfer hit penalty: 4 points per transfer beyond available FTs
TRANSFER_HIT_PENALTY = 4

# Free transfer option value: expected value of having an extra free transfer
# over a season, due to optionality. Configurable heuristic.
FREE_TRANSFER_OPTION_VALUE = 0.75

# FPL budget in tenths of a million pounds
MAX_BUDGET_TENTHS = 1000.0

# Maximum players from a single club
MAX_PER_CLUB = 3

# Official FPL squad position limits (used for validation / documentation)
SQUAD_COMPOSITION = {1: 2, 2: 5, 3: 5, 4: 3}

POSITION_CODES = {
    "GKP": 1,
    "GK": 1,
    "GOALKEEPER": 1,
    "DEF": 2,
    "DEFENDER": 2,
    "MID": 3,
    "MIDFIELDER": 3,
    "FWD": 4,
    "FORWARD": 4,
}
POSITION_NAMES = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


# --------------------------------------------------------------------------- #
# Transfer Scenario Enumeration
# --------------------------------------------------------------------------- #


class TransferScenario:
    """Enum-like class for transfer scenarios."""

    NO_TRANSFER = "NO_TRANSFER"
    SINGLE_TRANSFER = "SINGLE_TRANSFER"
    MULTIPLE_TRANSFERS = "MULTIPLE_TRANSFERS"
    TRANSFER_HIT = "TRANSFER_HIT"


@dataclass
class _PlayerMeta:
    """Internal resolved metadata for one player."""

    id: Any
    index: int
    cost: float
    club: Any
    position: int
    raw: Dict[str, Any]

    @property
    def name(self) -> str:
        raw = self.raw or {}
        return str(
            raw.get("name")
            or raw.get("web_name")
            or raw.get("player_name")
            or f"Player {self.id}"
        )


@dataclass
class _SquadEntry:
    """Internal resolved squad slot."""

    ref: Any  # identifier used by caller / predictions dictionary
    meta: _PlayerMeta
    prediction: Optional[PlayerPrediction]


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
        self.decision_framework = decision_framework or DecisionFramework(
            engine=self.engine, optimizer=self.optimizer
        )

    # ------------------------------------------------------------------- #
    # Input resolution / validation helpers
    # ------------------------------------------------------------------- #

    @staticmethod
    def _normalise_position(raw: Any) -> int:
        if isinstance(raw, str):
            key = raw.strip().upper()
            if key in POSITION_CODES:
                return POSITION_CODES[key]
            try:
                value = int(key)
            except ValueError as exc:
                raise ValueError(f"Unknown position: {raw!r}") from exc
        else:
            try:
                value = int(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid position: {raw!r}") from exc
        if value not in POSITION_NAMES:
            raise ValueError(f"Position must be one of 1,2,3,4; got {raw!r}")
        return value

    @staticmethod
    def _player_id(player: Dict[str, Any], index: int) -> Any:
        if not isinstance(player, dict):
            return index
        for key in ("id", "player_id", "element"):
            value = player.get(key)
            if value is not None:
                return value
        return index

    @staticmethod
    def _prediction_for(
        predictions: Dict[Any, PlayerPrediction], player_id: Any
    ) -> Optional[PlayerPrediction]:
        if not predictions:
            return None
        if player_id in predictions:
            return predictions[player_id]
        # Tolerate int/str key mismatches from JSON-backed callers.
        for candidate in (str(player_id),):
            if candidate in predictions:
                return predictions[candidate]
        try:
            as_int = int(player_id)
        except (TypeError, ValueError):
            return None
        return predictions.get(as_int)

    def _index_players(
        self,
        all_players: List[Dict[str, Any]],
        costs: Sequence[float],
        clubs: Sequence[Any],
        positions: Sequence[Any],
    ) -> Tuple[List[_PlayerMeta], Dict[Any, _PlayerMeta]]:
        if all_players is None:
            raise ValueError("all_players must be a list of player dicts")
        n = len(all_players)
        if len(costs) != n or len(clubs) != n or len(positions) != n:
            raise ValueError(
                "all_players, costs, clubs and positions must have the same length"
            )
        records: List[_PlayerMeta] = []
        by_id: Dict[Any, _PlayerMeta] = {}
        for i, player in enumerate(all_players):
            if not isinstance(player, dict):
                raise ValueError(f"all_players[{i}] must be a dict")
            try:
                cost = float(costs[i])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid cost for player index {i}") from exc
            if cost < 0:
                raise ValueError(f"Negative cost for player index {i}")
            position = self._normalise_position(positions[i])
            pid = self._player_id(player, i)
            rec = _PlayerMeta(
                id=pid,
                index=i,
                cost=cost,
                club=clubs[i],
                position=position,
                raw=player,
            )
            if pid in by_id:
                raise ValueError(f"Duplicate player id in all_players: {pid!r}")
            records.append(rec)
            by_id[pid] = rec
        return records, by_id

    @staticmethod
    def _validate_free_transfers(free_transfers: int) -> int:
        try:
            ft = int(free_transfers)
        except (TypeError, ValueError) as exc:
            raise ValueError("free_transfers must be an integer") from exc
        if ft < 0:
            raise ValueError("free_transfers must be non-negative")
        return ft

    def _resolve_squad(
        self,
        selected_indices: Sequence[Any],
        player_predictions: Dict[Any, PlayerPrediction],
        records: List[_PlayerMeta],
        by_id: Dict[Any, _PlayerMeta],
    ) -> List[_SquadEntry]:
        entries: List[_SquadEntry] = []
        seen_ids = set()
        for ref in selected_indices or []:
            meta = by_id.get(ref)
            if meta is None and isinstance(ref, int) and 0 <= ref < len(records):
                # Fallback for callers using list indices instead of ids.
                meta = records[ref]
            if meta is None:
                raise ValueError(
                    f"Selected player {ref!r} not found in all_players metadata"
                )
            if meta.id in seen_ids:
                raise ValueError(f"Duplicate player in selected squad: {meta.id!r}")
            seen_ids.add(meta.id)
            entries.append(
                _SquadEntry(
                    ref=ref,
                    meta=meta,
                    prediction=self._prediction_for(player_predictions, ref),
                )
            )
        return entries

    @staticmethod
    def _sum_prediction(
        entries: Sequence[_SquadEntry], attribute: str
    ) -> float:
        total = 0.0
        for entry in entries:
            pred = entry.prediction
            if pred is None:
                continue
            value = getattr(pred, attribute)
            if attribute == "mean_points_per_gw":
                total += float(value[0]) if len(value) else 0.0
            else:
                total += float(value)
        return total

    @staticmethod
    def _current_1gw_points(entries: Sequence[_SquadEntry]) -> float:
        return TransferIntelligenceEngine._sum_prediction(
            entries, "mean_points_per_gw"
        )

    @staticmethod
    def _current_5gw_points(entries: Sequence[_SquadEntry]) -> float:
        return TransferIntelligenceEngine._sum_prediction(
            entries, "total_expected_points"
        )

    @staticmethod
    def _player_name(pred: Optional[PlayerPrediction], meta: _PlayerMeta) -> str:
        if pred is not None and getattr(pred, "player_name", None):
            return str(pred.player_name)
        return meta.name

    # ------------------------------------------------------------------- #
    # Scenario A: NO_TRANSFER
    # ------------------------------------------------------------------- #

    def evaluate_no_transfer(
        self,
        selected_indices: List[int],
        player_predictions: Dict[int, PlayerPrediction],
        free_transfers: int,
        current_gameweek: int,
    ) -> Dict[str, Any]:
        """Evaluate keeping the current squad and saving free transfers."""
        ft = self._validate_free_transfers(free_transfers)
        results = self.decision_framework.evaluate_squad(
            list(selected_indices or []), player_predictions or {}, "BALANCED"
        )

        one_gw_pts = 0.0
        five_gw_pts = 0.0
        for pid in selected_indices or []:
            pred = self._prediction_for(player_predictions or {}, pid)
            if pred is None:
                continue
            if len(pred.mean_points_per_gw):
                one_gw_pts += float(pred.mean_points_per_gw[0])
            five_gw_pts += float(pred.total_expected_points)

        return {
            "scenario": TransferScenario.NO_TRANSFER,
            "expected_points_1gw": one_gw_pts,
            "expected_points_5gw": five_gw_pts,
            "current_squad_pts_1gw": one_gw_pts,
            "current_squad_pts_5gw": five_gw_pts,
            "free_transfers_remaining": ft,
            "free_transfers_after": ft,
            "free_transfer_option_value": FREE_TRANSFER_OPTION_VALUE,
            "downside_risk": results.downside_risk,
            "uncertainty": results.uncertainty,
            "uses_hit": False,
            "hit_penalty": 0.0,
            "transfers_count": 0,
            "net_benefit_1gw": 0.0,
            "net_benefit_5gw": 0.0,
            "rationale": (
                f"Preserve {ft} free transfer(s) for future use; no immediate "
                "point loss and no hit incurred."
            ),
        }

    # ------------------------------------------------------------------- #
    # Core Transfer Set Evaluation
    # ------------------------------------------------------------------- #

    def _evaluate_transfer_set(
        self,
        squad_entries: Sequence[_SquadEntry],
        outs: Sequence[_SquadEntry],
        ins: Sequence[_PlayerMeta],
        ins_predictions: Sequence[PlayerPrediction],
        free_transfers: int,
        current_cost: float,
        current_club_counts: Dict[Any, int],
        current_pos_counts: Dict[int, int],
    ) -> Optional[Dict[str, Any]]:
        """Validate and evaluate a concrete transfer set.

        Returns None when the set violates an FPL constraint.
        """
        k = len(outs)
        if k == 0 or len(ins) != k:
            return None
        out_ids = {out.meta.id for out in outs}
        in_ids = {rec.id for rec in ins}
        if len(out_ids) != k or len(in_ids) != k or out_ids & in_ids:
            return None
        squad_ids = {entry.meta.id for entry in squad_entries}
        if in_ids & squad_ids:
            return None

        # Budget check
        total_cost = current_cost - sum(o.meta.cost for o in outs) + sum(
            r.cost for r in ins
        )
        if total_cost > MAX_BUDGET_TENTHS + 1e-9:
            return None

        # Club limit check
        club_counts = dict(current_club_counts)
        for out in outs:
            club_counts[out.meta.club] = club_counts.get(out.meta.club, 0) - 1
        for rec in ins:
            club_counts[rec.club] = club_counts.get(rec.club, 0) + 1
        if any(count > MAX_PER_CLUB for count in club_counts.values()):
            return None

        # Position composition check: a valid FPL squad keeps the same
        # position counts (2 GKP / 5 DEF / 5 MID / 3 FWD for a 15-player squad).
        pos_counts = dict(current_pos_counts)
        for out in outs:
            pos_counts[out.meta.position] = pos_counts.get(out.meta.position, 0) - 1
        for rec in ins:
            pos_counts[rec.position] = pos_counts.get(rec.position, 0) + 1
        if any(count < 0 for count in pos_counts.values()):
            return None
        if pos_counts != current_pos_counts:
            return None

        gain_1gw = 0.0
        gain_5gw = 0.0
        for out, pred in zip(outs, ins_predictions):
            if out.prediction is not None:
                gain_1gw -= float(out.prediction.mean_points_per_gw[0])
                gain_5gw -= float(out.prediction.total_expected_points)
            gain_1gw += float(pred.mean_points_per_gw[0])
            gain_5gw += float(pred.total_expected_points)

        hit_count = max(0, k - free_transfers)
        hit_penalty = float(TRANSFER_HIT_PENALTY * hit_count)
        used_free = min(k, free_transfers)
        flexibility_loss = float(FREE_TRANSFER_OPTION_VALUE * used_free)
        free_transfers_after = max(0, free_transfers - k)
        uses_hit = hit_count > 0

        net_benefit_1gw = gain_1gw - hit_penalty
        net_benefit_5gw = gain_5gw - hit_penalty - flexibility_loss

        return {
            "outs": outs,
            "ins": ins,
            "ins_predictions": ins_predictions,
            "transfers_count": k,
            "hit_count": hit_count,
            "hit_penalty": hit_penalty,
            "flexibility_loss": flexibility_loss,
            "uses_hit": uses_hit,
            "free_transfers_after": free_transfers_after,
            "gain_1gw": gain_1gw,
            "gain_5gw": gain_5gw,
            "net_benefit_1gw": net_benefit_1gw,
            "net_benefit_5gw": net_benefit_5gw,
            "cost_change": total_cost - current_cost,
            "total_cost": total_cost,
        }

    def _squad_financials(
        self, entries: Sequence[_SquadEntry]
    ) -> Tuple[float, Dict[Any, int], Dict[int, int]]:
        current_cost = sum(entry.meta.cost for entry in entries)
        club_counts: Dict[Any, int] = {}
        pos_counts: Dict[int, int] = {}
        for entry in entries:
            club_counts[entry.meta.club] = club_counts.get(entry.meta.club, 0) + 1
            pos_counts[entry.meta.position] = (
                pos_counts.get(entry.meta.position, 0) + 1
            )
        return current_cost, club_counts, pos_counts

    def _prepare(
        self,
        selected_indices: Sequence[Any],
        player_predictions: Dict[Any, PlayerPrediction],
        all_players: List[Dict[str, Any]],
        costs: Sequence[float],
        clubs: Sequence[Any],
        positions: Sequence[Any],
    ):
        records, by_id = self._index_players(all_players, costs, clubs, positions)
        entries = self._resolve_squad(
            selected_indices, player_predictions or {}, records, by_id
        )
        current_cost, club_counts, pos_counts = self._squad_financials(entries)
        return records, by_id, entries, current_cost, club_counts, pos_counts

    def _strategy_tiebreak(
        self,
        strategy: str,
        out_pred: Optional[PlayerPrediction],
        in_pred: PlayerPrediction,
    ) -> float:
        """Small strategy-aligned tiebreak (never overrides positive net gain)."""
        try:
            if out_pred is None:
                return 0.0
            eval_in = self.decision_framework.evaluate_player(in_pred, strategy)
            eval_out = self.decision_framework.evaluate_player(out_pred, strategy)
            delta = float(eval_in.decision_score - eval_out.decision_score)
            if not (delta == delta):  # NaN guard
                return 0.0
            return 0.001 * delta
        except Exception:
            return 0.0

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
    ) -> Dict[str, Any]:
        """Evaluate all valid one-player replacements."""
        ft = self._validate_free_transfers(free_transfers)
        (
            records,
            by_id,
            entries,
            current_cost,
            club_counts,
            pos_counts,
        ) = self._prepare(
            selected_indices,
            player_predictions,
            all_players,
            costs,
            clubs,
            positions,
        )
        current_1gw = self._current_1gw_points(entries)
        current_5gw = self._current_5gw_points(entries)

        squad_ids = {entry.meta.id for entry in entries}
        best: Optional[Dict[str, Any]] = None
        best_score = None

        for target in records:
            if target.id in squad_ids:
                continue
            target_pred = self._prediction_for(player_predictions or {}, target.id)
            if target_pred is None:
                continue
            for out_entry in entries:
                if out_entry.meta.position != target.position:
                    continue
                result = self._evaluate_transfer_set(
                    entries,
                    [out_entry],
                    [target],
                    [target_pred],
                    ft,
                    current_cost,
                    club_counts,
                    pos_counts,
                )
                if result is None:
                    continue
                out_pred = out_entry.prediction
                tiebreak = self._strategy_tiebreak(strategy, out_pred, target_pred)
                score_key = (
                    result["net_benefit_5gw"] + tiebreak,
                    result["net_benefit_1gw"],
                )
                if best_score is None or score_key > best_score:
                    best_score = score_key
                    best = result

        if best is None:
            return {
                "scenario": TransferScenario.SINGLE_TRANSFER,
                "best_transfer": None,
                "best_transfer_detail": None,
                "current_squad_pts": current_5gw,
                "current_squad_pts_1gw": current_1gw,
                "current_squad_pts_5gw": current_5gw,
                "projected_points_1gw": current_1gw,
                "projected_points_5gw": current_5gw,
                "free_transfers_after": ft,
                "uses_hit": False,
                "hit_penalty": 0.0,
                "hit_count": 0,
                "net_benefit_1gw": 0.0,
                "net_benefit_5gw": 0.0,
                "rationale": "No valid single transfer found; keeping current squad.",
                "strategy_used": strategy,
            }

        out_entry = best["outs"][0]
        in_meta = best["ins"][0]
        in_pred = best["ins_predictions"][0]
        out_name = self._player_name(out_entry.prediction, out_entry.meta)
        in_name = self._player_name(in_pred, in_meta)
        rationale = (
            f"{in_name} ({in_meta.position}) replaces {out_name} "
            f"({out_entry.meta.position}): expected 5GW change "
            f"{best['gain_5gw']:+.2f}, 1GW change {best['gain_1gw']:+.2f}, "
            f"hit -{best['hit_penalty']:.0f}, flexibility loss "
            f"{best['flexibility_loss']:.2f}, net {best['net_benefit_5gw']:+.2f}."
        )
        best_transfer = {
            "out": out_entry.meta.id,
            "in": in_meta.id,
            "position_out": out_entry.meta.position,
            "position_in": in_meta.position,
            "club_out": out_entry.meta.club,
            "club_in": in_meta.club,
            "cost_change": best["cost_change"],
            "gain_1gw": best["gain_1gw"],
            "gain_5gw": best["gain_5gw"],
            "hit_penalty": best["hit_penalty"],
            "hit_count": best["hit_count"],
            "flexibility_loss": best["flexibility_loss"],
            "net_benefit_1gw": best["net_benefit_1gw"],
            "net_benefit_5gw": best["net_benefit_5gw"],
            "uses_hit": best["uses_hit"],
            "transfers_count": 1,
            "free_transfers_after": best["free_transfers_after"],
            "rationale": rationale,
        }
        best_detail = {
            "out_name": out_name,
            "in_name": in_name,
            "expected_points_change_1gw": best["gain_1gw"],
            "expected_points_change_5gw": best["gain_5gw"],
            "cost_change": best["cost_change"],
            "hit_penalty": best["hit_penalty"],
            "flexibility_loss": best["flexibility_loss"],
            "rationale": rationale,
        }
        return {
            "scenario": TransferScenario.SINGLE_TRANSFER,
            "best_transfer": best_transfer,
            "best_transfer_detail": best_detail,
            "current_squad_pts": current_5gw,
            "current_squad_pts_1gw": current_1gw,
            "current_squad_pts_5gw": current_5gw,
            "projected_points_1gw": current_1gw + best["gain_1gw"],
            "projected_points_5gw": current_5gw + best["gain_5gw"],
            "free_transfers_after": best["free_transfers_after"],
            "uses_hit": best["uses_hit"],
            "hit_penalty": best["hit_penalty"],
            "hit_count": best["hit_count"],
            "flexibility_loss": best["flexibility_loss"],
            "net_benefit_1gw": best["net_benefit_1gw"],
            "net_benefit_5gw": best["net_benefit_5gw"],
            "rationale": rationale,
            "strategy_used": strategy,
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
        max_candidates_per_out: int = 15,
    ) -> Dict[str, Any]:
        """Evaluate valid two-transfer combinations (disjoint swaps).

        Hit accounting uses the official rule: 4 points for each transfer
        beyond the number of available free transfers. With 0 FT a two-transfer
        move costs 8 points; with 1 FT it costs 4 points; with 2+ FT it is free
        but consumes the free transfers (and their option value).
        """
        ft = self._validate_free_transfers(free_transfers)
        (
            records,
            by_id,
            entries,
            current_cost,
            club_counts,
            pos_counts,
        ) = self._prepare(
            selected_indices,
            player_predictions,
            all_players,
            costs,
            clubs,
            positions,
        )
        current_1gw = self._current_1gw_points(entries)
        current_5gw = self._current_5gw_points(entries)
        squad_ids = {entry.meta.id for entry in entries}

        if len(entries) < 2:
            return self._no_multi_result(ft, current_1gw, current_5gw, strategy)

        # Shortlist plausible individual swaps per outgoing player.
        shortlists: Dict[int, List[Tuple[_PlayerMeta, PlayerPrediction]]] = {}
        for out_idx, out_entry in enumerate(entries):
            candidates: List[Tuple[float, _PlayerMeta, PlayerPrediction]] = []
            for rec in records:
                if rec.id in squad_ids:
                    continue
                if rec.position != out_entry.meta.position:
                    continue
                pred = self._prediction_for(player_predictions or {}, rec.id)
                if pred is None:
                    continue
                single = self._evaluate_transfer_set(
                    entries,
                    [out_entry],
                    [rec],
                    [pred],
                    ft,
                    current_cost,
                    club_counts,
                    pos_counts,
                )
                if single is None:
                    continue
                candidates.append((single["gain_5gw"], rec, pred))
            candidates.sort(key=lambda item: item[0], reverse=True)
            shortlists[out_idx] = [
                (rec, pred) for _, rec, pred in candidates[:max_candidates_per_out]
            ]

        best: Optional[Dict[str, Any]] = None
        best_key = None
        n = len(entries)
        for i in range(n):
            for j in range(i + 1, n):
                out_i = entries[i]
                out_j = entries[j]
                list_i = shortlists.get(i, [])
                list_j = shortlists.get(j, [])
                if not list_i or not list_j:
                    continue
                for rec_a, pred_a in list_i:
                    for rec_b, pred_b in list_j:
                        if rec_a.id == rec_b.id:
                            continue
                        result = self._evaluate_transfer_set(
                            entries,
                            [out_i, out_j],
                            [rec_a, rec_b],
                            [pred_a, pred_b],
                            ft,
                            current_cost,
                            club_counts,
                            pos_counts,
                        )
                        if result is None:
                            continue
                        tb = self._strategy_tiebreak(
                            strategy, out_i.prediction, pred_a
                        ) + self._strategy_tiebreak(
                            strategy, out_j.prediction, pred_b
                        )
                        key = (
                            result["net_benefit_5gw"] + 0.001 * tb,
                            result["net_benefit_1gw"],
                        )
                        if best_key is None or key > best_key:
                            best_key = key
                            best = result

        if best is None:
            return self._no_multi_result(ft, current_1gw, current_5gw, strategy)

        outs: List[_SquadEntry] = list(best["outs"])
        ins: List[_PlayerMeta] = list(best["ins"])
        in_preds: List[PlayerPrediction] = list(best["ins_predictions"])
        out_ids = [o.meta.id for o in outs]
        in_ids = [r.id for r in ins]
        out_names = [self._player_name(o.prediction, o.meta) for o in outs]
        in_names = [self._player_name(p, r) for p, r in zip(in_preds, ins)]

        rationale = (
            f"Two transfers ({', '.join(out_names)} -> {', '.join(in_names)}): "
            f"expected 5GW change {best['gain_5gw']:+.2f}, hit "
            f"-{best['hit_penalty']:.0f} ({best['hit_count']} paid transfer(s)), "
            f"flexibility loss {best['flexibility_loss']:.2f}, net "
            f"{best['net_benefit_5gw']:+.2f}."
        )
        best_transfer = {
            "out": out_ids,
            "in": in_ids,
            "position_out": [o.meta.position for o in outs],
            "position_in": [r.position for r in ins],
            "club_out": [o.meta.club for o in outs],
            "club_in": [r.club for r in ins],
            "cost_change": best["cost_change"],
            "gain_1gw": best["gain_1gw"],
            "gain_5gw": best["gain_5gw"],
            "hit_penalty": best["hit_penalty"],
            "hit_count": best["hit_count"],
            "flexibility_loss": best["flexibility_loss"],
            "net_benefit_1gw": best["net_benefit_1gw"],
            "net_benefit_5gw": best["net_benefit_5gw"],
            "uses_hit": best["uses_hit"],
            "transfers_count": 2,
            "free_transfers_after": best["free_transfers_after"],
            "rationale": rationale,
        }
        best_detail = {
            "out_names": out_names,
            "in_names": in_names,
            "expected_points_change_1gw": best["gain_1gw"],
            "expected_points_change_5gw": best["gain_5gw"],
            "cost_change": best["cost_change"],
            "hit_penalty": best["hit_penalty"],
            "flexibility_loss": best["flexibility_loss"],
            "rationale": rationale,
        }
        return {
            "scenario": TransferScenario.MULTIPLE_TRANSFERS,
            "best_transfer": best_transfer,
            "best_transfer_detail": best_detail,
            "current_squad_pts": current_5gw,
            "current_squad_pts_1gw": current_1gw,
            "current_squad_pts_5gw": current_5gw,
            "projected_points_1gw": current_1gw + best["gain_1gw"],
            "projected_points_5gw": current_5gw + best["gain_5gw"],
            "free_transfers_after": best["free_transfers_after"],
            "uses_hit": best["uses_hit"],
            "hit_penalty": best["hit_penalty"],
            "hit_count": best["hit_count"],
            "flexibility_loss": best["flexibility_loss"],
            "net_benefit_1gw": best["net_benefit_1gw"],
            "net_benefit_5gw": best["net_benefit_5gw"],
            "rationale": rationale,
            "strategy_used": strategy,
            "note": (
                "Exact best disjoint two-transfer combination among validation-"
                "checked candidates."
            ),
        }

    def _no_multi_result(
        self,
        ft: int,
        current_1gw: float,
        current_5gw: float,
        strategy: str,
    ) -> Dict[str, Any]:
        return {
            "scenario": TransferScenario.MULTIPLE_TRANSFERS,
            "best_transfer": None,
            "best_transfer_detail": None,
            "current_squad_pts": current_5gw,
            "current_squad_pts_1gw": current_1gw,
            "current_squad_pts_5gw": current_5gw,
            "projected_points_1gw": current_1gw,
            "projected_points_5gw": current_5gw,
            "free_transfers_after": ft,
            "uses_hit": False,
            "hit_penalty": 0.0,
            "hit_count": 0,
            "flexibility_loss": 0.0,
            "net_benefit_1gw": 0.0,
            "net_benefit_5gw": 0.0,
            "rationale": "No valid two-transfer combination found.",
            "strategy_used": strategy,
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
    ) -> Dict[str, Any]:
        """Evaluate whether a transfer hit is mathematically justified.

        A hit costs 4 points per transfer beyond available free transfers.
        The hit is justified only when the best hit-using move still has a
        positive net benefit after deducting the hit and flexibility loss.
        """
        ft = self._validate_free_transfers(free_transfers)
        single = self.evaluate_single_transfer(
            selected_indices,
            player_predictions,
            all_players,
            costs,
            clubs,
            positions,
            ft,
            current_gameweek,
            strategy,
        )
        multi = self.evaluate_multi_transfer(
            selected_indices,
            player_predictions,
            all_players,
            costs,
            clubs,
            positions,
            ft,
            current_gameweek,
            strategy,
        )

        candidates: List[Tuple[str, Dict[str, Any]]] = []
        if single.get("best_transfer") is not None and single.get("uses_hit"):
            candidates.append(("single", single))
        if multi.get("best_transfer") is not None and multi.get("uses_hit"):
            candidates.append(("multi", multi))

        best_kind = None
        best_result = None
        for kind, result in candidates:
            if best_result is None or (
                result["net_benefit_5gw"] > best_result["net_benefit_5gw"]
            ):
                best_kind = kind
                best_result = result

        if best_result is None:
            return {
                "scenario": TransferScenario.TRANSFER_HIT,
                "hit_justified": False,
                "gain_5gw": 0.0,
                "net_benefit": 0.0,
                "hit_penalty": 0.0,
                "hit_count": 0,
                "transfers_count": 0,
                "free_transfers_available": ft > 0,
                "would_require_hit": False,
                "free_transfers_after": ft,
                "best_transfer": None,
                "rationale": (
                    "No transfer beyond available free transfers improves "
                    "expected points after hit deductions."
                ),
                "strategy_used": strategy,
            }

        best_move = best_result["best_transfer"]
        hit_justified = bool(best_result["net_benefit_5gw"] > 0.0)
        gain_5gw = float(best_move["gain_5gw"])
        hit_penalty = float(best_move["hit_penalty"])
        flexibility_loss = float(best_move["flexibility_loss"])
        return {
            "scenario": TransferScenario.TRANSFER_HIT,
            "hit_justified": hit_justified,
            "gain_5gw": gain_5gw,
            "net_benefit": float(best_result["net_benefit_5gw"]),
            "hit_penalty": hit_penalty,
            "hit_count": int(best_move["hit_count"]),
            "transfers_count": int(best_move["transfers_count"]),
            "flexibility_loss": flexibility_loss,
            "free_transfers_available": ft > 0,
            "would_require_hit": True,
            "free_transfers_after": int(best_move["free_transfers_after"]),
            "best_transfer": best_move,
            "best_transfer_kind": best_kind,
            "rationale": (
                f"Transfer hit justified ({best_kind}): expected 5GW gain "
                f"{gain_5gw:+.2f} exceeds {hit_penalty:.0f} "
                f"hit plus {flexibility_loss:.2f} flexibility "
                f"loss (net {best_result['net_benefit_5gw']:+.2f})."
                if hit_justified
                else (
                    f"Transfer hit NOT justified ({best_kind}): expected 5GW "
                    f"gain {gain_5gw:+.2f} does not cover "
                    f"{hit_penalty:.0f} hit plus "
                    f"{flexibility_loss:.2f} flexibility loss "
                    f"(net {best_result['net_benefit_5gw']:+.2f})."
                )
            ),
            "strategy_used": strategy,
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
    ) -> Dict[str, Any]:
        """Recommend the optimal transfer scenario among all evaluated options."""
        no_transfer_result = self.evaluate_no_transfer(
            selected_indices, player_predictions, free_transfers, current_gameweek
        )
        single_result = self.evaluate_single_transfer(
            selected_indices,
            player_predictions,
            all_players,
            costs,
            clubs,
            positions,
            free_transfers,
            current_gameweek,
            strategy,
        )
        multi_result = self.evaluate_multi_transfer(
            selected_indices,
            player_predictions,
            all_players,
            costs,
            clubs,
            positions,
            free_transfers,
            current_gameweek,
            strategy,
        )
        hit_result = self.evaluate_transfer_hit(
            selected_indices,
            player_predictions,
            all_players,
            costs,
            clubs,
            positions,
            free_transfers,
            current_gameweek,
            strategy,
        )

        # Build eligible positive-net-benefit transfer options.
        options: List[Tuple[str, float, Dict[str, Any]]] = []
        if (
            single_result.get("best_transfer") is not None
            and single_result["net_benefit_5gw"] > 0.0
        ):
            options.append(
                ("single", single_result["net_benefit_5gw"], single_result)
            )
        if (
            multi_result.get("best_transfer") is not None
            and multi_result["net_benefit_5gw"] > 0.0
        ):
            options.append(
                ("multi", multi_result["net_benefit_5gw"], multi_result)
            )

        options.sort(key=lambda item: item[1], reverse=True)

        no_benefit = float(no_transfer_result["expected_points_5gw"])
        if not options:
            return {
                "recommended_scenario": TransferScenario.NO_TRANSFER,
                "no_transfer": no_transfer_result,
                "single_transfer": single_result,
                "hit": hit_result,
                "multi_transfer": multi_result,
                "recommended_detail": {
                    "type": "no_transfer",
                    "expected_points_5gw": no_benefit,
                    "net_benefit": 0.0,
                    "hit_penalty": 0.0,
                    "free_transfers_after": int(free_transfers),
                    "rationale": (
                        "No transfer has positive expected net benefit after "
                        "hit and flexibility deductions; preserve free transfer(s)."
                    ),
                },
                "strategy_used": strategy,
            }

        kind, net_benefit, chosen = options[0]
        if chosen["uses_hit"]:
            # Only recommend a hit when the hit evaluation also justifies it.
            if not hit_result.get("hit_justified"):
                return {
                    "recommended_scenario": TransferScenario.NO_TRANSFER,
                    "no_transfer": no_transfer_result,
                    "single_transfer": single_result,
                    "hit": hit_result,
                    "multi_transfer": multi_result,
                    "recommended_detail": {
                        "type": "no_transfer",
                        "expected_points_5gw": no_benefit,
                        "net_benefit": 0.0,
                        "hit_penalty": 0.0,
                        "free_transfers_after": int(free_transfers),
                        "rationale": (
                            "Transfer hit not mathematically justified; "
                            "preserve free transfer(s)."
                        ),
                    },
                    "strategy_used": strategy,
                }
            scenario = TransferScenario.TRANSFER_HIT
            detail_type = "transfer_hit"
        elif kind == "multi":
            scenario = TransferScenario.MULTIPLE_TRANSFERS
            detail_type = "multiple_transfers"
        else:
            scenario = TransferScenario.SINGLE_TRANSFER
            detail_type = "single_transfer"

        chosen_move = chosen["best_transfer"]
        detail = {
            "type": detail_type,
            "expected_points_5gw": no_benefit + chosen_move["gain_5gw"],
            "gain_5gw": chosen_move["gain_5gw"],
            "net_benefit": net_benefit,
            "hit_penalty": chosen_move["hit_penalty"],
            "flexibility_loss": chosen_move["flexibility_loss"],
            "free_transfers_after": chosen_move["free_transfers_after"],
            "rationale": chosen["rationale"],
            "best_transfer": chosen_move,
            "best_transfer_detail": chosen["best_transfer_detail"],
        }
        if kind == "single":
            detail["in_player"] = chosen["best_transfer_detail"]["in_name"]
            detail["out_player"] = chosen["best_transfer_detail"]["out_name"]
        else:
            detail["in_players"] = chosen["best_transfer_detail"]["in_names"]
            detail["out_players"] = chosen["best_transfer_detail"]["out_names"]

        return {
            "recommended_scenario": scenario,
            "no_transfer": no_transfer_result,
            "single_transfer": single_result,
            "hit": hit_result,
            "multi_transfer": multi_result,
            "recommended_detail": detail,
            "strategy_used": strategy,
        }


# --------------------------------------------------------------------------- #
# Module-level convenience wrappers
# --------------------------------------------------------------------------- #


def evaluate_transfer(
    selected_indices: List[int],
    player_predictions: Dict[int, PlayerPrediction],
    all_players: List[Dict[str, Any]],
    costs: List[float],
    clubs: List[int],
    positions: List[int],
    free_transfers: int,
    current_gameweek: int,
    strategy: str = "BALANCED",
) -> Dict[str, Any]:
    """Convenience wrapper returning the recommended transfer decision."""
    return TransferIntelligenceEngine().recommend_transfer(
        selected_indices,
        player_predictions,
        all_players,
        costs,
        clubs,
        positions,
        free_transfers,
        current_gameweek,
        strategy,
    )
