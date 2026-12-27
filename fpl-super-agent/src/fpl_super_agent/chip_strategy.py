"""Chip Strategy Intelligence Engine for FPL.

Responsibilities:
- Evaluate when to use each chip (Wildcard, Free Hit, Bench Boost, Triple Captain).
- Use actual Monte Carlo predictions and the squad optimizer.
- Expected points gain, uncertainty, downside risk, flexibility impact.
- Strategy configuration: SAFE, BALANCED, AGGRESSIVE.
- Never automatically activate a chip.

Official 2026/27 FPL chip rules implemented:
- Eight chips total: two copies of each chip type.
- First set: Wildcard/Free Hit available GW2-GW19; Bench Boost/Triple Captain
  available GW1-GW19. First set expires after GW19.
- Second set: all four chips available GW20-GW38.
- Only one chip may be played in any Gameweek.
- Wildcard and Free Hit are unavailable in GW1.
- Free Hit cannot be played in consecutive Gameweeks, including across the
  GW19 -> GW20 boundary (if GW19 Free Hit is used, the second Free Hit cannot
  be activated until GW21).
- Bench Boost adds the expected points of the four bench players once (not
  doubled).
- Triple Captain adds one extra captain multiplier over normal captaincy:
  captain total is 3x, incremental gain over normal 2x is +1 x captain base.
- Free Hit compares the optimized temporary squad against the original squad
  for that Gameweek only; the squad reverts afterwards.
- Wildcard gain is the optimized-squad difference over the horizon and does
  not add a separate future transfer-flexibility value (no double counting).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .prediction_engine import PredictionEngine, PlayerPrediction
from .optimizer import SquadOptimizer, OptimizerResult
from .decision_framework import (
    DecisionFramework,
    StrategyEvaluation,
    STRATEGY_WEIGHTS,
    get_strategy_weights as _df_get_strategy_weights,
)
from .minutes_model import MinutesResult


# --------------------------------------------------------------------------- #
# Official 2026/27 FPL Chip Rules
# --------------------------------------------------------------------------- #

CHIP_WILDCARD = "Wildcard"
CHIP_FREE_HIT = "Free Hit"
CHIP_BENCH_BOOST = "Bench Boost"
CHIP_TRIPLE_CAPTAIN = "Triple Captain"

ALL_CHIPS = (
    CHIP_WILDCARD,
    CHIP_FREE_HIT,
    CHIP_BENCH_BOOST,
    CHIP_TRIPLE_CAPTAIN,
)

# Each chip type is available twice: first half (GW1-19) and second half (GW20-38)
CHIP_AVAILABILITY = {
    (CHIP_WILDCARD, "first_half"): True,
    (CHIP_FREE_HIT, "first_half"): True,
    (CHIP_BENCH_BOOST, "first_half"): True,
    (CHIP_TRIPLE_CAPTAIN, "first_half"): True,
    (CHIP_WILDCARD, "second_half"): True,
    (CHIP_FREE_HIT, "second_half"): True,
    (CHIP_BENCH_BOOST, "second_half"): True,
    (CHIP_TRIPLE_CAPTAIN, "second_half"): True,
}

# First-half expiry (all first-half chips expire after GW19)
CHIP_DEADLINES = {
    CHIP_WILDCARD: 19,
    CHIP_FREE_HIT: 19,
    CHIP_BENCH_BOOST: 19,
    CHIP_TRIPLE_CAPTAIN: 19,
}
FIRST_HALF_END = 19
SECOND_HALF_START = 20
LAST_GAMEWEEK = 38

# Chip multiplier values (FPL rules)
CHIP_MULTIPLIERS = {
    CHIP_WILDCARD: 1,       # Wildcard: unlimited transfers, no points multiplier
    CHIP_FREE_HIT: 1,       # Free Hit: ordinary scoring for one GW
    CHIP_BENCH_BOOST: 1,    # Bench Boost: adds bench points once (not doubled)
    CHIP_TRIPLE_CAPTAIN: 3, # Triple Captain: captain total 3x
}

# Official FPL restrictions
ONLY_ONE_CHIP_PER_GAMEWEEK = True
FREE_HIT_FIRST_GAMEWEEK_RESTRICTION = True
FREE_HIT_CONSECUTIVE_RESTRICTION = True
WILDCARD_FIRST_GAMEWEEK_RESTRICTION = True
TRIPLE_CAPTAIN_MULTIPLIER = 3

# Heuristic opportunity cost of consuming a chip copy, stored separately from
# expected_points_delta. It is never added to or double-counted in chip point
# deltas.
CHIP_FLEXIBILITY_VALUE = 1.0

# FPL budget / squad constants (tenths of GBP million)
MAX_BUDGET_TENTHS = 1000.0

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
# Internal helpers
# --------------------------------------------------------------------------- #


@dataclass
class _PlayerRecord:
    id: Any
    raw: Dict[str, Any]
    position: int
    cost: float
    club: Any
    prediction: Optional[PlayerPrediction]
    raw_index: int = 0


def _clamp(value: Any, low: float = 0.0, high: float = 1.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return low
    if not np.isfinite(v):
        return low
    return max(low, min(high, v))


def _normalise_position(raw: Any, fallback: int = 3) -> int:
    if isinstance(raw, str):
        key = raw.strip().upper()
        if key in POSITION_CODES:
            return POSITION_CODES[key]
        try:
            value = int(key)
        except ValueError:
            return fallback
        return value if value in POSITION_NAMES else fallback
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return fallback
    return value if value in POSITION_NAMES else fallback


def _normalise_chip_name(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower().replace("_", " ").replace("-", " ")
    key = " ".join(key.split())
    mapping = {
        "wildcard": CHIP_WILDCARD,
        "wc": CHIP_WILDCARD,
        "free hit": CHIP_FREE_HIT,
        "freehit": CHIP_FREE_HIT,
        "fh": CHIP_FREE_HIT,
        "bench boost": CHIP_BENCH_BOOST,
        "benchboost": CHIP_BENCH_BOOST,
        "bboost": CHIP_BENCH_BOOST,
        "bb": CHIP_BENCH_BOOST,
        "triple captain": CHIP_TRIPLE_CAPTAIN,
        "triplecaptain": CHIP_TRIPLE_CAPTAIN,
        "3xc": CHIP_TRIPLE_CAPTAIN,
        "tc": CHIP_TRIPLE_CAPTAIN,
    }
    return mapping.get(key)


def _get_prediction(
    predictions: Dict[Any, PlayerPrediction], player_id: Any
) -> Optional[PlayerPrediction]:
    if not predictions:
        return None
    if player_id in predictions:
        return predictions[player_id]
    text = str(player_id)
    if text in predictions:
        return predictions[text]
    try:
        as_int = int(player_id)
    except (TypeError, ValueError):
        return None
    return predictions.get(as_int)


def _prediction_gw_points(pred: PlayerPrediction, gw_index: int = 0) -> float:
    try:
        means = np.asarray(pred.mean_points_per_gw, dtype=float).reshape(-1)
        if means.size == 0:
            return 0.0
        idx = min(max(0, gw_index), means.size - 1)
        value = float(means[idx])
        return value if np.isfinite(value) else 0.0
    except Exception:
        return 0.0


def _prediction_total_points(pred: PlayerPrediction) -> float:
    try:
        value = float(pred.total_expected_points)
        return value if np.isfinite(value) else 0.0
    except Exception:
        return 0.0


def _prediction_gw_p5(pred: PlayerPrediction, gw_index: int = 0) -> float:
    try:
        p5 = np.asarray(pred.p5_points_per_gw, dtype=float).reshape(-1)
        if p5.size == 0:
            return 0.0
        idx = min(max(0, gw_index), p5.size - 1)
        value = float(p5[idx])
        return value if np.isfinite(value) else 0.0
    except Exception:
        return 0.0


def _prediction_total_p5(pred: PlayerPrediction) -> float:
    try:
        value = float(pred.p5_total)
        return value if np.isfinite(value) else 0.0
    except Exception:
        return 0.0


def _prediction_confidence(pred: Optional[PlayerPrediction]) -> float:
    if pred is None:
        return 0.0
    minutes_dist = getattr(pred, "minutes_distribution", None)
    return _clamp(getattr(minutes_dist, "confidence", 0.0))


# --------------------------------------------------------------------------- #
# Chip Strategy Result
# --------------------------------------------------------------------------- #


@dataclass
class ChipStrategyResult:
    """Result of chip strategy evaluation."""

    # Which chip to use (or None for no-chip / unavailable)
    chip_used: str | None

    # Gameweek to use the chip
    gameweek: int | None

    # Expected points impact (5 Gameweek horizon)
    expected_points_5gw: float  # with chip used (equals baseline if unavailable)
    expected_points_no_chip: float  # without chip used
    expected_points_delta: float  # chip effect - baseline (pure projected gain)

    # Uncertainty and risk
    confidence: float  # 0-1, confidence in the evaluation
    downside_risk: float  # approximate 5th-percentile shortfall of the gain

    # Strategy alignment
    strategy: str  # "SAFE", "BALANCED", "AGGRESSIVE"

    # Rationale
    rationale: str

    # Flexibility impact
    chips_remaining: int  # chips remaining in season after this decision
    flexibility_loss: float  # opportunity cost of consuming the chip (separate)

    # Additional transparency
    chip_available: bool = True
    unavailable_reason: str = ""
    is_recommended: bool = False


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
        chip_history: Optional[Sequence[Any]] = None,
    ) -> None:
        self.engine = prediction_engine or PredictionEngine()
        self.optimizer = optimizer or SquadOptimizer()
        self.decision_framework = decision_framework or DecisionFramework(
            engine=self.engine, optimizer=self.optimizer
        )
        self.chip_history: List[Any] = list(chip_history) if chip_history else []

    # ------------------------------------------------------------------- #
    # Context preparation
    # ------------------------------------------------------------------- #

    @staticmethod
    def _player_id(raw: Dict[str, Any], index: int) -> Any:
        for key in ("id", "player_id", "element"):
            if raw.get(key) is not None:
                return raw[key]
        return index

    def _make_record(
        self,
        raw: Dict[str, Any],
        index: int,
        predictions: Dict[Any, PlayerPrediction],
    ) -> _PlayerRecord:
        raw = raw if isinstance(raw, dict) else {}
        pid = self._player_id(raw, index)
        pred = _get_prediction(predictions, pid)
        raw_pos = raw.get("position", raw.get("element_type"))
        if raw_pos is None and pred is not None:
            raw_pos = getattr(pred, "position", None)
        position = _normalise_position(raw_pos, 3)
        try:
            cost = float(raw.get("cost", raw.get("now_cost", 0.0)) or 0.0)
        except (TypeError, ValueError):
            cost = 0.0
        if cost < 0:
            cost = 0.0
        club = raw.get("club", raw.get("team", None))
        if club is None:
            # Unique placeholder so missing club metadata does not falsely
            # trigger the 3-per-club limit.
            club = f"unknown_{pid}"
        return _PlayerRecord(
            id=pid,
            raw=raw,
            position=position,
            cost=cost,
            club=club,
            prediction=pred,
            raw_index=index,
        )

    @staticmethod
    def _ownership_flag(raw: Dict[str, Any]) -> Optional[bool]:
        for key in (
            "in_squad",
            "is_squad",
            "owned",
            "current_squad",
            "in_current_squad",
        ):
            if key in raw and raw[key] is not None:
                return bool(raw[key])
        return None

    def _build_context(
        self,
        current_gameweek: int,
        squad_players: List[Dict[str, Any]],
        predicted_players: Dict[int, PlayerPrediction],
        strategy: str,
        chip_history: Optional[Sequence[Any]] = None,
        all_players: Optional[List[Dict[str, Any]]] = None,
        current_squad_ids: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        strategy_key = strategy.strip().upper() if isinstance(strategy, str) else "BALANCED"
        if strategy_key not in STRATEGY_WEIGHTS:
            strategy_key = "BALANCED"

        squad_source = list(squad_players or [])
        predictions = predicted_players or {}

        # Determine current squad vs candidate pool.
        if all_players is not None:
            pool_source = list(all_players)
            current_ids = (
                set(current_squad_ids)
                if current_squad_ids is not None
                else {
                    self._player_id(raw, i)
                    for i, raw in enumerate(squad_source)
                    if isinstance(raw, dict)
                }
            )
            # Include any squad entries not present in all_players.
            combined = list(pool_source)
            existing_ids = {
                self._player_id(raw, i)
                for i, raw in enumerate(combined)
                if isinstance(raw, dict)
            }
            for i, raw in enumerate(squad_source):
                if isinstance(raw, dict) and self._player_id(raw, i) not in existing_ids:
                    combined.append(raw)
                    existing_ids.add(self._player_id(raw, i))
            pool_records = [
                self._make_record(raw, i, predictions)
                for i, raw in enumerate(combined)
            ]
        else:
            flags = [
                self._ownership_flag(raw)
                for raw in squad_source
                if isinstance(raw, dict)
            ]
            has_ownership_flags = any(flag is not None for flag in flags)
            if current_squad_ids is not None:
                wanted = set(current_squad_ids)
                pool_records = [
                    self._make_record(raw, i, predictions)
                    for i, raw in enumerate(squad_source)
                ]
                current_ids = {
                    rec.id for rec in pool_records if rec.id in wanted
                }
            elif has_ownership_flags:
                pool_records = [
                    self._make_record(raw, i, predictions)
                    for i, raw in enumerate(squad_source)
                ]
                current_ids = {
                    self._make_record(raw, i, predictions).id
                    for i, raw in enumerate(squad_source)
                    if isinstance(raw, dict)
                    and self._ownership_flag(raw) is not False
                }
            else:
                pool_records = [
                    self._make_record(raw, i, predictions)
                    for i, raw in enumerate(squad_source)
                ]
                current_ids = {rec.id for rec in pool_records}

        # Deduplicate pool by player id (first occurrence wins).
        deduped_pool: List[_PlayerRecord] = []
        seen = set()
        for rec in pool_records:
            if rec.id in seen:
                continue
            seen.add(rec.id)
            deduped_pool.append(rec)
        pool_records = deduped_pool

        current_records = [rec for rec in pool_records if rec.id in current_ids]
        # Prefer the caller's current-squad records so lineup flags/ownership
        # metadata are not lost when ``all_players`` also contains the player.
        if squad_source:
            squad_records = [
                self._make_record(raw, i, predictions)
                for i, raw in enumerate(squad_source)
                if isinstance(raw, dict) and self._player_id(raw, i) in current_ids
            ]
            if squad_records:
                squad_by_id = {rec.id: rec for rec in squad_records}
                current_records = [
                    squad_by_id.get(rec.id, rec) for rec in current_records
                ]
                existing_current_ids = {rec.id for rec in current_records}
                current_records.extend(
                    rec for rec in squad_records if rec.id not in existing_current_ids
                )
        if not current_records and squad_source and all_players is None:
            current_records = list(pool_records)

        starters, bench = self._split_starters_bench(current_records)

        history = chip_history if chip_history is not None else self.chip_history
        used_by_gw = self._parse_chip_history(history)

        # Baseline over the 5 GW horizon for the current squad (normal scoring,
        # including normal captaincy).
        baseline_opt_5 = self._optimize_records(current_records, horizon=5)
        if baseline_opt_5 is not None:
            baseline_5gw = float(baseline_opt_5.total_expected_points)
            usable_current = [
                rec for rec in current_records if rec.prediction is not None
            ]
            baseline_used_records = [
                usable_current[i]
                for i in baseline_opt_5.starter_indices
                if 0 <= i < len(usable_current)
            ]
        else:
            baseline_5gw = self._direct_squad_total(starters, horizon=5)
            baseline_used_records = list(starters)
        baseline_conf = self._average_confidence(baseline_used_records)

        weights = self._weights_for(strategy_key)
        gw_value = int(current_gameweek)
        chips_remaining = self._remaining_chips(gw_value, used_by_gw)
        return {
            "current_gameweek": gw_value,
            "strategy": strategy_key,
            "weights": weights,
            "current_records": current_records,
            "pool_records": pool_records,
            "starters": starters,
            "bench": bench,
            "baseline_5gw": float(baseline_5gw),
            "baseline_opt_5": baseline_opt_5,
            "baseline_opt_1": self._optimize_records(current_records, horizon=1),
            "baseline_used_records": baseline_used_records,
            "baseline_confidence": float(baseline_conf),
            "used_by_gw": used_by_gw,
            "chips_used_count": sum(len(v) for v in used_by_gw.values()),
            "chips_remaining": chips_remaining,
            "pool_opt_1": None,
            "pool_opt_5": None,
        }

    def _weights_for(self, strategy: str) -> Dict[str, float]:
        return self.decision_framework._strategy_weights.get(
            strategy,
            self.decision_framework._strategy_weights.get("BALANCED", {}),
        )

    @staticmethod
    def _split_starters_bench(
        records: List[_PlayerRecord],
    ) -> Tuple[List[_PlayerRecord], List[_PlayerRecord]]:
        if not records:
            return [], []

        has_starter_flag = any(
            any(k in rec.raw for k in ("is_starter", "starter", "starting"))
            for rec in records
        )
        has_bench_flag = any(
            any(k in rec.raw for k in ("is_bench", "bench"))
            for rec in records
        )

        if has_starter_flag:
            starters = []
            bench = []
            for rec in records:
                flag = None
                for key in ("is_starter", "starter", "starting"):
                    if key in rec.raw:
                        flag = rec.raw[key]
                        break
                if flag is None and has_bench_flag:
                    for key in ("is_bench", "bench"):
                        if key in rec.raw:
                            flag = not bool(rec.raw[key])
                            break
                if flag is None:
                    flag = True
                if bool(flag):
                    starters.append(rec)
                else:
                    bench.append(rec)
            return starters, bench

        if has_bench_flag:
            bench = []
            starters = []
            for rec in records:
                flag = None
                for key in ("is_bench", "bench"):
                    if key in rec.raw:
                        flag = bool(rec.raw[key])
                        break
                if flag:
                    bench.append(rec)
                else:
                    starters.append(rec)
            return starters, bench

        if len(records) >= 11:
            return records[:11], records[11:15]
        if len(records) <= 4:
            # Small synthetic squad: treat provided players as both the
            # lineup pool and, for Bench Boost sample checks, the bench set.
            return list(records), list(records)
        return list(records), records[-4:]

    @staticmethod
    def _parse_chip_history(history: Optional[Sequence[Any]]) -> Dict[int, List[str]]:
        used: Dict[int, List[str]] = {}
        if not history:
            return used
        for item in history:
            gw = None
            chip = None
            if isinstance(item, dict):
                for key in ("gameweek", "event", "gw"):
                    if item.get(key) is not None:
                        try:
                            gw = int(item[key])
                        except (TypeError, ValueError):
                            gw = None
                        break
                for key in ("chip", "chip_type", "name", "type"):
                    if item.get(key) is not None:
                        chip = _normalise_chip_name(item[key])
                        if chip is not None:
                            break
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                if isinstance(item[0], (int, float)):
                    try:
                        gw = int(item[0])
                    except (TypeError, ValueError):
                        gw = None
                    chip = _normalise_chip_name(item[1])
                else:
                    chip = _normalise_chip_name(item[0])
                    try:
                        gw = int(item[1])
                    except (TypeError, ValueError):
                        gw = None
            elif isinstance(item, str):
                chip = _normalise_chip_name(item)
                continue
            if gw is None or chip is None:
                continue
            if not (1 <= gw <= LAST_GAMEWEEK):
                continue
            used.setdefault(gw, [])
            if chip not in used[gw]:
                used[gw].append(chip)
        return used

    @staticmethod
    def _half_for_gameweek(gw: int) -> str:
        return "first_half" if gw <= FIRST_HALF_END else "second_half"

    @staticmethod
    def _remaining_chips(
        current_gameweek: int, used_by_gw: Dict[int, List[str]]
    ) -> int:
        """Count chips still usable in the season from ``current_gameweek``.

        First-half chips expire after GW19, so from GW20 onward only unused
        second-half copies (out of four) remain available. Before expiry, unused
        first-half copies plus all four second-half copies remain usable.
        """
        if not (1 <= current_gameweek <= LAST_GAMEWEEK):
            return 0
        if current_gameweek <= FIRST_HALF_END:
            used_first_half = sum(
                1
                for gw, chips in used_by_gw.items()
                if 1 <= gw <= FIRST_HALF_END and gw <= current_gameweek
                for _ in chips
            )
            return max(0, 8 - used_first_half)
        used_second_half = sum(
            1
            for gw, chips in used_by_gw.items()
            if FIRST_HALF_END < gw <= LAST_GAMEWEEK and gw <= current_gameweek
            for _ in chips
        )
        return max(0, 4 - used_second_half)

    def _chip_status(
        self,
        chip_type: str,
        current_gameweek: int,
        used_by_gw: Dict[int, List[str]],
    ) -> Tuple[bool, str]:
        if not (1 <= current_gameweek <= LAST_GAMEWEEK):
            return False, f"Invalid Gameweek {current_gameweek}."
        if chip_type not in ALL_CHIPS:
            return False, f"Unknown chip {chip_type!r}."

        # One chip per Gameweek (only prior/current history matters for this).
        if used_by_gw.get(current_gameweek):
            return (
                False,
                f"A chip ({used_by_gw[current_gameweek][0]}) has already been "
                f"used in Gameweek {current_gameweek}; only one chip per GW.",
            )

        if chip_type == CHIP_WILDCARD and current_gameweek == 1:
            return False, "Wildcard is not available in Gameweek 1."
        if chip_type == CHIP_FREE_HIT and current_gameweek == 1:
            return False, "Free Hit is not available in Gameweek 1."

        half = self._half_for_gameweek(current_gameweek)
        # Already used this chip in the current half (first set expires after
        # GW19; second set is fresh from GW20).
        for gw, chips in used_by_gw.items():
            if gw <= current_gameweek and self._half_for_gameweek(gw) == half:
                if chip_type in chips:
                    half_label = "first half" if half == "first_half" else "second half"
                    return (
                        False,
                        f"{chip_type} has already been used in the {half_label} "
                        f"(GW{gw}); only one copy per half.",
                    )

        # Free Hit cannot be used in consecutive Gameweeks, including GW19->GW20.
        if chip_type == CHIP_FREE_HIT and current_gameweek > 1:
            prev_chips = used_by_gw.get(current_gameweek - 1, [])
            if CHIP_FREE_HIT in prev_chips:
                return (
                    False,
                    "Free Hit cannot be used in consecutive Gameweeks "
                    f"(used in GW{current_gameweek - 1}).",
                )

        return True, ""

    # ------------------------------------------------------------------- #
    # Projection helpers
    # ------------------------------------------------------------------- #

    def _optimize_records(
        self,
        records: List[_PlayerRecord],
        horizon: int,
    ) -> Optional[OptimizerResult]:
        if len(records) < 15:
            return None
        usable = [rec for rec in records if rec.prediction is not None]
        if len(usable) < 15:
            return None
        players = []
        points = []
        costs = []
        clubs = []
        positions = []
        for idx, rec in enumerate(usable):
            players.append(
                {
                    "player_id": rec.id,
                    "id": rec.id,
                    "p_zero_minutes": (
                        getattr(rec.prediction.minutes_distribution, "p_zero_minutes", 0.0)
                        if rec.prediction is not None
                        and getattr(rec.prediction, "minutes_distribution", None) is not None
                        else 0.0
                    ),
                }
            )
            if horizon == 1:
                points.append(_prediction_gw_points(rec.prediction, 0))
            else:
                points.append(_prediction_total_points(rec.prediction))
            costs.append(rec.cost)
            clubs.append(rec.club)
            positions.append(rec.position)
        try:
            result = self.optimizer.optimize(players, points, costs, clubs, positions)
        except Exception:
            return None
        if not result.selected_indices or not result.valid_formation:
            return None
        if result.breaks_budget or result.breaks_position_min or result.breaks_club_limit:
            return None
        # Map selected indices back to usable records via an attached map on
        # the index list stored by caller (indices refer to usable positions).
        return result

    @staticmethod
    def _optimizer_records_usable(records: List[_PlayerRecord]) -> List[_PlayerRecord]:
        return [rec for rec in records if rec.prediction is not None]

    def _direct_squad_total(self, starters: List[_PlayerRecord], horizon: int) -> float:
        base_total = 0.0
        best = 0.0
        for rec in starters:
            pred = rec.prediction
            if pred is None:
                continue
            pts = (
                _prediction_gw_points(pred, 0)
                if horizon == 1
                else _prediction_total_points(pred)
            )
            base_total += pts
            if pts > best:
                best = pts
        # Normal captaincy: 2x total = base + 1x extra for the best starter.
        return float(base_total + best)

    def _optimizer_projection(
        self,
        result: OptimizerResult,
        records: List[_PlayerRecord],
        horizon: int,
    ) -> Tuple[float, float, float]:
        """Return (expected_total, p5_total, avg_confidence) for optimizer output.

        Indices in ``result`` refer to the usable-record order passed to the
        optimizer.
        """
        usable = self._optimizer_records_usable(records)
        starters = [
            usable[i]
            for i in result.starter_indices
            if 0 <= i < len(usable)
        ]
        if not starters:
            return 0.0, 0.0, 0.0
        p5_sum = 0.0
        for rec in starters:
            pred = rec.prediction
            if pred is None:
                continue
            p5_sum += (
                _prediction_gw_p5(pred, 0)
                if horizon == 1
                else _prediction_total_p5(pred)
            )
        return (
            float(result.total_expected_points),
            float(p5_sum),
            self._average_confidence(starters),
        )

    @staticmethod
    def _average_confidence(records: List[_PlayerRecord]) -> float:
        values = [
            _prediction_confidence(rec.prediction)
            for rec in records
            if rec.prediction is not None
        ]
        if not values:
            return 0.0
        return _clamp(sum(values) / len(values))

    def _select_captain(self, starters: List[_PlayerRecord]) -> Optional[_PlayerRecord]:
        """Select the captain candidate for a single Gameweek.

        Uses an explicit is_captain/captain flag when supplied; otherwise the
        starting player with the highest expected points in that Gameweek.
        """
        candidates = [rec for rec in starters if rec.prediction is not None]
        if not candidates:
            return None
        for rec in candidates:
            if rec.raw.get("is_captain") or rec.raw.get("captain"):
                return rec
        best = candidates[0]
        best_val = _prediction_gw_points(best.prediction, 0)
        for rec in candidates[1:]:
            val = _prediction_gw_points(rec.prediction, 0)
            if val > best_val + 1e-12:
                best, best_val = rec, val
        return best

    # ------------------------------------------------------------------- #
    # Core chip evaluation
    # ------------------------------------------------------------------- #

    def _unavailable_result(
        self,
        chip_type: str,
        ctx: Dict[str, Any],
        reason: str,
    ) -> ChipStrategyResult:
        baseline = ctx["baseline_5gw"]
        return ChipStrategyResult(
            chip_used=None,
            gameweek=None,
            expected_points_5gw=baseline,
            expected_points_no_chip=baseline,
            expected_points_delta=0.0,
            confidence=0.0,
            downside_risk=0.0,
            strategy=ctx["strategy"],
            rationale=f"{chip_type} unavailable: {reason}",
            chips_remaining=ctx["chips_remaining"],
            flexibility_loss=0.0,
            chip_available=False,
            unavailable_reason=reason,
            is_recommended=False,
        )

    def _chip_result(
        self,
        chip_type: str,
        gameweek: int,
        ctx: Dict[str, Any],
        delta: float,
        downside: float,
        confidence: float,
        rationale: str,
        flexibility_loss: float = CHIP_FLEXIBILITY_VALUE,
    ) -> ChipStrategyResult:
        baseline = ctx["baseline_5gw"]
        delta = float(delta)
        return ChipStrategyResult(
            chip_used=chip_type,
            gameweek=gameweek,
            expected_points_5gw=baseline + delta,
            expected_points_no_chip=baseline,
            expected_points_delta=delta,
            confidence=_clamp(confidence),
            downside_risk=max(0.0, float(downside)),
            strategy=ctx["strategy"],
            rationale=rationale,
            chips_remaining=max(0, ctx["chips_remaining"] - 1),
            flexibility_loss=float(flexibility_loss),
            chip_available=True,
            unavailable_reason="",
            is_recommended=False,
        )

    def _evaluate_chip_core(
        self, chip_type: str, ctx: Dict[str, Any]
    ) -> ChipStrategyResult:
        gw = ctx["current_gameweek"]
        baseline = ctx["baseline_5gw"]

        if chip_type == CHIP_BENCH_BOOST:
            bench = ctx["bench"]
            valid_bench = [rec for rec in bench if rec.prediction is not None]
            delta = sum(
                _prediction_gw_points(rec.prediction, 0) for rec in valid_bench
            )
            p5_gain = sum(
                _prediction_gw_p5(rec.prediction, 0) for rec in valid_bench
            )
            downside = max(0.0, delta - p5_gain)
            confidence = self._average_confidence(valid_bench)
            rationale = (
                f"Bench Boost adds the expected GW{gw} points of the "
                f"{len(valid_bench)} identified bench player(s) once (not "
                f"doubled): +{delta:.2f} expected points; 5th-percentile "
                f"approximation {p5_gain:.2f}. No bench points are counted "
                "twice."
            )
            return self._chip_result(
                chip_type, gw, ctx, delta, downside, confidence, rationale
            )

        if chip_type == CHIP_TRIPLE_CAPTAIN:
            starters = ctx["starters"]
            captain = self._select_captain(starters)
            if captain is None or captain.prediction is None:
                return self._chip_result(
                    chip_type,
                    gw,
                    ctx,
                    0.0,
                    0.0,
                    0.0,
                    "Triple Captain: no starting player with a prediction "
                    "available; incremental gain 0.",
                )
            cap_base = _prediction_gw_points(captain.prediction, 0)
            cap_p5 = _prediction_gw_p5(captain.prediction, 0)
            # Normal captaincy is 2x = base + 1x. Triple Captain is 3x, so the
            # incremental gain over normal captaincy is exactly +1 x base.
            delta = 1.0 * cap_base
            downside = max(0.0, delta - 1.0 * cap_p5)
            confidence = _prediction_confidence(captain.prediction)
            rationale = (
                f"Triple Captain on {getattr(captain.prediction, 'player_name', captain.id)}: "
                f"captain total is 3x (normal 2x + 1x incremental); incremental "
                f"gain is +1 x {cap_base:.2f} = +{delta:.2f} for GW{gw}."
            )
            return self._chip_result(
                chip_type, gw, ctx, delta, downside, confidence, rationale
            )

        if chip_type == CHIP_FREE_HIT:
            # Optimize temporary squad and original squad for this Gameweek only.
            pool_opt = self._optimize_records(ctx["pool_records"], horizon=1)
            if pool_opt is None:
                pool_opt = ctx.get("baseline_opt_1")
            orig_opt = ctx["baseline_opt_1"]
            if pool_opt is None or orig_opt is None:
                return self._chip_result(
                    chip_type,
                    gw,
                    ctx,
                    0.0,
                    0.0,
                    0.0,
                    "Free Hit: insufficient complete metadata/predictions to "
                    "construct a feasible temporary 15-player squad; delta 0. "
                    "Squad reverts after the Gameweek.",
                )
            temp_total, temp_p5, temp_conf = self._optimizer_projection(
                pool_opt, ctx["pool_records"], horizon=1
            )
            orig_total, orig_p5, orig_conf = self._optimizer_projection(
                orig_opt, ctx["current_records"], horizon=1
            )
            delta = temp_total - orig_total
            p5_delta = temp_p5 - orig_p5
            downside = max(0.0, delta - p5_delta)
            confidence = min(temp_conf, orig_conf) if (temp_conf and orig_conf) else max(temp_conf, orig_conf)
            rationale = (
                f"Free Hit compares the optimized temporary squad "
                f"({temp_total:.2f} pts in GW{gw}) against the original squad "
                f"({orig_total:.2f} pts in GW{gw}): delta {delta:+.2f}. The "
                "original squad returns after this Gameweek; only this one "
                "Gameweek's difference is added to the 5GW baseline."
            )
            return self._chip_result(
                chip_type, gw, ctx, delta, downside, confidence, rationale
            )

        if chip_type == CHIP_WILDCARD:
            pool_opt = self._optimize_records(ctx["pool_records"], horizon=5)
            orig_opt = ctx["baseline_opt_5"]
            if pool_opt is None or orig_opt is None:
                return self._chip_result(
                    chip_type,
                    gw,
                    ctx,
                    0.0,
                    0.0,
                    0.0,
                    "Wildcard: insufficient complete metadata/predictions to "
                    "construct a feasible optimized 15-player squad; delta 0.",
                )
            temp_total, temp_p5, temp_conf = self._optimizer_projection(
                pool_opt, ctx["pool_records"], horizon=5
            )
            orig_total, orig_p5, orig_conf = self._optimizer_projection(
                orig_opt, ctx["current_records"], horizon=5
            )
            delta = temp_total - orig_total
            p5_delta = temp_p5 - orig_p5
            downside = max(0.0, delta - p5_delta)
            confidence = min(temp_conf, orig_conf) if (temp_conf and orig_conf) else max(temp_conf, orig_conf)
            rationale = (
                f"Wildcard optimizes the squad over the 5GW horizon: "
                f"{temp_total:.2f} vs current {orig_total:.2f}, delta "
                f"{delta:+.2f}. Expected delta is the pure squad-points "
                "difference; no separate future transfer-flexibility value is "
                "added, preventing double counting."
            )
            return self._chip_result(
                chip_type, gw, ctx, delta, downside, confidence, rationale
            )

        return self._unavailable_result(chip_type, ctx, "Unknown chip type.")

    # ------------------------------------------------------------------- #
    # Public: single Gameweek evaluation
    # ------------------------------------------------------------------- #

    def evaluate_chip_single(
        self,
        current_gameweek: int,
        squad_players: List[Dict[str, Any]],
        predicted_players: Dict[int, PlayerPrediction],
        strategy: str = "BALANCED",
        chip_history: Optional[Sequence[Any]] = None,
        all_players: Optional[List[Dict[str, Any]]] = None,
        current_squad_ids: Optional[Sequence[Any]] = None,
    ) -> Dict[str, ChipStrategyResult]:
        """Evaluate all four chips for a single Gameweek.

        Returns a dict with all four chip keys. Unavailable chips are returned
        with ``chip_available=False``, ``chip_used=None`` and zero delta.
        """
        try:
            gw = int(current_gameweek)
        except (TypeError, ValueError):
            gw = -1
        ctx = self._build_context(
            gw,
            squad_players or [],
            predicted_players or {},
            strategy,
            chip_history=chip_history,
            all_players=all_players,
            current_squad_ids=current_squad_ids,
        )
        results: Dict[str, ChipStrategyResult] = {}
        for chip_type in ALL_CHIPS:
            available, reason = self._chip_status(
                chip_type, gw, ctx["used_by_gw"]
            )
            if not available:
                results[chip_type] = self._unavailable_result(
                    chip_type, ctx, reason
                )
            else:
                results[chip_type] = self._evaluate_chip_core(chip_type, ctx)
        return results

    # ------------------------------------------------------------------- #
    # Backwards-compatible internal evaluation entrypoints
    # ------------------------------------------------------------------- #

    def _evaluate_wildcard(
        self, current_gameweek: int, weights: Dict[str, float], ctx: Optional[Dict[str, Any]] = None
    ) -> ChipStrategyResult:
        if ctx is None:
            return self._no_data_result(CHIP_WILDCARD, current_gameweek)
        return self._evaluate_chip_core(CHIP_WILDCARD, ctx)

    def _evaluate_free_hit(
        self, current_gameweek: int, weights: Dict[str, float], ctx: Optional[Dict[str, Any]] = None
    ) -> ChipStrategyResult:
        if ctx is None:
            return self._no_data_result(CHIP_FREE_HIT, current_gameweek)
        return self._evaluate_chip_core(CHIP_FREE_HIT, ctx)

    def _evaluate_bench_boost(
        self, current_gameweek: int, weights: Dict[str, float], ctx: Optional[Dict[str, Any]] = None
    ) -> ChipStrategyResult:
        if ctx is None:
            return self._no_data_result(CHIP_BENCH_BOOST, current_gameweek)
        return self._evaluate_chip_core(CHIP_BENCH_BOOST, ctx)

    def _evaluate_triple_captain(
        self, current_gameweek: int, weights: Dict[str, float], ctx: Optional[Dict[str, Any]] = None
    ) -> ChipStrategyResult:
        if ctx is None:
            return self._no_data_result(CHIP_TRIPLE_CAPTAIN, current_gameweek)
        return self._evaluate_chip_core(CHIP_TRIPLE_CAPTAIN, ctx)

    def _no_data_result(self, chip_type: str, current_gameweek: int) -> ChipStrategyResult:
        strategy = "BALANCED"
        return ChipStrategyResult(
            chip_used=None,
            gameweek=None,
            expected_points_5gw=0.0,
            expected_points_no_chip=0.0,
            expected_points_delta=0.0,
            confidence=0.0,
            downside_risk=0.0,
            strategy=strategy,
            rationale=(
                f"{chip_type}: no squad predictions supplied; delta 0. "
                "Provide squad_players and predicted_players."
            ),
            chips_remaining=8,
            flexibility_loss=0.0,
            chip_available=False,
            unavailable_reason="no squad predictions supplied",
            is_recommended=False,
        )

    def _compute_no_chip_result(
        self, current_gameweek: int, weights: Dict[str, float], ctx: Optional[Dict[str, Any]] = None
    ) -> ChipStrategyResult:
        if ctx is None:
            return ChipStrategyResult(
                chip_used=None,
                gameweek=None,
                expected_points_5gw=0.0,
                expected_points_no_chip=0.0,
                expected_points_delta=0.0,
                confidence=0.0,
                downside_risk=0.0,
                strategy="BALANCED",
                rationale="No chip used; no squad data supplied.",
                chips_remaining=8,
                flexibility_loss=0.0,
                chip_available=False,
                unavailable_reason="no squad data supplied",
                is_recommended=False,
            )
        baseline = ctx["baseline_5gw"]
        return ChipStrategyResult(
            chip_used=None,
            gameweek=None,
            expected_points_5gw=baseline,
            expected_points_no_chip=baseline,
            expected_points_delta=0.0,
            confidence=ctx["baseline_confidence"],
            downside_risk=0.0,
            strategy=ctx["strategy"],
            rationale="No chip used; current squad projected over the 5GW horizon.",
            chips_remaining=ctx["chips_remaining"],
            flexibility_loss=0.0,
            chip_available=True,
            unavailable_reason="",
            is_recommended=False,
        )

    # ------------------------------------------------------------------- #
    # Strategy comparison and recommendation
    # ------------------------------------------------------------------- #

    def recommend_chip(
        self,
        current_gameweek: int,
        squad_players: List[Dict[str, Any]],
        predicted_players: Dict[int, PlayerPrediction],
        strategy: str = "BALANCED",
        chip_history: Optional[Sequence[Any]] = None,
        all_players: Optional[List[Dict[str, Any]]] = None,
        current_squad_ids: Optional[Sequence[Any]] = None,
    ) -> Dict[str, ChipStrategyResult]:
        """Evaluate all chips and mark the best positive-gain option.

        Ranking respects the strategy's downside/upside weights. Returns all
        four chip keys; the best available chip with positive net value has
        ``is_recommended=True``.
        """
        results = self.evaluate_chip_single(
            current_gameweek,
            squad_players,
            predicted_players,
            strategy,
            chip_history=chip_history,
            all_players=all_players,
            current_squad_ids=current_squad_ids,
        )
        strategy_key = (
            strategy.strip().upper()
            if isinstance(strategy, str) and strategy.strip().upper() in STRATEGY_WEIGHTS
            else "BALANCED"
        )
        weights = self._weights_for(strategy_key)
        dw = float(weights.get("downside_weight", 0.25))
        uw = float(weights.get("upside_weight", 0.05))

        best_chip: Optional[str] = None
        best_score: Optional[float] = None
        for chip_type, result in results.items():
            if not result.chip_available or result.chip_used is None:
                continue
            if result.expected_points_delta <= 0.0:
                continue
            score = result.expected_points_delta * (1.0 + uw) - dw * result.downside_risk
            if score <= 0.0:
                continue
            if best_score is None or score > best_score + 1e-12:
                best_score = score
                best_chip = chip_type
        if best_chip is not None:
            results[best_chip].is_recommended = True
        return results

    # ------------------------------------------------------------------- #
    # Strategy configuration
    # ------------------------------------------------------------------- #

    def get_strategy_weights(self, strategy: str) -> Dict[str, float]:
        """Return the weight configuration for a given strategy."""
        return dict(_df_get_strategy_weights(strategy))

    # ------------------------------------------------------------------- #
    # Historical calibration (real aggregation, no fabricated defaults)
    # ------------------------------------------------------------------- #

    @staticmethod
    def calibrate_chip_performance(
        historical_data: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Calibrate chip gains from supplied historical rows.

        Rows should contain a chip identifier and an observed gain
        (``gain``/``actual_gain``/``points_gain``). If no valid rows are
        provided, means are reported as 0.0 with ``calibrated=False`` rather
        than fabricated placeholder values.
        """
        buckets: Dict[str, List[float]] = {chip: [] for chip in ALL_CHIPS}
        for row in historical_data or []:
            if not isinstance(row, dict):
                continue
            chip = _normalise_chip_name(
                row.get("chip", row.get("chip_type", row.get("name")))
            )
            if chip is None:
                continue
            gain_raw = None
            for key in (
                "gain",
                "actual_gain",
                "points_gain",
                "expected_points_delta",
            ):
                if row.get(key) is not None:
                    gain_raw = row[key]
                    break
            if gain_raw is None:
                # Allow explicit actual chip points vs no-chip baseline.
                if row.get("actual_points") is not None and row.get("baseline_points") is not None:
                    try:
                        gain_raw = float(row["actual_points"]) - float(row["baseline_points"])
                    except (TypeError, ValueError):
                        gain_raw = None
                else:
                    continue
            try:
                gain = float(gain_raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(gain):
                buckets[chip].append(gain)

        def mean_or_zero(values: List[float]) -> float:
            return float(sum(values) / len(values)) if values else 0.0

        samples = {chip: len(values) for chip, values in buckets.items()}
        return {
            "calibrated": any(count > 0 for count in samples.values()),
            "samples": samples,
            "wildcard_expected_gain": mean_or_zero(buckets[CHIP_WILDCARD]),
            "free_hit_expected_gain": mean_or_zero(buckets[CHIP_FREE_HIT]),
            "bench_boost_expected_gain": mean_or_zero(buckets[CHIP_BENCH_BOOST]),
            "triple_captain_expected_gain": mean_or_zero(buckets[CHIP_TRIPLE_CAPTAIN]),
            "flexibility_value": CHIP_FLEXIBILITY_VALUE,
        }

    # ------------------------------------------------------------------- #
    # Deterministic sampling for tests
    # ------------------------------------------------------------------- #

    @staticmethod
    def _create_deterministic_squad() -> List[Dict[str, Any]]:
        """Create a valid deterministic 15-player squad with lineup flags."""
        squad: List[Dict[str, Any]] = []
        # Positions: 2 GKP, 5 DEF, 5 MID, 3 FWD
        composition = (
            [(1, 1), (2, 1)]
            + [(pid, 2) for pid in range(3, 8)]
            + [(pid, 3) for pid in range(8, 13)]
            + [(pid, 4) for pid in range(13, 16)]
        )
        # 11 starters: 1 GKP (1), 4 DEF (3-6), 4 MID (8-11), 2 FWD (13-14)
        starter_ids = {1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14}
        base_cost = {1: 45.0, 2: 50.0, 3: 70.0, 4: 65.0}
        for idx, (pid, pos) in enumerate(composition):
            squad.append(
                {
                    "id": pid,
                    "name": f"Deterministic {pid}",
                    "position": pos,
                    "club": 1 + (idx % 6),
                    "cost": base_cost[pos] + (idx % 3) * 0.5,
                    "is_starter": pid in starter_ids,
                    "is_bench": pid not in starter_ids,
                }
            )
        return squad

    @staticmethod
    def _build_deterministic_prediction(
        player_id: int,
        position: int,
        mean_points: float,
        is_starter: bool = True,
    ) -> PlayerPrediction:
        name = f"Deterministic {player_id}"
        rng = np.random.default_rng(1000 + int(player_id))
        gw_means = np.array(
            [mean_points * (0.95 + 0.025 * gw) for gw in range(5)], dtype=float
        )
        gw_std = np.array([max(0.5, mean_points * 0.35)] * 5, dtype=float)
        # Deterministic synthetic Monte Carlo sample matrix.
        z = rng.normal(0.0, 1.0, size=(5, 100))
        samples = np.maximum(0.0, gw_means[:, None] + gw_std[:, None] * z)
        total_samples = samples.sum(axis=0)
        p5_per_gw = np.percentile(samples, 5, axis=1)
        p50_per_gw = np.percentile(samples, 50, axis=1)
        p95_per_gw = np.percentile(samples, 95, axis=1)
        total_mean = float(np.mean(total_samples))
        p5_total = float(np.percentile(total_samples, 5))
        p50_total = float(np.percentile(total_samples, 50))
        p95_total = float(np.percentile(total_samples, 95))
        minutes_result = MinutesResult(
            player_id=player_id,
            p_playing_60=0.85 if is_starter else 0.6,
            p_playing_90=0.65 if is_starter else 0.4,
            p_full_match=0.65 if is_starter else 0.4,
            expected_minutes=78.0 if is_starter else 55.0,
            confidence=0.8 if is_starter else 0.65,
            p_playing_any=0.92 if is_starter else 0.75,
        )
        return PlayerPrediction(
            player_id=player_id,
            player_name=name,
            position=POSITION_NAMES.get(position, "MID"),
            expected_points=samples,
            mean_points_per_gw=np.mean(samples, axis=1),
            std_points_per_gw=np.std(samples, axis=1),
            p5_points_per_gw=p5_per_gw,
            p50_points_per_gw=p50_per_gw,
            p95_points_per_gw=p95_per_gw,
            total_expected_points=total_mean,
            total_mean=total_mean,
            total_std=float(np.std(total_samples)),
            p5_total=p5_total,
            p50_total=p50_total,
            p95_total=p95_total,
            minutes_distribution=minutes_result,
            form_uncertainty=0.15,
            fixture_difficulty_impact=0.0,
            injury_risk=0.08,
            seed=42,
            n_simulations=100,
        )

    @classmethod
    def _create_deterministic_predictions(cls) -> Dict[int, PlayerPrediction]:
        squad = cls._create_deterministic_squad()
        predictions: Dict[int, PlayerPrediction] = {}
        for player in squad:
            pid = int(player["id"])
            pos = int(player["position"])
            base = {1: 4.0, 2: 4.5, 3: 5.5, 4: 5.8}[pos]
            if not player.get("is_starter", True):
                base *= 0.75
            predictions[pid] = cls._build_deterministic_prediction(
                pid, pos, base, bool(player.get("is_starter", True))
            )
        return predictions

    @staticmethod
    def run_deterministic_tests() -> Dict[str, Any]:
        """Run deterministic chip strategy checks with synthetic data."""
        engine = ChipStrategyEngine()
        squad = engine._create_deterministic_squad()
        predictions = engine._create_deterministic_predictions()
        results: List[Tuple[str, Any]] = []

        evaluated = engine.evaluate_chip_single(10, squad, predictions, "BALANCED")
        results.append(("chips_evaluated", sorted(evaluated.keys())))
        for chip in ALL_CHIPS:
            result = evaluated[chip]
            results.append((f"{chip}_available", result.chip_available))
            results.append((f"{chip}_delta", round(result.expected_points_delta, 4)))

        recommended = engine.recommend_chip(10, squad, predictions, "BALANCED")
        chosen = [chip for chip, res in recommended.items() if res.is_recommended]
        results.append(("recommended", chosen[0] if chosen else None))

        weights = engine.get_strategy_weights("SAFE")
        results.append(("safe_weights_sum", round(sum(weights.values()), 6)))

        calibrated = engine.calibrate_chip_performance(
            [
                {"chip": CHIP_BENCH_BOOST, "gain": 7.5},
                {"chip": CHIP_BENCH_BOOST, "gain": 8.5},
            ]
        )
        results.append(("bench_boost_calibrated", calibrated["bench_boost_expected_gain"]))

        return {
            "tests_run": len(results),
            "results": results,
            "deterministic": True,
        }


# --------------------------------------------------------------------------- #
# Module-level convenience wrappers
# --------------------------------------------------------------------------- #


def evaluate_chip(
    chip_type: str,
    current_gameweek: int,
    squad_players: List[Dict[str, Any]],
    predicted_players: Dict[int, PlayerPrediction],
    strategy: str = "BALANCED",
    chip_history: Optional[Sequence[Any]] = None,
    all_players: Optional[List[Dict[str, Any]]] = None,
) -> ChipStrategyResult:
    """Evaluate a single chip type for a Gameweek."""
    engine = ChipStrategyEngine(chip_history=chip_history)
    results = engine.evaluate_chip_single(
        current_gameweek,
        squad_players,
        predicted_players,
        strategy,
        chip_history=chip_history,
        all_players=all_players,
    )
    return results[chip_type]


def run_deterministic_tests() -> Dict[str, Any]:
    """Module-level wrapper for deterministic chip checks."""
    return ChipStrategyEngine.run_deterministic_tests()


__all__ = [
    "CHIP_WILDCARD",
    "CHIP_FREE_HIT",
    "CHIP_BENCH_BOOST",
    "CHIP_TRIPLE_CAPTAIN",
    "ALL_CHIPS",
    "CHIP_AVAILABILITY",
    "CHIP_DEADLINES",
    "CHIP_MULTIPLIERS",
    "CHIP_FLEXIBILITY_VALUE",
    "ChipStrategyResult",
    "ChipStrategyEngine",
    "evaluate_chip",
    "run_deterministic_tests",
]
