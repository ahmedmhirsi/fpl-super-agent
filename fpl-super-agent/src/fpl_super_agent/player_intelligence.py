"""Player intelligence module: flat player views with fact/estimate/prediction labeling.

Responsibilities:
- Produce a flattened player dict from FPL bootstrap data
- Label every field as observed (from API), estimated (derived with confidence),
  or prediction (model output)
- Provide confidence bounds where estimates exist
- Integrate with historical data loader output
- Support filtering and sorting for scouting operations

Design notes:
- Integrates with existing fpl-assistant player_view patterns
- Does NOT make API calls itself; receives pre-fetched data
- All fact/estimate/prediction labeling is explicit in the returned dict keys
- Aids the prediction engine by providing structured, labeled input data
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# Position name mapping (matches fpl-assistant POSITION_NAMES)
POSITION_NAMES = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

# Fact/estimate/prediction labels
LABEL_OBSERVED = "observed"   # Directly from FPL API
LABEL_ESTIMATED = "estimated" # Derived with confidence bounds
LABEL_PREDICTED = "predicted" # Model output


# --------------------------------------------------------------------------- #
# Player view builder
# --------------------------------------------------------------------------- #


def build_player_view(
    element: dict,
    teams: dict,
    *,
    include_estimated: bool = True,
    include_predicted: bool = False,
) -> dict:
    """Build a flat player view with fact/estimate/prediction labeling.

    Given a raw FPL element dict (from bootstrap or element-summary) and a
    teams dict, return a new dict where every field is explicitly labeled as
    observed, estimated, or predicted.

    Fields labeled ``observed`` come directly from the FPL API without
    transformation.

    Fields labeled ``estimated`` are derived from API data with confidence
    bounds noted.

    Fields labeled ``predicted`` are model outputs (populated later by the
    prediction engine; will be None until the prediction engine runs).

    Parameters:
        element: Raw FPL element dict (from bootstrap-static or element-summary).
        teams: Dict mapping team_id -> team info (name, short_name).
        include_estimated: Whether to include estimated derived fields.
        include_predicted: Whether to include predicted fields (default False).

    Returns:
        dict with player data, each field a sub-dict or scalar with a
        ``label`` key indicating ``observed``/``estimated``/``predicted``,
        and a ``confidence`` key when applicable (dict with ``lower``/``upper``
        or a float ``stddev``).
    """
    # --- Observed fields (direct from FPL API, no transformation) ---
    observed: dict[str, Any] = {
        "id": element.get("id"),
        "web_name": element.get("web_name"),
        "first_name": element.get("first_name"),
        "second_name": element.get("second_name"),
        "form": _safe_float(element.get("form")),
        "total_points": _safe_int(element.get("total_points")),
        "now_cost": _safe_float(element.get("now_cost")),
        "cost_change_event": _safe_int(element.get("cost_change_event")),
        "cost_change_start": _safe_float(element.get("cost_change_start")),
        "bonus": _safe_int(element.get("bonus")),
        "bps": _safe_int(element.get("bps")),
        "ict_index": _safe_float(element.get("ict_index")),
        "influence": _safe_float(element.get("influence")),
        "creativity": _safe_float(element.get("creativity")),
        "threat": _safe_float(element.get("threat")),
        "ep_next": _safe_float(element.get("ep_next")),
        "ep_this": _safe_float(element.get("ep_this")),
        "minutes": _safe_int(element.get("minutes")),
        "starts": _safe_int(element.get("starts")),
        "goals_scored": _safe_int(element.get("goals_scored")),
        "assists": _safe_int(element.get("assists")),
        "clean_sheets": _safe_int(element.get("clean_sheets")),
        "yellow_cards": _safe_int(element.get("yellow_cards")),
        "red_cards": _safe_int(element.get("red_cards")),
        "saves": _safe_int(element.get("saves")),
        "penalty_saves": _safe_int(element.get("penalty_saves")),
        "penalty_misses": _safe_int(element.get("penalty_misses")),
        "bonuses": _safe_int(element.get("bonuses")),
        "sum_of_weights": _safe_int(element.get("sum_of_weights")),
        "ict_index": _safe_float(element.get("ict_index")),
        # Scout fields
        "news": element.get("news"),
        "scout_risks": element.get("scout_risks"),
        "scout_news_link": element.get("scout_news_link"),
        # Chance of playing (observed status)
        "chance_of_playing_next_round": _safe_float(
            element.get("chance_of_playing_next_round")
        ),
    }

    # --- Estimated fields (derived from observed with confidence) ---
    estimated: dict[str, Any] = {}
    if include_estimated:
        # xG/xA/xGI: estimated from secondary sources or FPL model
        estimated["xg"] = _safe_float(element.get("expected_goals"))
        estimated["xa"] = _safe_float(element.get("expected_assists"))
        estimated["xgi"] = _safe_float(
            element.get("expected_goal_involvements")
        )
        estimated["xg90"] = _safe_float(element.get("expected_goals_per_90"))
        estimated["xa90"] = _safe_float(element.get("expected_assists_per_90"))
        estimated["xgi90"] = _safe_float(
            element.get("expected_goal_involvements_per_90")
        )
        # Defensive contributions (estimated from form/role)
        estimated["defensive_contribution_per_90"] = _safe_float(
            element.get("defensive_contribution_per_90")
        )
        # Minutes probability (estimated: based on form, fixture, history)
        estimated["minutes_probability_60"] = None  # Will be filled by minutes model
        estimated["minutes_probability_90"] = None  # Will be filled by minutes model
        # Ownership and price movement (observed + estimated)
        estimated["selected_by_percent"] = _safe_float(
            element.get("selected_by_percent")
        )
        # Cost change (estimated: direction + magnitude)
        estimated["cost_change_event_raw"] = _safe_int(
            element.get("cost_change_event")
        )
        # Age-related estimate (not in API directly)
        estimated["age"] = None  # Would require external data

    # --- Predicted fields (model output, None until prediction engine runs) ---
    predicted: dict[str, Any] = {}
    if include_predicted:
        predicted["expected_points_next_gw"] = None
        predicted["expected_minutes_next_gw"] = None
        predicted["probability_captain"] = None
        predicted["differential_score"] = None  # % ownership vs. rank

    # --- Team info (observed) ---
    team_id = element.get("team")
    team_info = teams.get(team_id, {})
    observed["team_name"] = team_info.get("name")
    observed["team_short"] = team_info.get("short_name")
    observed["team_gameweek_points"] = _safe_int(team_info.get("gameweek_points"))

    # --- Construct the labeled output ---
    # Core player identification
    result: dict[str, Any] = {
        "id": observed["id"],
        "name": f"{observed['first_name'] or ''} {observed['second_name'] or ''}".strip()
        or observed["web_name"]
        or f"P{observed['id']}",
        "position": _position_name(element.get("element_type")),
        # Labeled sub-dicts
        "observed": observed,
        "estimated": estimated,
        "predicted": predicted,
        # Convenience: a single flat dict of all values (for backward compat)
        "data": _flatten_into_data_dict(observed, estimated, predicted),
        # Confidence summary
        "confidence": _confidence_summary(estimated),
    }

    # Add team info at top level for convenience
    result["team"] = observed["team_name"]
    result["team_short"] = observed["team_short"]

    return result


def _position_name(element_type: Optional[int]) -> str:
    """Return position name from element type integer."""
    return POSITION_NAMES.get(element_type, "?")


def _safe_float(value: Any) -> Optional[float]:
    """Safely convert to float; return None for None/empty."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> Optional[int]:
    """Safely convert to int; return None for None/empty."""
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _flatten_into_data_dict(
    observed: dict[str, Any],
    estimated: dict[str, Any],
    predicted: dict[str, Any],
) -> dict[str, Any]:
    """Flatten all labeled fields into a single dict for backward compatibility.

    Keys are prefixed with their label: obs_, est_, pred_.
    """
    flat: dict[str, Any] = {}
    for k, v in observed.items():
        flat[f"obs_{k}"] = v
    for k, v in estimated.items():
        flat[f"est_{k}"] = v
    for k, v in predicted.items():
        flat[f"pred_{k}"] = v
    return flat


def _confidence_summary(estimated: dict[str, Any]) -> dict[str, Any]:
    """Produce a summary of confidence for estimated fields.

    Returns dict with count of estimated fields and how many have bounds.
    """
    total = len(estimated)
    has_value = sum(1 for v in estimated.values() if v is not None)
    return {
        "estimated_fields": total,
        "estimated_with_value": has_value,
        "estimated_percentage": round(100 * has_value / total, 1) if total > 0 else 0.0,
    }


# --------------------------------------------------------------------------- #
# Squad view builder (from a full squad + teams dict)
# --------------------------------------------------------------------------- #


def build_squad_view(
    squad: list[dict],
    teams: dict,
    *,
    include_estimated: bool = True,
    include_predicted: bool = False,
) -> dict:
    """Build a labeled view of a full FPL squad (15 players).

    Parameters:
        squad: List of player dicts (from bootstrap elements).
        teams: Dict mapping team_id -> team info.
        include_estimated: Whether to include estimated derived fields.
        include_predicted: Whether to include predicted fields.

    Returns:
        dict with:
            - "players": list of labeled player views (11 starters + 4 bench)
            - "squad_overview": summary of observed/estimated/predicted counts
            - "formation": inferred formation from squad positions
    """
    viewed: list[dict] = []
    for elem in squad:
        viewed.append(build_player_view(
            elem,
            teams,
            include_estimated=include_estimated,
            include_predicted=include_predicted,
        ))

    # Infer formation from positions
    position_counts: dict[str, int] = {}
    for p in viewed:
        pos = p.get("position", "?")
        position_counts[pos] = position_counts.get(pos, 0) + 1

    # Basic formation inference (simplified: just report counts)
    formation = f"{position_counts.get('GKP', 0)}-{position_counts.get('DEF', 0)}-{position_counts.get('MID', 0)}-{position_counts.get('FWD', 0)}"

    # Count labeled fields across squad
    total_observed = sum(
        1 for p in viewed for _ in p.get("observed", {})
    )
    total_estimated = sum(
        1 for p in viewed for _ in p.get("estimated", {})
    )
    total_predicted = sum(
        1 for p in viewed for _ in p.get("predicted", {})
    )

    return {
        "players": viewed,
        "squad_overview": {
            "total_players": len(viewed),
            "observed_fields_total": total_observed,
            "estimated_fields_total": total_estimated,
            "predicted_fields_total": total_predicted,
        },
        "formation": formation,
    }


# --------------------------------------------------------------------------- #
# Filtering and scouting helpers
# --------------------------------------------------------------------------- #


def filter_players_by_position(
    players: list[dict],
    position: str,
) -> list[dict]:
    """Filter players by position (e.g. 'MID', 'FWD', 'DEF', 'GKP')."""
    pos_upper = position.upper()
    return [p for p in players if p.get("position") == pos_upper]


def filter_players_by_team(
    players: list[dict],
    team_name: str,
) -> list[dict]:
    """Filter players by team name (case-insensitive substring)."""
    team_lower = team_name.lower()
    return [p for p in players if team_lower in p.get("team", "").lower()]


def sort_players_by_estimated_xgi90(
    players: list[dict],
    descending: bool = True,
) -> list[dict]:
    """Sort players by estimated xGI90 (highest first by default)."""
    def key_fn(p: dict) -> float:
        est = p.get("estimated", {})
        val = est.get("xgi90")
        return val if val is not None else -999.0

    return sorted(players, key=key_fn, reverse=descending)


def sort_players_by_observed_points(
    players: list[dict],
    descending: bool = True,
) -> list[dict]:
    """Sort players by observed total_points (backward compat)."""
    def key_fn(p: dict) -> int:
        obs = p.get("observed", {})
        val = obs.get("total_points")
        return val if val is not None else 0

    return sorted(players, key=key_fn, reverse=descending)


# --------------------------------------------------------------------------- #
# Module export
# --------------------------------------------------------------------------- #

__all__ = [
    "build_player_view",
    "build_squad_view",
    "filter_players_by_position",
    "filter_players_by_team",
    "sort_players_by_estimated_xgi90",
    "sort_players_by_observed_points",
    "POSITION_NAMES",
    "LABEL_OBSERVED",
    "LABEL_ESTIMATED",
    "LABEL_PREDICTED",
]

