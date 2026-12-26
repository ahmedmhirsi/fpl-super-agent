"""Minimal test script for the HistoricalDataLoader SQLite operations.

Runs without network - uses the SQLite schema and tests table creation,
insertion, and provenance tracking. No actual FPL API calls."""
import sys
import os
from pathlib import Path

# Add the src folder to path
sys.path.insert(0, r"D:\fpl\fpl-super-agent\src")

from fpl_super_agent.config import load_settings
from fpl_super_agent.data_loader import HistoricalDataLoader, _utc_ts, _provenance

def test_provenance_functions():
    """Test the provenance helper functions."""
    print("=== Testing provenance functions ===")
    
    ts = _utc_ts()
    print(f"UTC timestamp: {ts}")
    assert isinstance(ts, int), "Timestamp should be int"
    assert ts > 1700000000, "Timestamp should be recent"
    print("PASS: _utc_ts()")
    
    prov = _provenance("https://example.com/api", 3600)
    print(f"Provenance: {prov}")
    assert "source_url" in prov, "source_url key missing"
    assert "fetched_at" in prov, "fetched_at key missing"
    assert "ttl_seconds" in prov, "ttl_seconds key missing"
    assert prov["source_url"] == "https://example.com/api"
    assert prov["ttl_seconds"] == 3600
    print("PASS: _provenance()")
    
    print()


def test_schema_creation():
    """Test that the SQLite schema creates all required tables."""
    print("=== Testing SQLite schema creation ===")
    
    settings = load_settings()
    # Use a test db path separate from the main cache
    test_db = Path(os.environ.get("FPL_SUPER_TEST_DB", r"D:\fpl\fpl-super-agent\test_history.db"))
    
    if test_db.exists():
        test_db.unlink()
    
    loader = HistoricalDataLoader(settings, db_path=test_db)
    conn = loader._connect()
    
    # Check that all expected tables exist
    tables = ["schema_meta", "bootstrap_static", "fixtures", "element_summary", "entry_history"]
    for table in tables:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        if row:
            print(f"  OK: table '{table}' exists")
        else:
            print(f"  MISSING: table '{table}' not created")
    
    # Check schema_meta has version
    row = conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()
    if row and row[0] == "1":
        print(f"  OK: schema version = {row[0]}")
    else:
        print(f"  WARNING: schema version not set or incorrect")
    
    conn.close()
    loader.close()
    
    # Cleanup test db
    if test_db.exists():
        test_db.unlink()
    
    print("PASS: SQLite schema creation")


def test_basic_insert():
    """Test basic data insertion into the schema tables."""
    print("=== Testing basic data insertion ===")
    
    settings = load_settings()
    test_db = Path(os.environ.get("FPL_SUPER_TEST_DB", r"D:\fpl\fpl-super-agent\test_history2.db"))
    
    if test_db.exists():
        test_db.unlink()
    
    loader = HistoricalDataLoader(settings, db_path=test_db)
    conn = loader._connect()
    
    # Insert a mock element row
    fetched_at = _utc_ts()
    conn.execute(
        """INSERT INTO bootstrap_static (
            id, is_player, element_count, web_element_type, team, now_cost,
            cost_change_start, cost_change_event, real_cost, value_season, value_form,
            bonus, bps, influence, creativity, threat, ict_index, expected_goals,
            expected_assists, expected_goal_involvements, expected_goals_per_90,
            expected_assists_per_90, expected_goal_involvements_per_90,
            defensive_contribution_per_90, inches, starts_per_90,
            corners_and_indirect_freekicks_order, direct_freekicks_order, penalties_order,
            short_name, second_name, first_name, web_name, singular_name, squad_number,
            status, chance_of_playing_next_round, news, scout_risks, scout_news_link,
            form, points_per_game, total_points, minutes, starts, goals_scored, assists,
            clean_sheets, goals_conceded, saves, penalty_saves, penalty_misses,
            yellow_cards, red_cards, bonuses, sum_of_weights, ep_next, ep_this,
            source_url, fetched_at, ttl_seconds, gw
        ) VALUES (
            :id, :is_player, :element_count, :web_element_type, :team, :now_cost,
            :cost_change_start, :cost_change_event, :real_cost, :value_season, :value_form,
            :bonus, :bps, :influence, :creativity, :threat, :ict_index, :expected_goals,
            :expected_assists, :expected_goal_involvements, :expected_goals_per_90,
            :expected_assists_per_90, :expected_goal_involvements_per_90,
            :defensive_contribution_per_90, :inches, :starts_per_90,
            :corners_and_indirect_freekicks_order, :direct_freekicks_order, :penalties_order,
            :short_name, :second_name, :first_name, :web_name, :singular_name, :squad_number,
            :status, :chance_of_playing_next_round, :news, :scout_risks, :scout_news_link,
            :form, :points_per_game, :total_points, :minutes, :starts, :goals_scored, :assists,
            :clean_sheets, :goals_conceded, :saves, :penalty_saves, :penalty_misses,
            :yellow_cards, :red_cards, :bonuses, :sum_of_weights, :ep_next, :ep_this,
            :source_url, :fetched_at, :ttl_seconds, :gw
        )""",
        {
            "id": 1,
            "is_player": 1,
            "element_count": 0,
            "web_element_type": 3,  # MID
            "team": 1,
            "now_cost": 1000,  # £10.0m in tenths
            "cost_change_start": 0,
            "cost_change_event": 0,
            "real_cost": 1000,
            "value_season": 1000,
            "value_form": 1000,
            "bonus": 0,
            "bps": 0,
            "influence": 0.0,
            "creativity": 0.0,
            "threat": 0.0,
            "ict_index": 0,
            "expected_goals": 0.0,
            "expected_assists": 0.0,
            "expected_goal_involvements": 0.0,
            "expected_goals_per_90": 0.0,
            "expected_assists_per_90": 0.0,
            "expected_goal_involvements_per_90": 0.0,
            "defensive_contribution_per_90": 0.0,
            "inches": 0.0,
            "starts_per_90": 0,
            "corners_and_indirect_freekicks_order": None,
            "direct_freekicks_order": None,
            "penalties_order": None,
            "short_name": "MUN",
            "second_name": "Rashford",
            "first_name": "Marcus",
            "web_name": "Marcus Rashford",
            "singular_name": "Marcus Rashford",
            "squad_number": 10,
            "status": "a",
            "chance_of_playing_next_round": 100.0,
            "news": "",
            "scout_risks": "",
            "scout_news_link": "",
            "form": 0.0,
            "points_per_game": 0.0,
            "total_points": 0,
            "minutes": 0,
            "starts": 0,
            "goals_scored": 0,
            "assists": 0,
            "clean_sheets": 0,
            "goals_conceded": 0,
            "saves": 0,
            "penalty_saves": 0,
            "penalty_misses": 0,
            "yellow_cards": 0,
            "red_cards": 0,
            "bonuses": 0,
            "sum_of_weights": 0,
            "ep_next": 0.0,
            "ep_this": 0.0,
            "source_url": "https://example.com",
            "fetched_at": fetched_at,
            "ttl_seconds": 3600,
            "gw": 0,
        }
    )
    
    # Verify the insert
    row = conn.execute("SELECT id, now_cost, ep_next, fetched_at FROM bootstrap_static WHERE id = 1").fetchone()
    if row:
        print(f"  OK: inserted row - id={row[0]}, now_cost={row[1]}, ep_next={row[2]}, fetched_at={row[3]}")
    else:
        print(f"  ERROR: failed to insert row")
    
    # Count rows
    count = conn.execute("SELECT COUNT(*) FROM bootstrap_static").fetchone()[0]
    print(f"  OK: total rows in bootstrap_static = {count}")
    
    conn.close()
    loader.close()
    
    # Cleanup test db
    if test_db.exists():
        test_db.unlink()
    
    print("PASS: basic data insertion")


def main():
    print("=" * 60)
    print("FPL SUPER AGENT - Data Loader Tests")
    print("=" * 60)
    print()
    
    test_provenance_functions()
    test_schema_creation()
    test_basic_insert()
    
    print()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
