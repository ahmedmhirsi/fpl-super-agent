"""Entry point for FPL SUPER AG CLI and service."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the src folder is on the path so `fpl_super_agent` package is importable
_src_dir = Path(__file__).resolve().parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from fpl_super_agent.config import load_settings
from fpl_super_agent.data_loader import HistoricalDataLoader
from fpl_super_agent.player_intelligence import PlayerIntelligence


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="fpl-super-agent",
        description="FPL SUPER AGENT: Semi-autonomous Fantasy Premier League intelligence platform",
    )
    parser.add_command("status", help="Show configuration and status")
    parser.add_command("load-data", help="Load historical FPL data into SQLite")
    parser.add_command("analyze", help="Analyze squad and generate recommendations")

    args = parser.parse_args(argv)

    if args.command == "status":
        settings = load_settings()
        print(f"FPL SUPER AGENT v{__import__('fpl_super_agent').__version__}")
        print(f"Entry ID configured: {settings.entry_id is not None}")
        print(f"Cache directory: {settings.cache_dir}")
        print(f"Python: {sys.version}")

    elif args.command == "load-data":
        settings = load_settings()
        loader = HistoricalDataLoader(settings)
        print("Loading historical FPL data...")
        loader.load_bootstrap()
        loader.load_fixtures()
        loader.load_element_summaries()
        print("Historical data load complete.")

    elif args.command == "analyze":
        # Minimal analyze command - will be expanded in later tasks
        print("Analysis mode - under construction")
        settings = load_settings()
        print(f"Entry ID: {settings.entry_id}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
