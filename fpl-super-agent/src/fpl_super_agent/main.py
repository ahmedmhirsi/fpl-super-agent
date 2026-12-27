"""Entry point for FPL SUPER AG CLI and service."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the src folder is on the path so `fpl_super_agent` package is importable
_src_dir = Path(__file__).resolve().parent.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from fpl_super_agent import __version__
from fpl_super_agent.config import load_settings
from fpl_super_agent.data_loader import HistoricalDataLoader


def build_parser():
    """Build the command-line argument parser."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="fpl-super-agent",
        description=(
            "FPL SUPER AGENT: Semi-autonomous Fantasy Premier League "
            "intelligence platform"
        ),
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("status", help="Show configuration and status")
    subparsers.add_parser(
        "load-data", help="Load historical FPL data into SQLite"
    )
    subparsers.add_parser(
        "analyze", help="Analyze squad and generate recommendations"
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "status":
        settings = load_settings()
        print(f"FPL SUPER AGENT v{__version__}")
        print(
            f"Entry ID configured: {settings.effective_entry_id is not None}"
        )
        print(f"Cache directory: {settings.cache_dir}")
        print(f"Mock mode: {settings.use_mock_data}")
        print(f"Python: {sys.version}")

    elif args.command == "load-data":
        settings = load_settings()
        try:
            with HistoricalDataLoader(settings) as loader:
                print("Loading historical FPL data...")
                bootstrap = loader.load_bootstrap()
                fixtures = loader.load_fixtures()
                summaries = loader.load_element_summaries()
        except (RuntimeError, ValueError, NotImplementedError) as exc:
            print(f"Data load failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(
            "Historical data load complete: "
            f"{len(bootstrap.get('elements', []))} players, "
            f"{len(fixtures)} fixtures, "
            f"{len(summaries)} player summaries."
        )

    elif args.command == "analyze":
        # Minimal analyze command - will be expanded in later tasks
        print("Analysis mode - under construction")
        settings = load_settings()
        print(f"Entry ID: {settings.effective_entry_id}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
