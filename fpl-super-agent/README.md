# fpl-super-agent

Semi-autonomous Fantasy Premier League intelligence platform for the 2026/27
FPL rules: squad optimization, transfer/hit evaluation, chip strategy,
captaincy/vice-captain analysis, probabilistic player projections, and
provenance-aware historical backtesting.

## Requirements

- Python >= 3.12
- Runtime dependencies: `httpx`, `numpy`, `scipy`, `ortools`
- Development dependencies: `pytest`, `pytest-asyncio`, `ruff`

## Installation

Use an isolated virtual environment:

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows
pip install -e ".[dev]"
```

## Usage

```bash
fpl-super-agent status
fpl-super-agent load-data
fpl-super-agent analyze
```

Data is persisted to SQLite under the configured cache directory
(`FPL_SUPER_CACHE_DIR` or `~/.cache/fpl-super-agent/fpl_history.db`).

## Configuration

Resolution order is environment variable, then `config.toml` under
`FPL_SUPER_HOME` (default `~/.config/fpl-super-agent`), then built-in defaults:

- `FPL_SUPER_ENTRY_ID` / `entry_id`
- `FPL_SUPER_OVERRIDE_ENTRY_ID` / `override_entry_id`
- `FPL_SUPER_CACHE_DIR` / `cache_dir`
- `FPL_SUPER_CACHE_TTL` / `cache_ttl`
- `FPL_SUPER_USER_AGENT` / `user_agent`
- `FPL_SUPER_USE_MOCK` / `use_mock`

Mock mode never calls the network and only reads previously cached API data.

## FPL rules implemented

- Captain scores 2x points.
- Vice-captain scores 2x only if the captain plays zero minutes; otherwise 1x.
- Each transfer beyond available free transfers costs 4 points.
- Bench Boost adds the expected points of the four bench players (not doubled).
- Triple Captain adds one extra captain multiplier over normal captaincy
  (captain total 3x, incremental +1x captain base).
- Free Hit compares the temporary squad with the original squad for that
  Gameweek only; the squad reverts afterwards.
- Wildcard value compares optimized squads over the horizon without
  double-counting future transfer flexibility.
- Two sets of each chip: first set expires after GW19 (GW1-19), second set is
  GW20-38; one chip per Gameweek; Wildcard/Free Hit are unavailable in GW1;
  Free Hit cannot be used in GW19 or GW20, nor in consecutive Gameweeks.

## Data provenance and limitations

- `element_summary` stores observed historical player-Gameweek results.
- `predeadline_snapshots` stores only rows captured before the Gameweek
  deadline (`captured_at < deadline_at`). Post-deadline captures are rejected
  as look-ahead leakage.
- `fixtures` stores the current/future fixture list separately from observed
  results.
- Each row carries `source_url`, `fetched_at`, and `ttl_seconds`.
- Synthetic fixtures are only used in explicitly labelled tests and are never
  presented as real predictive accuracy.
- Genuine historical predictive accuracy can only be claimed when real
  pre-deadline snapshots and matching actual results have been recorded. If
  those are absent, backtests report unavailable metrics instead of fabricated
  numbers.

## Testing

```bash
python -m compileall -q src tests
pytest
python test_data_loader.py
```
