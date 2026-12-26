# FPL SUPER AGENT — Stage 0: Investigation & Audit

## Current Workspace

- **Working directory**: `D:\fpl` (empty, ready for new project)
- **Existing project**: `D:\fpl\fpl-assistant` at GitHub `mpvii/fpl-assistant` — a fully functional FPL assistant running inside OpenCode
- **Environment**: Windows 11, Python 3.11+ (verified via project), uv package manager, OpenCode V2

## Primary Reusable Foundation: `mpvii/fpl-assistant`

I inspected the complete codebase at https://github.com/mpvii/fpl-assistant. It is a **production-quality, open-source FPL assistant** with the following architecture:

### Core Modules (all pure Python, no network in tests)

| Module | Purpose |
|---|---|
| `fpl.py` | FPL API client: bootstrap-static, fixtures, element-summary, entry, history, picks, leagues-classic. Returns raw shapes + derived helpers (`player_view`, `my_team_view`, `filter_players`, `sort_players`). |
| `http.py` | Cached HTTP layer: one httpx.AsyncClient, descriptive User-Agent, disk cache with per-endpoint TTLs, stale-degrade fallback. Authenticated reads (my-team) bypass cache. |
| `config.py` | TOML config + env vars: entry_id, cache_dir, cache_ttl, user_agent, refresh_token (credential). Resolution order: env > config.toml > defaults. |
| `strength.py` | Custom fixture-difficulty model: results (PPG + form), attack (GFpg + xGfor90), defence (GApg + xGagainst90). Min-max normalised, venue-nudged, mapped 0-1 → FPL 1-5. |
| `footballdata.py` | football-data.co.uk CSV downloader: per-season matches → per-team table (points, goals, xG, shots, form). Independent second source. |
| `understat.py` | Understat xG/xA/xGI best-effort scrape: league page JSON blobs → per-player and per-team stats. Degrades gracefully to empty. |
| `scout.py` | Scout fields from FPL API + `fetch_page_text`: URL → cleaned HTML text (strip scripts/styles, keep block tags). 8000 char cap. |
| `auth.py` | PingOne OIDC: refresh-token exchange, rotation, Bearer header (`X-API-Authorization`). Keychain-persisted tokens (macOS) + fallback JSON file (mode 600). `fpl login` uses Playwright browser. |
| `mcp_server.py` | MCP surface: ~30 tools (`status`, `auth_status`, `login`, `logout`, `list_players`, `get_player`, `fixture_difficulty`, `league_strength`, `fixture_ticker`, `get_my_team`, `get_squad`, `analyze_my_squad`, `optimize_lineup`, `suggest_transfers`, `league_table`, `scout_report`, `fetch_page`, `football_data_table`, `team_form`, `understat_players`, `understat_teams`, `team_news`, `api_football_injuries`, draft tools, `gameweek_digest`, etc.). |
| `analyze.py` | Squad analysis: best XI, formation, flags, fixture flags, transfer suggestions. Uses OR-Tools-like scoring (FPL expected points × fixture difficulty + form). |
| `draft.py` / `draftstrategy.py` | FPL Draft support: separate public API, unique ownership, position-preserving trades, waiver recommendations. Read-only recommendations. |
| `teamnews.py` | FFScout Team News round-up + API-Football structured injuries (optional key). |
| `keychain.py` | macOS Keychain access (preferred) + plaintext fallback (mode 600). |

### Key Design Decisions (relevant for reuse)

1. **MCP over stdio**: Shared HTTP server (`http://127.0.0.1:8765/mcp`) — one process serves all OpenCode sessions. Avoids stdio process proliferation.
2. **Disk cache with TTL**: JSON cache per URL, 3600s default, configurable. Stale degrades to older data rather than failing.
3. **Token auth (OIDC)**: Refresh-token flow; never stores passwords. Keychain primary, file fallback. Read-only integration — no automated transfer/chip submission.
4. **Pure logic tests**: All logic tested without network (conftest monkeypatches Keychain, fixtures in `tests/support.py`).
5. **Optional dependencies**: `playwright` only for `fpl login`; `api-football` key optional for injuries; `understat` best-effort.
6. **No data leakage**: Models use only finished-game data + upcoming fixtures; no lookahead.
7. **Explainable recommendations**: Every recommendation states reasoning (fixtures, form, minutes, price, flags).

### Project Metadata

- **License**: MIT
- **Python**: >=3.11
- **Deps**: httpx, mcp, uvicorn (core); playwright (login); api-football key (injuries)
- **Scripts**: `fpl-assistant-mcp` entry point, `fpl` CLI
- **Tests**: `pytest`, `ruff` (lint/format), 16 test files covering all modules
- **CI**: GitHub Actions (`.github/workflows`)

## Reuse vs. Rebuild Decision

**REUSE the existing fpl-assistant foundation.** Reasons:

1. **Already architected**: All FPL data infrastructure, auth, caching, MCP surface, and core logic are built and tested.
2. **MCP integration ready**: OpenCode already connects to this repo's MCP server. Adding new agents/skills is the documented path.
3. **Tests exist**: 16 test files validate pure logic; adding integration tests for new capabilities is straightforward.
4. **Dependencies aligned**: uv, httpx, mcp, Playwright (for login) are already configured.
5. **Avoids duplication**: Auth flow, caching, and MCP tooling are ~2,000 lines of well-tested code; rebuilding would be wasteful.
6. **Risk mitigation**: Using proven code reduces the risk of errors in core data integration.

**What needs to be ADDED** (the "super agent" enhancements):

| Area | What's Missing / Needs Extension |
|---|---|
| **Prediction engine** | No xG/expected-points baseline, minutes model, probabilistic outcome models, uncertainty estimates, multi-Gameweek forecasts. |
| **Squad optimization** | No OR-Tools integration; current `analyze.py` uses a simpler scorer. Needs formal optimizer with full FPL rule respect (budget, squad composition, club limits, formations, free transfers, transfer hits, chips, availability). |
| **Balanced decision-making** | No downside risk, uncertainty, transfer cost, future flexibility analysis. Current tools give single best-option recommendations. |
| **Chip strategy** | No Wildcard/Free Hit/Bench Boost/Triple Captain evaluation via Monte Carlo + multi-GW projections. |
| **Rival intelligence** | Mini-league tracking, ownership exposure, differentials. Currently only mini-league standings via `league_tools`. |
| **News intelligence** | Structured injury reports with source URLs, publication times, confidence scores. Currently has FFScout team news but needs provenance tracking. |
| **Learning engine** | No persistence of predictions/outcomes, no backtesting against historical GWs, no MAE/calibration/drift tracking. |
| **Tunisia/ country tracking** | No country-aware rival tracking; needs manager profile country detection. |
| **Decision audit trail** | No structured "why" for every recommendation (already partially in instructions, needs formalization). |

## Proposed Architecture for FPL SUPER AGENT

The new project will be named `fpl-super-agent` and will **extend** (not replace) the existing `fpl-assistant`. It will add the following layers:

### 1. Data Ingestion & Caching Layer (extends `fpl-assistant`)

- Resilient FPL client with **circuit breaker**, **stale-while-revalidate**, **provenance tracking** (every data point carries source URL + fetched_at timestamp).
- **Historical data loader**: saves bootstrap-static, fixtures, element-summary per GW into SQLite/PostgreSQL for backtesting.
- **Independent source integration**: football-data.co.uk + Understat cached to DB, with schema-stability monitoring.

### 2. Player Intelligence Engine

- Evaluates: xG, xA, xGI, minutes probability (beta binomial), starts rate, rotation risk (history-based), injuries (API-Football + FFScout), set pieces (corners/freekicks orders), ownership, price movement (cost change %), form, defensive contributions (tackles, interceptions if available), bonus potential.
- **Fact vs estimate distinction**: every field labeled as `observed` or `estimated` with confidence bounds.

### 3. Prediction Engine

- **Expected-points baseline**: FPL's `ep_next`/`ep_this` + custom calibration against historical actuals.
- **Minutes model**: logistic regression / LightGBM on historical minutes played vs. fixtures, form, player type. Uncertainty: probability of playing >60, >90 mins.
- **Probabilistic attacking model**: Poisson-binomial for team goals; per-player goal/assist probability from xG and minutes share.
- **Defensive outcome model**: shots faced → saves → clean sheets, based on team xG against and keeper stats.
- **5-Gameweek forecasts**: Monte Carlo simulation (10,000 runs) propagating minutes uncertainty + fixture difficulty + form variance.
- **LightGBM/scikit-learn**: Only when sufficient validated training data exists (historical GW data from this season + last season). Cross-validated to avoid leakage.

### 4. Squad Optimization (OR-Tools)

- **Validator**: Full FPL rule respect — budget (£100m), squad composition (2 GKP / 5 DEF / 5 MID / 3 FWD), club limits (3 per club), valid formations (4-2-3-1, 4-3-3, 3-5-2, etc.), free transfers (1 per GW), transfer hits (-4pts), chips (Wildcard, Free Hit, Bench Boost, Triple Captain - each once per season), player availability (injury/suspension).
- **Optimization objectives**: 
  - Maximize expected points (primary)
  - Subject to downside risk constraints (variance penalty)
  - Transfer cost / flexibility value
- **Outputs**: XI, bench order, captain, vice-captain, transfers, hits decision, chip usage strategy.

### 5. Balanced Decision-Making

- **Expected gain** + **uncertainty** + **downside risk** + **budget impact** + **alternatives** + **evidence** for every recommendation.
- **Safe / balanced / aggressive** alternatives presented for each decision point.
- Every recommendation explains: *what would change your mind* (injury news, price rise, rotation).

### 6. Chip Strategy (Monte Carlo)

- **Wildcard**: multi-GW projection comparing current squad vs. wildcard squad across all remaining GWs.
- **Free Hit**: single-GW optimization without long-term consequences.
- **Bench Boost**: which GW gives most bench points given fixture difficulty.
- **Triple Captain**: which player tripled is worth it vs. bench boost or wildcard.
- Monte Carlo simulations with uncertainty propagation.

### 7. Rival Intelligence

- **Country-aware**: Verify manager's actual FPL profile country eligibility (never assume Tunisia or any country).
- **Mini-league rivals**: Track overall rank, country-league rank, ownership exposure, differentials.
- **Ownership %**: From FPL API; differentials: % transferring in/out.

### 8. News Intelligence

- **Credible sources only**: FFScout team news (RSS), API-Football injuries (with key), press conferences.
- **Provenance**: source URL, publication time, retrieval time, confidence score.
- **Never present unverified rumors as facts**.

### 9. Learning Engine

- **Persistence**: predictions, recommendations, actual outcomes stored in SQLite/PostgreSQL.
- **Backtesting**: against historical GWs and simple baselines (FPL's own ep, points-per-game).
- **Metrics tracked**: MAE, calibration (predicted vs. actual distribution), ranking quality (Spearman/Kendall vs. actual ranks), decision performance (transfer hit payoff), model drift detection.
- **Evidence-based**: never claim model "learns successfully" without measured evidence.

### 10. OpenCode Agents & Skills

Create specialized OpenCode agents (per the instructions):
- `fpl` — general FPL assistant (already exists in fpl-assistant)
- `fpl-data` — data ingestion, caching, provenance
- `fpl-analyst` — player evaluation, prediction
- `fpl-predictor` — prediction engine, forecasts
- `fpl-optimizer` — OR-Tools squad optimization
- `fpl-scout` — differential scouting, news intelligence
- `fpl-strategist` — chip strategy, transfer decisions
- `fpl-rivals` — rival intelligence, country tracking
- `fpl-auditor` — learning engine, backtesting, model drift

Project skills (per instructions):
- `fpl-data-engineering`
- `fpl-player-analysis`
- `fpl-xp-prediction`
- `fpl-squad-optimization`
- `fpl-transfer-strategy`
- `fpl-captaincy`
- `fpl-chip-strategy`
- `fpl-differential-scouting`
- `fpl-injury-intelligence`
- `fpl-rank-tracking`
- `fpl-backtesting`
- `fpl-decision-audit`

### 11. MCP Tools (new / extended)

New/modified MCP tools for the super agent:

| Tool | Purpose |
|---|---|
| `status` | Extended: Gameweek, deadline, data freshness, confidence score |
| `analyze` | Full squad analysis with risk, alternatives, chip-aware projections |
| `lineup` | Optimized XI with captain/vice, transfer suggestions, chip strategy |
| `transfers` | Ranked transfers with expected gain, downside risk, budget impact |
| `scout` | Differential scouting with news provenance |
| `rivals` | Country-aware rival tracking, ownership exposure |
| `chips` | Chip evaluation with Monte Carlo simulations |
| `predictions` | 5-Gameweek forecasts with uncertainty estimates |
| `report` | Comprehensive gameweek report (all sections) |
| `backtest` | Historical backtesting + model performance |
| `learn` | Persist prediction/outcome, update model |

### 12. Dashboard (later-stage, not prerequisite)

- FastAPI backend (reuses MCP tools)
- React/TypeScript dashboard (visualizations: xG plots, fixture difficulty maps, ownership heatmaps, rank projections)
- **Not a prerequisite** for core engine — initial system locally runnable on Windows 11/WSL2 Ubuntu.

## Phased Implementation Plan

### Phase 1 — Data Infrastructure & Core Extension (8 weeks)

| Week | Deliverable |
|---|---|
| 1 | Project scaffold `fpl-super-agent`; connect to local MCP server; verify existing fpl-assistant tools still work from new OpenCode session. |
| 2 | Historical data loader: save bootstrap-static, fixtures, element-summary per GW into SQLite. Provenance (source + fetched_at) on every record. |
| 3 | Player intelligence module: xG/xA/xGI, minutes probability, starts rate, rotation risk, injury status, set pieces, ownership, price movement. Fact/estimate labeling. |
| 4 | Prediction engine skeleton: expected-points baseline (FPL ep + calibration), minutes model (lightweight logistic regression), 5-Gameweek forecast structure. |
| 5 | OR-Tools squad optimizer: full FPL rule respect (budget, composition, club limits, formations, free transfers, hits, chips, availability). Output: XI, bench, captain, transfers. |
| 6 | Balanced decision framework: expected gain + uncertainty + downside risk + budget + alternatives + evidence for every recommendation. Safe/balanced/aggressive triad. |
| 7 | Chip strategy module: Monte Carlo simulations for Wildcard, Free Hit, Bench Boost, Triple Captain using multi-GW projections. |
| 8 | Audit & testing: unit tests for all new modules (no network), integration tests with fpl-assistant MCP, backport bug fixes. |

### Phase 2 — Rival Intelligence & News (6 weeks)

| Week | Deliverable |
|---|---|
| 9 | Country-aware rival intelligence: verify manager profile country from FPL API; mini-league tracking; ownership exposure; differentials. |
| 10 | News intelligence: structured injury reports (API-Football + FFScout), press conference monitoring, source URL + publication time + retrieval time + confidence. Unverified rumors explicitly flagged. |
| 11 | Learning engine: persist predictions+outcomes; backtesting framework against historical GWs and baselines; MAE/calibration/ranking quality metrics; model drift detection. |
| 12 | OpenCode agents & skills: create all specialized agents (fpl, fpl-data, fpl-analyst, fpl-predictor, fpl-optimizer, fpl-scout, fpl-strategist, fpl-rivals, fpl-auditor) with Skill.md conventions; connect MCP tools. |

### Phase 3 — Dashboard & Polishing (6 weeks)

| Week | Deliverable |
|---|---|
| 13 | FastAPI wrapper for core MCP tools; CLI commands (/fpl status, /fpl analyze, /fpl lineup, /fpl captain, /fpl transfers, /fpl scout, /fpl rivals, /fpl chips, /fpl predictions, /fpl report, /fpl backtest). |
| 14 | Docker Compose setup for local development (Python service + optional PostgreSQL). |
| 15 | Observability: structured logs, failure recovery, data freshness monitoring. |
| 16 | Documentation: API docs, architecture guide, usage examples, configuration. |
| 17 | Backtesting reports against last season; calibration analysis; model drift summary. |
| 18 | Final validation: end-to-end test with signed-in FPL team; performance benchmark; security review (secrets, permissions). |

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| **FPL API changes** (bootstrap-static fields shift) | Abstract FPL API calls behind thin adapter layer; add schema validation + migration tests when API changes. |
| **OIDC auth rotation** (PingOne token changes) | The existing auth.py already handles refresh-token rotation; add monitoring for new auth flows. |
| **Data leakage in prediction models** | Strict temporal split: train on GWs before t, test on GWs after t. No future data used. Validate with cross-season data. |
| **Overfitting LightGBM models** | Require minimum validated training data (2+ full seasons). Use hold-out validation; report validation MAE. |
| **OR-Tools model complexity** | Start with validated rule set; add objective functions incrementally. Test with legal/illegal squad edge cases. |
| **Monte Carlo chip simulations** | Calibrate against historical GW outcomes where chips were used. Report confidence intervals, not point predictions. |
| **Country eligibility assumption** | Always verify from manager's actual FPL profile; display "country unverified" when not signed in or profile missing. |
| **News source credibility** | Only credible sources: FFScout RSS, API-Football (with key), official press. Never unverified Twitter/Reddit rumors. Flag confidence explicitly. |
| **Learning engine overclaiming** | Track and display metrics (MAE, calibration error, drift). Only claim success when metrics improve over baselines. |
| **OR-Tools licensing** | OR-Tools Apache 2.0 — free for commercial/closed source. Alternative: simple LP/heuristic if licensing becomes issue. |

## Acceptance Criteria (for Stage 0 approval)

The project will be considered ready to proceed to implementation when all of the following are satisfied:

1. **Project scaffold**: `fpl-super-agent` directory created as separate repo/project without overwriting existing `fpl-assistant`.
2. **MCP connectivity**: New OpenCode session can connect to local MCP server and call existing fpl-assistant tools (`status`, `auth_status`, `login`, `list_players`, `get_player`, `fixture_difficulty`, `league_strength`, `get_my_team`, `get_squad`, `analyze_my_squad`, `optimize_lineup`, `suggest_transfers`, `league_table`, `scout_report`, `fetch_page`, `football_data_table`, `team_form`, `understat_players`, `understat_teams`, `team_news`, `api_football_injuries`, draft tools, `gameweek_digest`).
3. **Historical data loader**: Can save bootstrap-static, fixtures, and element-summary for all 380 GWs of a season into SQLite with provenance (source URL + fetched_at timestamp). No network errors unhandled.
4. **Player intelligence module**: Can produce a flat player view with: xG, xA, xGI, minutes probability, starts rate, rotation risk flag, injury status, set-piece orders, ownership %, price change %, form, defensive contributions. Every field labeled `observed` or `estimated` with confidence bound.
5. **Prediction engine**: Can produce a 5-Gameweek Monte Carlo forecast with uncertainty estimates (percentiles) for any player. Baseline calibrated against historical actuals; LightGBM/sklearn used only when validated training data exists (>500 data points).
6. **Squad optimizer**: Can accept a squad + budget + fixtures and output a valid FPL lineup respecting: budget (£100m), composition (2/5/5/3), club limits (3 per club), valid formations, free transfers, transfer hits (-4pts), player availability. Tested with legal and illegal inputs (rejects illegal, explains why).
7. **Balanced decision framework**: Every recommendation includes expected gain, uncertainty (stddev or percentiles), downside risk (5th percentile score), budget impact (remaining bank after transfers), alternative options (at least 2), and evidence (fixtures, form, minutes, price). Safe/balanced/aggressive triad presented.
8. **Chip strategy**: Can evaluate Wildcard, Free Hit, Bench Boost, Triple Captain using multi-Gameweek projections and Monte Carlo simulations. Respects current rules and remaining chip availability. Reports expected gain and uncertainty for each.
9. **Rival intelligence**: Can track overall rank, Tunisia country-league rank (verified from manager profile), mini-league rivals, ownership exposure, differentials. Country eligibility verified from actual FPL profile; never assumed.
10. **News intelligence**: Can monitor injury reports, press conferences, rotation risk. Shows source URL, publication time, retrieval time, confidence. Never presents unverified rumors as facts.
11. **Learning engine**: Can persist predictions, recommendations and actual outcomes. Backtest against historical Gameweeks and simple baselines. Track MAE, calibration, ranking quality, decision performance, model drift. Evidence-based — never claim model learns successfully without measured evidence.
12. **OpenCode agents**: All 9 specialized agents created with Skill.md conventions; MCP tools connect and function from new session.
13. **Tests**: All new modules have unit tests (no network). Integration tests verify MCP tool round-trips. Existing fpl-assistant tests still pass.

## Approval

This audit and implementation plan is presented for **approval before major implementation**. 

**Please approve Phase 1 tasks**, or provide feedback on the architecture, risks, or phased plan. Once approved, I will begin with Project scaffold creation and MCP connectivity verification in Week 1.

---
*End of Stage 0 Audit*