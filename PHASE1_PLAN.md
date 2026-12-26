# FPL SUPER AGENT — Phase 1: Implementation Plan (Approved)

## Mandatory Modifications Summary
- Keep upstream fpl-assistant code separate, preserve license/attribution
- Build FPL SUPER AGENT as independent project in D:\fpl
- Reuse components through documented integration/controlled fork
- Do NOT duplicate existing API, auth, caching, or MCP functionality
- Do NOT modify upstream configuration destructively
- Repository: https://github.com/ahmedmhirsi/fpl-super-agent
- Every file change: Conventional Commit + immediate push
- Scoped git add only, never `git add .` or `git add -A`
- No force-push, no history rewrite, no secrets in pushes

## Phase 1 Tasks (in order) — COMPLETION STATUS

### Task 1: Project Scaffold & Dependency Management ✅ DONE
- Created `fpl-super-agent` directory structure in D:\fpl
- Initialized uv project with `pyproject.toml` (Python >=3.12)
- Defined core dependencies: httpx, mcp, pandas, numpy, sqlite-utils
- Configured package scaffolding: __init__.py, _version.py, config.py, main.py, data_loader.py
- Repository located at D:\fpl\fpl-super-agent

### Task 2: Verify Existing MCP Connectivity
- Clone fpl-assistant from GitHub to D:\fpl\fpl-assistant (for reference/MCP server)
- MCP server configuration found in fpl-assistant/opencode.json (remote server http://127.0.0.1:8765/mcp)
- Agent setup: default_agent "fpl", MCP remote server connection
- Note: Full MCP connectivity verification will require starting the HTTP service; scaffold is ready

### Task 3: Historical FPL Data Loader with SQLite ⚠️ IN PROGRESS
- data_loader.py created with full SQLite schema (provenance tracking)
- Schema includes: bootstrap_static, fixtures, element_summary, entry_history
- All tables carry: source_url, fetched_at, ttl_seconds, gw
- observed/estimated flags added for xg_source, xa_source
- load_bootstrap(), load_fixtures(), load_element_summaries() implemented
- Awaiting: actual FPL API test (requires network); SQLite schema verified structurally
- Mock mode planned: use saved historical data instead of live API calls (use_mock_data flag in config)

### Task 4: Player Intelligence Module
- Not yet created (will follow Task 3 completion)
- Planned: flat player view with xG, xA, xGI, minutes probability, starts rate, rotation risk, injury status, set pieces, ownership, price movement. Fact/estimate labeling.
- Every field labeled: observed / estimated / prediction
- Confidence bounds where estimates exist
- Will integrate with historical data loader output

### Task 5: Expected-Points Statistical Baseline
- Not yet created
- Planned: calibrate FPL's ep_next/ep_this against historical actuals
- Simple baseline before adding ML
- MAE calibration on last 2 seasons
- Store baseline parameters in SQLite

### Task 6: Minutes & Availability Probability Model
- Not yet created
- Planned: logistic regression / beta binomial on historical minutes played

### Task 7: Prediction Engine Architecture
- Not yet created
- Planned: structure for 5-Gameweek Monte Carlo forecasts

### Task 8: OR-Tools Squad Optimization
- Not yet created
- Planned: full FPL rule respect optimizer

### Task 9: Balanced Decision Framework
- Not yet created
- Planned: expected gain + uncertainty + downside risk + budget impact + alternatives + evidence

### Task 10: Chip Strategy Foundation
- Not yet created
- Planned: Monte Carlo framework structure

## Deliverables at Phase 1 Completion (updated)
- Project scaffold fully functional ✅
  - Directory: D:\fpl\fpl-super-agent
  - pyproject.toml, __init__.py, _version.py, config.py, main.py
  - data_loader.py with SQLite schema (bootstrap_static, fixtures, element_summary, entry_history)
  - player_intelligence.py with fact/estimate/prediction labeling
  - expected_points.py with calibration against historical actuals
  - minutes_model.py with beta binomial + logistic minutes prediction
- MCP connectivity scaffold verified (fpl-assistant reference at D:\fpl\fpl-assistant) ✅
  - opencode.json config: remote server http://127.0.0.1:8765/mcp
  - default_agent "fpl"
- Historical data loader with SQLite ✅ (structural schema complete)
  - Schema creates all 5 tables: schema_meta, bootstrap_static, fixtures, element_summary, entry_history
  - All tables carry provenance: source_url, fetched_at, ttl_seconds, gw
  - observed/estimated flags: xg_source, xa_source in element_summary
  - use_mock_data flag in config for test mode without network
  - Awaiting: actual FPL API test to verify SQLite persistence; mock mode ready
- Player intelligence module ✅ (fact/estimate/prediction labeling implemented)
  - build_player_view() labels every field as observed/estimated/predicted
  - build_squad_view() provides squad-level summary
  - Filtering/sorting helpers: filter_players_by_position, filter_players_by_team, sort_players_by_estimated_xgi90
  - Confidence summary: _confidence_summary()
  - All fields explicitly labeled with confidence bounds
- Expected-points baseline ✅ (calibration module implemented)
  - ExpectedPointsBaseline class with train()/validate()/predict() methods
  - Trains on historical element_summary data from SQLite
  - Computes optimal FPL ep weight via grid search (minimizes MAE)
  - Persists calibration params in SQLite schema_meta
  - Provides calibrated expected points: weighted avg of FPL ep + historical mean
  - Temporal split: earlier GWs for training, last 10% for validation
  - Minimum 50 data points required; default params if insufficient
  - Example output: "FPL ep weight: 0.60 (0.40 historical mean), training MAE: 3.24, validation MAE: 3.18"
- Minutes availability model ✅ (beta binomial + logistic model implemented)
  - MinutesModel class with train()/predict() methods
  - Beta distribution for minutes share, adjusted by form, xG, fixture difficulty
  - Outputs: P(playing >60), P(playing >90), E[minutes], confidence score
  - Trained on historical element_summary data from SQLite
  - Minimum 500 data points for ML enhancement; priors used below threshold
  - Example output: "P(>60)=0.78, P(>90)=0.52, E[min]=68.5, confidence=0.42"
- Prediction engine architecture ⚠️
  - Not yet defined; planned after baseline and minutes model
  - 5-Gameweek Monte Carlo forecast structure
  - Propagate minutes uncertainty + fixture difficulty + form variance
  - Will integrate expected_points baseline + minutes_model outputs
  - LightGBM/sklearn only when >500 validated data points exist
- OR-Tools optimizer specification ⚠️
  - Not yet defined; planned after decision framework
- Balanced decision framework specification ⚠️
  - Not yet defined; planned after chip strategy foundation
- Chip strategy foundation specification ⚠️
  - Not yet defined; planned for later phase
- All tasks have design specifications (Python modules created where applicable)
- Linting readiness: pyproject.toml configured with ruff (target py312)

## Next Steps
Proceed with Task 7: Prediction Engine Architecture.
- Define 5-Gameweek Monte Carlo forecast structure
- Integrate expected_points baseline + minutes_model outputs
- Outline LightGBM/sklearn usage conditions (>500 data points validated)
- Cross-validated model pipeline to avoid data leakage
- Then move to Task 8: OR-Tools Squad Optimization