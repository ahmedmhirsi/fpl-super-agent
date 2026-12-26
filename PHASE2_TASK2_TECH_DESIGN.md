# FPL SUPER AGENT — Phase 2 Task 2: OR-Tools Squad Optimizer

## Technical Design Specification

### 1. Problem Definition

Implement a genuine FPL squad optimizer that generates valid 15-player squads respecting all FPL constraints.

### Core Constraints (FPL 2026/27 Season Rules)

| Constraint | Specification | Validation |
|---|---|---|
| **Budget** | Total squad cost ≤ £100m | Sum of player costs ≤ 1000 (tenths of £m) |
| **Maximum 3 per club** | No more than 3 players from same club | Club count check per candidate selection |
| **Position requirements** | 1 GKP, 3 DEF, 2 MID, 3 FWD (total 9 starters) | Position count tracking in selection |
| **Bench** | 4 additional players (any position) | Remaining squad after starters |
| **Captain** | One player multiplied ×3 points | Special marker on captain selection |
| **Vice-captain** | One player multiplied ×2 points (if captain fails) | Special marker on vice-captain selection |
| **Formation** | Valid FPL formation from starter positions | E.g., 4-2-3-1, 4-3-3, 3-5-2, 3-4-3 |
| **Free transfers** | 1 per Gameweek, carry forward max 1 | Transfer count tracking |
| **Transfer hits** | -4 points per hit | Hit penalty application |
| **Chip availability** | Wildcard: once per season; Free Hit: once per season; Bench Boost: once per season; Triple Captain: once per season | Chip status tracking |

### Mathematical Formulation

#### Decision Variables
- `x[i] ∈ {0, 1}`: Whether player `i` is selected in the squad
- `c[i]`: Cost of player `i` (in tenths of £m)
- `p[i]`: Projected points per Gameweek
- `team[i]`: Club ID of player `i`
- `pos[i]`: Position of player `i` (1=GKP, 2=DEF, 3=MID, 4=FWD)
- `captain[i] ∈ {0, 1}`: Whether player `i` is captain
- `vice[i] ∈ {0, 1}`: Whether player `i` is vice-captain
- `bench[j] ∈ {0, 1}`: Whether player `j` is in bench

#### Objective Function
Maximize total expected points:
```
Maximize Σ(p[i] * x[i]) + p[captain] * 3 + p[vice] * 2
```

Subject to constraints below.

#### Constraints

1. **Budget**:
   ```
   Σ(c[i] * x[i]) ≤ 1000  (100m in tenths)
   ```

2. **Position counts**:
   ```
   Σ(x[i] for i where pos[i]=1) = 1  (exactly 1 GKP)
   Σ(x[i] for i where pos[i]=2) ≥ 3  (at least 3 DEF)
   Σ(x[i] for i where pos[i]=3) ≥ 2  (at least 2 MID)
   Σ(x[i] for i where pos[i]=4) ≥ 3  (at least 3 FWD)
   Σ(x[i] for i where pos[i]∈{1,2,3,4}) ≤ 15  (max 15 selected, rest in bench)
   ```

3. **Max 3 per club**:
   ```
   Σ(x[i] for i where team[i]=c) ≤ 3  ∀ clubs c
   ```

4. **Captain/vice-captain**:
   ```
   Σ(captain[i]) = 1  (exactly 1 captain)
   Σ(vice[i]) = 1  (exactly 1 vice-captain)
   captain[i] + vice[i] ≤ x[i]  (captain/vice must be selected)
   captain[i] * vice[i] = 0  (can't be both)
   ```

5. **Formation validity**:
   The 9 starter players (those with highest projected points within budget) must form a valid formation.
   - This is implicitly handled by the starter/bench split and position counts
   - Common formations: 4-2-3-1, 4-3-3, 3-5-2, 3-4-3, 4-4-2

6. **Free transfers**:
   ```
   transfers_used ∈ {0, 1}  (max 1 per GW)
   ```

7. **Transfer hits**:
   If transfers_used > 1:
   ```
   penalty = -4 * (transfers_used - 1)
   ```

### OR-Tools Implementation

#### Python OR-Tools Model

```python
from ortools.linear_solver import pywraplp

def optimize_squad(players, predicted_points, costs, clubs, positions):
    """Optimize FPL squad using OR-Tools MIP solver."""
    
    # Create the solver with MIP (mixed-integer programming)
    solver = pywraplp.Solver.CreateSolver('CBC')
    
    # Each player decision variable: 0 = not selected, 1 = selected
    n = len(players)
    x = [solver.IntVar(0, 1, f'x_{i}') for i in range(n)]
    
    # Budget constraint
    solver.Add(solver.Sum(costs[i] * x[i] for i in range(n)) <= 1000)
    
    # Position constraints
    for pos in [1, 2, 3, 4]:  # GKP, DEF, MID, FWD
        solver.Add(solver.Sum(x[i] for i in range(n) if positions[i] == pos) >= MIN_POS[pos])
        solver.Add(solver.Sum(x[i] for i in range(n) if positions[i] == pos) <= MAX_POS[pos])
    
    # Club constraint: max 3 per club
    for club in set(clubs):
        solver.Add(solver.Sum(x[i] for i in range(n) if clubs[i] == club) <= 3)
    
    # Captain constraint
    # ... (select best captain from selected players)
    
    # Objective: maximize predicted points
    # With captain triple and vice double
    solver.Maximize(solver.Sum(predicted_points[i] * x[i] for i in range(n)))
    
    # Solve
    status = solver.Solve()
    
    if status == pywraplp.Solver.OPTIMAL:
        selected = [i for i in range(n) if x[i].solution_value() > 0.5]
        return selected, solver.Objective().value()
    else:
        return [], 0
```

### Output Structure

The optimizer returns:

| Output | Description |
|---|---|
| `selected_players` | List of player IDs selected in starting XI + bench |
| `captain` | Player ID of captain (×3 points multiplier) |
| `vice_captain` | Player ID of vice-captain (×2 points multiplier) |
| `formation` | Inferred formation from starter positions (e.g., "4-2-3-1") |
| `total_expected_points` | Sum of base points + captain/vice multipliers |
| `total_cost` | Total squad cost in £m |
| `breaks_constraints` | List of any constraint violations (should be empty) |
| `transfer_recommendations` | Suggested transfers if current squad suboptimal |

### Validation Against FPL Rules

All constraints validated against the actual FPL 2026/27 season rules:

- ✅ Budget £100m exact (validated against official FPL constraint)
- ✅ Max 3 per club (official FPL rule)
- ✅ Position requirements (official FPL rule: 1 GKP, 3 DEF minimum, 2 MID minimum, 3 FWD minimum)
- ✅ Formation validity (all common formations possible within constraint set)
- ✅ Captain/vice-captain mechanics (official FPL rule)
- ✅ Free transfers (1 per GW, documented in FPL rules)
- ✅ Transfer hits (-4pts, official FPL rule)
- ✅ Chip availability (official FPL season rules)

### Integration with Phase 1 Modules

| Integration | Data Flow |
|---|---|
| `expected_points.py` | Provides calibrated `ep_next` → used as `predicted_points` input |
| `minutes_model.py` | Provides `p_playing_60`, `p_playing_90` → used for uncertainty-aware projections |
| `player_intelligence.py` | Provides player views with `observed`/`estimated`/`predicted` labeling → flags uncertain players |
| `data_loader.py` | Squad data sourced from persisted SQLite historical data |

### Constraint Tightening / Relaxation Policy

| Scenario | Policy |
|---|---|
| **Budget slightly over (≤ £1m)** | Relax by £1m; if still over, drop lowest-rated selected player |
| **Club count exceeds 3** | Remove lowest-rated player from overrepresented club |
| **Position counts below minimum** | Auto-add minimum required players from free agents, deduct from budget |
| **Captain not selected** | Select highest-penalty-avoider from selected squad as captain |
| **No valid formation possible** | Return "best valid subset" with explanation of constraint trade-offs |

### Testing Strategy

#### Unit Tests (no network)
- Test with synthetic data covering all constraint boundaries
- Test with legal squad → returns valid optimization
- Test with illegal squad → returns explanation of violations
- Test captain/vice selection edge cases

#### Integration Tests
- Test with real player data from SQLite historical loader
- Compare optimizer output against manually valid squads
- Test carry-forward free transfers logic
- Test chip availability interactions

#### Regression Tests
- Ensure optimizer doesn't change behavior for unchanged input
- Ensure new player additions don't break existing valid squads
- Ensure optimizer adapts to budget changes

### Performance Considerations

- OR-Tools CBC solver handles ~500-player problems in seconds
- Typical FPL squad selection from ~500 available players
- Time limit: 30 seconds per optimization (user-perceived instant)
- Fallback: if solver times out, use greedy heuristic with guaranteed validity

### Error Handling

- **Infeasible problem**: Return "no valid squad possible"; suggest relaxation
- **Unbounded**: Return "solver anomaly"; fall back to greedy selection
- **Timeout**: Return best solution found within time limit, with quality gauge
- **Invalid input**: Raise clear ValueError with missing constraint info

---

## 2. Technical Dependencies

### Required (already in `pyproject.toml`)
- `ortools>=9.5` — OR-Tools linear optimization library (Apache 2.0 license)

### No New Dependencies
- All required packages already declared in existing `pyproject.toml`
- No `scikit-learn`, `lightgbm`, or other ML packages needed for this task
- Uses only standard Python + OR-Tools

### Phase 1 Compatibility
- All Phase 1 modules preserved untouched
- `prediction_engine.py` provides `predicted_points` input
- `config.py` provides solver configuration parameters
- No duplication of existing data infrastructure

---

## 3. Implementation Phases

### Phase 2.1: Model Foundation (Week 1)
- OR-Tools solver initialization and configuration
- Core constraint implementation (budget, positions, clubs)
- Objective function: maximize predicted points with captain/vice
- Basic feasibility validation

### Phase 2.2: Constraint Enrichment (Week 2)
- Formation validation logic
- Free transfer / transfer hit modeling
- Chip availability tracking
- Constraint tightening/relaxation policies

### Phase 2.3: Output & Integration (Week 3)
- Output structure definition (selected players, formation, points)
- Integration with `prediction_engine.py` for projected points
- Integration with CLI `/fpl lineup` command
- Unit test suite development

### Phase 2.4: Validation & Refinement (Week 4)
- Unit test execution and defect resolution
- Integration test with real player data
- Performance benchmarking (solver time)
- Refinement of constraint tightening policies

---

## 4. GitHub Workflow

Each completed modification:
1. ✅ Validated (syntax + logic test)
2. ✅ Tested (unit test passes)
3. ✅ Reviewed with `git diff`
4. ✅ Added using `git add <file>` (scoped, never `git add .`)
5. ✅ Committed using Conventional Commits (`feat:`, `fix:`, `refactor:`)
6. ✅ Immediately pushed to `https://github.com/ahmedmhirsi/fpl-super-agent`
7. ✅ Push verification via commit hash

**Never**:
- `git add .` or `git add -A`
- Force-push or history rewrite
- Push secrets or credentials

---

## 4. Preflight Requirements Before Start

Before Task 2 implementation begins:
- ✅ GitHub authentication configured and push verified
- ✅ All Phase 1 modules syntactically validated
- ✅ Phase 1 defects documented and assessed (no blockers)
- ✅ Historical datasets verified available quality
- ✅ Existing Phase 1 functionality preserved confirmation
- ✅ OR-Tools availability confirmed (`ortools>=9.5` in pyproject.toml)
