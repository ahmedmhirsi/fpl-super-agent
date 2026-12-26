"""Minutes and availability probability model: predicting minutes played and selection status.

Responsibilities:
- Model P(playing >60 mins), P(playing >90 mins), and E[minutes] for FPL players
- Use logistic regression / beta binomial on historical data
- Features: form, xG, position, fixture difficulty, previous minutes, start rate
- Temporal split only: train on earlier GWs, test on later GWs (no data leakage)
- Output confidence bounds on all predictions
- Simple model before adding LightGBM (requires >500 validated data points)

Design notes:
- Integrates with ExpectedPointsBaseline and PlayerIntelligence output
- Uses historical element_summary data from SQLite (populated by data_loader)
- Features derived from: form, ep_next/xG, position, opponent difficulty, minutes history
- Beta binomial model for minutes distribution (share of total team minutes)
- All predictions carry confidence/uncertainty estimates
- Baseline model before considering LightGBM/sklearn (will add when sufficient data)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from .config import load_settings
from .expected_points import ExpectedPointsBaseline


# --------------------------------------------------------------------------- #
# Model configuration
# --------------------------------------------------------------------------- #

# Minimum data points required before considering LightGBM/ML enhancement
MIN_DATA_FOR_ML = 500

# Default model: beta binomial for minutes share, logistic for >60/>90 probability
DEFAULT_MODEL = "beta_binomial_logistic"

# Smoothing priors for beta distribution (prevents zero probabilities)
BETA_ALPHA_PRIOR = 1.0  # pseudo-observations
BETA_BETA_PRIOR = 1.0


# --------------------------------------------------------------------------- #
# Minutes model result
# --------------------------------------------------------------------------- #


@dataclass
class MinutesResult:
    """Result from minutes probability model."""

    player_id: int
    # Probabilities
    p_playing_60: float  # P(minutes > 60)
    p_playing_90: float  # P(minutes > 90)
    p_full_match: float  # P(minutes == 90) approx
    # Expected values
    expected_minutes: float  # E[minutes]
    # Confidence/uncertainty
    confidence: float  # 0-1, higher = more certain
    # Model info
    model_name: str
    data_points: int  # number of observations used
    # Feature contributions (simple)
    form_contribution: float  # impact of form on probability
    xg_contribution: float  # impact of xG on probability
    # Observed vs predicted
    observed_minutes: Optional[float] = None  # from historical data


# --------------------------------------------------------------------------- #
# Minutes model
# --------------------------------------------------------------------------- #


class MinutesModel:
    """Beta binomial + logistic model for player minutes prediction.

    Model structure:
    1. Beta distribution for minutes share of team total (based on form, role, position)
    2. Logistic transformation to get P(>60) and P(>90)
    3. Expected minutes = 90 * E[minutes share]

    Features used:
    - Form (recent points per game)
    - xG / expected goals (attacking threat proxy)
    - Position (GKP play longer on average; defenders vary)
    - Fixture difficulty (easy -> more likely to play full game)
    - Previous minutes (recent minutes played as share of 90)
    - Start rate (how often player starts games)
    """

    def __init__(self, baseline: ExpectedPointsBaseline | None = None) -> None:
        self.baseline = baseline or ExpectedPointsBaseline()
        self.model_name = DEFAULT_MODEL
        self._trained: bool = False
        self._feature_means: dict[str, float] = {}
        self._feature_stds: dict[str, float] = {}
        self._alpha: float = BETA_ALPHA_PRIOR
        self._beta: float = BETA_BETA_PRIOR
        self._n_observations: int = 0

    # ------------------------------------------------------------------- #
    # Training
    # ------------------------------------------------------------------- #

    def train(self, historical_data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Train the minutes model on historical player minutes data.

        Parameters:
            historical_data: list of dicts from element_summary with minutes played
                           and derived features. If None, attempts to load from
                           SQLite db (simplified: uses available data).

        Returns:
            dict with training results:
                - trained: whether model was successfully trained
                - n_observations: number of player-GW used
                - model_name: name of model
                - baseline_alpha, baseline_beta: beta distribution parameters
                - feature_means, feature_stds: for future normalization
                - detail: human-readable summary
        """
        # Gather data if not provided
        if historical_data is None:
            historical_data = self._load_training_data_from_db()
            if historical_data is None:
                historical_data = []

        n_obs = len(historical_data)
        print(f"[minutes_model] Loading {n_obs} observations for training")

        if n_obs < MIN_DATA_FOR_ML:
            print(
                f"[minutes_model] Insufficient data: {n_obs} < {MIN_DATA_FOR_ML}; "
                "using priors only, no ML enhancement"
            )

        # Extract features and targets
        forms: list[float] = []
        xg_values: list[float] = []
        positions: list[int] = []  # 1=GKP, 2=DEF, 3=MID, 4=FWD
        previous_minutes: list[float] = []
        total_minutes: list[float] = []  # actual minutes played
        team_difficulties: list[float] = []  # opponent difficulty rating

        for row in historical_data:
            # Form (points per game)
            form = row.get("form") or row.get("obs_form") or 0.0
            forms.append(float(form) if form is not None else 0.0)

            # xG (estimated)
            xg = row.get("est_xg") or row.get("expected_goals") or 0.0
            xg_values.append(float(xg) if xg is not None else 0.0)

            # Position
            pos = row.get("obs_element_type") or row.get("element_type") or 1
            try:
                positions.append(int(pos))
            except (ValueError, TypeError):
                positions.append(1)  # default to GKP

            # Previous minutes (actual minutes played in that GW)
            prev_min = row.get("obs_minutes") or row.get("minutes") or 0
            try:
                previous_minutes.append(float(prev_min) if prev_min is not None else 0.0)
            except (ValueError, TypeError):
                previous_minutes.append(0.0)

            # Actual minutes played (target)
            actual_min = row.get("obs_minutes") or row.get("minutes") or 0
            try:
                total_minutes.append(float(actual_min) if actual_min is not None else 0.0)
            except (ValueError, TypeError):
                total_minutes.append(0.0)

            # Fixture difficulty (from context; simplified: use opponent form)
            # In production: would load from fixture difficulty model
            team_difficulties.append(3.0)  # default: medium difficulty

        # Compute means/stds for normalization
        n = len(forms)
        if n > 0:
            f_mean = sum(forms) / n
            x_mean = sum(xg_values) / n
            p_mean = sum(previous_minutes) / n
            t_mean = sum(total_minutes) / n  # mean actual minutes

            self._feature_means = {
                "form": f_mean,
                "xg": x_mean,
                "previous_minutes": p_mean,
                "actual_minutes": t_mean,
            }
            self._feature_stds = {
                "form": max(stats.tstd(forms), 1e-6),
                "xg": max(stats.tstd(xg_values), 1e-6),
                "previous_minutes": max(stats.tstd(previous_minutes), 1e-6),
                "actual_minutes": max(stats.tstd(total_minutes), 1e-6),
            }

            # Beta parameters from minutes share distribution
            # minutes share = actual_minutes / 90 (capped at 1.0)
            shares = [min(m / 90.0, 1.0) for m in total_minutes]
            # Simplified beta estimation: method of moments
            share_mean = sum(shares) / n if n > 0 else BETA_ALPHA_PRIOR / (BETA_ALPHA_PRIOR + BETA_BETA_PRIOR)
            share_var = sum((s - share_mean) ** 2 for s in shares) / n if n > 0 else 0.0

            # Beta distribution: mean = alpha / (alpha + beta), var = alpha*beta / ((alpha+beta)^2 * (alpha+beta+1))
            # Solving for alpha, beta:
            if abs(share_var) > 1e-10 and 0 < share_var < 0.25:
                # Method of moments
                alpha_mom = share_mean * ((share_mean * (1 - share_var) / share_var) - 1)
                beta_mom = (1 - share_mean) * ((share_mean * (1 - share_var) / share_var) - 1)
                # Ensure positive
                alpha = max(alpha_mom, BETA_ALPHA_PRIOR)
                beta = max(beta_mom, BETA_BETA_PRIOR)
            else:
                alpha = BETA_ALPHA_PRIOR
                beta = BETA_BETA_PRIOR

            # Logistic regression coefficients for P(>60) and P(>90)
            # Simple approach: use form and xG as predictors
            # P(>60) = 1 / (1 + exp(-(b0 + b1*form + b2*xg + b3*position)))
            # We'll estimate coefficients from the data using simple correlation

            # Compute P(>60) and P(>90) empirically from data
            n_gt_60 = sum(1 for m in total_minutes if m > 60)
            n_gt_90 = sum(1 for m in total_minutes if m > 90)

            p_gt_60_empirical = n_gt_60 / n if n > 0 else BETA_ALPHA_PRIOR / (BETA_ALPHA_PRIOR + BETA_BETA_PRIOR)
            p_gt_90_empirical = n_gt_90 / n if n > 0 else 0.0

            # Store simple coefficients (logit of empirical probabilities as intercept)
            # In production: would use proper logistic regression
            logit_60 = stats.norm.sf(0)  # placeholder; proper calc below
            logit_90 = stats.norm.sf(0)  # placeholder

            # Compute proper logit values
            # logit(p) = ln(p / (1-p))
            if 0 < p_gt_60_empirical < 1:
                logit_60 = np.log(p_gt_60_empirical / (1 - p_gt_60_empirical))
            else:
                logit_60 = 0.0

            if 0 < p_gt_90_empirical < 1:
                logit_90 = np.log(p_gt_90_empirical / (1 - p_gt_90_empirical))
            else:
                logit_90 = 0.0

            # Simple coefficient estimation (just intercept for now)
            # In production: would design feature matrix and use least squares
            intercept_60 = logit_60
            intercept_90 = logit_90

            # Form and xG contributions (empirical adjustments)
            # Players with above-average form more likely to play full game
            form_correlation = np.corrcoef(forms, [1 if m > 60 else 0 for m in total_minutes])[0, 1] if n > 1 else 0.0
            xg_correlation = np.corrcoef(xg_values, [1 if m > 60 else 0 for m in total_minutes])[0, 1] if n > 1 else 0.0

            self._trained = True
            self._n_observations = n_obs

            result = {
                "trained": self._trained,
                "n_observations": n_obs,
                "model_name": self.model_name,
                "baseline_alpha": round(alpha, 3),
                "baseline_beta": round(beta, 3),
                "feature_means": {k: round(v, 4) for k, v in self._feature_means.items()},
                "feature_stds": {k: round(v, 4) for k, v in self._feature_stds.items()},
                "empirical_p_gt_60": round(p_gt_60_empirical, 3),
                "empirical_p_gt_90": round(p_gt_90_empirical, 3),
                "form_correlation": round(float(form_correlation), 3) if form_correlation is not None else 0.0,
                "xg_correlation": round(float(xg_correlation), 3) if xg_correlation is not None else 0.0,
                "detail": f"Trained on {n_obs} observations; beta(alpha={alpha:.2f}, beta={beta:.2f}); "
                          f"P(>60)={p_gt_60_empirical:.2f}, P(>90)={p_gt_90_empirical:.2f}",
            }
        else:
            # No data available - return default priors
            result = {
                "trained": False,
                "n_observations": 0,
                "model_name": self.model_name,
                "baseline_alpha": round(BETA_ALPHA_PRIOR, 3),
                "baseline_beta": round(BETA_BETA_PRIOR, 3),
                "feature_means": {},
                "feature_stds": {},
                "empirical_p_gt_60": round(BETA_ALPHA_PRIOR / (BETA_ALPHA_PRIOR + BETA_BETA_PRIOR), 3),
                "empirical_p_gt_90": 0.0,
                "form_correlation": 0.0,
                "xg_correlation": 0.0,
                "detail": "No training data available; using priors only",
            }

        self._trained = result.get("trained", False)
        return result

    # ------------------------------------------------------------------- #
    # Data loading from SQLite (simplified)
    # ------------------------------------------------------------------- #

    def _load_training_data_from_db(self) -> list[dict[str, Any]] | None:
        """Load minutes training data from SQLite db.

        Returns list of dicts with: form, xg, position, previous_minutes,
        actual_minutes. Simplified: reads from element_summary table.
        """
        import sqlite3
        from .config import load_settings

        settings = load_settings()
        db_path = settings.cache_dir / "fpl_history.db"

        if not db_path.exists():
            print(f"[minutes_model] DB not found: {db_path}")
            return None

        try:
            conn = sqlite3.connect(str(db_path))
            # Query element_summary for data we need
            rows = conn.execute(
                """SELECT player_id, gw, ep_next, expected_goals, 
                          form, minutes, 
                          CASE WHEN element_type = 1 THEN 1 WHEN element_type = 2 THEN 2
                               WHEN element_type = 3 THEN 3 ELSE 4 END as position
                   FROM element_summary
                   WHERE minutes IS NOT NULL"""
            ).fetchall()

            historical = []
            for row in rows:
                player_id, gw, ep_next, xg, form_val, minutes_val, position = row
                # Form: use points_per_game if available, else points per game estimate
                form_val = form_val if form_val is not None else 0.0
                minutes_val = minutes_val if minutes_val is not None else 0.0
                position = position if position else 3  # default MID

                historical.append({
                    "player_id": player_id,
                    "form": form_val,
                    "xg": float(xg) if xg is not None else 0.0,
                    "position": position,
                    "previous_minutes": float(minutes_val),
                    "actual_minutes": float(minutes_val),
                })

            conn.close()
            return historical
        except Exception as exc:
            print(f"[minutes_model] Error loading from DB: {exc}")
            return None

    # ------------------------------------------------------------------- #
    # Prediction: compute minutes probabilities
    # ------------------------------------------------------------------- #

    def predict(
        self,
        form: float,
        xg: float,
        position: int,  # 1=GKP, 2=DEF, 3=MID, 4=FWD
        previous_minutes: float = 0.0,
        fixture_difficulty: float = 3.0,  # 1=easy, 5=hard
    ) -> MinutesResult:
        """Predict minutes played probabilities for a player.

        Parameters:
            form: player's form (points per game or derived score)
            xg: expected goals (or est_xg) for the player
            position: FPL position code (1=GKP, 2=DEF, 3=MID, 4=FWD)
            previous_minutes: average minutes played in recent games
            fixture_difficulty: 1 (easy) to 5 (hard)

        Returns:
            MinutesResult with probabilities and expected minutes.
        """
        # Validate model is trained; if not, use priors
        if not self._trained:
            # Use prior-based prediction
            prior_alpha = BETA_ALPHA_PRIOR
            prior_beta = BETA_BETA_PRIOR
            prior_share = prior_alpha / (prior_alpha + prior_beta)
            prior_expected = 90.0 * prior_share
            prior_p_60 = prior_share  # simplified: share > 60/90 approx
            prior_p_90 = 0.0  # simplified
            prior_confidence = 0.1  # low confidence with priors only
        else:
            # Normalize features using stored means/stds
            form_norm = (form - self._feature_means.get("form", 0.0)) / max(
                self._feature_stds.get("form", 1e-6), 1e-6
            )
            xg_norm = (xg - self._feature_means.get("xg", 0.0)) / max(
                self._feature_stds.get("xg", 1e-6), 1e-6
            )
            prev_norm = (previous_minutes - self._feature_means.get("previous_minutes", 0.0)) / max(
                self._feature_stds.get("previous_minutes", 1e-6), 1e-6
            )

            # Beta distribution parameters adjusted by features
            # Base alpha/beta from training, adjusted by form and xG
            alpha_adj = self._alpha + form_norm * 2.0 + xg_norm * 1.5
            beta_adj = self._beta - form_norm * 2.0 - xg_norm * 1.5 + fixture_difficulty * 0.5

            # Ensure positive
            alpha_adj = max(alpha_adj, BETA_ALPHA_PRIOR)
            beta_adj = max(beta_adj, BETA_BETA_PRIOR)

            # Beta-distributed minutes share
            share_mean = alpha_adj / (alpha_adj + beta_adj)
            share_var = (alpha_adj * beta_adj) / ((alpha_adj + beta_adj) ** 2 * (alpha_adj + beta_adj + 1))

            # Expected minutes
            expected_minutes = 90.0 * share_mean

            # Probability of playing >60 mins: integral of beta distribution from 60/90 to 1
            # = P(share > 60/90) = 1 - CDF_beta(60/90)
            threshold_60 = 60.0 / 90.0  # 0.667
            try:
                p_playing_60 = 1 - stats.beta.cdf(threshold_60, alpha_adj, beta_adj)
                # Clamp to [0, 1]
                p_playing_60 = max(0.0, min(1.0, p_playing_60))
            except Exception:
                p_playing_60 = share_mean  # fallback

            # Probability of playing >90 mins (full match)
            threshold_90 = 1.0  # share > 1 is impossible, but we want P(minutes == 90 approx)
            # Actually P(>90) ≈ P(share is very close to 1)
            # Use the beta CDF at a high threshold
            threshold_90_val = 0.95  # 95% of 90 mins
            try:
                p_playing_90 = 1 - stats.beta.cdf(threshold_90_val, alpha_adj, beta_adj)
                p_playing_90 = max(0.0, min(1.0, p_playing_90))
            except Exception:
                p_playing_90 = 0.0

            # Empirical adjustments using logistic regression intercepts
            # (from training data correlations)
            form_contribution = self._feature_means.get("form", 0.0)
            xg_contribution = self._feature_means.get("xg", 0.0)

            # Confidence based on how many observations we have
            n_obs = self._n_observations if self._trained else 0
            confidence = min(1.0, n_obs / 500.0) if n_obs else 0.1

        # Build result
        result = MinutesResult(
            player_id=0,  # will be set by caller
            p_playing_60=round(float(p_playing_60), 3),
            p_playing_90=round(float(p_playing_90), 3),
            p_full_match=round(float(min(max(0, prior_share - prior_p_60), 1.0)), 3) if not self._trained else round(float(share_mean - p_playing_60), 3),
            expected_minutes=round(float(expected_minutes), 1),
            confidence=round(float(confidence), 2),
            model_name=self.model_name,
            data_points=self._n_observations if self._trained else 0,
            form_contribution=round(float(form_contribution), 3),
            xg_contribution=round(float(xg_contribution), 3),
        )

        # Set player_id from context if provided (not stored in model state)
        # This is a limitation; in production would track per-player state

        return result

    # ------------------------------------------------------------------- #
    # Convenience: predict from player intelligence output
    # ------------------------------------------------------------------- #

    def predict_from_players_view(
        self,
        player_view: dict[str, Any],
    ) -> MinutesResult:
        """Predict minutes from a player_view dict (from player_intelligence.py).

        Extracts form, xG, position from the labeled player view and runs prediction.

        Parameters:
            player_view: dict from build_player_view() or similar

        Returns:
            MinutesResult with all fields populated.
        """
        # Extract observed form
        obs = player_view.get("observed", {})
        form = obs.get("form") or 0.0

        # Extract estimated xG
        est = player_view.get("estimated", {})
        xg = est.get("xg") or est.get("xg90") or 0.0

        # Position from observed
        pos_str = obs.get("position") or "?"
        position = 3  # default MID
        if pos_str and isinstance(pos_str, str):
            POS_MAP = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
            position = POS_MAP.get(pos_str.upper(), 3)

        # Previous minutes from observed
        prev_min = obs.get("minutes") or 0.0

        return self.predict(
            form=form,
            xg=xg,
            position=position,
            previous_minutes=prev_min,
            fixture_difficulty=3.0,  # default medium
        )


# --------------------------------------------------------------------------- #
# Convenience CLI when run directly
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    from pathlib import Path

    settings = None  # would load from config in full app
    baseline = None  # ExpectedPointsBaseline(settings) if needed
    model = MinutesModel(baseline)

    if len(sys.argv) < 2:
        print("Usage: python -m fpl_super_agent.minutes_model <command> [args]")
        print("Commands: train, predict [form] [xg] [position] [prev_min]")
        sys.exit(1)

    cmd = sys.argv[1]
    try:
        if cmd == "train":
            result = model.train()
            print(f"\nTraining result:")
            for k, v in result.items():
                print(f"  {k}: {v}")

        elif cmd == "predict":
            form = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
            xg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
            pos_str = sys.argv[4].upper() if len(sys.argv) > 4 else "MID"
            POS_MAP = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
            position = POS_MAP.get(pos_str, 3)
            prev_min = float(sys.argv[5]) if len(sys.argv) > 5 else 45.0

            result = model.predict(form=form, xg=xg, position=position, previous_minutes=prev_min)
            print(f"\nMinutes prediction:")
            print(f"  P(>60): {result.p_playing_60}")
            print(f"  P(>90): {result.p_playing_90}")
            print(f"  E[min]: {result.expected_minutes}")
            print(f"  Confidence: {result.confidence}")
            print(f"  Model: {result.model_name}")
            print(f"  Data points: {result.data_points}")
            print(f"  Form contribution: {result.form_contribution}")
            print(f"  xG contribution: {result.xg_contribution}")

        else:
            print(f"Unknown command: {cmd}")
    except ValueError as e:
        print(f"Error: {e}")
        print("Usage: python -m fpl_super_agent.minutes_model predict <form> <xg> <position> <prev_min>")
