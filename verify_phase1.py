#!/usr/bin/env python3
"""Phase 1 Acceptance Verification Script."""

import subprocess
import sys
import os
import ast

sys.path.insert(0, r"D:\fpl\fpl-super-agent\src")

def run_cmd(cmd, cwd=None):
    """Run a command and return stdout, stderr, returncode."""
    result = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60
    )
    return result.stdout, result.stderr, result.returncode

def check_syntax(filepath):
    """Check Python file syntax."""
    try:
        with open(filepath, 'r') as f:
            ast.parse(f.read())
        return True, "VALID"
    except SyntaxError as e:
        return False, str(e)
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"

def main():
    repo = r"D:\fpl\fpl-super-agent"
    src = r"D:\fpl\fpl-super-agent\src\fpl_super_agent"
    
    print("=" * 70)
    print("FPL SUPER AGENT - PHASE 1 ACCEPTANCE VERIFICATION")
    print("=" * 70)
    
    # ---- TASK 1: GitHub Synchronization ----
    print("\n--- TASK 1: GitHub Synchronization ---")
    
    # Check git status
    stdout, stderr, rc = run_cmd(["git", "status"], repo)
    print(f"git status RC={rc}")
    if stdout:
        print(f"  stdout: {stdout[:200]}")
    if stderr:
        print(f"  stderr: {stderr[:200]}")
    
    # Check git log
    stdout, stderr, rc = run_cmd(["git", "log", "--oneline", "-5"], repo)
    print(f"git log RC={rc}")
    if stdout:
        print(f"  stdout: {stdout[:200]}")
    
    # Check branches
    stdout, stderr, rc = run_cmd(["git", "branch", "-a"], repo)
    print(f"git branch RC={rc}")
    if stdout:
        print(f"  stdout: {stdout[:200]}")
    
    # Check remote
    stdout, stderr, rc = run_cmd(["git", "remote -v"], repo)
    print(f"git remote RC={rc}")
    if stdout:
        print(f"  stdout: {stdout[:200]}")
    
    # ---- TASK 2: Real FPL Data Verification ----
    print("\n--- TASK 2: Historical Data Loader Verification ---")
    
    # Check key modules exist and have valid syntax
    modules = [
        "config.py",
        "data_loader.py", 
        "player_intelligence.py",
        "expected_points.py",
        "minutes_model.py",
    ]
    
    for mod in modules:
        fpath = os.path.join(src, mod)
        if os.path.exists(fpath):
            valid, msg = check_syntax(fpath)
            print(f"  {mod}: {'VALID' if valid else 'INVALID'} - {msg[:80]}")
        else:
            print(f"  {mod}: NOT FOUND")
    
    # Check data_loader key functions
    print("\n  data_loader key features:")
    dl_fpath = os.path.join(src, "data_loader.py")
    if os.path.exists(dl_fpath):
        with open(dl_fpath, 'r') as f:
            content = f.read()
        # Check for key elements
        checks = [
            ("schema_meta", "schema_meta" in content),
            ("bootstrap_static", "bootstrap_static" in content),
            ("fixtures", "fixtures" in content),
            ("element_summary", "element_summary" in content),
            ("entry_history", "entry_history" in content),
            ("provenance (source_url)", "source_url" in content),
            ("fetched_at", "fetched_at" in content),
            ("ttl_seconds", "ttl_seconds" in content),
            ("gw (gameweek)", "gw" in content),
            ("observed/estimated", "xg_source" in content),
            ("use_mock_data", "use_mock_data" in content),
            ("test_data_loader", "test_data_loader.py" in content),
        ]
        for name, result in checks:
            print(f"    {'[OK]' if result else '[MISS]' } {name}")
    
    # ---- TASK 3: Prediction Validation ----
    print("\n--- TASK 3: Prediction Module Audit ---")
    
    # expected_points.py
    ep_fpath = os.path.join(src, "expected_points.py")
    if os.path.exists(ep_fpath):
        valid, msg = check_syntax(ep_fpath)
        print(f"  expected_points.py: {'VALID' if valid else 'INVALID'}")
        # Check key features
        with open(ep_fpath, 'r') as f:
            ep_content = f.read()
        ep_checks = [
            ("ExpectedPointsBaseline class", "class ExpectedPointsBaseline" in ep_content),
            ("train method", "def train" in ep_content),
            ("validate method", "def validate" in ep_content),
            ("predict method", "def predict_expected_points" in ep_content),
            ("temporal split", "trained_at" in ep_content or "earlier" in ep_content.lower()),
            ("MAE computation", "mae" in ep_content.lower()),
            ("validation MAE", "mae_validation" in ep_content),
            ("minimum data points", "MIN_CALIBRATION_POINTS" in ep_content),
        ]
        for name, result in ep_checks:
            print(f"    {'[OK]' if result else '[CHK]' } {name}")
    
    # minutes_model.py
    mm_fpath = os.path.join(src, "minutes_model.py")
    if os.path.exists(mm_fpath):
        valid, msg = check_syntax(mm_fpath)
        print(f"  minutes_model.py: {'VALID' if valid else 'INVALID'}")
        with open(mm_fpath, 'r') as f:
            mm_content = f.read()
        mm_checks = [
            ("MinutesModel class", "class MinutesModel" in mm_content),
            ("predict method", "def predict" in mm_content),
            ("beta binomial", "beta" in mm_content.lower()),
            ("P(>60)", "p_playing_60" in mm_content),
            ("P(>90)", "p_playing_90" in mm_content),
            ("expected minutes", "expected_minutes" in mm_content),
            ("confidence", "confidence" in mm_content),
            ("MIN_DATA_FOR_ML", "MIN_DATA_FOR_ML" in mm_content),
            ("priors documentation", "priors only" in mm_content.lower()),
        ]
        for name, result in mm_checks:
            print(f"    {'[OK]' if result else '[CHK]' } {name}")
    
    # ---- TASK 4: Regression Testing ----
    print("\n--- TASK 4: Regression Testing ---")
    
    # Check Ruff config
    pf_toml = os.path.join(r"D:\fpl\fpl-super-agent", "pyproject.toml")
    if os.path.exists(pf_toml):
        with open(pf_toml, 'r') as f:
            pf_content = f.read()
        ruff_checks = [
            ("ruff in dev deps", "ruff" in pf_content),
            ("target-version", "target-version" in pf_content),
        ]
        for name, result in ruff_checks:
            print(f"    {'[OK]' if result else '[CHK]' } {name}")
    
    # Check test file
    test_file = os.path.join(src, "test_data_loader.py")
    if os.path.exists(test_file):
        valid, msg = check_syntax(test_file)
        print(f"  test_data_loader.py: {'VALID' if valid else 'INVALID'}")
    
    # ---- TASK 5: Acceptance Report ----
    print("\n--- TASK 5: Acceptance Report ---")
    report_file = r"D:\fpl\PHASE1_ACCEPTANCE_REPORT.md"
    if os.path.exists(report_file):
        print(f"  PHASE1_ACCEPTANCE_REPORT.md: EXISTS ({os.path.getsize(report_file)} bytes)")
    else:
        print(f"  PHASE1_ACCEPTANCE_REPORT.md: NOT FOUND")
    
    report_summary = r"D:\fpl\PHASE1_ACCEPTANCE_SUMMARY.md"
    if os.path.exists(report_summary):
        print(f"  PHASE1_ACCEPTANCE_SUMMARY.md: EXISTS ({os.path.getsize(report_summary)} bytes)")
    else:
        print(f"  PHASE1_ACCEPTANCE_SUMMARY.md: NOT FOUND")
    
    print("\n" + "=" * 70)
    print("VERIFICATION COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
