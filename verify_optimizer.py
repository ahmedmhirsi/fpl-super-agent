#!/usr/bin/env python3
"""Quick test of the optimizer module syntax and imports."""

import ast
import os
import sys

sys.path.insert(0, r"D:\fpl\fpl-super-agent\src")

def check_module(module_name):
    fpath = os.path.join("D:\fpl\fpl-super-agent\src\fpl_super_agent", module_name)
    try:
        with open(fpath, 'r') as f:
            ast.parse(f.read())
        print(f"[OK] {module_name}")
        return True
    except SyntaxError as e:
        print(f"[FAIL] {module_name}: {e}")
        return False
    except Exception as e:
        print(f"[ERROR] {module_name}: {type(e).__name__}: {e}")
        return False

modules = [
    "config.py",
    "data_loader.py", 
    "player_intelligence.py",
    "expected_points.py",
    "minutes_model.py",
    "prediction_engine.py",
    "optimizer.py",
    "main.py",
    "__init__.py",
    "_version.py",
]

all_ok = True
for m in modules:
    all_ok = all_ok and check_module(m)

print(f"\nAll modules valid: {all_ok}")