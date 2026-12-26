#!/usr/bin/env python3
"""Verify the complete project state for Phase 2 start."""

import os
import ast

src = r"D:\fpl\fpl-super-agent\src\fpl_super_agent"
root = r"D:\fpl\fpl-super-agent"

print("=" * 70)
print("PROJECT STATE VERIFICATION FOR PHASE 2")
print("=" * 70)

# Check all Python files exist and have valid syntax
python_files = []
for root_dir, dirs, files in os.walk(src):
    for f in files:
        if f.endswith('.py'):
            python_files.append(os.path.join(root_dir, f))

print(f"\nPython files found: {len(python_files)}")

syntax_ok = True
for fpath in python_files:
    try:
        with open(fpath, 'r') as f:
            ast.parse(f.read())
        print(f"[OK] {os.path.relpath(fpath, src)}")
    except SyntaxError as e:
        print(f"[FAIL] {os.path.relpath(fpath, src)}: {e}")
        syntax_ok = False
    except Exception as e:
        print(f"[ERROR] {os.path.relpath(fpath, src)}: {type(e).__name__}: {e}")
        syntax_ok = False

# Check key modules are present
key_modules = [
    "config.py",
    "data_loader.py",
    "player_intelligence.py",
    "expected_points.py",
    "minutes_model.py",
    "prediction_engine.py",
    "main.py",
]

print(f"\nKey modules present: ")
for mod in key_modules:
    fpath = os.path.join(src, mod)
    if os.path.exists(fpath):
        print(f"  [OK] {mod}")
    else:
        print(f"  [MISSING] {mod}")
        syntax_ok = False

# Check project root files
root_files = [f for f in os.listdir(root) if os.path.isfile(os.path.join(root, f))]
print(f"\nProject root files: {len(root_files)}")
for f in sorted(root_files):
    size = os.path.getsize(os.path.join(root, f))
    print(f"  [FILE] {f} ({size} bytes)")

# Check Pyproject.toml
print(f"\npyproject.toml present: {os.path.exists(os.path.join(root, 'pyproject.toml'))}")

# Summary
print(f"\n{'=' * 70}")
print(f"SYNTAX VALIDATION: {'PASS' if syntax_ok else 'FAIL'}")
print(f"{'=' * 70}")
