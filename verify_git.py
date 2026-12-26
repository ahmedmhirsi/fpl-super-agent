#!/usr/bin/env python3
import subprocess
import sys
import os

def run_cmd(cmd, cwd):
    """Run a shell command and return stdout, stderr, returncode."""
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60
    )
    return proc.stdout, proc.stderr, proc.returncode

repo = r"D:\fpl\fpl-super-agent"

print("=" * 60)
print("GIT VERIFICATION FOR FPL SUPER AGENT")
print("=" * 60)

# Check git status
print("\n--- Git status ---")
stdout, stderr, rc = run_cmd(["git", "status"], repo)
print(f"stdout: {stdout}")
print(f"stderr: {stderr}")
print(f"returncode: {rc}")

# Check git log
print("\n--- Git log (last 10) ---")
stdout, stderr, rc = run_cmd(["git", "log", "--oneline", "-10"], repo)
print(f"stdout: {stdout}")
print(f"stderr: {stderr}")
print(f"returncode: {rc}")

# Check branches
print("\n--- Git branch ---")
stdout, stderr, rc = run_cmd(["git", "branch", "-a"], repo)
print(f"stdout: {stdout}")
print(f"stderr: {stderr}")
print(f"returncode: {rc}")

# Check remotes
print("\n--- Git remote ---")
stdout, stderr, rc = run_cmd(["git", "remote", "-v"], repo)
print(f"stdout: {stdout}")
print(f"stderr: {stderr}")
print(f"returncode: {rc}")

# Try to push
print("\n--- Git push origin main ---")
stdout, stderr, rc = run_cmd(["git", "push", "origin", "main"], repo)
print(f"stdout: {stdout}")
print(f"stderr: {stderr}")
print(f"returncode: {rc}")

print("\n" + "=" * 60)
print("VERIFICATION COMPLETE")
print("=" * 60)
