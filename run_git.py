#!/usr/bin/env python3
"""Run git operations for fpl-super-agent."""

import subprocess
import sys
import os

def run_git(args: list[str], cwd: str) -> tuple[str, str, int]:
    """Run a git command and return (stdout, stderr, returncode)."""
    result = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result.stdout, result.stderr, result.returncode


def main():
    repo_dir = r"D:\fpl\fpl-super-agent"
    
    # Initialize git repo
    print("=== Initializing git repo ===")
    stdout, stderr, rc = run_git(["init"], repo_dir)
    print(f"stdout: {stdout}")
    print(f"stderr: {stderr}")
    print(f"returncode: {rc}")
    
    if rc != 0:
        print("FAILED to init git repo")
        sys.exit(1)
    
    # Add remote
    print("\n=== Adding remote origin ===")
    stdout, stderr, rc = run_git(["remote", "add", "origin", "https://github.com/ahmedmhirsi/fpl-super-agent.git"], repo_dir)
    print(f"stdout: {stdout}")
    print(f"stderr: {stderr}")
    print(f"returncode: {rc}")
    
    # Since we can't push without authentication, let's at least add files individually
    # using scoped git add (per the requirements)
    print("\n=== Adding files with scoped git add ===")
    
    # Get list of all files
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
    )
    print(f"git status:\n{result.stdout}")
    
    # Add each file individually (scoped git add)
    files = result.stdout.strip().split("\n") if result.stdout.strip() else []
    for line in files:
        if line.strip():
            # line format: XY filename (XY = status codes)
            parts = line.split()
            if len(parts) >= 2:
                filename = parts[1]
                print(f"  Adding: {filename}")
                stdout, stderr, rc = run_git(["add", filename], repo_dir)
                print(f"    add stdout: {stdout[:100] if stdout else ''}")
                print(f"    add stderr: {stderr[:100] if stderr else ''}")
                print(f"    add returncode: {rc}")
    
    # Try commit
    print("\n=== Creating initial commit ===")
    stdout, stderr, rc = run_git(["commit", "-m", "chore: initial fpl-super-agent scaffold"], repo_dir)
    print(f"stdout: {stdout[:200] if stdout else ''}")
    print(f"stderr: {stderr[:200] if stderr else ''}")
    print(f"returncode: {rc}")
    
    # Try push (will likely fail without auth, but we try)
    print("\n=== Attempting git push ===")
    stdout, stderr, rc = run_git(["push", "-u", "origin", "main"], repo_dir)
    print(f"stdout: {stdout[:300] if stdout else ''}")
    print(f"stderr: {stderr[:300] if stderr else ''}")
    print(f"returncode: {rc}")
    
    if rc != 0:
        print("\nPush failed (expected without GitHub authentication setup).")
        print("The local commit is preserved and will be pushed when auth is available.")
    
    print("\n=== Git operations complete ===")


if __name__ == "__main__":
    main()
