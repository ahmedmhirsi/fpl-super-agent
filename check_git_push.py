#!/usr/bin/env python3
"""Check GitHub push capability."""

import subprocess
import sys
import os

def run_cmd(cmd, cwd):
    result = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30
    )
    return result.stdout.strip(), result.stderr.strip(), result.returncode

repo = r"D:\fpl\fpl-super-agent"

print("=" * 50)
print("GIT PUSH CAPABILITY CHECK")
print("=" * 50)

# Check remote
stdout, stderr, rc = run_cmd(["git", "remote -v"], repo)
print(f"\nRemote URLs:")
print(f"  stdout: {stdout[:200] if stdout else 'empty'}")
print(f"  stderr: {stderr[:200] if stderr else 'empty'}")
print(f"  returncode: {rc}")

# Try fetch first
stdout, stderr, rc = run_cmd(["git", "fetch", "origin"], repo)
print(f"\nFetch status: RC={rc}")
if rc == 0:
    print("  Fetch succeeded")
else:
    print(f"  Fetch failed: {stderr[:100]}")

# Try pull
stdout, stderr, rc = run_cmd(["git", "pull", "origin", "main"], repo)
print(f"\nPull status: RC={rc}")
if rc == 0:
    print("  Pull succeeded")
    print(f"  Latest: {stdout[:100] if stdout else ''}")
else:
    print(f"  Pull failed: {stderr[:100]}")

# Try push
stdout, stderr, rc = run_cmd(["git", "push", "origin", "main"], repo)
print(f"\nPush status: RC={rc}")
if rc == 0:
    print("  Push succeeded! Ready for implementation.")
else:
    print(f"  Push blocked: {stderr[:200]}")
    print("\nTo enable pushes:")
    print("  1. Generate GitHub SSH key: ssh-keygen -t ed25519 -C 'your_email@example.com'")
    print("  2. Add key to ssh-agent: eval $(ssh-agent) && ssh-add ~/.ssh/id_ed25519")
    print("  3. Add key to GitHub: Settings → SSH and GPG keys → New SSH key")
    print("  4. Or use PAT: Settings → Developer settings → Personal access tokens → Generate token")
