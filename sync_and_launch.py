import subprocess
import sys

# Step 1: uv sync
print("=== Running uv sync ===")
result = subprocess.run(
    [sys.executable, '-m', 'pip', 'install', 'uv'],
    capture_output=True, text=True, timeout=60000
)
print('pip install uv:', result.returncode)

# Step 2: Change to fpl-assistant and run uv sync
print("\n=== Running uv sync in fpl-assistant ===")
result2 = subprocess.run(
    ['cmd', '/c', 'cd D:\\fpl\\fpl-assistant && uv sync'],
    capture_output=True, text=True, timeout=120000
)
print('stdout:', result2.stdout[:3000] if result2.stdout else '')
print('stderr:', result2.stderr[:3000] if result2.stderr else '')
print('returncode:', result2.returncode)

# Step 3: Start MCP server
print("\n=== Starting MCP server ===")
result3 = subprocess.run(
    ['cmd', '/c', 'cd D:\\fpl\\fpl-assistant && uv run fpl-assistant-mcp --transport streamable-http --port 8765'],
    capture_output=True, text=True, timeout=30000
)
print('stdout:', result3.stdout[:3000] if result3.stdout else '')
print('stderr:', result3.stderr[:3000] if result3.stderr else '')
print('returncode:', result3.returncode)
