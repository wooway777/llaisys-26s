"""Run all op test scripts under test/ops and report a summary.

Usage:
    python test/test_ops.py [--device cpu|nvidia] [--profile]
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OPS_DIR = Path(__file__).resolve().parent / "ops"


def main():
    parser = argparse.ArgumentParser(description="Run all tests under test/ops")
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia"], type=str)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    scripts = sorted(p for p in OPS_DIR.glob("*.py") if p.name != "__init__.py")
    if not scripts:
        print("No test scripts found in", OPS_DIR)
        return 1

    failed = []
    for script in scripts:
        cmd = [sys.executable, str(script), "--device", args.device]
        if args.profile:
            cmd.append("--profile")
        print(f"\n===== Running {script.name} =====", flush=True)
        result = subprocess.run(cmd, cwd=REPO_ROOT)
        if result.returncode != 0:
            failed.append(script.name)

    print("\n===== Summary =====")
    print(f"Passed: {len(scripts) - len(failed)}/{len(scripts)}")
    if failed:
        print("Failed:", ", ".join(failed))
        return 1
    print("All op tests passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
