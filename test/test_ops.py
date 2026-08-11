import argparse
import subprocess
import sys
from pathlib import Path


OPS_TESTS = [
    "add.py",
    "argmax.py",
    "embedding.py",
    "linear.py",
    "rms_norm.py",
    "rope.py",
    "self_attention.py",
    "swiglu.py",
]


def run_test(script_path: Path, device: str, profile: bool):
    cmd = [sys.executable, str(script_path), "--device", device]
    if profile:
        cmd.append("--profile")
    print(f"Running {script_path.name} on {device}")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia", "maca"], type=str)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    ops_dir = root_dir / "test" / "ops"

    for test_name in OPS_TESTS:
        run_test(ops_dir / test_name, args.device, args.profile)

    print("Test passed!")
