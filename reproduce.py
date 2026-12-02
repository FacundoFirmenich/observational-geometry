#!/usr/bin/env python3
"""Replay the two currently published computational modules."""
import argparse
from pathlib import Path
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh output directory")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    tasks = [
        ("local", ["verification/verify_local_revisions.py", str(out / "local")]),
        ("finite", ["verification/verify_finite_complement.py", "--output-dir", str(out / "finite")]),
    ]
    completed = []
    for name, cmd in tasks:
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        completed.append(name)
    (out / "replay.json").write_text(json.dumps({"completed": completed, "status": "PASS"}, indent=2) + "\n")

if __name__ == "__main__":
    main()
