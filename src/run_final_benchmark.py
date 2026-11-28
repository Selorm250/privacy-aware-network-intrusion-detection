"""Opt-in replay of the 18 final benchmark runs; outputs stay in ignored paths."""
import argparse
import os
from pathlib import Path
import runpy

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-runs", type=int, default=None, help="Maximum new experiments to execute")
    p.add_argument("--run", action="store_true", help="Explicitly allow model training")
    args = p.parse_args()
    if not args.run:
        p.error("Training is optional. Pass --run to start; use verify_saved_results.py to check existing results without training.")
    if args.max_runs is not None and args.max_runs < 1:
        p.error("--max-runs must be positive")
    root = Path(__file__).resolve().parents[1]
    os.environ["IDS_PROJECT_ROOT"] = str(root)
    env = runpy.run_path(str(root / "src/final_benchmark_engine.py"))
    env["run_benchmark"](max_runs=args.max_runs)
