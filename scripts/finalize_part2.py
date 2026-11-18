"""Freeze a reviewed Part II candidate OR explicitly evaluate its final period."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument(
        "--evaluate",
        action="store_true",
        help="claim the one-time final-evaluation receipt and read final labels",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    from src.part2_final import freeze_candidate, evaluate_final

    result = (freeze_candidate if args.freeze else evaluate_final)(ROOT, args.run_dir)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
