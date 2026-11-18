"""Plan, run, or inspect the Part 2 development studies."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STUDIES = ("reference", "windows", "models", "robustness", "opponent")


def _positive_int(value):
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("choose a positive integer") from None
    if parsed < 1:
        raise argparse.ArgumentTypeError("choose a positive integer")
    return parsed


def _study_list(value):
    names = [name.strip() for name in value.split(",")]
    for name in names:
        if name not in STUDIES:
            raise argparse.ArgumentTypeError(f"unknown study {name!r}; choose from {', '.join(STUDIES)}")
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("specify each study at most once")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--doctor", action="store_true", help="inspect the runtime without training")
    mode.add_argument(
        "--plan-only", action="store_true", help="show the planned studies without training"
    )
    parser.add_argument(
        "--profile",
        choices=("debug", "standard", "extended"),
        default="standard",
        help="study budget (default: standard; debug runs a bounded smoke check)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="XGBoost device (default: auto)",
    )
    parser.add_argument(
        "--workers", type=_positive_int, default=1, help="maximum number of workers (default: 1)"
    )
    parser.add_argument("--run-dir", type=Path, help="directory for run outputs")
    parser.add_argument("--no-resume", action="store_true", help="disable checkpoint reuse")
    parser.add_argument(
        "--studies",
        type=_study_list,
        default=",".join(STUDIES),
        help=f"comma-separated studies (default: {','.join(STUDIES)})",
    )
    args = parser.parse_args(argv)
    if args.doctor:
        from src.compute_runtime import inspect_runtime

        print(json.dumps(inspect_runtime(), indent=2))
        return

    from src.part2_pipeline import run_part2

    result = run_part2(
        root=ROOT,
        profile=args.profile,
        device=args.device,
        workers=args.workers,
        resume=not args.no_resume,
        run_dir=args.run_dir,
        studies=args.studies,
        plan_only=args.plan_only,
    )
    if result is not None:
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
