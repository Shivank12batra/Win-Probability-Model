#!/usr/bin/env python3
"""Run one experiment through the harness.

    python3 scripts/run_experiment.py --id ladder-state --structure B --features state
    python3 scripts/run_experiment.py --id struct --structure B,C --features state+elo
"""

from __future__ import annotations

import argparse

from wpm.harness.run import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True)
    parser.add_argument("--structure", default="B", help="comma list of A,B,C,D")
    parser.add_argument("--features", required=True, help="e.g. state+elo+evidence")
    parser.add_argument("--seeds", default=None, help="comma list; default 0,1,2")
    parser.add_argument("--folds", default=None, help="comma list; default 2023,2024,2025")
    args = parser.parse_args()
    run(
        args.id,
        args.structure.split(","),
        args.features,
        seeds=[int(s) for s in args.seeds.split(",")] if args.seeds else None,
        folds=[int(s) for s in args.folds.split(",")] if args.folds else None,
    )


if __name__ == "__main__":
    main()
