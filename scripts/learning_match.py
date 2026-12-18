"""Matches against learning opponents (docs/plan_learning_opponent.md)."""

import argparse
from pathlib import Path

import yaml

from sdi.evaluation.learning_match import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--agents", default=None, help="comma-separated subset of the config's agents"
    )
    parser.add_argument("--out", default="outputs/learning_match")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    agents = args.agents.split(",") if args.agents else None
    run(cfg, args.seed, Path(args.out) / f"seed{args.seed}", agents)


if __name__ == "__main__":
    main()
