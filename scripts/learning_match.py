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
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=None,
        help="matches per cell; overrides the config",
    )
    parser.add_argument(
        "--learners",
        default=None,
        help="comma-separated subset of the config's `learners` (to split a run)",
    )
    parser.add_argument("--out", default="outputs/learning_match")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.n_seeds is not None:
        cfg["n_seeds"] = args.n_seeds
    if args.learners:
        keep = args.learners.split(",")
        cfg["learners"] = {k: v for k, v in cfg["learners"].items() if k in keep}
        cfg["results_suffix"] = "_" + "_".join(keep)
        cfg["learner_starts"] = {}  # no max-ent cells in a split run
    agents = args.agents.split(",") if args.agents else None
    run(cfg, args.seed, Path(args.out) / f"seed{args.seed}", agents)


if __name__ == "__main__":
    main()
