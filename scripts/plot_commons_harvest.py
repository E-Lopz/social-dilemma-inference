"""Draw the poster figures for Commons Harvest: our method against plain PPO.

matplotlib is not a dependency of the project, so run it with

    uv run --with matplotlib python scripts/plot_commons_harvest.py \
        --evaluations outputs/eval --runs outputs/commons_harvest \
        --methods "Ours (sdi-agent)=sdi_seed*" "PPO, without our term=ppo_seed*" \
        --out outputs/figures/commons_harvest

Every ``--methods`` item is ``LABEL=GLOB``, a glob on run names; the order fixes the colours.
It writes every figure as PDF and PNG, and ``numbers.csv`` with every plotted summary number.
"""

import argparse
from pathlib import Path

from sdi.evaluation.commons_harvest_figures import (
    FIGURES,
    Number,
    load_methods,
    save_figure,
    write_numbers,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--evaluations",
        type=Path,
        nargs="+",
        required=True,
        help="folders of evaluation JSON files",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        required=True,
        help="folder with one folder per training run",
    )
    parser.add_argument(
        "--methods", nargs="+", required=True, help='"LABEL=GLOB" on run names'
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="checkpoint to use (default: each run's last)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/figures/commons_harvest")
    )
    args = parser.parse_args()

    methods = load_methods(args.methods, args.evaluations, args.runs, args.step)
    args.out.mkdir(parents=True, exist_ok=True)
    numbers: list[Number] = []
    for name, draw in FIGURES.items():
        fig = draw(methods, numbers)
        if fig is None:
            print(f"Skipped {name}: no run logs the sdi/cost_meal_* metrics.")
            continue
        for path in save_figure(fig, args.out, name):
            print(path)
    write_numbers(args.out / "numbers.csv", numbers)
    print(args.out / "numbers.csv")


if __name__ == "__main__":
    main()
