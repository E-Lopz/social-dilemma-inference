"""Draw the Commons Harvest figures in NeurIPS style, one plot per file.

matplotlib is not a dependency of the project, so run it with

    uv run --with matplotlib python scripts/plot_commons_harvest_paper.py \
        --evaluations outputs/eval --runs outputs/commons_harvest --step 34000 \
        --methods "Ours, β=100=f6_q2_b100_seed*" "AdAlign=adalign_seed*" "PPO=v*_b0_seed*" \
        --out outputs/figures/commons_harvest_paper

Every ``--methods`` item is ``LABEL=GLOB``, a glob on run names; the order fixes the colours.
It writes every figure as PDF and PNG, and ``numbers.csv`` with every plotted number.
"""

import argparse
from pathlib import Path

from sdi.evaluation.commons_harvest_figures import load_methods, write_numbers
from sdi.evaluation.commons_harvest_paper_figures import draw_all, save


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--evaluations", type=Path, nargs="+", required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/figures/commons_harvest_paper")
    )
    args = parser.parse_args()

    methods = load_methods(args.methods, args.evaluations, args.runs, args.step)
    args.out.mkdir(parents=True, exist_ok=True)
    figures, numbers = draw_all(methods)
    for name, fig in figures.items():
        for path in save(fig, args.out, name):
            print(path)
    write_numbers(args.out / "numbers.csv", numbers)
    print(args.out / "numbers.csv")


if __name__ == "__main__":
    main()
