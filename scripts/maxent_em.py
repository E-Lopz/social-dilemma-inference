"""Experiment 1: learn the prior over opponent types by EM (planted data, then the field).

    uv run python scripts/maxent_em.py --config configs/maxent_em.yaml --seed 0

The logic is in `sdi/evaluation/maxent_experiments.py` (plan: docs/plan_maxent_reputation.md,
Sec. 8). Saves its tables and a copy of the config in
`outputs/maxent_reputation/em/<config name>/seed<seed>/`.
"""

import argparse
from pathlib import Path

import yaml

from sdi.evaluation.maxent_experiments import (
    copy_config,
    run_em,
    summarize_em,
)

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--out", type=Path, default=REPO / "outputs" / "maxent_reputation"
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = args.out / "em" / args.config.stem / f"seed{args.seed}"
    result = run_em(config, args.seed, out)
    copy_config(args.config, out)
    print(summarize_em(result))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
