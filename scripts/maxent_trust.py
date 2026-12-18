"""Experiment 3: sweep the trust kappa and choose kappa* (labelled tuned).

    uv run python scripts/maxent_trust.py --config configs/maxent_trust.yaml --seed 0

The logic is in `sdi/evaluation/maxent_experiments.py` (plan: docs/plan_maxent_reputation.md,
Sec. 8). Saves its tables and a copy of the config in
`outputs/maxent_reputation/trust/<config name>/seed<seed>/`.
"""

import argparse
from pathlib import Path

import yaml

from sdi.evaluation.maxent_experiments import (
    copy_config,
    run_trust,
    summarize_trust,
)
from sdi.evaluation.seeds import with_seed

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--out", type=Path, default=REPO / "outputs" / "maxent_reputation"
    )
    args = parser.parse_args()

    config = with_seed(
        yaml.safe_load(args.config.read_text(encoding="utf-8")), args.seed
    )  # {seed} in a path
    out = args.out / "trust" / args.config.stem / f"seed{args.seed}"
    result = run_trust(config, args.seed, out)
    copy_config(args.config, out)
    print(summarize_trust(result))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
