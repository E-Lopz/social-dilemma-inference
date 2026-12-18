"""Experiment 5: tabular learners trained against the max-ent reputation agent and others.

    uv run python scripts/maxent_vs_learners.py --config configs/maxent_vs_learners.yaml --seed 0

The run seeds are ``--seed`` plus each entry of the config's ``seeds``. Saves
``curves.csv`` (per logged iteration), ``final.csv`` (exact final returns),
``results.json`` and ``config.yaml`` in
``outputs/maxent_reputation/vs_learners/<config name>/seed<seed>/``.
See ``sdi/evaluation/maxent_dynamics.py``.
"""

import argparse
from pathlib import Path

import yaml

from sdi.evaluation.maxent_dynamics import (
    learner_rows,
    learner_table,
    save_json,
    save_rows,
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
    runs = learner_table(config, args.seed)
    curves, finals = learner_rows(runs)
    out = args.out / "vs_learners" / args.config.stem / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    save_rows(curves, out / "curves.csv")
    save_rows(finals, out / "final.csv")
    save_json(
        {"seed": args.seed, "final": finals, "curves": curves}, out / "results.json"
    )

    print(
        f"{'learner':12s} {'partner':9s} {'seed':>4s} {'ret learner':>11s} {'ret partner':>11s}  P(C) per obs"
    )
    for r in finals:
        pc = " ".join(f"{r[f'p_coop_obs{o}']:.2f}" for o in range(5))
        print(
            f"{r['learner']:12s} {r['partner']:9s} {r['seed']:4d} "
            f"{r['return_learner']:11.3f} {r['return_partner']:11.3f}  {pc}"
        )
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
