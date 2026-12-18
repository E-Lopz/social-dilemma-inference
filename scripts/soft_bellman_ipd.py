"""Compare exact and variational soft Bellman backups on the IPD against fixed opponents.

For every noise level, opponent, temperature alpha and method (exact, variational) it
computes our policy by a soft Bellman backup, then plays that policy against the
opponent. It reports what the method expects to get (``v[0, START]``), what the policy
really gets in soft return and in plain return, and how much it cooperates. Exact
inference is optimistic: it also assumes the opponent's moves and the noise go our way,
so its expectation can be higher than what the policy gets.

uv run python scripts/soft_bellman_ipd.py --config configs/soft_bellman_ipd.yaml

The computation is exact and deterministic, so it takes no seed. One table per noise
level is printed, and all rows are saved to
``outputs/soft_bellman_ipd/<config name>/results.csv``.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from sdi.agents import fixed
from sdi.envs.iterated import START
from sdi.inference.soft_bellman import soft_backup, soft_return, state_distribution
from sdi.training.experiment import OUTPUTS, make_env

COOPERATE = 0
METHODS = ["exact", "variational"]
COLUMNS = [
    "noise",
    "opponent",
    "alpha",
    "method",
    "expects",
    "gets_soft",
    "gets_return",
    "coop_rate",
    "p_c_first",
    "p_c_last_on_path",
]


def row(env, opponent, alpha: float, method: str) -> dict:
    """The measurements for one backup. ``coop_rate`` is how often we intend C on path."""
    backup = soft_backup(env, opponent, alpha, method)
    d = state_distribution(env, backup.policy, opponent)
    p_c = backup.policy[:, :, COOPERATE]  # (T, S)
    last = env.n_rounds - 1
    return {
        "expects": backup.v[0, START],
        "gets_soft": soft_return(env, backup.policy, opponent, alpha),
        "gets_return": env.expected_returns(backup.policy, opponent)[0],
        "coop_rate": np.mean(np.sum(d[:-1] * p_c, axis=1)),
        "p_c_first": p_c[0, START],
        "p_c_last_on_path": np.sum(d[last] * p_c[last]),
    }


def print_table(rows: list[dict]) -> None:
    columns = COLUMNS[1:]
    cells = [
        [f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in columns]
        for r in rows
    ]
    widths = [max(len(c), *(len(x[i]) for x in cells)) for i, c in enumerate(columns)]
    print("  ".join(c.rjust(w) for c, w in zip(columns, widths, strict=True)))
    for x in cells:
        print("  ".join(v.rjust(w) for v, w in zip(x, widths, strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())

    all_rows = []
    for noise in config["noises"]:
        env = make_env(**config["env"], noise=noise)
        rows = []
        for name in config["opponents"]:
            opponent = getattr(fixed, name)
            for alpha in config["alphas"]:
                for method in METHODS:
                    measured = row(env, opponent, alpha, method)
                    rows.append(
                        {
                            "noise": noise,
                            "opponent": name,
                            "alpha": alpha,
                            "method": method,
                            **{k: float(v) for k, v in measured.items()},
                        }
                    )
        print(f"\nnoise = {noise}")
        print_table(rows)
        all_rows += rows

    out = OUTPUTS / "soft_bellman_ipd" / args.config.stem
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)
    print("\nsaved to", out / "results.csv")
