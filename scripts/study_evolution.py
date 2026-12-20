"""An evolutionary tournament on a saved round robin: who survives when success breeds?

    uv run python scripts/study_evolution.py --config configs/study_robin_ipd.yaml

The config's candidates and opponents are the same players, so the saved results are a
square table M[i, j], player i's payoff per round against j. A population is a share
x_i of each player. A player's fitness is its payoff against the population,
f = M x, and shares grow with fitness (replicator dynamics, discrete time; Axelrod's
ecological tournament):

    x_i <- x_i (f_i - c) / sum_j x_j (f_j - c),      c = min M - 1 (keeps it positive).

We start from equal shares and from many random mixes, and report the shares at the
end. Then, for each pair, whether a few of one can invade a population of the other:
i invades j if M[i, j] > M[j, j].
"""

import argparse
from pathlib import Path

import numpy as np
from study_fields import REPO, load


def evolve(m: np.ndarray, x: np.ndarray, steps: int) -> np.ndarray:
    shift = m.min() - 1.0
    for _ in range(steps):
        x = x * (m @ x - shift)
        x = x / x.sum()
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--starts", type=int, default=2000)
    parser.add_argument(
        "--without", nargs="*", default=[], help="leave these players out"
    )
    args = parser.parse_args()
    results = load(REPO / "outputs" / "compare_designs" / args.config.stem)
    rng = np.random.default_rng(args.seed)
    for noise, (names, opponents, payoffs) in results.items():
        keep = [n for n in opponents if n in names and n not in args.without]
        rows = [names.index(n) for n in keep]
        cols = [opponents.index(n) for n in keep]
        m = payoffs.mean(axis=0)[np.ix_(rows, cols)]
        k = len(keep)
        width = max(len(n) for n in keep)
        print(f"\naction-error rate {noise:g}: {k} players")
        equal = evolve(m, np.full(k, 1 / k), args.steps)
        starts = rng.dirichlet(np.ones(k), args.starts)
        ends = np.array([evolve(m, x, args.steps) for x in starts])
        wins = np.bincount(ends.argmax(axis=1), minlength=k) / args.starts
        print(f"  {'':<{width}}  vs field  vs self  from equal  mean share  largest in")
        for i in np.argsort(-ends.mean(axis=0)):
            print(
                f"  {keep[i]:<{width}}  {m[i].mean():8.3f} {m[i, i]:8.3f}  {equal[i]:10.1%}"
                f"  {ends[:, i].mean():10.1%}  {wins[i]:10.1%}"
            )
        print(
            "  invasions (a few of the row among many of the column do better than the column does with itself):"
        )
        for i in range(k):
            beats = [keep[j] for j in range(k) if j != i and m[i, j] > m[j, j] + 0.02]
            falls = [keep[j] for j in range(k) if j != i and m[j, i] > m[i, i] + 0.02]
            print(
                f"  {keep[i]:<{width}}  invades {len(beats):2d}; invaded by {len(falls):2d}: {', '.join(falls) or '-'}"
            )


if __name__ == "__main__":
    main()
