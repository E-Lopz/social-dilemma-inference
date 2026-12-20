"""How much does a ranking depend on the field of opponents we chose?

    uv run python scripts/study_fields.py --config configs/final_ipd.yaml --seed 0

From saved ``compare_designs.py`` results (no games are played). A field is a weight on
every opponent; a design's score in it is the weighted mean of its scores. We draw many
fields at random, weights ~ Dirichlet(concentration): 1 is uniform over all fields, a
small value makes fields where a few opponents dominate. For each design we report how
often it is the best, and its mean and worst shortfall from the best design of each
field. Then each group of the config as a field of its own, and each design's worst
single opponent against every other design.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]


def load(folder: Path, only: list[str] | None = None) -> dict[float, tuple]:
    """``{noise: (candidates, opponents, payoffs[seed, candidate, opponent])}`` from
    every saved file of a config."""
    joined: dict[float, dict] = {}
    for path in sorted(folder.glob("results*.json")):
        for noise, r in json.loads(path.read_text())["results"].items():
            into = joined.setdefault(float(noise), {"c": [], "p": [], "o": None})
            if into["o"] not in (None, r["opponents"]):
                raise ValueError(f"{path.name}: other opponents than the rest")
            into["o"] = r["opponents"]
            for i, c in enumerate(r["candidates"]):
                if c not in into["c"] and (only is None or c in only):
                    into["c"].append(c)
                    into["p"].append(np.array(r["payoffs"])[:, i])
    return {
        n: (j["c"], j["o"], np.stack(j["p"], axis=1)) for n, j in sorted(joined.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fields", type=int, default=20000)
    parser.add_argument("--only", nargs="*", help="only these candidates")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results = load(REPO / "outputs" / "compare_designs" / args.config.stem, args.only)
    rng = np.random.default_rng(args.seed)
    for noise, (names, opponents, payoffs) in results.items():
        mean = payoffs.mean(axis=0)  # [candidate, opponent]
        width = max(len(n) for n in names)
        print(f"\naction-error rate {noise:g}: {len(opponents)} opponents")
        for concentration in (1.0, 0.2):
            w = rng.dirichlet(np.full(len(opponents), concentration), args.fields)
            scores = w @ mean.T  # [field, candidate]
            short = scores.max(axis=1, keepdims=True) - scores
            best = np.bincount(scores.argmax(axis=1), minlength=len(names))
            print(f"  random fields, Dirichlet({concentration:g}):")
            print(f"  {'':<{width}}  best in   mean short   worst short")
            for i, n in enumerate(names):
                print(
                    f"  {n:<{width}}  {best[i] / args.fields:7.1%}"
                    f"   {short[:, i].mean():9.3f}   {short[:, i].max():10.3f}"
                )
        print("  each group as the whole field (score, * the best):")
        print(f"  {'':<{width}}" + "".join(f"{g[:11]:>12}" for g in config["groups"]))
        index = {o: j for j, o in enumerate(opponents)}
        table = np.stack(
            [
                mean[:, [index[o] for o in g]].mean(axis=1)
                for g in config["groups"].values()
            ],
            axis=1,
        )
        for i, n in enumerate(names):
            cells = "".join(
                f"{v:>11.3f}{'*' if v == table[:, j].max() else ' '}"
                for j, v in enumerate(table[i])
            )
            print(f"  {n:<{width}}{cells}")
        print(
            "  worst single opponent (row minus column, the opponent where it is lowest):"
        )
        for i, a in enumerate(names):
            cells = []
            for k, b in enumerate(names):
                if k == i:
                    continue
                d = mean[i] - mean[k]
                cells.append(f"{b}: {d.min():+.2f} ({opponents[d.argmin()]})")
            print(f"  {a:<{width}}  " + "; ".join(cells))


if __name__ == "__main__":
    main()
