"""Print saved study results: candidates in rows, groups or opponents in columns.

uv run python scripts/study_table.py --config configs/study_ipd.yaml
uv run python scripts/study_table.py --config C --opponents --only Base T-min4 --minus Base
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from study_fields import REPO, load


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--opponents", action="store_true", help="one column each")
    parser.add_argument("--minus", help="show differences from this candidate")
    parser.add_argument("--noise", type=float, nargs="*")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results = load(REPO / "outputs" / "compare_designs" / args.config.stem, args.only)
    for noise, (names, opponents, payoffs) in results.items():
        if args.noise and noise not in args.noise:
            continue
        index = {o: j for j, o in enumerate(opponents)}
        if args.opponents:
            columns = {o: [j] for o, j in index.items()}
        else:
            columns = {g: [index[o] for o in m] for g, m in config["groups"].items()}
        columns = {"all": list(range(len(opponents))), **columns}
        per_seed = np.stack(
            [payoffs[:, :, js].mean(axis=2) for js in columns.values()], axis=2
        )  # [seed, candidate, column]
        if args.minus:
            per_seed = per_seed - per_seed[:, [names.index(args.minus)]]
        mean = per_seed.mean(axis=0)
        sd = (
            per_seed.std(axis=0, ddof=1) / np.sqrt(len(per_seed))
            if len(per_seed) > 1
            else 0 * mean
        )
        width = max(len(n) for n in names)
        print(
            f"\naction-error rate {noise:g} ({payoffs.shape[0]} seeds; 'all' has its standard error)"
        )
        if args.opponents:
            for j, col in enumerate(columns):
                print(
                    f"  {col:<14}"
                    + "".join(
                        f"{mean[i, j]:+8.2f}" if args.minus else f"{mean[i, j]:8.2f}"
                        for i in range(len(names))
                    )
                )
            print("  " + " " * 14 + "".join(f"{n[-8:]:>8}" for n in names))
            continue
        print(f"  {'':<{width}}" + "".join(f"{c[:9]:>10}" for c in columns))
        for i, n in enumerate(names):
            cells = "".join(f"{v:10.3f}" for v in mean[i])
            print(f"  {n:<{width}}{cells}   ±{sd[i, 0]:.3f}")


if __name__ == "__main__":
    main()
