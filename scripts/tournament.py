"""Play a round-robin tournament and print its tables, one per action-error rate.

    uv run python scripts/tournament.py --config configs/tournament_ipd.yaml --seed 0

``sdi/evaluation/players.py`` describes the config and ``sdi/evaluation/tournament.py``
how to read a table. Saves ``results.json`` in
``outputs/tournament/<config name>/seed<seed>/``.
"""

import argparse
import json
from pathlib import Path

import yaml

from sdi.evaluation.players import report, run

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "tournament")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results = run(config, args.seed)
    print(report(results))

    saved = {
        "config": config,
        "seed": args.seed,
        "tables": {
            str(noise): {
                "names": result.names,
                "payoffs": result.payoffs.tolist(),
                "sem": result.sem.tolist(),
                "exact": result.exact.tolist(),
                "averages": result.averages.tolist(),
                "notes": result.notes,
            }
            for noise, result in results.items()
        },
    }
    out = args.out / args.config.stem / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
