"""Compare candidate agents on a field of opponents, over several seeds.

    uv run python scripts/compare_designs.py --config configs/compare_designs_ipd.yaml

``sdi/evaluation/compare.py`` says what is computed. The config has the tournament's
``env``, ``noise``, ``n_games`` and ``players``, plus ``seeds``, ``candidates`` (names of
players) and ``groups`` (named lists of opponents). Saves ``results.json`` in
``outputs/compare_designs/<config name>/`` (``results_noise<rate>.json`` with ``--noise``).
"""

import argparse
import json
from pathlib import Path

import yaml

from sdi.evaluation.compare import compare, summary

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=REPO / "outputs" / "compare_designs"
    )
    parser.add_argument(
        "--noise",
        type=float,
        help="only this error rate of the config (to run in parallel)",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rates = config["noise"] if args.noise is None else [args.noise]
    saved = {"config": config, "results": {}}
    out = args.out / args.config.stem
    out.mkdir(parents=True, exist_ok=True)
    name = "results.json" if args.noise is None else f"results_noise{args.noise:g}.json"
    for noise in rates:
        result = compare(config, noise)
        print(summary(result, config["groups"]), flush=True)
        saved["results"][str(noise)] = {
            "candidates": result.candidates,
            "opponents": result.opponents,
            "seeds": result.seeds,
            "payoffs": result.payoffs.tolist(),
            "theirs": result.theirs.tolist(),
        }
        # Saved after every error rate, so a long run keeps what it has done.
        (out / name).write_text(json.dumps(saved, indent=2) + "\n")


if __name__ == "__main__":
    main()
