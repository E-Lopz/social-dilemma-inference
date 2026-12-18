"""Mean +- standard error over seeds of the max-ent reputation experiments.

    uv run python scripts/maxent_seeds_summary.py --config configs/maxent_seeds_summary.yaml

Reads the per-seed outputs that the config names and prints tables as markdown. The
logic is in ``sdi/evaluation/seeds_summary.py``. With ``--out`` it also saves the text.
"""

import argparse
from pathlib import Path

import yaml

from sdi.evaluation.seeds_summary import summarize

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    text = summarize(config, REPO)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
