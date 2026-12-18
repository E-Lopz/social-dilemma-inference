"""Compare candidate agents on a field of opponents, over several seeds.

    uv run python scripts/compare_designs.py --config configs/compare_designs_ipd.yaml

``sdi/evaluation/compare.py`` says what is computed. The config has the tournament's
``env``, ``noise``, ``n_games`` and ``players``, plus ``seeds``, ``candidates`` (names of
players) and ``groups`` (named lists of opponents). Saves ``results.json`` in
``outputs/compare_designs/<config name>/`` (``results_noise<rate>.json`` with ``--noise``).

To use more cores, run one candidate per process with ``--noise`` and ``--candidate``,
then print all of them together with ``--report``:

    uv run python scripts/compare_designs.py --config C --noise 0 --candidate A
    uv run python scripts/compare_designs.py --config C --report
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml

from sdi.evaluation.compare import Comparison, compare, summary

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
    parser.add_argument(
        "--candidate",
        action="append",
        help="only this candidate (repeat for several); needs --noise",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="print every saved result of the config together, one table per rate",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = args.out / args.config.stem
    if args.report:
        report(out, config)
        return
    if args.candidate:
        if args.noise is None:
            parser.error("--candidate needs --noise")
        config = {**config, "candidates": args.candidate}
    rates = config["noise"] if args.noise is None else [args.noise]
    saved = {"config": config, "results": {}}
    out.mkdir(parents=True, exist_ok=True)
    name = "results.json" if args.noise is None else f"results_noise{args.noise:g}.json"
    if args.candidate:
        tag = re.sub(r"[^\w.+-]", "_", "+".join(args.candidate))  # safe on Windows
        name = name.replace(".json", f"_{tag}.json")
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


def report(out: Path, config: dict) -> None:
    """Join the saved results of every run of a config, by error rate, and print them.
    Runs must share the seeds and the opponents; a candidate saved twice counts once."""
    joined: dict[float, dict] = {}
    for path in sorted(out.glob("results*.json")):
        for noise, r in json.loads(path.read_text())["results"].items():
            into = joined.setdefault(float(noise), {"candidates": [], "payoffs": []})
            if into.setdefault("key", (r["seeds"], r["opponents"])) != (
                r["seeds"],
                r["opponents"],
            ):
                raise ValueError(f"{path.name}: other seeds or opponents than the rest")
            for i, c in enumerate(r["candidates"]):
                if c not in into["candidates"]:
                    into["candidates"].append(c)
                    into["payoffs"].append((np.array(r["payoffs"])[:, i], r["theirs"]))
    for noise in sorted(joined):
        j = joined[noise]
        seeds, opponents = j["key"]
        result = Comparison(
            noise=noise,
            candidates=tuple(j["candidates"]),
            opponents=tuple(opponents),
            seeds=tuple(seeds),
            payoffs=np.stack([p for p, _ in j["payoffs"]], axis=1),
            theirs=np.zeros((len(seeds), len(j["candidates"]), len(opponents))),
        )
        print(summary(result, config["groups"]), flush=True)


if __name__ == "__main__":
    main()
