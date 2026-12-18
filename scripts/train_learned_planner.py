"""Train the learned filter and planner on samples of an exact planner's model.

    uv run python scripts/train_learned_planner.py --config configs/learned_ipd.yaml \\
        --variant base --noise 0.025 --seed 0

``sdi/training/learned_planner.py`` has the losses. The config names the game, the
planner whose model is sampled (``model``, one of its ``players``), the training settings
(``train``) and named changes to them (``variants``). ``--check`` compares the result with exact inference at every
history, for a game short enough to enumerate. Saves ``model.pt`` and ``log.json``
in ``outputs/learned_planner/<config name>/<variant>/noise<rate>/seed<seed>/``.
"""

import argparse
import json
import time
from pathlib import Path

import yaml

from sdi.agents.learned_planner import save
from sdi.evaluation.learned import exact_check, model_world
from sdi.inference.type_world import TypeWorld
from sdi.training.learned_planner import LearnedPlannerConfig, train

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--noise", type=float, required=True, help="action-error rate")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare with exact inference at every history (short games only)",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO / "outputs" / "learned_planner"
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.variant not in config["variants"]:
        parser.error(f"unknown variant; the config has {list(config['variants'])}")
    settings = LearnedPlannerConfig(
        **{**config["train"], **config["variants"][args.variant]}
    )
    world = model_world(config, args.noise)
    start = time.time()
    network, log = train(
        world, settings, args.seed, log_every=args.log_every, device=args.device
    )
    out = (
        args.out
        / args.config.stem
        / args.variant
        / f"noise{args.noise:g}"
        / f"seed{args.seed}"
    )
    save(network, out / "model.pt", alpha=settings.alpha)
    record = {
        "settings": settings.to_dict(),
        "noise": args.noise,
        "seed": args.seed,
        "seconds": time.time() - start,
        "log": log,
    }
    if args.check:
        if not isinstance(world, TypeWorld):
            raise SystemExit("--check needs an exact planner: matrix games only")
        record["check"] = exact_check(world.planner, network, settings.alpha)
        for row in record["check"]:
            print({k: round(v, 4) for k, v in row.items()})
    (out / "log.json").write_text(json.dumps(record, indent=2) + "\n")
    last = log[-1] if log else {}
    print(f"{out}: {time.time() - start:.0f}s {last}")


if __name__ == "__main__":
    main()
