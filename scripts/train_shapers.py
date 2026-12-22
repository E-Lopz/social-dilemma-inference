"""Train one shaper and save its policy, for the tournaments.

    uv run python scripts/train_shapers.py --config configs/shapers_ipd.yaml --seed 0 --method linear --noise 0.0

Saves ``outputs/shapers/<config name>/seed<seed>/<method>_noise<noise>.npz``, which the player
kind ``shaper`` reads. ``exact`` sums over every state, ``linear`` is first order from played episodes.
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import torch
import yaml

from sdi.agents.fixed import TFT
from sdi.inference.learning_game import learning_game, objective, solve
from sdi.training.experiment import make_env
from sdi.training.shaped import ShapedConfig, train_shaped

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    methods = ["ignore", "exact", "linear", "eq7"]
    parser.add_argument("--method", choices=methods, required=True)
    parser.add_argument("--noise", type=float, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env = make_env(**config["env"], noise=args.noise)
    folder = REPO / "outputs" / "shapers" / args.config.stem / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    game = learning_game(env, **config["game"])
    if args.method in ("exact", "ignore"):
        target = game
        if args.method == "ignore":
            target = dataclasses.replace(game, weights=(1.0,))
        # solve: {start: tft} begins the climb near TFT instead of at uniform.
        options = dict(config["solve"])
        if options.pop("start", "uniform") == "tft":
            options["first"] = 0.9 * TFT[game.last] + 0.05
        best = solve(target, seed=args.seed, **options)
        pi = best.pi
        print(f"{args.method}: converged {best.converged}")
    else:
        terms = "q2" if args.method == "eq7" else "all"
        run = ShapedConfig(**config["train"], terms=terms)
        *_, (_, learner) = train_shaped(game, run, args.seed, log_every=10**9)
        pi = learner.policy()
    path = folder / f"{args.method}_noise{args.noise}.npz"
    np.savez(path, pi=pi, next_state=game.next_state)
    print(
        f"{args.method} noise {args.noise}: J {objective(game, pi):.3f}, saved {path}"
    )


if __name__ == "__main__":
    main()
