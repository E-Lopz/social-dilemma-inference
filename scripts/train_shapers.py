"""Train one shaper and save its policy, for the tournaments.

    uv run python scripts/train_shapers.py --config configs/shapers_ipd.yaml --seed 0 --method mixture --noise 0.0

Saves ``outputs/shapers/<config name>/seed<seed>/<method>_noise<noise>.npz``, which the player
kind ``shaper`` reads. ``exact`` sums over every state; the other methods play episodes.

A config with a ``pool`` (configs/shapers_pool4_ipd.yaml) is solved exactly against a learner
drawn evenly from it. A learner is its start, or ``{p: start, eta: rate}`` to give it its
own learning rate. The objective has local optima, so solve from each ``--start``, then
``--method best`` keeps the one with the highest objective:

    uv run python scripts/train_shapers.py --config configs/shapers_pool4_ipd.yaml --seed 0 --method exact --noise 0.0 --start tft
    uv run python scripts/train_shapers.py --config configs/shapers_pool4_ipd.yaml --seed 0 --method best --noise 0.0
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import torch
import yaml

from sdi.agents.fixed import GRIM, TFT, memory_one
from sdi.inference.learner_pool import pool
from sdi.inference.learning_game import learning_game, objective, solve
from sdi.training.experiment import make_env
from sdi.training.shaped import ShapedConfig, train_shaped

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    methods = ["ignore", "exact", "mixture", "ratio", "linear", "best"]
    parser.add_argument("--method", choices=methods, required=True)
    parser.add_argument("--noise", type=float, required=True)
    parser.add_argument(
        "--start", choices=["uniform", "tft", "grim"], help="for a pool"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env = make_env(**config["env"], noise=args.noise)
    folder = REPO / "outputs" / "shapers" / args.config.stem / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.method == "best":
        keep_best(folder, args.noise)
        return
    if "pool" in config:
        solve_pool(config, env, folder, args)
        return
    game = learning_game(env, **config["game"])
    if args.method in ("exact", "ignore"):
        target = game
        if args.method == "ignore":
            target = dataclasses.replace(game, weights=(1.0,))
        pi = solve(target, seed=args.seed, **config["solve"]).pi
    else:
        run = ShapedConfig(estimator=args.method, **config["train"])
        *_, (_, learner) = train_shaped(game, run, args.seed, log_every=10**9)
        pi = learner.policy()
    path = folder / f"{args.method}_noise{args.noise}.npz"
    np.savez(path, pi=pi, next_state=game.next_state)
    print(
        f"{args.method} noise {args.noise}: J {objective(game, pi):.3f}, saved {path}"
    )


def solve_pool(config: dict, env, folder: Path, args) -> None:
    games = []
    for learner in config["pool"].values():
        own = learner if isinstance(learner, dict) else {"p": learner}
        settings = config["game"] | {"eta": own.get("eta", config["game"]["eta"])}
        games.append(learning_game(env, **settings, opponent=memory_one(*own["p"])))
    game = pool(games, np.full(len(games), 1 / len(games)))
    near = {"tft": TFT, "grim": GRIM}
    if args.start in near:
        first = 0.9 * near[args.start][games[0].last] + 0.05
    else:  # from uniform: one update first, then all the episodes from there
        one = dataclasses.replace(game, weights=(0.0, 1.0))
        first = solve(one, seed=args.seed, n_starts=1, iterations=250, tol=1e-6).pi
    best = solve(game, seed=args.seed, first=first, **config["solve"])
    path = folder / f"exact-{args.start}_noise{args.noise}.npz"
    np.savez(path, pi=best.pi, next_state=games[0].next_state, objective=best.value)
    print(
        f"{args.config.stem} from {args.start}: objective {best.value:.3f}, "
        f"converged {best.converged}; its start had {objective(game, first):.3f}"
    )


def keep_best(folder: Path, noise: float) -> None:
    runs = {}
    for path in folder.glob(f"exact-*_noise{noise}.npz"):
        with np.load(path) as saved:
            runs[path.name] = (float(saved["objective"]), dict(saved))
    name = max(runs, key=lambda n: runs[n][0])
    np.savez(folder / f"best_noise{noise}.npz", **runs[name][1])
    print(f"kept {name}:", {n: round(value, 3) for n, (value, _) in runs.items()})


if __name__ == "__main__":
    main()
