"""Train the one model's network on one game.

uv run python scripts/train_one_network.py --game prisoners_dilemma --noise 0.025 --seed 0
"""

import argparse
import json
import time
from pathlib import Path

import torch

from sdi.agents.one_network import save
from sdi.evaluation.one_model import draw_machines, read_model
from sdi.inference.machine_worlds import make_world
from sdi.inference.round_game import round_game
from sdi.training.experiment import make_env
from sdi.training.one_network import Recipe, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="configs/one_model.yaml")
    parser.add_argument("--game", required=True)
    parser.add_argument("--noise", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--moves",
        action="store_true",
        help="learn every move of the Coin Game, not one choice per coin",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--memory",
        type=float,
        default=1.0,
        help="share of the GPU's memory it may keep, so that several fit side by side",
    )
    parser.add_argument("--out", default="outputs/one_model")
    parser.add_argument(
        "--set", nargs="*", default=[], help="recipe changes, key=value"
    )
    args = parser.parse_args()

    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory)
    torch.set_num_threads(4)
    model = read_model(args.model)
    changes = {k: json.loads(v) for k, v in (s.split("=") for s in args.set)}
    recipe = Recipe(**(model["train"] | changes))
    env = make_env(**model["games"][args.game], noise=args.noise)
    game = round_game(env, min_noise=model["min_noise"])
    world, play = (
        make_world(
            env,
            game,
            draw_machines(game, model),
            hazard=model["hazard"],
            noise=max(args.noise, model["min_noise"]),
            device=device,
            seed=args.seed,
            moves=args.moves,
        )
        for device in (args.device, "cpu")
    )
    # The temperature is for one choice. A move is a part of one.
    alpha = model["alpha"] * game.payoff_range / (game.steps if args.moves else 1)
    folder = Path(args.out) / args.game / f"noise{args.noise:g}"
    began, rows = time.time(), []

    def log(row: dict) -> None:
        rows.append(row | {"seconds": round(time.time() - began)})
        print(rows[-1], flush=True)

    network = train(world, recipe, play=play, alpha=alpha, seed=args.seed, log=log)
    save(network, folder / f"seed{args.seed}.pt", alpha=alpha)
    (folder / f"seed{args.seed}.json").write_text(json.dumps(rows, indent=1))
    print("saved", folder, "peak MB", torch.cuda.max_memory_allocated() >> 20)


if __name__ == "__main__":
    main()
