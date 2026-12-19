"""Compare the one model's network with its exact agent on simulated opponents.

uv run python scripts/compare_solvers.py --game prisoners_dilemma --noise 0.025 --seeds 0 1 2
"""

import argparse
import json
from pathlib import Path

import torch

from sdi.agents.crowd import CrowdAgent
from sdi.evaluation.one_model import (
    draw_machines,
    one_model_player,
    one_network_player,
    read_model,
)
from sdi.evaluation.solvers import compare_solvers, play_world
from sdi.inference.machine_worlds import World, make_world
from sdi.inference.machines import named_rules
from sdi.inference.round_game import round_game
from sdi.training.experiment import make_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="configs/one_model.yaml")
    parser.add_argument("--game", required=True)
    parser.add_argument("--noise", type=float, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--run", default="outputs/one_model")
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--play-seed", type=int, default=1000)
    args = parser.parse_args()

    torch.set_num_threads(4)
    model = read_model(args.model)
    env = make_env(**model["games"][args.game], noise=args.noise)
    game = round_game(env, min_noise=model["min_noise"])
    machines = draw_machines(game, model)

    def world(seed: int) -> World:
        return make_world(
            env,
            game,
            machines,
            hazard=model["hazard"],
            noise=max(args.noise, model["min_noise"]),
            device="cpu",
            seed=seed,
        )

    exact = one_model_player("exact", env, {}, model=args.model).make()
    folder = Path(args.run) / args.game
    for name in ("AllC", "AllD", "TFT"):
        simple = CrowdAgent(env, named_rules(game, [name]))
        paid = play_world(
            world(args.play_seed),
            simple,
            args.games,
            50,
            args.play_seed,
            lambda *_: None,
        )
        print(args.game, args.noise, name, f"payoff={paid:.4f}", flush=True)
    for seed in args.seeds:
        network = one_network_player("net", env, {}, run=str(folder), seed=seed).make()
        result = compare_solvers(
            world, exact, network, batch=args.games, seed=args.play_seed
        )
        out = folder / f"noise{args.noise:g}" / f"seed{seed}_vs_exact.json"
        out.write_text(json.dumps(result, indent=1))
        shown = " ".join(f"{k}={v:.4f}" for k, v in result.items())
        print(args.game, args.noise, "seed", seed, shown, flush=True)


if __name__ == "__main__":
    main()
