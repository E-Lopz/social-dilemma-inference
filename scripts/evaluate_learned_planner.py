"""Score trained networks inside the model they were trained on.

    uv run python scripts/evaluate_learned_planner.py --config configs/learned_ipd.yaml \\
        --noise 0.025 --seeds 0 1 2 --variants base no-memory

For each network of ``scripts/train_learned_planner.py``: its own payoff per round against
opponents sampled from the model, and its filter's error (KL from the exact belief, in
nats) on three kinds of games: its own, uniformly random play, and the exact planner's
play. The last two are histories it was not trained on. With ``--exact`` the exact
planner's own score is computed too (slow: a tree per round; matrix games only), and
``--references`` scores other players of the config against the same sampled opponents. Saves ``in_model.json`` in
``outputs/learned_planner/<config name>/``, adding to what is there.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.agents.learned_planner import load
from sdi.evaluation.learned import choose, model_world, train_settings
from sdi.evaluation.players import make_players
from sdi.training.learned_planner import filter_error, sample_games

REPO = Path(__file__).resolve().parents[1]


def with_belief(network, games):
    """``games`` with ``network``'s belief in place of the one they were played with."""
    import torch

    with torch.no_grad():
        log_belief, _, _ = network(games.inputs)
    return type(games)(**{**games.__dict__, "log_belief": log_belief})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--game", help="which of the config's games, if it has several")
    parser.add_argument("--noise", type=float, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--variants", nargs="+", default=["base"])
    parser.add_argument("--games", type=int, default=4000)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--exact-games", type=int, default=400)
    parser.add_argument(
        "--references",
        nargs="*",
        default=[],
        help="players of the config to score in the same games' model, for reference",
    )
    parser.add_argument("--reference-games", type=int, default=1000)
    parser.add_argument(
        "--out", type=Path, default=REPO / "outputs" / "learned_planner"
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = choose(config, args.variants[0], args.game)
    world = model_world(config, args.noise)
    alpha = train_settings(config, world).alpha
    folder = args.out / args.config.stem / (args.game or "")
    path = folder / "in_model.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    rate = saved.setdefault(f"{args.noise:g}", {})

    rng = np.random.default_rng(10_000)
    uniform = sample_games(world, None, args.games, rng, alpha=alpha, epsilon=0)
    rate["uniform"] = {"own": uniform.own.mean().item()}
    exact = None
    if args.exact:
        exact = sample_games(
            world, None, args.exact_games, rng, alpha=alpha, epsilon=0, exact_play=True
        )
        per_game = exact.own.mean(dim=1)
        rate["exact"] = {
            "own": per_game.mean().item(),
            "sem": (per_game.std() / np.sqrt(len(per_game))).item(),
            "goal": exact.goal.mean().item(),
        }
        print(f"exact planner: {rate['exact']}", flush=True)

    if args.references:
        players = {p.name: p for p in make_players(world.env, config["players"])}
        for name in args.references:
            games = sample_games(
                world,
                None,
                args.reference_games,
                np.random.default_rng(30_000),
                alpha=alpha,
                epsilon=0,
                agent=players[name].make(),
            )
            per_game = games.own.mean(dim=1)
            rate.setdefault("references", {})[name] = {
                "own": per_game.mean().item(),
                "sem": (per_game.std() / np.sqrt(len(per_game))).item(),
            }
            print(name, rate["references"][name], flush=True)

    for variant in args.variants:
        for seed in args.seeds:
            model = (
                folder / variant / f"noise{args.noise:g}" / f"seed{seed}" / "model.pt"
            )
            if not model.exists():
                print(f"missing {model}")
                continue
            network, settings = load(model)
            rng = np.random.default_rng(20_000 + seed)
            games = sample_games(
                world, network, args.games, rng, alpha=settings["alpha"], epsilon=0
            )
            per_game = games.own.mean(dim=1)
            kl = filter_error(games)
            top = games.log_belief.argmax(dim=-1)
            row = {
                "own": per_game.mean().item(),
                "sem": (per_game.std() / np.sqrt(len(per_game))).item(),
                "goal": games.goal.mean().item(),
                "cooperates": (games.actions == 0).float().mean().item(),
                "kl_own_games": kl.mean().item(),
                "kl_by_round": kl.mean(dim=0).tolist(),
                "top_is_true_type": (top == games.kinds).float().mean().item(),
                "exact_top_is_true_type": (games.exact.argmax(dim=-1) == games.kinds)
                .float()
                .mean()
                .item(),
                "kl_uniform_games": filter_error(with_belief(network, uniform))
                .mean()
                .item(),
            }
            if exact is not None:
                row["kl_exact_games"] = (
                    filter_error(with_belief(network, exact)).mean().item()
                )
            rate.setdefault(variant, {})[str(seed)] = row
            short = {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}
            print(variant, seed, short, flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2) + "\n")


if __name__ == "__main__":
    main()
