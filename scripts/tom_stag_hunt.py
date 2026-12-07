"""Play our extension of the Bayesian Reciprocator on the Iterated Stag Hunt.

The paper does not define the agent for this game, so there is nothing to reproduce
here: this shows what our extension (`SymmetricGameBeliefs`) does. For scale, each
row also has what the opponent earns against a copy of itself, computed exactly.

    uv run python scripts/tom_stag_hunt.py --config configs/tom_stag_hunt.yaml --seed 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.agents import FixedAgent, memory_one
from sdi.agents.bayesian_tom import BayesianReciprocator, SymmetricGameBeliefs
from sdi.envs import IteratedMatrixGame, stag_hunt
from sdi.training.rollout import play

REPO = Path(__file__).resolve().parents[1]


def run(cfg: dict, seed: int) -> dict:
    stage = stag_hunt(**cfg["payoffs"])
    game = IteratedMatrixGame(stage, n_rounds=cfg["rounds"], noise=cfg["noise"])
    strategies = {name: memory_one(*p) for name, p in cfg["strategies"].items()}

    def reciprocator():
        return BayesianReciprocator(
            SymmetricGameBeliefs(
                strategies, game=stage, noise=cfg["noise"], prior=cfg["prior"]
            )
        )

    opponents = {"self": reciprocator} | {
        name: (lambda pi=pi: FixedAgent(pi)) for name, pi in strategies.items()
    }
    # One child seed per matchup, by its place in the list: adding an opponent at the
    # end changes no other result; reordering them does.
    seeds = np.random.SeedSequence(seed).generate_state(len(opponents))
    results = {}
    for (name, make_opponent), match_seed in zip(opponents.items(), seeds, strict=True):
        returns = play(
            game,
            [reciprocator(), make_opponent()],
            cfg["n_games"],
            np.random.default_rng(int(match_seed)),
        ).rewards.sum(axis=1)
        per_round = returns / cfg["rounds"]
        sem = per_round.std(axis=0, ddof=1) / np.sqrt(cfg["n_games"])
        results[name] = {
            "reciprocator_mean": per_round[:, 0].mean(),
            "reciprocator_sem": sem[0],
            "opponent_mean": per_round[:, 1].mean(),
            "opponent_sem": sem[1],
        }
        if name in strategies:
            pi = strategies[name]
            exact = game.expected_returns(pi, pi)[0] / cfg["rounds"]
            results[name]["opponent_vs_itself_exact"] = exact
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "tom_stag_hunt")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results = {
        "config": cfg,
        "seed": args.seed,
        "per_round_payoff": run(cfg, args.seed),
    }

    print(f"{'opponent':<10}{'reciprocator':>14}{'opponent':>10}{'opp. vs itself':>16}")
    for name, row in results["per_round_payoff"].items():
        itself = row.get("opponent_vs_itself_exact")
        print(
            f"{name:<10}{row['reciprocator_mean']:>14.3f}{row['opponent_mean']:>10.3f}"
            + (f"{itself:>16.3f}" if itself is not None else f"{'':>16}")
        )

    out = args.out / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    path.write_text(
        json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8"
    )
    print(f"saved {path}")


if __name__ == "__main__":
    main()
