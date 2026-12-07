"""Play our extension of the Bayesian Reciprocator on the Coin Game.

The paper does not define the agent for this game, so there is nothing to reproduce
here: this shows what our extension (`sdi/agents/bayesian_tom_coin.py`) does.

    uv run python scripts/tom_coin_game.py --config configs/tom_coin_game.yaml --seed 0

Opponents: a copy of itself, and fixed players (`sdi/agents/coin_baselines.py`):

- always cooperate, always defect, random: the hand-coded players of the LOQA league,
  which Advantage Alignment is also evaluated against;
- retaliator: always cooperate until the other takes one of its coins, then always
  defect until the other lets one of them be. Ours, and not one of the agent's types.

For scale, the fixed players also play each other; those payoffs are exact.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.agents import FixedAgent
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator, behaviour_payoffs
from sdi.agents.coin_baselines import always_cooperate, always_defect, uniform_random
from sdi.envs import CoinGame
from sdi.training.rollout import play

REPO = Path(__file__).resolve().parents[1]
THE_OTHER = 2  # last taker of a colour, from a player's own side (coin_game.py)


def run(cfg: dict, penalty: float, seed: int) -> dict:
    game = CoinGame(
        cfg["height"],
        cfg["width"],
        n_rounds=cfg["rounds"],
        penalty=penalty,
        noise=cfg["noise"],
    )
    cooperate, defect = always_cooperate(game), always_defect(game)
    # Who took my last coin is part of the state; retaliate while it was the other.
    my_last_taker = game.unpack(np.arange(game.n_states))[4]
    retaliator = np.where((my_last_taker == THE_OTHER)[:, None], defect, cooperate)
    fixed = {
        "always cooperate": cooperate,
        "always defect": defect,
        "retaliator": retaliator,
        "random": uniform_random(game),
    }

    def reciprocator():
        return CoinGameReciprocator(game, prior=cfg["prior"])

    opponents = {"self": reciprocator} | {
        name: (lambda pi=pi: FixedAgent(pi)) for name, pi in fixed.items()
    }
    # One child seed per matchup, by its place in the list: adding an opponent at the
    # end changes no other result; reordering them does.
    seeds = np.random.SeedSequence(seed).generate_state(len(opponents))
    # What the agent decides on: Always Cooperate (0) against Always Defect (1).
    (r, s), (t, p) = table = behaviour_payoffs(game)
    results = {
        "behaviour_payoffs": table.tolist(),
        # The belief above which cooperating is worth it, by what the partner plays.
        "threshold_if_partner_cooperates": (t - r) / (r - s),
        "threshold_if_partner_defects": (p - s) / (t - p),
        "reciprocator": {},
        "fixed_exact": {},
    }
    for (name, make_opponent), match_seed in zip(opponents.items(), seeds, strict=True):
        me = reciprocator()
        returns = play(
            game,
            [me, make_opponent()],
            cfg["n_games"],
            np.random.default_rng(int(match_seed)),
        ).rewards.sum(axis=1)
        per_step = returns / cfg["rounds"]
        sem = per_step.std(axis=0, ddof=1) / np.sqrt(cfg["n_games"])
        results["reciprocator"][name] = {
            "reciprocator_mean": per_step[:, 0].mean(),
            "reciprocator_sem": sem[0],
            "opponent_mean": per_step[:, 1].mean(),
            "opponent_sem": sem[1],
            # Share of games it ends playing Always Defect, taking the opponent's
            # coins.
            "distrusts": (me.equilibrium()[:, 0] < 0.5).mean(),
        }
    for first, second in [
        ("always cooperate", "always cooperate"),
        ("always defect", "always defect"),
        ("always cooperate", "always defect"),
        ("retaliator", "always defect"),
        ("always cooperate", "random"),
        ("always defect", "random"),
    ]:
        exact = game.expected_returns(fixed[first], fixed[second]) / cfg["rounds"]
        results["fixed_exact"][f"{first} vs {second}"] = exact.tolist()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "tom_coin_game")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results = {"config": cfg, "seed": args.seed, "per_step_payoff": {}}
    for penalty in cfg["penalties"]:
        result = results["per_step_payoff"][str(penalty)] = run(cfg, penalty, args.seed)
        print(f"penalty {penalty}")
        (r, s), (t, p) = result["behaviour_payoffs"]
        print(
            f"  cooperate / defect table: R {r:.3f}, S {s:.3f}, T {t:.3f}, P {p:.3f}; "
            f"threshold {result['threshold_if_partner_cooperates']:.3f} if the partner "
            f"cooperates, {result['threshold_if_partner_defects']:.3f} if it defects"
        )
        print(
            f"  {'reciprocator against':<38}{'agent':>8}{'opponent':>10}{'distrusts':>11}"
        )
        for name, row in result["reciprocator"].items():
            print(
                f"  {name:<38}{row['reciprocator_mean']:>8.3f}"
                f"{row['opponent_mean']:>10.3f}{row['distrusts']:>11.2f}"
            )
        print(f"  {'fixed players (exact)':<38}{'first':>8}{'second':>10}")
        for name, (first, second) in result["fixed_exact"].items():
            print(f"  {name:<38}{first:>8.3f}{second:>10.3f}")

    out = args.out / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    path.write_text(
        json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8"
    )
    print(f"saved {path}")


if __name__ == "__main__":
    main()
