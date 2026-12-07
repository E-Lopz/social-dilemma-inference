"""Play our Bayesian Reciprocator on our IPD and compare with the reference code.

Last step of the reproduction of Kleiman-Weiner et al. (2025): the port already matches
the reference code decision by decision; this checks the whole loop (agent, opponents,
env, noise) by comparing per-round payoffs with those of the reference run.

    uv run python scripts/tom_ipd.py --config configs/tom_ipd.yaml --seed 0

The two runs use different random numbers, so payoffs are compared in distribution:
`z` is the difference in means over its standard error, and |z| below about 3 is what
two samples of the same thing give.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.agents import FixedAgent, memory_one
from sdi.agents.bayesian_tom import BayesianReciprocator, ReciprocatorBeliefs
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.training.rollout import play

REPO = Path(__file__).resolve().parents[1]


def run(cfg: dict, seed: int) -> dict:
    b, c = cfg["benefit"], cfg["cost"]
    game = IteratedMatrixGame(
        prisoners_dilemma(R=b - c, S=-c, T=b, P=0),
        n_rounds=cfg["rounds"],
        noise=cfg["noise"],
    )
    strategies = {name: memory_one(*p) for name, p in cfg["strategies"].items()}

    def reciprocator():
        return BayesianReciprocator(
            ReciprocatorBeliefs(
                strategies, benefit=b, cost=c, noise=cfg["noise"], prior=cfg["prior"]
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
    return results


def compare(ours: dict, reference: dict) -> dict:
    """z = (ours - reference) / sqrt(sem_ours^2 + sem_reference^2), per payoff."""
    out = {}
    for name, mine in ours.items():
        theirs = reference[name]
        out[name] = {}
        for who in ("reciprocator", "opponent"):
            diff = mine[f"{who}_mean"] - theirs[f"{who}_mean"]
            sem = np.hypot(mine[f"{who}_sem"], theirs[f"{who}_sem"])
            out[name][who] = {
                "ours": mine[f"{who}_mean"],
                "reference": theirs[f"{who}_mean"],
                "z": diff / sem,
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "tom_ipd")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results = {
        "config": cfg,
        "seed": args.seed,
        "ipd_per_round_payoff": run(cfg, args.seed),
    }

    reference_path = REPO / cfg["reference"]
    if reference_path.exists():
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        same_game = {
            "benefit": "benefit",
            "cost": "cost",
            "noise": "tremble",
            "rounds": "rounds",
            "prior": "prior",
        }
        for ours, theirs in same_game.items():
            if cfg[ours] != reference["config"][theirs]:
                raise ValueError(f"{ours} differs from the reference run's {theirs}")
        # The strategies too: their names against the reference run's opponents, and
        # their vectors against the ones it exported with its traces, if they are there.
        if set(cfg["strategies"]) != set(reference["config"]["opponents"]):
            raise ValueError("strategies differ from the reference run's opponents")
        traces_path = reference_path.with_name("traces.json")
        if traces_path.exists():
            exported = json.loads(traces_path.read_text(encoding="utf-8"))["strategies"]
            for name, ours in cfg["strategies"].items():
                theirs = [exported[name]["first"], *exported[name]["p"]]
                if not np.allclose(ours, theirs, rtol=1e-12, atol=0.0):
                    raise ValueError(
                        f"strategy {name} differs from the reference run's"
                    )
        else:
            print(
                f"no {traces_path.name} next to the reference run; names checked only"
            )
        results["vs_reference"] = compare(
            results["ipd_per_round_payoff"], reference["ipd_per_round_payoff"]
        )
        print(f"{'opponent':<10}{'reciprocator: ours':>20}{'ref':>8}{'z':>7}", end="")
        print(f"{'opponent: ours':>18}{'ref':>8}{'z':>7}")
        for name, row in results["vs_reference"].items():
            r, o = row["reciprocator"], row["opponent"]
            print(
                f"{name:<10}{r['ours']:>20.3f}{r['reference']:>8.3f}{r['z']:>7.2f}"
                f"{o['ours']:>18.3f}{o['reference']:>8.3f}{o['z']:>7.2f}"
            )
    else:
        print(f"no reference run at {reference_path}; saving our payoffs only")

    out = args.out / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    path.write_text(
        json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8"
    )
    print(f"saved {path}")


if __name__ == "__main__":
    main()
