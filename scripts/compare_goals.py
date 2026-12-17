"""Compare the goals of the history planner, with and without planning, against ToM.

Every agent meets the fixed strategies, the ToM agent and a copy of itself. Both payoffs
are reported, because an agent can score well by exploiting a cooperative partner.

uv run python scripts/compare_goals.py --config configs/compare_goals_ipd.yaml

The computation is exact, so it takes no seed. Results are saved to
``outputs/compare_goals/<config name>/results.json``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.agents.bayesian_tom import BayesianReciprocator, SymmetricGameBeliefs
from sdi.agents.tom_type import ReciprocatorType
from sdi.envs import IteratedMatrixGame
from sdi.evaluation.histories import play_exact, table_policy, tom_policy
from sdi.evaluation.players import make_players
from sdi.inference.history_planner import history_tree, plan
from sdi.inference.opponent_types import OpponentType, PolicyType, TableType
from sdi.training.experiment import OUTPUTS, make_env

# What a sweep over priors prints.
SUMMARY = ["ToM", "Itself", "Caring-planner", "AllD", "Field"]


def agent_policies(
    config: dict, env, tables: dict[str, np.ndarray], prior: float
) -> dict:
    """``policy[t][h, a]`` of ToM and of each of our agents, all with the same model."""
    noise = max(env.noise, config["min_noise"])
    assumed = IteratedMatrixGame(env.stage, env.n_rounds, noise)
    knows = config["tom"]["knows"]
    strategies = {name: tables[name] for name in knows}

    def beliefs() -> SymmetricGameBeliefs:
        return SymmetricGameBeliefs(
            strategies, game=env.stage, noise=noise, prior=prior
        )

    friend: OpponentType = ReciprocatorType(assumed, beliefs())
    others = [TableType(assumed, table) for table in strategies.values()]
    policies = {"ToM": tom_policy(env, BayesianReciprocator(beliefs()))}
    for name, settings in config["agents"].items():
        # The friends on the list share the prior; the agent may care about each.
        friends = [friend]
        if "lists" in settings:  # one of our agents above it, as a copy one level down
            friends.append(PolicyType(assumed, policies[settings["lists"]]))
        weights = np.array(
            [prior / len(friends)] * len(friends)
            + [(1 - prior) / len(knows)] * len(knows)
        )
        care = np.zeros(len(weights))
        care[: len(friends)] = settings["care"]
        policies[name], _ = plan(
            assumed,
            history_tree(assumed, [*friends, *others], weights),
            alpha=config["alpha"],
            care=care,
            depth=settings["depth"],
        )
    return policies


def compare(config: dict, noise: float, prior: float) -> dict[str, dict[str, dict]]:
    """``[agent][opponent]``: both payoffs per round, and both cooperation rates.

    ``prior`` is everyone's, including the ToM opponent's, since its model assumes that
    both players start from the same beliefs.
    """
    env = make_env(**config["env"], noise=noise)
    tables = {p.name: p.table for p in make_players(env, config["opponents"])}
    policies = agent_policies(config, env, tables, prior)
    fixed = {name: table_policy(env, table) for name, table in tables.items()}
    results: dict[str, dict[str, dict]] = {}
    for name, ours in policies.items():
        results[name] = {}
        for other, theirs in {**fixed, **policies, "Itself": ours}.items():
            payoffs, cooperation = play_exact(env, ours, theirs)
            results[name][other] = {
                "payoffs": payoffs.mean(axis=0).tolist(),
                "cooperation": cooperation.mean(axis=0).tolist(),
                "our_cooperation_by_round": cooperation[:, 0].tolist(),
            }
        results[name]["Field"] = {  # the fixed strategies and ToM, equally weighted
            "payoffs": np.mean(
                [results[name][o]["payoffs"] for o in [*fixed, "ToM"]], axis=0
            ).tolist()
        }
    return results


def print_table(results: dict[str, dict[str, dict]]) -> None:
    """Our payoff / the partner's, per round."""
    agents = list(results)
    print(" " * 9 + "".join(a.rjust(17) for a in agents))
    for other in results[agents[0]]:
        cells = [results[a][other]["payoffs"] for a in agents]
        print(
            other.ljust(9) + "".join(f"{u:.2f} /{v:6.2f}".rjust(17) for u, v in cells)
        )


def print_sweep(by_prior: dict[str, dict[str, dict[str, dict]]], other: str) -> None:
    """Our payoff / the partner's against one opponent, one row per prior."""
    agents = list(next(iter(by_prior.values())))
    print(" " * 9 + "".join(a.rjust(17) for a in agents))
    for prior, results in by_prior.items():
        cells = [results[a][other]["payoffs"] for a in agents]
        print(
            prior.ljust(9) + "".join(f"{u:.2f} /{v:6.2f}".rjust(17) for u, v in cells)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())

    everything: dict[str, dict[str, dict]] = {}
    priors = config["tom"]["priors"]
    for noise in config["noise"]:
        by_prior = {str(prior): compare(config, noise, prior) for prior in priors}
        everything[str(noise)] = by_prior
        print(f"\nnoise = {noise}: our payoff / the partner's, per round")
        if len(priors) == 1:
            print_table(by_prior[str(priors[0])])
        else:
            opponents = by_prior[str(priors[0])]["ToM"]
            for other in filter(opponents.__contains__, SUMMARY):
                print(f"\nagainst {other}, by prior")
                print_sweep(by_prior, other)

    out = OUTPUTS / "compare_goals" / args.config.stem
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(everything, indent=2))
    print("\nsaved to", out / "results.json")
