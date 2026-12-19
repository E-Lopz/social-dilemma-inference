"""The one model (``sdi/inference/machine_planner.py``) in configs and tournaments."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from sdi.agents.crowd import CrowdAgent
from sdi.agents.one_model import CoinOneModelAgent, OneModelAgent
from sdi.agents.one_network import CoinOneNetworkAgent, OneNetworkAgent, load
from sdi.envs import CoinGame, Env, IteratedMatrixGame
from sdi.evaluation.tournament import Player
from sdi.inference.machine_planner import MachinePlanner, seen_from_outside
from sdi.inference.machine_worlds import views
from sdi.inference.machines import (
    Machines,
    answer_tables,
    memory_one_machines,
    named_rules,
    random_machines,
    reaction_rules,
    reweighted,
)
from sdi.inference.round_game import RoundGame, round_game

REPO = Path(__file__).resolve().parents[2]


def read_model(model: str, **changes: Any) -> dict[str, Any]:
    """The settings in the file ``model`` (from the repo's root), with ``changes``."""
    with open(REPO / model) as file:
        return yaml.safe_load(file) | changes


def draw_machines(game: RoundGame, model: Mapping[str, Any]) -> Machines:
    """The opponents that a model's settings describe."""
    family = dict(model["family"])
    kind = family.pop("kind")
    if kind == "named":
        return named_rules(game, **family)
    n, seed = family.pop("n"), family.pop("seed")
    if kind == "reaction_rules":
        return reaction_rules(game, n, seed, **family)
    if kind == "random_machines":
        return random_machines(n, seed, **family)
    if kind == "memory_one":
        return memory_one_machines(n, seed, **family)
    if kind == "answer_tables":
        return answer_tables(n, seed, **family)
    raise ValueError(f"unknown family {kind}")


def make_planner(env: Env, model: Mapping[str, Any], device: str) -> MachinePlanner:
    """The exact solver of ``model`` in ``env``."""
    game = round_game(env, min_noise=model["min_noise"])
    machines = draw_machines(game, model)

    def solve(machines: Machines) -> MachinePlanner:
        return MachinePlanner(
            game,
            machines,
            alpha=model["alpha"] * game.payoff_range,
            hazard=model["hazard"],
            depth=model["depth"],
            care=model["care"],
            device=device,
        )

    planner = solve(machines)
    if model["like_me"] > 0:
        seen = seen_from_outside(
            planner, np.random.default_rng(model["family"]["seed"])
        )
        prior = (1 - model["like_me"]) * machines.prior + model["like_me"] * seen
        planner = solve(reweighted(machines, prior))
    return planner


def one_model_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    model: str = "configs/one_model.yaml",
    device: str = "cpu",
    **changes: Any,
) -> Player:
    """The exact agent. ``changes`` replace settings of the model file."""
    settings = read_model(model, **changes)
    planner = make_planner(env, settings, device)
    if isinstance(env, CoinGame):
        noise = max(env.noise, settings["min_noise"])
        return Player(name, lambda: CoinOneModelAgent(env, planner, noise=noise))
    return Player(name, lambda: OneModelAgent(env, planner))


def crowd_player(
    name: str, env: Env, others: Mapping[str, Player], **family: Any
) -> Player:
    """A crowd of unseen opponents; ``family`` as in a model file, its kind under
    ``drawn_from``."""
    if not isinstance(env, CoinGame | IteratedMatrixGame):
        raise ValueError("crowds play matrix games and the Coin Game")
    family["kind"] = family.pop("drawn_from")
    machines = draw_machines(round_game(env), {"family": family})
    return Player(name, lambda: CrowdAgent(env, machines))


def one_network_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    run: str,
    seed: int = 0,
    trained_at: float | None = None,
) -> Player:
    """The network trained by ``scripts/train_one_network.py`` in the folder ``run`` of
    its game. It is the one for the env's error rate, at least 0.025, unless
    ``trained_at`` says another."""
    noise = max(env.noise, 0.025) if trained_at is None else trained_at
    network, _ = load(REPO / run / f"noise{noise:g}" / f"seed{seed}.pt")
    if isinstance(env, CoinGame) and network.sizes["n_actions"] == 2:
        return Player(name, lambda: CoinOneNetworkAgent(network, env))
    seen = torch.as_tensor(views(env))
    return Player(name, lambda: OneNetworkAgent(network, seen))
