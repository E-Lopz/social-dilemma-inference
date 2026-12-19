"""The one model (``sdi/inference/machine_planner.py``) in configs and tournaments."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from sdi.agents.one_model import CoinOneModelAgent, OneModelAgent
from sdi.envs import CoinGame, Env
from sdi.evaluation.tournament import Player
from sdi.inference.machine_planner import MachinePlanner
from sdi.inference.machines import Machines, random_machines, reaction_rules
from sdi.inference.round_game import RoundGame, round_game

REPO = Path(__file__).resolve().parents[2]


def read_model(model: str, **changes: Any) -> dict[str, Any]:
    """The settings in the file ``model`` (from the repo's root), with ``changes``."""
    with open(REPO / model) as file:
        return yaml.safe_load(file) | changes


def draw_machines(game: RoundGame, model: Mapping[str, Any]) -> Machines:
    """The opponents that a model's settings describe."""
    family = dict(model["family"])
    kind, n, seed = family.pop("kind"), family.pop("n"), family.pop("seed")
    if kind == "reaction_rules":
        return reaction_rules(game, n, seed, **family)
    if kind == "random_machines":
        return random_machines(n, seed, **family)
    raise ValueError(f"unknown family {kind}")


def make_planner(env: Env, model: Mapping[str, Any], device: str) -> MachinePlanner:
    """The exact solver of ``model`` in ``env``."""
    game = round_game(env, min_noise=model["min_noise"])
    return MachinePlanner(
        game,
        draw_machines(game, model),
        alpha=model["alpha"] * game.payoff_range,
        hazard=model["hazard"],
        depth=model["depth"],
        care=model["care"],
        device=device,
    )


def one_model_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    model: str = "configs/one_model.yaml",
    device: str = "cuda",
    **changes: Any,
) -> Player:
    """The exact agent. ``changes`` replace settings of the model file."""
    settings = read_model(model, **changes)
    planner = make_planner(env, settings, device)
    if isinstance(env, CoinGame):
        noise = max(env.noise, settings["min_noise"])
        return Player(name, lambda: CoinOneModelAgent(env, planner, noise=noise))
    return Player(name, lambda: OneModelAgent(env, planner))
