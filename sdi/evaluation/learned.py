"""The learned planner (``sdi.agents.learned_planner``) in configs and tournaments."""

from collections.abc import Mapping
from functools import partial
from pathlib import Path

import numpy as np

from sdi.agents.bayesian_tom_coin import CoinGameReciprocator
from sdi.agents.coin_baselines import CoinGrim
from sdi.agents.learned_planner import LearnedPlannerAgent, flat_encoder, load
from sdi.envs import CoinGame, Env
from sdi.evaluation.tournament import Player
from sdi.inference.behaviour_world import BehaviourWorld
from sdi.inference.board_world import (
    BoardWorld,
    GrimMember,
    PoolMember,
    ReciprocatorMember,
    TableMember,
    egocentric,
)
from sdi.inference.history_planner import Planner
from sdi.inference.shared_model import SharedModel
from sdi.inference.type_world import TypeWorld
from sdi.training.experiment import make_env
from sdi.training.learned_planner import LearnedPlannerConfig

REPO = Path(__file__).resolve().parents[2]


def model_planner(config: Mapping, noise: float) -> Planner:
    """The exact planner that a config names as its ``model``, for a game with action
    errors ``noise``."""
    from sdi.evaluation.players import make_players  # it imports this module

    env = make_env(**config["env"], noise=noise)
    players = {p.name: p for p in make_players(env, config["players"])}
    planner = getattr(players[config["model"]].make(), "planner", None)
    if not isinstance(planner, Planner):
        raise ValueError(f"{config['model']} is not a tree planner")
    return planner


def board_world(config: Mapping, noise: float) -> BoardWorld:
    """The Coin Game sampler that a config describes: ``pool`` maps names of its
    ``players`` to their weights in the prior, and ``hazard`` is the chance per step of
    a change of partner. A member must be a fixed table, Grim or the reciprocator."""
    from sdi.evaluation.players import make_players  # it imports this module

    env = make_env(**config["env"], noise=noise)
    if not isinstance(env, CoinGame):
        raise ValueError("a pool is for the Coin Game")
    players = {p.name: p for p in make_players(env, config["players"])}
    members: list[PoolMember] = []
    for name in config["pool"]:
        player = players[name]
        agent = player.make()
        if player.table is not None:
            members.append(TableMember(player.table))
        elif isinstance(agent, CoinGrim):
            members.append(GrimMember(env))
        elif isinstance(agent, CoinGameReciprocator):
            members.append(ReciprocatorMember(agent))
        else:
            raise ValueError(f"{name} cannot be in a pool: no distribution over moves")
    prior = np.array(list(config["pool"].values()), dtype=float)
    return BoardWorld(env, members, prior, hazard=config.get("hazard", 0.0))


def shared_model_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    model: str,
    depth: int,
) -> Player:
    """The exact agent of a ``SharedModel``.

    Args:
        model: the model's file, relative to the repository, such as
            ``configs/shared_model.yaml``.
        depth: rounds it plans ahead.
    """
    shared = SharedModel.load(REPO / model)
    return Player(
        name,
        lambda: shared.agent(env, depth=depth),
        note=f"exact agent of {model}, {depth} rounds ahead",
    )


def choose(config: Mapping, variant: str, game: str | None = None) -> dict:
    """A training config narrowed to one variant and one game.

    A config with ``games`` trains the same recipe on each; ``game`` picks one as its
    ``env``. A variant changes some of ``train``, and may name another ``shared_model``.
    """
    if variant not in config["variants"]:
        raise ValueError(f"unknown variant; the config has {list(config['variants'])}")
    if ("games" in config) != (game is not None):
        raise ValueError(f"pick one of the games {list(config.get('games', {}))}")
    changes = dict(config["variants"][variant])
    out = {**config, "train": dict(config["train"])}
    if game is not None:
        out["env"] = config["games"][game]
    if "shared_model" in changes:
        out["shared_model"] = changes.pop("shared_model")
    out["train"].update(changes)
    return out


def train_settings(
    config: Mapping, world: TypeWorld | BoardWorld | BehaviourWorld
) -> LearnedPlannerConfig:
    """The settings under ``train``. With a shared model the temperature is the model's:
    a network with another one would have another goal."""
    settings = dict(config["train"])
    if "shared_model" in config:
        if "alpha" in settings:
            raise ValueError("alpha is the shared model's; take it out of train")
        assert isinstance(world, TypeWorld | BehaviourWorld)
        settings["alpha"] = world.planner.alpha
    return LearnedPlannerConfig(**settings)


def model_world(
    config: Mapping, noise: float
) -> TypeWorld | BoardWorld | BehaviourWorld:
    """The sampler a config describes: the model in the file ``shared_model``, its
    ``pool`` on the board, or else the model of the planner it names as ``model``."""
    if "shared_model" in config:
        model = SharedModel.load(REPO / config["shared_model"])
        env = make_env(**config["env"], noise=noise)
        return model.world(env, depth=config.get("depth", 1))
    if "pool" in config:
        return board_world(config, noise)
    return TypeWorld(model_planner(config, noise))


def learned_planner_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    run: str,
    min_noise: float,
    seed: int = 0,
    trained_at: float | None = None,
) -> Player:
    """A network trained by ``scripts/train_learned_planner.py``.

    Args:
        run: the variant's folder, relative to the repository, such as
            ``outputs/learned_planner/learned_ipd/base``.
        min_noise: it plays the network trained at the game's error rate, but at least
            this one, as the exact planners assume.
        seed: which training seed.
        trained_at: play the network trained at this rate instead, whatever the
            game's is (to test a wrong assumption about the errors).
    """
    rate = (
        max(getattr(env, "noise", 0.0), min_noise) if trained_at is None else trained_at
    )
    path = REPO / run / f"noise{rate:g}" / f"seed{seed}" / "model.pt"

    def make() -> LearnedPlannerAgent:
        # Checked when it plays, so a config can list networks not trained yet.
        if not path.exists():
            raise ValueError(f"{name}: no trained network at {path}; train it first")
        network, settings = load(path)
        encode = flat_encoder(env)
        if isinstance(env, CoinGame):  # as BoardWorld.encode
            encode = partial(egocentric, env)
        return LearnedPlannerAgent(network, settings["alpha"], encode)

    return Player(
        name, make, note=f"learned filter and soft Q, trained at error {rate:g}"
    )


def exact_check(planner: Planner, network, alpha: float) -> list[dict]:
    """Compare a network with exact inference at every history of a short game.

    Exact before approximate: on a game with few rounds, ``grow_tree`` and ``plan``
    give the exact belief and the exact soft-optimal policy at each of the A^(2t)
    histories before round t. The planner must plan the whole game, and with a hazard
    it must also expect changes in its plan (``hazard_in_plan``), as the sampler does.

    Returns:
        One entry per round: the number of histories, and for the filter the KL from
        the exact belief to the network's, for the policy the absolute difference in
        the probability of the first action. Each as the mean over histories weighted
        by how often the exact policy reaches them (``*_on_path``), the plain mean
        over all histories, and the largest (``*_max``). Most histories are never
        reached by the exact policy; the training games reach them only by exploring.
    """
    import numpy as np
    import torch

    from sdi.envs import START
    from sdi.inference.history_planner import grow_tree, plan
    from sdi.inference.opponent_models import noise_kernel

    env = planner.env
    if planner.depth < env.n_rounds or (planner.hazard and not planner.hazard_in_plan):
        raise ValueError(
            "the check needs a planner of the full depth, with its hazard in the plan"
        )
    log_prior = np.log(planner.belief(planner.start(1)))
    tree = grow_tree(
        env,
        planner.types,
        log_prior,
        [k.start(1) for k in planner.types],
        np.array([START]),
        env.n_rounds,
        hazard=planner.hazard,
        log_prior=log_prior[0],
    )
    policy, _ = plan(
        env, tree, alpha=alpha, care=planner.care, if_returned=planner.if_returned
    )
    n, kernel = env.n_actions, noise_kernel(env)
    joint = n * n
    reach = np.ones(1)
    rows = []
    for t, (node, exact) in enumerate(zip(tree, policy, strict=True)):
        h = np.arange(joint**t)
        digits = [(h // joint ** (t - 1 - i)) % joint for i in range(t)]
        states = np.stack([np.full(len(h), START), *(1 + d for d in digits)], axis=1)
        with torch.no_grad():
            inputs = torch.as_tensor(env.encode(states), dtype=torch.float32)
            log_belief, q, _ = network(inputs)
        learned = (q[:, -1].double() / alpha).softmax(dim=-1).numpy()
        log_b = log_belief[:, -1].double().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(
                node.belief > 0, node.belief * (np.log(node.belief) - log_b), 0.0
            ).sum(axis=1)
        gap = np.abs(learned[:, 0] - exact[:, 0])
        rows.append(
            {
                "round": t,
                "histories": len(h),
                "belief_kl_on_path": float(reach @ kl),
                "belief_kl": float(kl.mean()),
                "belief_kl_max": float(kl.max()),
                "policy_gap_on_path": float(reach @ gap),
                "policy_gap": float(gap.mean()),
                "policy_gap_max": float(gap.max()),
            }
        )
        ours = exact @ kernel  # executed x0
        theirs = (node.belief[:, :, None] * node.said).sum(axis=1)
        reach = (reach[:, None, None] * ours[:, :, None] * theirs[:, None, :]).ravel()
    return rows
