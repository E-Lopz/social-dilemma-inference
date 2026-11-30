"""Run one training experiment from a config, and save it.

The scripts in ``scripts/`` call ``main`` with the networks and weights that they are
named after. A config has three sections:

- ``env``: the game and its settings, for ``make_env``.
- ``network``: settings for the function that builds the networks.
- ``train``: every field of ``TrainConfig``.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import yaml

from sdi.agents.actor_critic import (
    ActorCritic,
    TrainConfig,
    WeightsFn,
    naive_weights,
)
from sdi.agents.networks import Networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import (
    CoinGame,
    FiniteEnv,
    IteratedMatrixGame,
    prisoners_dilemma,
    stag_hunt,
)
from sdi.training.loop import train
from sdi.training.rollout import play

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
STAGE_GAMES = {"prisoners_dilemma": prisoners_dilemma, "stag_hunt": stag_hunt}

# Builds one player's networks from the env and the config's network section.
MakeNetworks = Callable[..., Networks]


def make_env(game: str, **settings) -> FiniteEnv:
    """Build the game that a config's ``env`` section describes.

    ``game`` is ``coin_game`` or one of ``STAGE_GAMES``. The other settings are that
    game's own, and matrix games also need their ``payoffs``.
    """
    if game == "coin_game":
        return CoinGame(**settings)
    payoffs = settings.pop("payoffs")
    return IteratedMatrixGame(STAGE_GAMES[game](**payoffs), **settings)


def make_players(
    env: FiniteEnv,
    make_networks: MakeNetworks,
    network: dict,
    config: TrainConfig,
    seed: int,
    device: str,
) -> list[ActorCritic]:
    """Two players with their own networks, initialised from ``seed``.

    PyTorch's initialisers only use its global random state, so that state is seeded
    here and restored afterwards.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        networks = [make_networks(env, **network) for _ in range(2)]
    return [ActorCritic(player, config, device) for player in networks]


def run(
    config: dict,
    make_networks: MakeNetworks,
    weights_fn: WeightsFn,
    seed: int,
    out: Path,
    device: str = "cpu",
) -> None:
    """Train two players, print their progress and save the run in ``out``.

    To make runs repeatable, this turns on PyTorch's deterministic algorithms for the
    whole process. Where PyTorch has no deterministic version, as for some operations
    on Apple GPUs, it warns and the results can vary between runs.

    Saves:
        - ``config.yaml``: the config.
        - ``metrics.npz``: ``iteration``, shape ``(L,)``, and ``payoffs``, shape
          ``(L, 2)``, the average payoff per round. See ``train``.
        - ``final_play.npz``: ``obs``, ``actions`` and ``rewards`` of one more batch,
          played by the final policies. See ``Rollout``.
        - ``policy0.pt`` and ``policy1.pt``: the final policies' ``state_dict``s.
    """
    torch.use_deterministic_algorithms(True, warn_only=True)
    env = make_env(**config["env"])
    train_config = TrainConfig(**config["train"])
    players = make_players(
        env, make_networks, config["network"], train_config, seed, device
    )
    rng = np.random.default_rng(seed)

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    iterations, payoffs = [], []
    for iteration, payoff in train(env, players, train_config, rng, weights_fn):
        # Flushed, so that progress also shows up straight away in a log file.
        print(
            f"iteration {iteration:5d}: payoff per round {np.round(payoff, 2)}",
            flush=True,
        )
        iterations.append(iteration)
        payoffs.append(payoff)
    np.savez(out / "metrics.npz", iteration=iterations, payoffs=payoffs)

    agents = [PolicyAgent(player.policy, player.encode) for player in players]
    final = play(env, agents, train_config.batch_size, rng)
    np.savez(
        out / "final_play.npz",
        obs=final.obs,
        actions=final.actions,
        rewards=final.rewards,
    )
    for i, player in enumerate(players):
        torch.save(player.policy.state_dict(), out / f"policy{i}.pt")


def main(
    name: str, make_networks: MakeNetworks, weights_fn: WeightsFn = naive_weights
) -> None:
    """Command-line entry point for the scripts.

    Args:
        name: ``<algorithm>_<network>``, such as ``naive_rnn``. Runs are saved in
            ``outputs/<name>/<config name>/seed<seed>/``. Running the same config and
            seed again overwrites that run.
        make_networks: builds one player's networks.
        weights_fn: the weights of each policy gradient.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    out = OUTPUTS / name / args.config.stem / f"seed{args.seed}"
    run(config, make_networks, weights_fn, args.seed, out, args.device)
    print("saved to", out)
