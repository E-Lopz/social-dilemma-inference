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
from torch import nn

from sdi.agents.actor_critic import (
    ActorCritic,
    TrainConfig,
    WeightsFn,
    naive_weights,
)
from sdi.agents.networks import Env
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import CoinGame, IteratedMatrixGame, prisoners_dilemma, stag_hunt
from sdi.training.loop import train
from sdi.training.rollout import Rollout, play

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
STAGE_GAMES = {"prisoners_dilemma": prisoners_dilemma, "stag_hunt": stag_hunt}

# Builds one player's (policy, critic) from the env and the config's network section.
MakeNetworks = Callable[..., tuple[nn.Module, nn.Module]]


def make_env(game: str, **settings) -> Env:
    """Build the game that a config's ``env`` section describes.

    ``game`` is ``coin_game`` or one of ``STAGE_GAMES``. The other settings are that
    game's own, and matrix games also need their ``payoffs``.
    """
    if game == "coin_game":
        return CoinGame(**settings)
    payoffs = settings.pop("payoffs")
    return IteratedMatrixGame(STAGE_GAMES[game](**payoffs), **settings)


def make_players(
    env: Env,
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
    return [
        ActorCritic(policy.to(device), critic.to(device), config)
        for policy, critic in networks
    ]


def first_action_rates(batch: Rollout, n_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """How often each player chose action 0 after each observation.

    In the matrix games, action 0 is the cooperative one, so these are the empirical
    cooperation rates that Figure 1(b) of Duque et al. (2024) shows. A rate is noisy if
    its observation was rarely seen, so the counts are returned too.

    Returns:
        The rates, NaN where a player never saw the observation, and how many times
        each player saw each observation. Both have shape ``(2, n_obs)``.
    """
    rates = np.full((2, n_obs), np.nan)
    counts = np.zeros((2, n_obs), dtype=int)
    for i in range(2):
        obs = batch.obs[..., i].numpy().ravel()
        chose_first = batch.actions[..., i].numpy().ravel() == 0
        counts[i] = np.bincount(obs, minlength=n_obs)
        chosen = np.bincount(obs, weights=chose_first, minlength=n_obs)
        np.divide(chosen, counts[i], out=rates[i], where=counts[i] > 0)
    return rates, counts


def run(
    config: dict,
    make_networks: MakeNetworks,
    weights_fn: WeightsFn,
    seed: int,
    out: Path,
    device: str = "cpu",
) -> None:
    """Train two players, print their progress and save the run in ``out``.

    Saves:
        - ``config.yaml``: the config.
        - ``metrics.npz``: ``iteration``, shape ``(L,)``, and ``payoffs``, shape
          ``(L, 2)``, the average payoff per round. See ``train``.
        - ``final_play.npz``: ``obs``, ``actions`` and ``rewards`` of one more batch,
          played by the final policies. See ``Rollout``.
        - ``policy0.pt`` and ``policy1.pt``: the final policies' ``state_dict``s.
    """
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

    agents = [PolicyAgent(player.policy) for player in players]
    final = play(env, agents, train_config.batch_size, rng)
    np.savez(
        out / "final_play.npz",
        obs=final.obs.numpy(),
        actions=final.actions.numpy(),
        rewards=final.rewards.numpy(),
    )
    for i, player in enumerate(players):
        torch.save(player.policy.state_dict(), out / f"policy{i}.pt")

    if isinstance(env, IteratedMatrixGame):
        names = env.stage.action_names
        columns = ["START", *(f"{own}/{other}" for own in names for other in names)]
        print(f"how often each player chose {names[0]} after (own, other) last actions")
        print(" " * 10 + "".join(f"{column:>11}" for column in columns))
        for i, (rates, counts) in enumerate(
            zip(*first_action_rates(final, env.n_states), strict=True)
        ):
            print(f"player {i}: " + "".join(f"{rate:11.2f}" for rate in rates))
            print("   times: " + "".join(f"{count:11d}" for count in counts))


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
