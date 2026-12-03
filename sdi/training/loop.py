"""Training two players together.

Each player is an ``ActorCritic``, with its own policy and critic. ``learning_step``
follows the order of Algorithm 1 in J. A. Duque et al., "Advantage Alignment
Algorithms", arXiv:2406.14662v3: update both critics, then estimate both players'
advantages, then update both policies.
"""

from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from sdi.agents.actor_critic import ActorCritic, TrainConfig, WeightsFn, naive_weights
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import Env
from sdi.training.rollout import Rollout, play


class Side(NamedTuple):
    """One player's side of a batch, as tensors on its device.

    ``inputs`` has shape ``(B, T, ...)``; the others have shape ``(B, T)``.
    """

    inputs: Tensor
    actions: Tensor
    rewards: Tensor


def one_side(batch: Rollout, seat: int, player: ActorCritic) -> Side:
    """What ``player`` learns from when it played ``seat``."""
    return Side(
        inputs=torch.as_tensor(
            player.encode(batch.obs[:, :, seat]), device=player.device
        ),
        actions=torch.as_tensor(batch.actions[:, :, seat], device=player.device),
        rewards=torch.as_tensor(
            batch.rewards[:, :, seat], dtype=torch.float32, device=player.device
        ),
    )


def learning_step(
    players: Sequence[ActorCritic], batch: Rollout, weights_fn: WeightsFn
) -> None:
    """One iteration of Algorithm 1 for both players, in place.

    Each step finishes for both players before the next one starts, so neither
    player's update uses the other's new policy or an old critic. Each critic takes
    ``critic_updates`` steps on the batch.
    """
    sides = [one_side(batch, seat, player) for seat, player in enumerate(players)]
    for player, side in zip(players, sides, strict=True):
        for _ in range(player.config.critic_updates):
            player.update_critic(side.inputs, side.rewards)
    advantages = [
        player.advantages(side.inputs, side.rewards)
        for player, side in zip(players, sides, strict=True)
    ]
    for i, (player, side) in enumerate(zip(players, sides, strict=True)):
        weights = weights_fn(advantages[i], advantages[1 - i], player.config.gamma)
        player.update_actor(side.inputs, side.actions, weights)


def train(
    env: Env,
    players: Sequence[ActorCritic],
    config: TrainConfig,
    rng: np.random.Generator,
    weights_fn: WeightsFn = naive_weights,
) -> Iterator[tuple[int, np.ndarray]]:
    """Train two players against each other, in place.

    Every update uses a new batch of episodes. This is a generator: it only trains
    while you loop over it.

    Yields:
        ``(iteration, payoffs)`` every ``log_every`` iterations and after the last one.
        ``iteration`` counts learning steps so far, and ``payoffs[i]`` is player
        ``i``'s average payoff per round, undiscounted, in a batch played by the
        current policies.
    """
    agents = [PolicyAgent(player.policy, player.encode) for player in players]
    for _ in range(config.critic_warmup):
        batch = play(env, agents, config.batch_size, rng)
        for seat, player in enumerate(players):
            side = one_side(batch, seat, player)
            player.update_critic(side.inputs, side.rewards)
    for iteration in range(config.iterations):
        batch = play(env, agents, config.batch_size, rng)
        if iteration % config.log_every == 0:
            yield iteration, average_payoffs(batch)
        learning_step(players, batch, weights_fn)
    yield config.iterations, average_payoffs(play(env, agents, config.batch_size, rng))


def average_payoffs(batch: Rollout) -> np.ndarray:
    """Each player's average payoff per round, undiscounted, shape ``(2,)``."""
    return batch.rewards.mean(axis=(0, 1))
