"""Playing batches of episodes between two agents.

Envs and agents pass each other numpy arrays; a batch comes back as torch tensors, ready
for learning. All randomness comes from the numpy ``Generator`` that the caller passes.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from sdi.agents.networks import Env
from sdi.agents.policy_agent import Agent


@dataclass(frozen=True)
class Rollout:
    """A batch of whole episodes. Every tensor has shape ``(B, T, 2)``.

    Attributes:
        obs: ``obs[b, t, i]`` is what player ``i`` saw *before* acting in round ``t``.
        actions: ``actions[b, t, i]`` is the action player ``i`` sampled, before any
            execution noise.
        rewards: ``rewards[b, t, i]`` is player ``i``'s payoff for round ``t``.
    """

    obs: Tensor
    actions: Tensor
    rewards: Tensor


def play(
    env: Env, agents: Sequence[Agent], batch_size: int, rng: np.random.Generator
) -> Rollout:
    """Play ``batch_size`` whole episodes, with one agent per seat.

    Args:
        env: the game.
        agents: the agents for seat 0 and seat 1. They must be two objects, because
            each one remembers its own side of the episodes.
        batch_size: number of episodes, played in parallel.
        rng: the only source of randomness, for the env and both agents.
    """
    obs = env.reset(seed=rng, batch_size=batch_size)
    for agent in agents:
        agent.reset(batch_size)
    steps = []
    done = False
    while not done:
        actions = np.stack(
            [agent.act(obs[:, i], rng) for i, agent in enumerate(agents)], axis=1
        )
        next_obs, rewards, done, _ = env.step(actions)
        steps.append((obs, actions, rewards))
        obs = next_obs
    all_obs, all_actions, all_rewards = (
        np.stack(x, axis=1) for x in zip(*steps, strict=True)
    )
    return Rollout(
        obs=torch.from_numpy(all_obs),
        actions=torch.from_numpy(all_actions),
        rewards=torch.from_numpy(all_rewards).float(),
    )
