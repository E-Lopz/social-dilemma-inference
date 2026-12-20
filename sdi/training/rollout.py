"""Playing batches of episodes between two agents."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sdi.agents.policy_agent import Agent, MatchLearner
from sdi.envs import Env


@dataclass(frozen=True)
class Rollout:
    """A batch of whole episodes, as numpy arrays.

    Each array starts with axes for the episode, round and player, ``(B, T, 2)``.

    Attributes:
        obs: ``obs[b, t, i]`` is what player ``i`` saw *before* acting in round ``t``,
            as the env gave it.
        actions: ``actions[b, t, i]`` is the action player ``i`` chose, before any
            execution noise. If there is noise, only player ``i`` knows it.
        executed: ``executed[b, t, i]`` is the action that player ``i`` ended up doing.
            The payoffs and what both players see next follow from it.
        rewards: ``rewards[b, t, i]`` is player ``i``'s payoff for round ``t``.
    """

    obs: np.ndarray
    actions: np.ndarray
    executed: np.ndarray
    rewards: np.ndarray


def play(
    env: Env, agents: Sequence[Agent], batch_size: int, rng: np.random.Generator
) -> Rollout:
    """Play ``batch_size`` whole episodes, with one agent per seat.

    Agents that learn during their matches (``MatchLearner``) learn after every round.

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
    learners = [
        (i, agent) for i, agent in enumerate(agents) if isinstance(agent, MatchLearner)
    ]
    steps = []
    done = False
    while not done:
        actions = np.stack(
            [agent.act(obs[:, i], rng) for i, agent in enumerate(agents)], axis=1
        )
        next_obs, rewards, done, info = env.step(actions)
        for i, agent in learners:
            agent.learn(obs[:, i], actions[:, i], rewards[:, i], next_obs[:, i], done)
        steps.append((obs, actions, info["executed"], rewards))
        obs = next_obs
    return Rollout(*(np.stack(x, axis=1) for x in zip(*steps, strict=True)))
