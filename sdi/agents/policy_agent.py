"""The interface that every agent shares, and the agent that plays a policy network."""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from torch import nn


class Agent(Protocol):
    """Anything that can play one seat.

    This is the interface proposed on ``feat/fixed-strategies``, so learned and fixed
    agents can play each other. Every agent gets the env's observations as they are.
    An agent that needs another form converts them itself.
    """

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` new episodes."""

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One action per episode, given this seat's observations.

        Both arrays have one row per episode.
        """
        ...


@runtime_checkable
class MatchLearner(Agent, Protocol):
    """An agent that learns during its matches, such as those in ``match_learners.py``.

    A match is many episodes in a row against the same opponent. ``rollout.play`` calls
    ``learn`` after every round, and ``reset`` starts the next episodes but keeps what the
    agent has learned. Agents that learn in training, such as AdAlign, don't need this.
    """

    def learn(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Learn from the round just played, seen from this seat.

        Args:
            obs: what the agent saw before acting.
            actions: the actions it chose, before any execution noise.
            rewards: its own payoffs.
            next_obs: what it sees now.
            done: whether the episodes are over. Then nothing follows ``next_obs``.
        """
        ...


class PolicyAgent:
    """Plays a policy network, sampling every action from it.

    Args:
        policy: the network; see ``networks.py``.
        encode: turns observations into the network's inputs, as in ``Networks``.
    """

    def __init__(
        self, policy: nn.Module, encode: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        self.policy = policy
        self.encode = encode
        self._state = None

    def reset(self, batch_size: int) -> None:
        self._state = None

    @torch.no_grad()
    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        device = next(self.policy.parameters()).device
        one_round = torch.as_tensor(self.encode(obs), device=device)[:, None]
        logits, self._state = self.policy(one_round, self._state)
        # numpy samples in float64, which Apple GPUs don't support, so this moves the
        # logits to the CPU before converting them.
        probs = logits[:, 0].cpu().double().softmax(dim=-1).numpy()
        return rng.multinomial(1, probs).argmax(axis=-1)
