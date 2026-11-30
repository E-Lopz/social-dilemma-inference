"""The interface that every agent shares, and the agent that plays a policy network."""

from typing import Protocol

import numpy as np
import torch
from torch import nn


class Agent(Protocol):
    """Anything that can play one seat.

    This is the interface proposed on ``feat/fixed-strategies``, so learned and fixed
    agents can play each other.
    """

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` new episodes."""

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One action per episode, given this seat's observations, both ``(B,)``."""
        ...


class PolicyAgent:
    """Plays a policy network (see ``networks.py``), sampling every action from it."""

    def __init__(self, policy: nn.Module) -> None:
        self.policy = policy
        self._state = None

    def reset(self, batch_size: int) -> None:
        self._state = None

    @torch.no_grad()
    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        device = next(self.policy.parameters()).device
        one_round = torch.as_tensor(obs, device=device)[:, None]  # (B, 1)
        logits, self._state = self.policy(one_round, self._state)
        # float64, because multinomial can reject float32 rows for adding up to slightly
        # more than 1. It also rejects NaN. On the CPU, because Apple GPUs lack float64.
        probs = logits[:, 0].cpu().double().softmax(dim=-1).numpy()
        return rng.multinomial(1, probs).argmax(axis=-1)
