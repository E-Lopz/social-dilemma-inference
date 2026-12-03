"""Several agents that share one seat."""

from collections.abc import Sequence

import numpy as np

from sdi.agents.policy_agent import Agent


class PopulationAgent:
    """Lets several agents share one seat, each in its own block of episodes.

    Args:
        agents: the agents, in the order of their blocks.
        sizes: how many episodes each one plays. They must add up to the batch size.
    """

    def __init__(self, agents: Sequence[Agent], sizes: Sequence[int]) -> None:
        if len(agents) != len(sizes):
            raise ValueError(f"got {len(agents)} agents but {len(sizes)} sizes")
        self.agents = agents
        self.sizes = sizes
        self._boundaries = np.cumsum(sizes)[:-1]

    def reset(self, batch_size: int) -> None:
        if batch_size != sum(self.sizes):
            raise ValueError(
                f"these agents play {sum(self.sizes)} episodes, not {batch_size}"
            )
        for agent, size in zip(self.agents, self.sizes, strict=True):
            agent.reset(size)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        blocks = np.split(obs, self._boundaries)
        actions = [
            agent.act(block, rng)
            for agent, block in zip(self.agents, blocks, strict=True)
        ]
        return np.concatenate(actions)
