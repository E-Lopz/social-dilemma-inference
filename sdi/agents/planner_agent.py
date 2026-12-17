"""The history planner as a player: filter the opponent's type, plan, act."""

import numpy as np

from sdi.envs import START
from sdi.inference.history_planner import Planner


class PlannerAgent:
    """Plays what a ``Planner`` plans (``sdi/inference/history_planner.py``).

    It works in either seat: the planner reasons as player 0, and an observation is
    already the state from the agent's own side.
    """

    def __init__(self, planner: Planner) -> None:
        self.planner = planner
        self._memory: np.ndarray | None = None
        self._last: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        self._memory = self.planner.start(batch_size)
        self._last = None

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Learn from last round, plan, and draw this round's moves."""
        if self._memory is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        if self._last is not None:
            self._memory = self.planner.update(self._memory, self._last, obs)
        elif np.any(obs != START):
            raise RuntimeError("the first observation must be START; call reset first")
        self._last = obs.copy()
        policy = self.planner.policy(self._memory, obs)
        draws = rng.random((len(policy), 1))
        return (draws > policy.cumsum(axis=1)[:, :-1]).sum(axis=1)
