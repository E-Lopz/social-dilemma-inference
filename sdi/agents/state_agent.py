"""Plays a policy on the states of a ``LearningGame``."""

import numpy as np

from sdi.envs import START


class StateAgent:
    """Follows the game's state from its observations and samples from ``pi[x]``.

    An observation is the last executed joint move seen from our side, 1 + n a + b, which
    is all ``next_state[x, a, b]`` needs, so the same table plays either seat.
    """

    def __init__(self, pi: np.ndarray, next_state: np.ndarray) -> None:
        self.pi, self.next_state = pi, next_state
        self._x: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        self._x = None

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        obs = np.asarray(obs)
        if self._x is None:
            if np.any(obs != START):
                raise RuntimeError(
                    "the first observation must be START; call reset first"
                )
            self._x = np.zeros(len(obs), dtype=int)
        else:
            a, b = np.divmod(obs - 1, self.pi.shape[1])
            self._x = self.next_state[self._x, a, b]
        chance = np.cumsum(self.pi[self._x], axis=1)
        draw = (rng.random((len(obs), 1)) > chance).sum(axis=1)
        return np.minimum(draw, self.pi.shape[1] - 1)
