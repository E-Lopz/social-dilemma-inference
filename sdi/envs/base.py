"""The interface that every game shares. ``README.md`` describes the conventions."""

from abc import ABC, abstractmethod

import numpy as np


class Env(ABC):
    """A two-player game, simulated for a batch of episodes at once.

    Each player gets its own observations, from its own side of the game. How they look
    depends on the game: numbers in the matrix games, for example. Agents that need
    another form, such as neural networks, convert them with ``encode``.
    """

    @property
    @abstractmethod
    def n_actions(self) -> int:
        """Actions per player."""

    @property
    @abstractmethod
    def input_shape(self) -> tuple[int, ...]:
        """Shape of one observation after ``encode``."""

    @abstractmethod
    def reset(
        self, *, seed: int | np.random.Generator | None, batch_size: int = 1
    ) -> np.ndarray:
        """Start ``batch_size`` episodes.

        Args:
            seed: seed or generator for all the game's randomness. Required on the
                first reset; pass ``None`` afterwards to keep drawing from the same
                generator.
            batch_size: number of episodes played in parallel.

        Returns:
            The first observations: ``obs[b, i]`` is what player ``i`` sees in episode
            ``b``.
        """

    @abstractmethod
    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, np.ndarray]]:
        """Play one step in every episode.

        Args:
            actions: intended actions, int array of shape ``(batch_size, 2)``.

        Returns:
            obs: the next observations, as in ``reset``.
            rewards: each player's payoff, floats of shape ``(batch_size, 2)``.
            done: whether the episodes are over. They all end together.
            info: extra information. Every game gives ``executed``, the actions after
                its execution noise, shape ``(batch_size, 2)``. The rest depends on the
                game.
        """

    @abstractmethod
    def encode(self, obs: np.ndarray) -> np.ndarray:
        """Convert observations into input for neural networks.

        Args:
            obs: observations as ``reset`` and ``step`` return them, with any leading
                axes, such as episodes and rounds.

        Returns:
            float32, the default dtype of network weights: one array of shape
            ``input_shape`` for each observation, after the same leading axes.
        """


class FiniteEnv(Env):
    """A game with a fixed number of rounds and a finite number of states.

    States and observations are numbered ``0, ..., n_states - 1``. So policies and
    values can be tables, and the expected returns of two such policies can be
    calculated exactly.

    Attributes:
        n_states: number of states, and of observations.
        n_rounds: rounds per episode.
    """

    n_states: int
    n_rounds: int

    @abstractmethod
    def observe(self, state: np.ndarray | int, player: int) -> np.ndarray:
        """What ``player`` observes in the given state(s)."""

    @abstractmethod
    def expected_returns(
        self, pi0: np.ndarray, pi1: np.ndarray, gamma: float = 1.0
    ) -> np.ndarray:
        """Each player's exact expected discounted return, shape ``(2,)``.

        Args:
            pi0, pi1: the players' policies, ``pi[obs, action]`` or, if they change with
                the round, ``pi[t, obs, action]``.
            gamma: discount factor.
        """
