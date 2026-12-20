"""Opponents that break the assumptions of our planners, to test them on purpose.

Both designs assume something about the opponent within a game. Design A (the history
planner) assumes its type is fixed. Design B (the reactive agent) assumes its answer to
the last round is fixed, except for rare changes. These players do not follow either:

- ``Switcher`` plays one agent for the first rounds and another after that, a
  "distribution shift" in the middle of a game.
- ``QLearner`` learns during the game, by tabular Q-learning on the last round. It is
  the simplest learning opponent: its next policy depends on what we did, which is
  what opponent shaping (LOLA, LOQA, AdAlign) is about.
"""

import numpy as np

from sdi.envs import START, IteratedMatrixGame


class Switcher:
    """Plays ``first`` for ``at`` rounds, then ``then`` until the end.

    Both agents see every observation from the start, so a stateful second agent (such
    as ToM) has followed the game when it takes over. With ``fresh`` the second agent
    has seen nothing: its first observation, at the switch, is ``START``, as if a new
    player sat down.
    """

    def __init__(self, first, then, at: int, fresh: bool = False) -> None:
        if at < 1:
            raise ValueError(f"switch after at least one round, got {at}")
        self.first, self.then, self.at, self.fresh = first, then, at, fresh
        self._t = 0

    def reset(self, batch_size: int) -> None:
        self.first.reset(batch_size)
        self.then.reset(batch_size)
        self._t = 0

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        a = self.first.act(obs, rng)
        self._t += 1
        if self.fresh:
            if self._t <= self.at:
                return a
            seen = np.full_like(obs, START) if self._t == self.at + 1 else obs
            return self.then.act(seen, rng)
        b = self.then.act(obs, rng)
        return a if self._t <= self.at else b


class QLearner:
    """Tabular Q-learning during the game, on the five states of an iterated matrix
    game (start, CC, CD, DC, DD in its own view), with epsilon-greedy moves.

    After each round, with r its own payoff and s' the new state,

        Q(s, a) <- Q(s, a) + lr [r + gamma max_a' Q(s', a') - Q(s, a)].

    Args:
        env: the game, for its payoffs.
        lr: learning rate.
        gamma: discount; 0 makes it myopic, so it learns to defect in a Prisoner's
            Dilemma whatever we do.
        epsilon: chance of a random move.
        q0: the starting value of every Q; above the game's payoffs it is optimistic and
            tries every move early.
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        *,
        lr: float,
        gamma: float,
        epsilon: float,
        q0: float,
    ) -> None:
        if env.n_actions != 2:
            raise ValueError("QLearner needs a two-action game")
        self.payoff = np.asarray(env.stage.payoffs[0], dtype=float)  # R[own, other]
        self.lr, self.gamma, self.epsilon, self.q0 = lr, gamma, epsilon, q0
        self.n_states = env.n_states
        self._q: np.ndarray | None = None
        self._last: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        self._q = np.full((batch_size, self.n_states, 2), float(self.q0))
        self._last = None

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        q = self._q
        if q is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        games = np.arange(len(obs))
        if self._last is not None:
            joint = obs - 1  # 2x + y, x its own executed move
            x = joint // 2  # it learns from what it did, errors included
            reward = self.payoff[x, joint % 2]
            target = reward + self.gamma * q[games, obs].max(axis=1)
            q[games, self._last, x] += self.lr * (target - q[games, self._last, x])
        elif np.any(obs != START):
            raise RuntimeError("the first observation must be START; call reset first")
        greedy = q[games, obs].argmax(axis=1)
        explore = rng.random(len(obs)) < self.epsilon
        self._last = obs.copy()
        return np.where(explore, rng.integers(0, 2, len(obs)), greedy)
