"""Opponent types with a memory: what "theta" is in the graphical model.

A type theta is a kind of opponent, drawn once before the game and hidden from us. It is
three things (we are player 0, the opponent is player 1):

    m_0     = start                       what it remembers before the first round
    e(x)    = p(x | s_t, m_t, theta)      its executed move this round
    m_{t+1} = f_theta(m_t, s_t, s_{t+1})  what it remembers after the round

``s_{t+1}`` records both executed moves of round t, so f_theta sees our move and its own.
Two things follow from f_theta using only what both players saw:

- we can compute m_t ourselves for every type, so theta is the only hidden variable and
  the filter stays Bayes' rule, b'(theta) ∝ b(theta) p(x_t | s_t, m_t, theta);
- a planner can ask "what will it think of me if I do this?", because our move changes
  m_{t+1} and through it the opponent's later moves.

A type without memory is a fixed policy table (``TableType``), the only kind that
``forward_filter.py`` has. ``GrimType`` is the smallest type that needs a memory. The
reciprocator of Kleiman-Weiner et al. (2025), whose memory is its belief about us, is
``sdi.agents.tom_type.ReciprocatorType``, next to the agent it describes.

Executed moves, not intended ones, for the reason in ``opponent_models.py``: our own slip
is the same under every type and cancels in the filter.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from sdi.envs import COOPERATE, DEFECT, START, IteratedMatrixGame
from sdi.inference.opponent_models import (
    CountingLearner,
    executed_moves,
    executed_table,
    noise_kernel,
)


class OpponentType(Protocol):
    """One theta. Memories are passed in and returned, never stored or changed in
    place, so a planner can try out moves without touching the real game.

    A memory is an array whose first axis is the game; the rest is up to the type. All
    states are the env's, that is, from our side.
    """

    def start(self, batch_size: int) -> np.ndarray:
        """``m_0`` for ``batch_size`` games."""
        ...

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        """``e[game, x] = p(x | state, memory, theta)``, its executed move."""
        ...

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        """``f_theta``: the memory after a round that went from ``state`` to
        ``next_state``."""
        ...


class TableType:
    """A fixed memory-1 strategy. It remembers nothing beyond the state.

    Args:
        env: the iterated game. Its noise is the opponent's action error.
        table: ``pi[o, b]``, intended moves, indexed by the opponent's own observation.
    """

    def __init__(self, env: IteratedMatrixGame, table: np.ndarray) -> None:
        seen = env.observe(np.arange(env.n_states), 1)
        self._executed = executed_table(env, table)[seen]  # [state, x]

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, 0))

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self._executed[state]

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        return memory

    def update_soft(
        self,
        memory: np.ndarray,
        state: np.ndarray,
        next_state: np.ndarray,
        evidence: np.ndarray,
    ) -> np.ndarray:
        return memory


class GrimType:
    """Cooperates until we defect once, then intends to defect forever.

    Its memory is one flag, "have they ever defected?". The table ``GRIM`` only
    approximates this when moves can slip: it reads the last round alone, so it can
    forgive by accident.
    """

    def __init__(self, env: IteratedMatrixGame) -> None:
        intends = np.zeros((2, env.n_states, env.n_actions))
        intends[0, :, COOPERATE] = 1.0
        intends[1, :, DEFECT] = 1.0
        self._executed = executed_table(env, intends)[:, START]  # [flag, x]
        self._ours = executed_moves(env)[0]

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros(batch_size, dtype=bool)

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self._executed[memory.astype(int)]

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        return memory | (self._ours[next_state] != COOPERATE)


class PolicyType:
    """An opponent that plays a given policy of the whole history, such as one of our
    own planners (``history_planner.plan``).

    This is how a planner can have "someone like me" on its list without the endless
    "I think that you think": the planner of level n lists the one of level n - 1, which
    is already computed. So the copy it has in mind is one level simpler than itself.

    Its memory is the round and the history so far, as ``(t, h)`` with h numbered from
    the opponent's side (``history_planner.py``). All games of a batch must be in the
    same round.

    Args:
        env: the iterated game. Its noise is the opponent's action error.
        policy: ``policy[t][h, b]``, its intended moves, seen from its own side.
    """

    def __init__(self, env: IteratedMatrixGame, policy: Sequence[np.ndarray]) -> None:
        kernel = noise_kernel(env)
        self._executed = [np.asarray(p) @ kernel for p in policy]
        self._swap = env.observe(np.arange(env.n_states), 1)
        self._joint = env.n_actions**2

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, 2), dtype=int)

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        t = memory[0, 0]
        if np.any(memory[:, 0] != t):
            raise ValueError("the games of a batch must be in the same round")
        return self._executed[t][memory[:, 1]]

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        seen = self._swap[next_state] - 1
        return np.stack([memory[:, 0] + 1, memory[:, 1] * self._joint + seen], axis=1)


class UnknownTableType:
    """Some memory-1 strategy we were not told about: a table whose five rows each have
    an unknown probability of cooperating, with a Beta(1/2, 1/2) prior per row.

    The table is integrated out, so the type's memory is the counts n[s, x] of what it
    did after each state, and it predicts the posterior mean

        p(x | s, n) = (n[s, x] + 1/2) / (n[s] + A / 2)

    (``CountingLearner`` with memory one, indexed by our side of the state). Because the
    counts are the memory, a planner sees that a move of ours tells it about a row it
    has not seen yet: it can plan to probe (Bayes-adaptive).

    With ``forget`` rho < 1 every count shrinks by rho each round, so an old table fades
    after a change. rho = 1 - h is the usual approximation for a table that may change
    with hazard h.
    """

    def __init__(self, env: IteratedMatrixGame, *, forget: float = 1.0) -> None:
        if not 0 < forget <= 1:
            raise ValueError(f"forget must be in (0, 1], got {forget}")
        self.forget = forget
        self._learner = CountingLearner(env, "one")
        self._theirs = executed_moves(env)[1]

    def start(self, batch_size: int) -> np.ndarray:
        return self._learner.start(batch_size)

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self._learner.predict(memory, state)

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        return self._learner.update(
            self.forget * memory, state, self._theirs[next_state]
        )

    def update_soft(
        self,
        memory: np.ndarray,
        state: np.ndarray,
        next_state: np.ndarray,
        evidence: np.ndarray,
    ) -> np.ndarray:
        """Count only clear evidence, as ``StrangerType.update_soft``."""
        theirs = evidence[:, 1]
        clear = theirs.max(axis=1) >= 2 * theirs.min(axis=1)
        counted = self._learner.update(
            self.forget * memory, state, theirs.argmax(axis=1)
        )
        clear = clear.reshape(-1, *[1] * (memory.ndim - 1))
        return np.where(clear, counted, self.forget * memory)


class StrangerType:
    """Someone we have no model of: it cooperates with some unknown probability,
    whatever we do.

    The biased coin with a Beta(1/2, 1/2) prior. Its memory is the counts of what it
    did, and it predicts (n_x + 1/2) / (n + A / 2): ``CountingLearner`` without memory
    of the past moves. With a small prior it only matters when every other type
    predicts badly. It keeps the planner from trusting the closest wrong type.
    """

    def __init__(self, env: IteratedMatrixGame) -> None:
        self._learner = CountingLearner(env, "none")
        self._theirs = executed_moves(env)[1]

    def start(self, batch_size: int) -> np.ndarray:
        return self._learner.start(batch_size)

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self._learner.predict(memory, state)

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        return self._learner.update(memory, state, self._theirs[next_state])

    def update_soft(
        self,
        memory: np.ndarray,
        state: np.ndarray,
        next_state: np.ndarray,
        evidence: np.ndarray,
    ) -> np.ndarray:
        """Count the opponent's move only when the evidence clearly says which it was
        (one move at least twice as likely as the other); see ``Planner.update_soft``."""
        theirs = evidence[:, 1]
        clear = theirs.max(axis=1) >= 2 * theirs.min(axis=1)
        counted = self._learner.update(memory, state, theirs.argmax(axis=1))
        clear = clear.reshape(-1, *[1] * (memory.ndim - 1))
        return np.where(clear, counted, memory)
