"""The Bayesian Reciprocator as an opponent type: an opponent that models us back.

``bayesian_tom.py`` is the agent. This is the same model seen from the other seat, in
the form of ``sdi.inference.opponent_types.OpponentType``: start, predict, update.
"""

import numpy as np

from sdi.agents.bayesian_tom import ReciprocatorBeliefs
from sdi.envs import IteratedMatrixGame
from sdi.inference.opponent_models import executed_moves, noise_kernel


class ReciprocatorType:
    """The reciprocator of Kleiman-Weiner et al. (2025) in the opponent's seat.

    Its memory is the evidence behind its two beliefs (paper Eq. 3):

        m[k, j] = sum_t log p(executed move of player k in round t | k is of type j).

    k = 0 is what it thinks of us. k = 1 is what it thinks we think of it, which it
    needs to judge us: defecting against a known defector is not held against us. Both
    use only moves both players saw, so we can compute its memory exactly.

    It assumes we are a reciprocator or one of its strategies, never a planner. So this
    cuts the "I think that you think" regress at one level: it is a model of a ToM
    agent, not of a copy of us.

    Args:
        env: the iterated game. Its noise is the opponent's action error.
        beliefs: the model the opponent uses, with its own prior, strategies and assumed
            noise. Only used for its rules: each call loads the memory it is given.
    """

    def __init__(self, env: IteratedMatrixGame, beliefs: ReciprocatorBeliefs) -> None:
        if env.n_actions != 2:
            raise ValueError("the reciprocator needs a game with two actions")
        self._beliefs = beliefs
        self._kernel = noise_kernel(env)
        self._moves = np.stack(executed_moves(env), axis=1)  # [state, player]

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, 2, len(self._beliefs.type_names)))

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        self._beliefs.resume(self._moves[state], memory)
        return self._beliefs.reciprocator_policy(1) @ self._kernel

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        self._beliefs.resume(self._moves[state], memory)
        self._beliefs.update(self._moves[next_state])
        return self._beliefs.evidence
