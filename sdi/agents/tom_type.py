"""The Bayesian Reciprocator as an opponent type: an opponent that models us back.

``bayesian_tom.py`` is the agent. This is the same model seen from the other seat, in
the form of ``sdi.inference.opponent_types.OpponentType``: start, predict, update.
"""

import numpy as np

from sdi.agents.bayesian_tom import ReciprocatorBeliefs, execution_likelihood
from sdi.agents.bayesian_tom_coin import TYPE_NAMES, reciprocator_q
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


class CoinReciprocatorType:
    """The Coin Game's reciprocator (``CoinGameReciprocator``) as an opponent type, on
    the game of its two behaviours.

    That game is an iterated matrix game: action 0 is Always Cooperate, action 1 Always
    Defect, with the per-step payoffs ``A`` of ``behaviour_payoffs``. Its memory is the
    agent's evidence ``[game, player, type]`` with player 0 = us, so its prediction of
    the partner's behaviour is the agent's own rule (``reciprocator_q``).

    Two updates:

    - ``update_soft``, during play, from what the moves say about each player's
      behaviour: ``m[k, j] += log Σ_b π_j^k(b) evidence[k, b]``. With ``evidence[k, b]
      = P(move of k | k plays behaviour b)``, at the agent's assumed error rate, this
      is exactly the agent's own update (tested).
    - ``update``, inside the planner's tree, from the behaviours themselves, with the
      matrix game's action errors.

    Args:
        env: the matrix game of the two behaviours; its noise is the error the tree
            assumes.
        payoffs: ``A[own, other]``.
        prior: the agent's prior that a player is a reciprocator.
    """

    def __init__(
        self, env: IteratedMatrixGame, payoffs: np.ndarray, prior: float
    ) -> None:
        self._payoffs = np.asarray(payoffs, dtype=float)
        self._log_prior = np.log(np.array([prior, (1 - prior) / 2, (1 - prior) / 2]))
        self._noise = env.noise
        self._kernel = noise_kernel(env)
        self._moves = np.stack(executed_moves(env), axis=1)  # [state, player]

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, 2, len(TYPE_NAMES)))

    def _intends(self, memory: np.ndarray) -> np.ndarray:
        """``pi[game, player, type, behaviour]``."""
        q = reciprocator_q(self._payoffs, self._log_prior, memory)
        intends = np.zeros((*q.shape, 3, 2))
        intends[..., 0, 0], intends[..., 0, 1] = q, 1 - q
        intends[..., 1, 0] = 1.0  # always cooperate
        intends[..., 2, 1] = 1.0  # always defect
        return intends

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self._intends(memory)[:, 1, 0] @ self._kernel

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        executed = execution_likelihood(self._intends(memory), self._noise)
        moves = self._moves[next_state]  # [game, player]
        seen = np.take_along_axis(executed, moves[:, :, None, None], axis=-1)[..., 0]
        return memory + np.log(seen)

    def update_soft(
        self,
        memory: np.ndarray,
        state: np.ndarray,
        next_state: np.ndarray,
        evidence: np.ndarray,
    ) -> np.ndarray:
        return memory + np.log(
            np.einsum("gptb,gpb->gpt", self._intends(memory), evidence)
        )
