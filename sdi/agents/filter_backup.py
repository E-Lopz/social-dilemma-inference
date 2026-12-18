"""Our forward filter, with a plain soft Bellman backup for planning.

The two halves of control as inference are kept apart, and talk through one table:

- forward (``Planner``'s filter, ``sdi/inference/history_planner.py``): the belief b(k)
  over the opponent types, which may have memories and may change (``hazard``), gives
  the next-move prediction p(x | s) = sum_k b(k) p(x | s, m_k, k) (``Planner.predictive``);
- backward (``sdi.inference.soft_bellman.soft_backup``, variational): plan against that
  table for the rest of the game, and play pi_t(a | s_t) ∝ exp(Q_t(s_t, a) / alpha).

The backup assumes the table stays as it is now until the end. So it misses what the
history planner sees: that our move changes what a reciprocator thinks of us, and with it
the table. It replans every round, so the table it uses is always the latest. It also
plays for its own payoff only (no ``care``). This is certainty equivalence (Bertsekas,
Dynamic Programming, Vol. 1, Sec. 6.1), as in ``reactive_agent.py``.
"""

import numpy as np

from sdi.envs import START, IteratedMatrixGame
from sdi.inference.history_planner import Planner
from sdi.inference.opponent_models import noise_kernel
from sdi.inference.soft_bellman import soft_backup


def intended_table(env: IteratedMatrixGame, executed: np.ndarray) -> np.ndarray:
    """``pi[o, b]`` of intended moves from executed ones ``e[s, x]`` (states from our
    side), for ``soft_backup``, which adds the errors itself.

        e = pi K  =>  pi = e K^-1,  clipped to [0, 1] and renormalised,

    then re-indexed by the opponent's own observation.
    """
    pi = np.clip(np.linalg.solve(noise_kernel(env).T, executed.T).T, 0, None)
    pi /= pi.sum(axis=1, keepdims=True)
    seen = env.observe(np.arange(env.n_states), 1)
    out = np.empty_like(pi)
    out[seen] = pi
    return out


class FilterBackupAgent:
    """Filters with a ``Planner``, plans with ``soft_backup``. Either seat."""

    def __init__(self, planner: Planner) -> None:
        self.planner = planner
        self._memory: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self._round = 0
        self._games: dict[int, IteratedMatrixGame] = {}

    def _game(self, rounds: int) -> IteratedMatrixGame:
        """The assumed game, cut to the rounds that are left."""
        if rounds not in self._games:
            env = self.planner.env
            self._games[rounds] = IteratedMatrixGame(
                env.stage, n_rounds=rounds, noise=env.noise
            )
        return self._games[rounds]

    def reset(self, batch_size: int) -> None:
        self._memory = self.planner.start(batch_size)
        self._last = None
        self._round = 0

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Filter last round, back up against the prediction, draw this round's moves."""
        if self._memory is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        if self._last is not None:
            self._memory = self.planner.update(self._memory, self._last, obs)
        elif np.any(obs != START):
            raise RuntimeError("the first observation must be START; call reset first")
        self._last = obs.copy()
        game = self._game(self.planner.env.n_rounds - self._round)
        self._round += 1
        tables = self.planner.predictive(self._memory)
        rows, back = np.unique(
            np.column_stack([obs, tables.reshape(len(obs), -1)]),
            axis=0,
            return_inverse=True,
        )
        policy = np.empty((len(rows), game.n_actions))
        for i, row in enumerate(rows):
            table = intended_table(game, row[1:].reshape(tables.shape[1:]))
            policy[i] = soft_backup(
                game, table, self.planner.alpha, "variational"
            ).policy[0, int(row[0])]
        policy = policy[back.ravel()]
        draws = rng.random((len(policy), 1))
        return (draws > policy.cumsum(axis=1)[:, :-1]).sum(axis=1)
