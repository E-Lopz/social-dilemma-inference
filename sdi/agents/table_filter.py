"""An agent that learns the opponent's table as it plays, with no list of types.

``TypeFilterAgent`` is told who the opponent might be. Here the opponent can be any
memory-1 strategy of a two-action game: a table with one unknown number per observation,
the probability p_o that it intends action 0 after seeing o. Each p_o lies on a grid of
``n_grid`` values, and the agent keeps one belief per observation over that grid
(``sdi.inference.forward_filter.factored_filter_step``): it learns the table by counting
what the opponent did after each observation, allowing for the noise.

There are ``n_grid ** 5`` possible opponents, too many for one backup each, so the rules
of ``TypeFilterAgent`` do not carry over as they are. Every round the agent builds one
opponent table per game from its belief and plans against it with a variational backup
of the rounds that are left (Levine 2018, arXiv:1805.00909, Sec. 3.1-3.2):

    Q_t(s, a) = sum_{b, s'} pi(b | o1(s)) P[s, a, b, s'] (r + V_{t+1}(s')),
    V_t(s)    = alpha log sum_a (1 / A) exp(Q_t(s, a) / alpha),   V_T = 0,
    pi_t(a | history) ∝ exp(Q_t(s_t, a) / alpha).

``rule`` says which table pi it plans against:

- ``"mean"``: the expected table, pibar[o] = E[p_o]. It is exactly what the belief
  predicts for the next move, but planning further against it treats the opponent as
  known (certainty equivalence), so the agent never acts to learn a row it has not seen.
- ``"sample"``: a table drawn from the belief, a new one every round (posterior
  sampling, Strens 2000). A draw can be more cooperative than the mean, and then the
  agent tries the rows that the mean rule leaves alone.

Neither is the best policy for an unknown opponent, which would plan on how the belief
will change. The exact rule of ``TypeFilterAgent`` is left out: its sum over the types
does not split into one term per row.
"""

import numpy as np

from sdi.envs.iterated import START, IteratedMatrixGame
from sdi.inference.forward_filter import (
    factored_filter_step,
    log_prior,
    mean_table,
    row_likelihood,
)

RULES = ("mean", "sample")


def pseudo_count_prior(
    grid: np.ndarray, expected: np.ndarray, strength: float
) -> np.ndarray:
    """A prior that leans towards a given table, ``prior[o, g]``.

        prior[o, g] ∝ grid[g] ** (k m_o) * (1 - grid[g]) ** (k (1 - m_o))

    with m_o = ``expected[o]`` and k = ``strength``. Without noise this is the belief
    of an agent that started uniform and has already watched the opponent move k times
    after each observation, cooperating a share m_o of them (a Beta(k m + 1,
    k (1 - m) + 1) density on the grid). So k is how many real observations it takes
    to outweigh the assumption, and k = 0 is the uniform prior.

    Args:
        grid: the values of p_o, shape (G,).
        expected: the probability of action 0 after each observation that the prior
            leans towards, shape (S,), in the order of the opponent's own observations.
        strength: k, at least 0.
    """
    expected = np.asarray(expected, dtype=float)
    if np.any(expected < 0) or np.any(expected > 1):
        raise ValueError("expected probabilities must be in [0, 1]")
    if strength < 0:
        raise ValueError(f"strength must be at least 0, got {strength}")
    grid = np.asarray(grid, dtype=float)
    yes = strength * expected[:, None]
    no = strength * (1.0 - expected[:, None])
    # 0 ** 0 = 1: a grid value of 0 or 1 is only ruled out by an imagined observation.
    prior = np.power(grid, yes) * np.power(1.0 - grid, no)
    return prior / prior.sum(axis=1, keepdims=True)


def backup_against(
    env: IteratedMatrixGame, tables: np.ndarray, alpha: float, t: int
) -> np.ndarray:
    """``Q_t[game, s, a]`` of the variational soft backup, one opponent table per game.

    The recursion of the module docstring from round ``n_rounds - 1`` down to ``t``.
    For one table it is ``soft_backup(env, table, alpha, "variational").q[t]`` of
    ``sdi.inference.soft_bellman`` (tested); it is repeated here because the agent
    needs a new table for every game and every round.

    Args:
        env: the iterated game; we are player 0.
        tables: ``tables[game, o, b]``, shape (B, S, A).
        alpha: temperature, finite and > 0.
        t: the round to return, 0 .. n_rounds - 1.
    """
    seen = tables[:, env.observe(np.arange(env.n_states), 1)]  # [game, s, b]
    # Under each table: where (s, a) leads, and what it pays on average.
    move = np.einsum("gsb,sabu->gsau", seen, env.transitions)
    paid = np.einsum("gsb,sabu,sabu->gsa", seen, env.transitions, env.rewards[..., 0])
    v = np.zeros((len(tables), env.n_states))
    q = paid
    for _ in range(env.n_rounds - t):
        q = paid + np.einsum("gsau,gu->gsa", move, v)
        top = q.max(axis=2, keepdims=True)
        v = top[:, :, 0] + alpha * np.log(np.exp((q - top) / alpha).mean(axis=2))
    return q


class TableFilterAgent:
    """Plays a two-action iterated matrix game against an unknown memory-1 opponent.

    It follows the shared agent interface (``reset``, ``act``) and works in either
    seat, as ``TypeFilterAgent``; the game must be symmetric.

    Args:
        env: the game the agent assumes, used for its tables only. Its ``noise`` is
            the error rate the agent assumes.
        alpha: temperature of the backup, finite and > 0.
        rule: ``"mean"`` or ``"sample"`` (module docstring).
        n_grid: number of values each p_o can take, evenly spaced from 0 to 1.
        prior: probability of each grid value, shape (n_grid,) for the same prior
            after every observation, or (S, n_grid) for one per observation of the
            opponent (see ``pseudo_count_prior``); uniform if None.

    Attributes:
        grid: the values of p_o, shape (n_grid,).
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        *,
        alpha: float,
        rule: str,
        n_grid: int,
        prior: np.ndarray | None = None,
    ) -> None:
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
        if not (np.isfinite(alpha) and alpha > 0):
            raise ValueError(f"alpha must be finite and positive, got {alpha}")
        if env.n_actions != 2:
            raise ValueError("the game must have two actions")
        if n_grid < 2:
            raise ValueError(f"n_grid must be at least 2, got {n_grid}")
        payoffs = np.asarray(env.stage.payoffs)
        if not np.array_equal(payoffs[1], payoffs[0].T):
            raise ValueError("the game must be symmetric")

        self.env = env
        self.alpha = alpha
        self.rule = rule
        self.grid = np.linspace(0.0, 1.0, n_grid)
        self._rows = np.stack([self.grid, 1.0 - self.grid], axis=1)  # [g, b]
        self._likelihood = row_likelihood(env, self._rows)  # [g, s, a, s']
        if prior is not None and np.ndim(prior) == 2:
            if len(prior) != env.n_states:
                raise ValueError(
                    f"a prior per observation needs {env.n_states} rows, "
                    f"got {len(prior)}"
                )
            self._log_prior = np.stack([log_prior(row, n_grid) for row in prior])
        else:
            self._log_prior = np.tile(log_prior(prior, n_grid), (env.n_states, 1))
        self._seen_by_other = env.observe(np.arange(env.n_states), 1)

        self._log_belief: np.ndarray | None = None  # [game, o, g]
        self._round = 0
        self._last: tuple[np.ndarray, np.ndarray] | None = None  # (state, action)

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` games: beliefs back to the prior."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self._log_belief = np.tile(self._log_prior, (batch_size, 1, 1))
        self._round = 0
        self._last = None

    @property
    def beliefs(self) -> np.ndarray:
        """``b[game, o, g]``: probability that the opponent's p_o is ``grid[g]``."""
        if self._log_belief is None:
            raise RuntimeError("call reset first")
        return np.exp(self._log_belief)

    @property
    def expected_table(self) -> np.ndarray:
        """``pibar[game, o, b]``, the opponent's table the agent expects."""
        if self._log_belief is None:
            raise RuntimeError("call reset first")
        return mean_table(self._log_belief, self._rows)

    def planned_against(
        self, log_belief: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """The opponent table the agent plans against, ``pi[game, o, b]``, by its rule.

        The sample rule draws one grid value per game and observation, by inverse CDF;
        the mean rule draws nothing.
        """
        if self.rule == "mean":
            return mean_table(log_belief, self._rows)
        cumulative = np.cumsum(np.exp(log_belief), axis=-1)[..., :-1]
        u = rng.random(log_belief.shape[:-1])
        return self._rows[(u[..., None] >= cumulative).sum(axis=-1)]

    def policy(self, tables: np.ndarray, t: int, state: np.ndarray) -> np.ndarray:
        """``pi[game, action]`` in round ``t`` when planning against ``tables``.

        Args:
            tables: ``tables[game, o, b]``, from ``planned_against``.
            t: the round, 0 .. n_rounds - 1.
            state: the agent's observation in each game, shape (B,).
        """
        q = backup_against(self.env, tables, self.alpha, t)
        q = q[np.arange(len(state)), state]  # [game, a]
        pi = np.exp((q - q.max(axis=1, keepdims=True)) / self.alpha)
        return pi / pi.sum(axis=1, keepdims=True)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Update the belief with last round and choose this round's actions.

        The update is ``factored_filter_step`` on the row the opponent played from
        last round, ``o1(s)`` for last round's observation s.

        Returns:
            Intended actions, int array of shape (B,).
        """
        log_belief = self._log_belief
        if log_belief is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        if obs.shape != (len(log_belief),):
            raise ValueError(
                f"obs must have shape {(len(log_belief),)}, got {obs.shape}"
            )
        if self._round == self.env.n_rounds:
            raise RuntimeError("the episodes are over; call reset")
        if self._last is None:
            if np.any(obs != START):
                raise ValueError("the first observation of a game must be START")
        else:
            state, action = self._last
            step = self._likelihood[:, state, action, obs].T  # [game, g]
            log_belief = self._log_belief = factored_filter_step(
                log_belief, step, self._seen_by_other[state]
            )

        tables = self.planned_against(log_belief, rng)
        pi = self.policy(tables, self._round, obs)
        actions = (rng.random(len(obs)) >= pi[:, 0]).astype(int)
        self._last = (obs.copy(), actions)
        self._round += 1
        return actions
