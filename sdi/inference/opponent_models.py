"""Opponent models for the forward filter: fixed tables and learners, in one form.

``forward_filter.py`` keeps a belief over a list of fixed policy tables. Here an entry
of the list is anything that says, before every round, how likely each *executed* move
of the opponent is after each thing it may have observed:

    e[o, x] = p(opponent's executed move is x | it observed o, what we saw so far).

This is the "type as a black box from the history to action probabilities" of Albrecht,
Crandall and Ramamoorthy (2016, arXiv:1507.07688, Sec. 3.1), restricted to models that
are a table at any one time. Two kinds:

- a fixed table ``pi[o, b]`` of intended moves: ``e = pi K`` with K the env's noise
  (``executed_table``). These are the types of ``forward_filter.py``;
- a learner that counts what the opponent did (``CountingLearner``). Its table changes
  as it sees more.

Why executed moves. The state records both executed moves, and the noise is
independent per player, so one round of the game splits in two (we are player 0, and
s' records the executed moves (x0, x1)):

    p(s' | s, a, model) = K(x0 | a) * e[o1(s), x1]            (``world``).

The first factor is our own slip. It is the same under every model, so it cancels in
Bayes' rule, and the belief update only needs the second:

    b'(k) ∝ b(k) e_k[o1(s), x1].

So the belief is a function of what both players saw, not of what we intended.

A learner's probability of a whole game is the product of its predictions, one per
round (Dawid 1984), so a learner is updated exactly as a fixed table is: multiply its
weight by what it said about the move that came. The learner here is the
Krichevsky-Trofimov estimator, the one at the nodes of Context Tree Weighting (Veness
et al. 2011, arXiv:0909.0801, Eq. 20): the Bayes prediction under a Dirichlet(1/2)
prior on the executed-move probabilities of each context,

    e[o, x] = (n[c(o), x] + 1/2) / (n[c(o)] + A / 2),

with n the counts so far and c(o) the context that observation o falls in. Three
context maps give three learners of growing memory: ``"none"`` (one context: the
opponent does the same whatever happened), ``"reactive"`` (it answers our last move)
and ``"one"`` (full memory-1, one context per observation). A learner with fewer
contexts pools its evidence and so learns faster; the belief over the list decides
which one fits, which is the idea of Context Tree Weighting at depth one.

The prior is on executed moves, so it also covers probabilities closer to 0 or 1 than
the noise allows any real intention to produce. That keeps the counting exact.
"""

import numpy as np

from sdi.envs.iterated import START, IteratedMatrixGame

MEMORIES = ("none", "reactive", "one")


def noise_kernel(env: IteratedMatrixGame) -> np.ndarray:
    """``K[a, x]``, probability that intended action a is executed as x."""
    n = env.n_actions
    return env.transitions[START, :, 0, 1:].reshape(n, n, n).sum(axis=2)


def executed_moves(env: IteratedMatrixGame) -> tuple[np.ndarray, np.ndarray]:
    """``(x0[s], x1[s])``: the executed moves that state s records, -1 for START."""
    states = np.arange(env.n_states)
    x0, x1 = np.divmod(states - 1, env.n_actions)
    return np.where(states == START, -1, x0), np.where(states == START, -1, x1)


def executed_table(env: IteratedMatrixGame, table: np.ndarray) -> np.ndarray:
    """``e[..., o, x] = sum_b table[..., o, b] K[b, x]``: a table of intended moves as
    the executed moves it leads to."""
    table = np.asarray(table, dtype=float)
    if table.shape[-2:] != (env.n_states, env.n_actions):
        raise ValueError(
            f"a table must end in shape {(env.n_states, env.n_actions)}, "
            f"got {table.shape}"
        )
    if np.any(table < 0) or not np.allclose(table.sum(axis=-1), 1.0):
        raise ValueError("each row of a table must be a distribution")
    return table @ noise_kernel(env)


def world(env: IteratedMatrixGame, executed: np.ndarray) -> np.ndarray:
    """One round under a model, ``w[..., s, a, s'] = K(x0 | a) e[..., o1(s), x1]``,
    with (x0, x1) the executed moves s' records; 0 for s' = START.

    Args:
        executed: ``e[..., o, x]``, shape (..., S, A).

    Returns:
        Shape (..., S, A, S); every ``w[..., s, a, :]`` sums to 1.
    """
    x0, x1 = executed_moves(env)
    seen = env.observe(np.arange(env.n_states), 1)
    ours = noise_kernel(env)[:, x0[1:]]  # [a, s']
    theirs = np.asarray(executed)[..., seen, :][..., x1[1:]]  # [..., s, s']
    w = np.zeros((*theirs.shape[:-1], env.n_actions, env.n_states))
    w[..., 1:] = ours * theirs[..., None, :]
    return w


def soft_q(
    env: IteratedMatrixGame, executed: np.ndarray, alpha: float, start: int = 0
) -> np.ndarray:
    """Variational soft backup against a batch of models, rounds ``start .. T - 1``.

        Q_t(s, a) = sum_{s'} w[s, a, s'] (r(s') + V_{t+1}(s')),
        V_t(s)    = alpha log sum_a (1 / A) exp(Q_t(s, a) / alpha),   V_T = 0,

    with ``w`` of ``world``. For a fixed table it is
    ``soft_backup(env, table, alpha, "variational").q`` of ``soft_bellman.py`` (Levine
    2018, arXiv:1805.00909, Sec. 3.1-3.2), which the tests check; it is repeated here
    for a batch, since a learner has a new table in every game and every round.

    Args:
        executed: ``e[g, o, x]``, shape (G, S, A).
        alpha: temperature, finite and > 0.
        start: first round to return.

    Returns:
        ``Q[g, t - start, s, a]``, shape (G, T - start, S, A).
    """
    if not (np.isfinite(alpha) and alpha > 0):
        raise ValueError(f"alpha must be finite and positive, got {alpha}")
    w = world(env, executed)  # [g, s, a, s']
    paid = w @ env.rewards[0, 0, 0, :, 0]  # [g, s, a]
    q = np.zeros((len(w), env.n_rounds - start, env.n_states, env.n_actions))
    v = np.zeros((len(w), env.n_states))
    for i in range(env.n_rounds - start - 1, -1, -1):
        q[:, i] = paid + np.einsum("gsau,gu->gsa", w, v)
        v = soft_value(q[:, i], alpha)
    return q


def soft_value(q: np.ndarray, alpha: float) -> np.ndarray:
    """``alpha log mean_a exp(q / alpha)`` over the last axis, max-shifted."""
    top = q.max(axis=-1, keepdims=True)
    return top[..., 0] + alpha * np.log(np.exp((q - top) / alpha).mean(axis=-1))


class CountingLearner:
    """A model of the opponent that counts its executed moves, per context.

    The counts are passed in and returned, never stored, so that a planner can try
    out "what if it does x next" without touching the real ones.

    Args:
        env: the iterated game; we are player 0.
        memory: ``"none"``, ``"reactive"`` or ``"one"`` (module docstring).

    Attributes:
        contexts: ``c[o]``, the context of each observation of the opponent.
        n_contexts: how many contexts there are.
    """

    def __init__(self, env: IteratedMatrixGame, memory: str) -> None:
        if memory not in MEMORIES:
            raise ValueError(f"memory must be one of {MEMORIES}, got {memory!r}")
        obs = np.arange(env.n_states)
        if memory == "none":
            contexts = np.zeros(env.n_states, dtype=int)
        elif memory == "reactive":
            # The opponent sees (its own move, ours); it answers ours. The first
            # round, with nothing to answer, is a context of its own.
            contexts = np.where(obs == START, 0, 1 + (obs - 1) % env.n_actions)
        else:
            contexts = obs
        self.memory = memory
        self.contexts = contexts
        self.n_contexts = int(contexts.max()) + 1
        self._n_actions = env.n_actions

    def start(self, batch_size: int) -> np.ndarray:
        """Counts before anything is seen, ``n[game, context, x]``, all 0."""
        return np.zeros((batch_size, self.n_contexts, self._n_actions))

    def predict(self, counts: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """``e[game, x]`` after the opponent observed ``seen[game]``:
        ``(n[c, x] + 1/2) / (n[c] + A / 2)`` with c the context of what it saw."""
        n = counts[np.arange(len(counts)), self.contexts[seen]]
        return (n + 0.5) / (n.sum(axis=1, keepdims=True) + 0.5 * self._n_actions)

    def table(self, counts: np.ndarray) -> np.ndarray:
        """``e[game, o, x]``: ``predict`` for every observation at once."""
        n = counts[:, self.contexts]
        return (n + 0.5) / (n.sum(axis=2, keepdims=True) + 0.5 * self._n_actions)

    def update(
        self, counts: np.ndarray, seen: np.ndarray, executed: np.ndarray
    ) -> np.ndarray:
        """The counts after the opponent observed ``seen[game]`` and its executed
        move was ``executed[game]``. Returns new counts; the input is not changed."""
        out = counts.copy()
        out[np.arange(len(counts)), self.contexts[seen], executed] += 1.0
        return out
