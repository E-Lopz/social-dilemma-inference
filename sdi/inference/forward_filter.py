"""Forward filtering: the belief over the opponent's type, updated from what was played.

The soft Bellman backup (``soft_bellman.py``) plans against an opponent it is given. Here
the opponent is one of a finite list of types theta, each a fixed policy table, drawn
once before the game and never shown to us. The state is observed, so the type is the
only hidden variable, and the forward message of the graphical model is the belief over
it. With our intended action a_t and the state s_t (we are player 0):

    b_0(theta)     = prior(theta)
    b_{t+1}(theta) ∝ b_t(theta) L[theta, s_t, a_t, s_{t+1}]
    L[theta, s, a, s'] = p(s' | s, a, theta) = sum_b pi_theta(b | o1(s)) P[s, a, b, s']

``o1(s)`` is the opponent's view of the state and ``P`` the env's transition table, so
the execution noise is the env's own. This is the forward algorithm of a hidden Markov
model (Rabiner 1989) whose hidden variable never changes, which leaves Bayes' rule once
per round. It is the belief update of Kleiman-Weiner et al. (2025, Eq. 3) restricted to
fixed strategies, with the likelihood read from the env's tables instead of written by
hand, so any number of actions works.

No correction for optimality is needed. In control as inference (Levine 2018,
arXiv:1805.00909, Sec. 2.2) every round has an optimality variable that depends on the
reward. Our rewards depend only on (s, a, s'), all observed, so given the history the
past optimality variables say nothing more about theta.

Beliefs are kept as logs, since a long game multiplies many small numbers.

Without a list of types (``row_likelihood``, ``factored_filter_step``, ``mean_table``).
The opponent is any table ``pi[o, b]`` whose rows are each one of G candidate rows, so
there are G^S types. With a prior that is independent across observations, the belief
stays independent: a round in which the opponent saw o only says something about row o.
So S small beliefs over G candidates replace one belief over G^S types,

    b_t(theta) = prod_o b_t^o(theta_o),
    b_{t+1}^o(g) ∝ b_t^o(g) * sum_b rows[g, b] P[s_t, a_t, b, s_{t+1}]   for o = o1(s_t),

and the other rows are left as they were. This is learning the opponent's table by
counting, on a grid (with no noise and a uniform prior it is the Beta-Bernoulli update).
The tests check it against the filter above run on all G^S types.
"""

import numpy as np

from sdi.envs.iterated import IteratedMatrixGame


def _check_types(env: IteratedMatrixGame, types: np.ndarray) -> np.ndarray:
    types = np.asarray(types, dtype=float)
    shape = (env.n_states, env.n_actions)
    if types.ndim != 3 or len(types) < 1 or types.shape[1:] != shape:
        raise ValueError(
            f"types must have shape (n_types >= 1, {shape[0]}, {shape[1]}), "
            f"got {types.shape}"
        )
    if np.any(types < 0) or not np.allclose(types.sum(axis=-1), 1.0):
        raise ValueError("each row of a type's table must be a distribution")
    return types


def log_prior(prior: np.ndarray | None, n_types: int) -> np.ndarray:
    """``log prior(theta)``, shape (n_types,); uniform if ``prior`` is None.

    A type with prior 0 is allowed (its log is -inf) and stays at 0 forever.
    """
    if prior is None:
        return np.full(n_types, -np.log(n_types))
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (n_types,):
        raise ValueError(f"prior must have shape {(n_types,)}, got {prior.shape}")
    if np.any(prior < 0) or not np.isclose(prior.sum(), 1.0):
        raise ValueError("prior must be a distribution over the types")
    with np.errstate(divide="ignore"):
        return np.log(prior / prior.sum())


def type_likelihood(env: IteratedMatrixGame, types: np.ndarray) -> np.ndarray:
    """What each type makes of one transition, ``L[theta, s, a, s']``.

        L[theta, s, a, s'] = sum_b types[theta, o1(s), b] * P[s, a, b, s']

    with ``o1(s) = env.observe(s, 1)``. The opponent's intended move b is never seen, so
    it is summed out; what is left is the likelihood term of the forward algorithm.
    Each ``L[theta, s, a, :]`` sums to 1.

    Args:
        env: the iterated game; we are player 0.
        types: ``types[theta, o, b]``, shape (n_types, S, A): each type's policy table,
            indexed by the opponent's own observation.

    Returns:
        Shape (n_types, S, A, S).
    """
    types = _check_types(env, types)
    seen = types[:, env.observe(np.arange(env.n_states), 1)]  # [theta, s, b]
    return np.einsum("ksb,sabu->ksau", seen, env.transitions)


def filter_step(log_belief: np.ndarray, likelihood: np.ndarray) -> np.ndarray:
    """One step of the filter, for any batch shape.

        log b'(theta) = log b(theta) + log L(theta) - log sum_theta b(theta) L(theta)

    Args:
        log_belief: ``log b(theta)``, shape (..., n_types).
        likelihood: ``L(theta)`` of what was just observed, same shape.

    Raises:
        ValueError: if the observation is impossible under every type the belief still
            holds, so there is no posterior. Without noise, one move off a type's table
            rules it out for good; a model with a little noise avoids this.
    """
    with np.errstate(divide="ignore"):
        log_post = log_belief + np.log(likelihood)
    top = log_post.max(axis=-1, keepdims=True)
    if np.any(np.isneginf(top)):
        raise ValueError(
            "an observation is impossible under every type; assume some noise"
        )
    log_post = log_post - top
    return log_post - np.log(np.exp(log_post).sum(axis=-1, keepdims=True))


def forward_filter(
    env: IteratedMatrixGame,
    types: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    """The belief after every round of one observed game.

    Runs ``filter_step`` with ``L[theta, s_t, a_t, s_{t+1}]`` of ``type_likelihood``
    for t = 0 .. n - 1 (equations in the module docstring).

    Args:
        env: the iterated game; we are player 0.
        types: ``types[theta, o, b]``, shape (n_types, S, A).
        states: the states ``s_0 .. s_n``, shape (n + 1,).
        actions: our intended actions ``a_0 .. a_{n-1}``, shape (n,).
        prior: ``prior(theta)``, shape (n_types,); uniform if None.

    Returns:
        ``b[t, theta]``, shape (n + 1, n_types): the belief before round t, so ``b[0]``
        is the prior. Every row sums to 1.
    """
    states, actions = np.asarray(states), np.asarray(actions)
    if states.ndim != 1 or actions.shape != (len(states) - 1,):
        raise ValueError(
            "need states of shape (n + 1,) and actions of shape (n,), got "
            f"{states.shape} and {actions.shape}"
        )
    likelihood = type_likelihood(env, types)
    log_belief = np.empty((len(states), len(likelihood)))
    log_belief[0] = log_prior(prior, len(likelihood))
    for t, a in enumerate(actions):
        seen = likelihood[:, states[t], a, states[t + 1]]
        log_belief[t + 1] = filter_step(log_belief[t], seen)
    return np.exp(log_belief)


def row_likelihood(env: IteratedMatrixGame, rows: np.ndarray) -> np.ndarray:
    """What each candidate row makes of one transition, ``L[g, s, a, s']``.

        L[g, s, a, s'] = sum_b rows[g, b] * P[s, a, b, s']

    ``type_likelihood`` for an opponent that plays ``rows[g]`` in state s, whatever it
    plays elsewhere.

    Args:
        env: the iterated game; we are player 0.
        rows: ``rows[g, b]``, shape (G, A): the candidates for one row of the
            opponent's table, each a distribution over its actions.

    Returns:
        Shape (G, S, A, S).
    """
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or len(rows) < 1 or rows.shape[1] != env.n_actions:
        raise ValueError(
            f"rows must have shape (G >= 1, {env.n_actions}), got {rows.shape}"
        )
    if np.any(rows < 0) or not np.allclose(rows.sum(axis=-1), 1.0):
        raise ValueError("each candidate row must be a distribution")
    return np.einsum("gb,sabu->gsau", rows, env.transitions)


def factored_filter_step(
    log_belief: np.ndarray, likelihood: np.ndarray, seen: np.ndarray
) -> np.ndarray:
    """One step of the filter with one belief per row of the opponent's table.

    Only the row the opponent just played from is updated, by ``filter_step``
    (equations in the module docstring).

    Args:
        log_belief: ``log b^o(g)``, shape (B, S, G).
        likelihood: ``L(g)`` of what was just observed, shape (B, G).
        seen: what the opponent observed before it moved, ``o1(s_t)``, shape (B,).

    Returns:
        The new ``log b^o(g)``, shape (B, S, G); the input is not changed.
    """
    games = np.arange(len(log_belief))
    out = log_belief.copy()
    out[games, seen] = filter_step(log_belief[games, seen], likelihood)
    return out


def mean_table(log_belief: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The opponent's expected table, ``pibar[game, o, b] = sum_g b^o(g) rows[g, b]``.

    This is exactly what the belief predicts for the opponent's next move. Planning
    against it for more than one round is an approximation: it forgets that the belief
    will change.
    """
    return np.einsum("...g,gb->...b", np.exp(log_belief), np.asarray(rows, dtype=float))
