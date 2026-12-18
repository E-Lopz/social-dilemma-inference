"""Soft Bellman backup on an iterated matrix game against a fixed opponent.

We write the game as a graphical model (Levine 2018, arXiv:1805.00909, Sec. 2.2-2.3):
each round has our action a (uniform prior), the opponent's move b (a fixed table that
reads the opponent's own observation), and the next state s' (execution noise). An
"optimality" variable is switched on with probability exp(r / alpha), so a reward of 0
is always fine and a negative reward makes "things went well" less likely. Our policy is
the posterior over our actions given that everything went well. (The temperature and
the requirement r <= 0 are Levine 2018, Sec. 2.5.)

Two ways to compute it, both a backward pass over the rounds:

- exact: the posterior also conditions the opponent's moves and the noise on "things
  went well". The backup takes a soft-max over the world's outcomes, so the agent acts as
  if the opponent would cooperate more and the noise would be kinder than they really are.
  This is the optimism of exact inference (Levine 2018, Sec. 2.3, Eq. 7, and Sec. 2.4,
  Eqs. 9-10).
- variational: we fit a policy while keeping the world's own probabilities for the
  opponent and the noise (Levine 2018, Sec. 3.1, Eqs. 11, 15, 16). The backup takes a plain average over
  the world's outcomes. Its value is exactly the soft return the policy earns in the
  true world, and it is never above the exact value (Jensen).

With no noise and a deterministic opponent the two coincide.

Conventions versus Levine 2018: he drops the log(1/|A|) prior term from V (his Eq. 19 holds
up to an additive constant); we keep the uniform prior inside V (log-mean-exp), so
V_0(START) = alpha log p(O) for exact and V_0(START) = J(pi) for variational hold exactly,
with no constant. He indexes rounds t = 1..T, we use 0..T-1.
"""

from dataclasses import dataclass

import numpy as np

from sdi.envs.iterated import START, IteratedMatrixGame

_METHODS = ("exact", "variational")


@dataclass(frozen=True)
class SoftBackup:
    """Result of a soft backup, rounds t = 0 .. T-1.

    Attributes:
        policy: ``pi_t(a | s)``, shape (T, S, A); every row sums to 1.
        q: ``Q_t(s, a)``, shape (T, S, A).
        v: ``V_t(s)``, shape (T + 1, S), with ``v[T] == 0``.
    """

    policy: np.ndarray
    q: np.ndarray
    v: np.ndarray


def _check_opponent(env: IteratedMatrixGame, opponent: np.ndarray) -> np.ndarray:
    opponent = np.asarray(opponent, dtype=float)
    shape = (env.n_states, env.n_actions)
    if opponent.shape != shape:
        raise ValueError(f"opponent must have shape {shape}, got {opponent.shape}")
    if np.any(opponent < 0) or not np.allclose(opponent.sum(axis=1), 1.0):
        raise ValueError("each row of the opponent table must be a distribution")
    return opponent


def _check_policy(env: IteratedMatrixGame, policy: np.ndarray) -> np.ndarray:
    policy = np.asarray(policy, dtype=float)
    shape = (env.n_rounds, env.n_states, env.n_actions)
    if policy.shape != shape:
        raise ValueError(f"policy must have shape {shape}, got {policy.shape}")
    if np.any(policy < 0) or not np.allclose(policy.sum(axis=-1), 1.0):
        raise ValueError("each row of the policy must be a distribution")
    return policy


def world_kernel(
    env: IteratedMatrixGame, opponent: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The world's side of one round, as seen by our agent (player 0).

        w[s, a, b, s'] = opponent[o1(s), b] * P[s, a, b, s'],    sum_{b, s'} w = 1,
        r[s, a, b, s'] = rewards[s, a, b, s', 0],

    where ``o1(s) = env.observe(s, 1)`` is the opponent's view of state ``s``. This is
    the product of the opponent and transition factors of the trajectory distribution
    p(tau) in Levine 2018, Sec. 2.2 (there with the reward depending on the transition).

    Returns:
        ``(w, r)``, both of shape (S, A, A, S).
    """
    opponent = _check_opponent(env, opponent)
    opp_seen = opponent[env.observe(np.arange(env.n_states), 1)]  # [s, b]
    w = opp_seen[:, None, :, None] * env.transitions
    r = env.rewards[..., 0]
    return w, r


def _log_mean_exp(x: np.ndarray, axis: int) -> np.ndarray:
    """``log mean exp(x)`` along ``axis``, max-shifted. ``x`` must be finite."""
    m = x.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.exp(x - m).mean(axis=axis))


def soft_backup(
    env: IteratedMatrixGame, opponent: np.ndarray, alpha: float, method: str
) -> SoftBackup:
    """Backward pass over the rounds, exact or variational.

    With ``V_T = 0`` and uniform prior ``1/A`` over our actions, for t = T-1 .. 0:

        Q_t(s, a) = alpha log sum_{b, s'} w[s, a, b, s'] exp((r + V_{t+1}(s')) / alpha)   (exact)
        Q_t(s, a) = sum_{b, s'} w[s, a, b, s'] (r + V_{t+1}(s'))                          (variational)
        V_t(s)    = alpha log sum_a (1/A) exp(Q_t(s, a) / alpha)
        pi_t(a|s) = (1/A) exp((Q_t(s, a) - V_t(s)) / alpha)

    Exact: Q = alpha log beta_t(s, a), the log backward message of
    p(O_{t:T-1} = 1 | s_t, a_t), and pi_t is the posterior p(a_t | s_t, O = 1)
    (Levine 2018, Sec. 2.3; the optimism is Secs. 2.3-2.4, Eqs. 7, 9-10). Variational: the
    same with the first line a plain expectation, because q keeps the world's factors and
    only q(a_t | s_t) is free (Levine 2018, Sec. 3.1, Eqs. 11, 15, 16; the backup is
    Sec. 3.2, Eqs. 18-19); then V_0(START) = J(pi), see
    ``soft_return``.

    The log-sum-exp is shifted by its maximum over the outcomes with positive
    probability, so entries with ``w = 0`` are masked and nothing overflows or hits log(0).

    Args:
        env: the iterated game; we are player 0.
        opponent: fixed table ``opponent[o, b]``, shape (S, A), indexed by the opponent's
            own observation.
        alpha: temperature, finite and > 0 (Levine 2018, Sec. 2.5).
        method: ``"exact"`` or ``"variational"``.

    Raises:
        ValueError: if ``alpha`` is not finite and positive, ``method`` is unknown, or ``opponent`` has the
            wrong shape or is not a distribution per row.
    """
    if not (np.isfinite(alpha) and alpha > 0):
        raise ValueError(f"alpha must be finite and positive, got {alpha}")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    w, r = world_kernel(env, opponent)
    T, S, A = env.n_rounds, env.n_states, env.n_actions
    support = w > 0

    q = np.zeros((T, S, A))
    v = np.zeros((T + 1, S))
    policy = np.zeros((T, S, A))
    for t in range(T - 1, -1, -1):
        target = r + v[t + 1][None, None, None, :]  # r + V_{t+1}(s')
        if method == "variational":
            q[t] = (w * target).sum(axis=(2, 3))
        else:
            x = np.where(support, target / alpha, -np.inf)  # masked exponent
            m = x.max(axis=(2, 3), keepdims=True)  # finite: w sums to 1
            total = (w * np.exp(x - m)).sum(axis=(2, 3))  # masked entries give 0
            q[t] = alpha * (m[:, :, 0, 0] + np.log(total))
        v[t] = alpha * _log_mean_exp(q[t] / alpha, axis=1)
        policy[t] = np.exp((q[t] - v[t][:, None]) / alpha) / A
        policy[t] /= policy[t].sum(axis=1, keepdims=True)  # remove round-off
    return SoftBackup(policy=policy, q=q, v=v)


def state_distribution(
    env: IteratedMatrixGame, policy: np.ndarray, opponent: np.ndarray
) -> np.ndarray:
    """Distribution of the state in each round under the true world, shape (T + 1, S).

        d_0 = delta_START,
        d_{t+1}(s') = sum_{s, a, b} d_t(s) pi_t(a | s) w[s, a, b, s'],

    the forward pass of the trajectory distribution with our policy in place of the
    uniform prior and no conditioning on optimality (Levine 2018, Sec. 2.2 and 3,
    where q(tau) has the world's factors).
    """
    policy = _check_policy(env, policy)
    w, _ = world_kernel(env, opponent)
    d = np.zeros((env.n_rounds + 1, env.n_states))
    d[0, START] = 1.0
    for t in range(env.n_rounds):
        d[t + 1] = np.einsum("s,sa,sabu->u", d[t], policy[t], w)
    return d


def soft_return(
    env: IteratedMatrixGame,
    policy: np.ndarray,
    opponent: np.ndarray,
    alpha: float,
) -> float:
    """Soft return of a policy under the true world.

        J(pi) = E[ sum_t r_t ] - alpha E[ sum_t KL(pi_t(. | s_t) || uniform) ],
        KL(pi || uniform) = sum_a pi(a) log(A pi(a))   (with 0 log 0 = 0).

    This is the variational objective of Levine 2018, Sec. 3.1 (Eq. 11) and Sec. 3.2
    (maximum-entropy RL with a uniform prior). Since -alpha KL(pi || U) = alpha H(pi) -
    alpha log A, it equals the entropy-regularised return up to the constant
    alpha * T * log A: minimising KL(q || p(tau | O)) over
    q(a_t | s_t) is the same as maximising J. The expectation is over the states
    ``d`` of ``state_distribution`` and over a, b, s' with weights pi * w.
    """
    if not (np.isfinite(alpha) and alpha > 0):
        raise ValueError(f"alpha must be finite and positive, got {alpha}")
    policy = _check_policy(env, policy)
    w, r = world_kernel(env, opponent)
    d = state_distribution(env, policy, opponent)
    A = env.n_actions

    reward_sa = (w * r).sum(axis=(2, 3))  # expected reward of (s, a), shape (S, A)
    safe = np.where(policy > 0, policy, 1.0)  # log(1) = 0 gives 0 log 0 = 0
    kl = (policy * np.log(A * safe)).sum(axis=-1)  # (T, S)
    reward_term = np.einsum("ts,tsa,sa->", d[:-1], policy, reward_sa)
    kl_term = (d[:-1] * kl).sum()
    return float(reward_term - alpha * kl_term)
