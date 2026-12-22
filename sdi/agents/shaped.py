"""The report's first-order shaped policy gradient, from played episodes.

Same game and names as ``sdi/inference/learning_game.py``, with sums over states replaced by
averages over episodes. The opponent plays pi2 today and learns once, pi2' = softmax(phi +
eta Q2). Instead of J = V1(pi, pi2') we climb its first-order expansion in eta,

    V1(pi, pi2) + eta Align,    Align = E[sum_t gamma^t Cov_b(Q1, Q2)]    (the report's Eq. 40),

so every value is against pi2 and the episodes are played against it too. With x_t our state,
b_k the opponent's moves and A_i(x, b) = Q_i(x, b) - mean, the gradient is (its Eq. 50-51)
E[sum_t gamma^t sum_a pi(a | x_t) S_t(a) dlog pi(a | x_t)] with

    S_t(a) = (1 + eta sum_{k<t} A2(x_k, b_k)) [Q1(x_t, a) - alpha log pi(a | x_t)]
             + eta [ sum_{k<t} A1(x_k, b_k) Q2(x_t, a)
                     + sum_b pi2(b) (A1(x_t, b) Q2(x_t, a, b) + A2(x_t, b) Q1(x_t, a, b))
                     + sum_b pi2(b) W(x_t, a, b) ],

W being a critic for the alignment still to come. Against the true gradient it is biased by
O(eta^2), and the weight 1 + eta sum A2 can turn negative. Summing over our own move a instead
of using the sampled one is free, since we know pi.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class PathValues:
    """What S_t needs in each visited state. All arrays start with ``[..., ]`` = the
    state, moves are intended ones, and expected values are over both players' moves.

    ``old`` is pi2, the opponent's policy of today. ``q[..., a, b, i]`` is player i's value
    against it, and ``w[..., a, b]`` is W: the discounted alignment after this round.
    """

    pi: np.ndarray
    old: np.ndarray
    q: np.ndarray
    w: np.ndarray


def centred(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    return q - (p * q).sum(axis=-1, keepdims=True)


def alignment(values: PathValues) -> np.ndarray:
    """``Cov_b(Q1, Q2)`` under the opponent's policy of today (the report's Eq. 14)."""
    a = values.pi[..., None, None]
    q1, q2 = (centred((a * values.q[..., i, None]).sum(-3)[..., 0], values.old)
              for i in range(2))  # fmt: skip
    return (values.old * q1 * q2).sum(axis=-1)


def shaped_signal(
    values: PathValues,
    played: np.ndarray,
    kernel: np.ndarray,
    *,
    alpha: float,
    eta: float,
) -> np.ndarray:
    """``S_t(a)``, shape ``(B, T, A)``, centred so that its mean over pi is 0.

    Args:
        values: at the states of the episodes, so every array starts with ``(B, T)``.
        played: ``(B, T)``, the opponent's executed moves.
        kernel: ``K[b, e]``, its action errors. The credit of an *executed* move is the mean
            of A1 (or A2) over the intended moves that may be behind it.
    """
    v = values
    a1 = centred(np.einsum("...a,...ab->...b", v.pi, v.q[..., 0]), v.old)
    a2 = centred(np.einsum("...a,...ab->...b", v.pi, v.q[..., 1]), v.old)
    q1 = np.einsum("...b,...ab->...a", v.old, v.q[..., 0])
    q2 = np.einsum("...b,...ab->...a", v.old, v.q[..., 1])
    soft = q1 - alpha * np.log(np.maximum(v.pi, 1e-300))

    def at_played(x: np.ndarray) -> np.ndarray:
        return np.take_along_axis(x @ kernel, played[..., None], axis=-1)[..., 0]

    chance = at_played(v.old)
    g = _before(at_played(v.old * a1) / chance)
    g2 = _before(at_played(v.old * a2) / chance)
    same_round = np.einsum("...b,...ab->...a", v.old * a1, v.q[..., 1])
    same_round = same_round + np.einsum("...b,...ab->...a", v.old * a2, v.q[..., 0])
    visits = np.einsum("...b,...ab->...a", v.old, v.w)
    signal = (1 + eta * g2)[..., None] * soft
    signal = signal + eta * (g[..., None] * q2 + same_round + visits)
    return centred(signal, v.pi)


def eq7_signal(
    values: PathValues,
    played: np.ndarray,
    kernel: np.ndarray,
    *,
    alpha: float,
    eta: float,
) -> np.ndarray:
    """``shaped_signal`` with only the ``q2`` part of the shaping (AdAlign Eq. 7),

        S_t(a) = Q1(x_t, a) - alpha log pi(a | x_t)
                 + eta [sum_{k<t} A1(x_k, b_k) Q2(x_t, a)
                        + sum_b pi2(b) A1(x_t, b) Q2(x_t, a, b)],

    omitting A2 (how we move our own values, q1) and W (which states we visit, w).
    """
    v = values
    a1 = centred(np.einsum("...a,...ab->...b", v.pi, v.q[..., 0]), v.old)
    q1 = np.einsum("...b,...ab->...a", v.old, v.q[..., 0])
    q2 = np.einsum("...b,...ab->...a", v.old, v.q[..., 1])
    soft = q1 - alpha * np.log(np.maximum(v.pi, 1e-300))

    def at_played(x: np.ndarray) -> np.ndarray:
        return np.take_along_axis(x @ kernel, played[..., None], axis=-1)[..., 0]

    g = _before(at_played(v.old * a1) / at_played(v.old))
    same_round = np.einsum("...b,...ab->...a", v.old * a1, v.q[..., 1])
    return centred(soft + eta * (g[..., None] * q2 + same_round), v.pi)


def _before(x: np.ndarray) -> np.ndarray:
    """``sum_{k<t} x_k``."""
    return np.cumsum(x, axis=1) - x
