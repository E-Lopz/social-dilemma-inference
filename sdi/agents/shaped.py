"""The shaped policy gradient from played episodes, for one opponent update.

Same game, messages and names as ``sdi/inference/learning_game.py``, with sums over states
replaced by averages over episodes. The opponent plays pi2 today and pi2' after learning,
and we want the gradient of J = V1(pi, pi2'). Along an episode, with x_t our state and b_k
the opponent's moves, let

    R_t = prod_{k<t} pi2'(b_k) / pi2(b_k)      how much likelier pi2' makes this episode
    G_t = sum_{k<t} R_{k+1} A1'(x_k, b_k)      the credit: how much its moves helped us

(A1', Q1' are our values against pi2', Q2 the opponent's against us today). Then
dJ/dtheta = E[sum_t gamma^t sum_a pi(a | x_t) S_t(a) dlog pi(a | x_t)] with

    S_t(a) = R_t [Q1'(x_t, a) - alpha log pi(a | x_t)
                  + eta sum_b pi2'(b) A1'(x_t, b) Q2(x_t, a, b)]  +  eta G_t Q2(x_t, a),

the exact backup's N Q* term by term: R_t stands for w, and G_t for m. Summing over our
own move a instead of using the sampled one is free, since we know pi.

Three ways to get the episodes and their weights:

- ``ratio``: play today's opponent pi2, as above. Unbiased, but R_t is a product over
  rounds: its variance grows exponentially with t, and the mean is soon carried by
  episodes that are never seen.
- ``mixture``: play an opponent that *switches*. It follows pi2' for the first j rounds
  and pi2 after that, with j random. S_t needs exactly such paths: pi2' up to t for the
  first part, and pi2' up to k, then pi2, for the credit of round k. Every path is
  weighted by how likely the whole mixture makes it (the balance heuristic, Veach and
  Guibas 1995), relative to pi2:

      M_t = sum_{j<t} P(j) R_j + P(j >= t) R_t,        S_t <- S_t / M_t.

  Still unbiased, and bounded: R_t / M_t <= 1 / P(j >= t), and each term of G_t / M_t
  has a weight of at most 1 / P(j = k + 1). It needs an opponent we can simulate, which
  the method assumes anyway: pi2' is computed from pi2 and Q2.
- ``linear``: the report's Eq. 50-51, first order in eta, on episodes of pi2. It puts
  1 + eta sum_k A2 for R_t, values against pi2 for those against pi2', and one more critic
  W for how visits change. Biased by O(eta^2), and the weight can turn negative.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

Estimator = Literal["ratio", "mixture", "linear"]


def switch_probabilities(n_rounds: int, estimator: Estimator) -> np.ndarray:
    """``P(j)`` for j = 0 .. T: how many rounds the opponent plays its updated policy.

    For the mixture, half of the episodes never switch back (the first part of S_t needs
    only those) and the other half switches at a uniformly random round.
    """
    p = np.zeros(n_rounds + 1)
    if estimator == "mixture":
        p[:-1], p[-1] = 0.5 / n_rounds, 0.5
    else:
        p[0] = 1.0
    return p


@dataclass(frozen=True, eq=False)
class PathValues:
    """What S_t needs in each visited state. All arrays start with ``[..., ]`` = the
    state, moves are intended ones, and expected values are over both players' moves.

    ``q[..., a, b, i]`` is player i's value: ours against pi2' (against pi2 for
    ``linear``), and the opponent's against us today. ``w[..., a, b]`` is the critic W of
    ``linear``: the discounted alignment after this round.
    """

    pi: np.ndarray
    old: np.ndarray
    new: np.ndarray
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
    switch: np.ndarray,
    *,
    alpha: float,
    eta: float,
    estimator: Estimator,
) -> np.ndarray:
    """``S_t(a)``, shape ``(B, T, A)``, centred so that its mean over pi is 0.

    Args:
        values: at the states of the episodes, so every array starts with ``(B, T)``.
        played: ``(B, T)``, the opponent's executed moves.
        kernel: ``K[b, e]``, its action errors. R_t is the ratio of the *executed* moves'
            probabilities, and the credit of one is the mean of A1' over the intended
            moves that may be behind it. Without errors both are the plain ones.
        switch: ``P(j)``, from ``switch_probabilities``.
    """
    v = values
    lean = v.old if estimator == "linear" else v.new
    a1 = centred(np.einsum("...a,...ab->...b", v.pi, v.q[..., 0]), lean)
    a2 = centred(np.einsum("...a,...ab->...b", v.pi, v.q[..., 1]), v.old)
    q1 = np.einsum("...b,...ab->...a", lean, v.q[..., 0])
    q2 = np.einsum("...b,...ab->...a", v.old, v.q[..., 1])
    soft = q1 - alpha * np.log(np.maximum(v.pi, 1e-300))
    same_round = np.einsum("...b,...ab->...a", lean * a1, v.q[..., 1])

    def at_played(x: np.ndarray) -> np.ndarray:
        return np.take_along_axis(x @ kernel, played[..., None], axis=-1)[..., 0]

    if estimator == "linear":
        chance = at_played(v.old)
        g = _before(at_played(v.old * a1) / chance)
        g2 = _before(at_played(v.old * a2) / chance)
        same_round = same_round + np.einsum("...b,...ab->...a", v.old * a2, v.q[..., 0])
        visits = np.einsum("...b,...ab->...a", v.old, v.w)
        signal = (1 + eta * g2)[..., None] * soft
        signal = signal + eta * (g[..., None] * q2 + same_round + visits)
        return centred(signal, v.pi)

    log_ratio = np.log(at_played(v.new)) - np.log(at_played(v.old))
    log_r = _before(log_ratio)
    r = np.exp(log_r)
    credit = _before(
        np.exp(log_r + log_ratio) * at_played(v.new * a1) / at_played(v.new)
    )
    later = 1 - np.cumsum(switch)[:-1] + switch[:-1]  # P(j >= t)
    density = _before(switch[:-1] * r) + later * r
    signal = r[..., None] * (soft + eta * same_round) + eta * credit[..., None] * q2
    return centred(signal / density[..., None], v.pi)


def _before(x: np.ndarray) -> np.ndarray:
    """``sum_{k<t} x_k``."""
    return np.cumsum(x, axis=1) - x
