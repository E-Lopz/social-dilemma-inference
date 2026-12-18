"""Planning on the history tree against an opponent whose behaviour depends on the history.

The opponent (a mixture of types, see ``maxent_opponent``) is summarised, for every history
``h`` of our view, by one number ``coop[t][h]``: the probability that its EXECUTED move in
the next round is C, given what we have seen (Bayesian-adaptive planning: the belief over
types is folded into this predictive). The world of one round is then

    w(a~, b~ | a) = K(a~ | a) P(b~ | h),   K(e | a) = 1 - eps if e = a else eps,
    P(b~ = C | h) = coop[t][h],

with ``a~, b~`` the executed moves and ``a`` our intended move. The next history is
``4h + 2a~ + b~`` (``HistoryTree``).

Backward pass with ``V_T = 0``, for t = T-1 .. 0 and every history h of level t, with
``X(a~, b~) = r(a~, b~) + V_{t+1}(4h + 2a~ + b~)``:

    Q_t(h, a) = sum w X                                  (kappa = 0)
    Q_t(h, a) = (alpha / kappa) log sum w exp(kappa X / alpha)   (kappa > 0)
    V_t(h)    = alpha log (1/2) sum_a exp(Q_t(h, a) / alpha)
    pi_t(a|h) = (1/2) exp((Q_t(h, a) - V_t(h)) / alpha)

``kappa`` is the trust knob. It interpolates between two readings of the same graphical
model (Levine 2018, arXiv:1805.00909):

- ``kappa = 1`` is exact inference (Secs. 2.3-2.4, Eqs. 7, 9-10): the posterior also
  conditions the opponent's moves and the noise on "things went well", which is optimism
  about the opponent. Then ``V_0(root) = alpha log p(O)``.
- ``kappa = 0`` is the variational objective with the world's own factors kept (Sec. 3,
  Eqs. 11, 15, 16, 18-19): a plain expectation, no optimism, and ``V_0(root)`` is the soft
  return ``J(pi)`` of the policy in this world.

For ``0 < kappa < 1`` and ``kappa > 1`` it is the entropic (exponential-utility) form, the
limit ``kappa -> 0`` being the expectation. By Jensen ``Q`` is non-decreasing in ``kappa``.
Its effect grows with ``kappa / alpha``.

Stable evaluation of the entropic form: normalise ``w`` per row, let ``m`` be the maximum of
``X`` over outcomes with ``w > 0``; then

    Q = m + (alpha / kappa) log1p(sum w expm1(kappa (X - m) / alpha)),

where every ``expm1`` argument is <= 0, so nothing overflows, and outcomes with ``w = 0``
are masked. When the sum inside ``log1p`` is <= -1/2, ``log sum w exp(kappa (X - m) / alpha)``
is used instead (same value, no cancellation): otherwise a tiny weight on the best outcome,
with every other term underflowing, would round ``log1p`` to ``log 0``. The log-mean-exp over our own
actions (1/2 inside) is the convention of ``soft_bellman``, so with a history-independent
opponent the result equals ``soft_backup`` (see the tests).
"""

from dataclasses import dataclass

import numpy as np

from sdi.inference.history_tree import HistoryTree


@dataclass(frozen=True)
class TreeBackup:
    """Result of ``tree_backup`` on the history tree of our view.

    Attributes:
        policy: ``pi_t(a | h)``, T entries, ``policy[t]`` of shape (4^t, 2): a tree policy
            in our own view; every row sums to 1.
        q: ``Q_t(h, a)``, T entries, ``q[t]`` of shape (4^t, 2).
        v: ``V_t(h)``, T + 1 entries, ``v[t]`` of shape (4^t,); ``v[T] == 0``.
    """

    policy: list[np.ndarray]
    q: list[np.ndarray]
    v: list[np.ndarray]


def _log_mean_exp(x: np.ndarray, axis: int) -> np.ndarray:
    """``log mean exp(x)`` along ``axis``, max-shifted. ``x`` must be finite."""
    m = x.max(axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.exp(x - m).mean(axis=axis))


def _check_inputs(
    tree: HistoryTree,
    own_payoffs: np.ndarray,
    coop: list[np.ndarray],
    noise: float,
    alpha: float,
    kappa: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    if not (np.isfinite(alpha) and alpha > 0):
        raise ValueError(f"alpha must be finite and positive, got {alpha}")
    if not (np.isfinite(kappa) and kappa >= 0):
        raise ValueError(f"kappa must be finite and >= 0, got {kappa}")
    if not (np.isfinite(noise) and 0.0 <= noise <= 1.0):
        raise ValueError(f"noise must be in [0, 1], got {noise}")
    own_payoffs = np.asarray(own_payoffs, dtype=float)
    if own_payoffs.shape != (2, 2):
        raise ValueError(f"own_payoffs must have shape (2, 2), got {own_payoffs.shape}")
    if not np.all(np.isfinite(own_payoffs)):
        raise ValueError("own_payoffs must be finite")
    T = tree.n_rounds
    if len(coop) != T:
        raise ValueError(f"coop must have {T} entries (one per level), got {len(coop)}")
    checked = []
    for t, c in enumerate(coop):
        c = np.asarray(c, dtype=float)
        if c.shape != (tree.size(t),):
            raise ValueError(
                f"coop[{t}] must have shape ({tree.size(t)},), got {c.shape}"
            )
        if not np.all((c >= 0.0) & (c <= 1.0)):  # also false for NaN
            raise ValueError(f"coop[{t}] must have values in [0, 1]")
        checked.append(c)
    return own_payoffs, checked


def tree_backup(
    tree: HistoryTree,
    own_payoffs: np.ndarray,
    coop: list[np.ndarray],
    noise: float,
    alpha: float,
    kappa: float,
) -> TreeBackup:
    """Backward pass over the history tree with trust ``kappa`` (equations in the module doc).

    With ``V_T = 0`` and a uniform prior over our two actions, for t = T-1 .. 0:

        Q_t(h, a) = sum_{a~, b~} w X                                  (kappa = 0)
        Q_t(h, a) = (alpha / kappa) log sum w exp(kappa X / alpha)    (kappa > 0)
        V_t(h)    = alpha log (1/2) sum_a exp(Q_t(h, a) / alpha)
        pi_t(a|h) = (1/2) exp((Q_t(h, a) - V_t(h)) / alpha)

    where ``X = r(a~, b~) + V_{t+1}(4h + 2a~ + b~)`` and ``w = K(a~ | a) P(b~ | h)``.
    ``kappa = 1`` is Levine 2018 exact inference (Secs. 2.3-2.4), so ``V_0(root)`` is
    ``alpha log p(O)`` with the opponent model inside the world; ``kappa = 0`` is the
    variational backup with the world's factors (Sec. 3), so ``V_0(root)`` is the soft return
    of ``policy`` in this world.

    Args:
        tree: the history tree, ``T = tree.n_rounds`` rounds.
        own_payoffs: ``(2, 2)``, ``own_payoffs[own, other]`` our payoff for executed moves.
        coop: T arrays, ``coop[t]`` of shape (4^t,): probability that the other's EXECUTED
            move after history h (our view) is C.
        noise: execution noise ``eps`` in [0, 1], independent flip of each executed move.
        alpha: temperature, finite and > 0 (Levine 2018, Sec. 2.5).
        kappa: trust, finite and >= 0.

    Raises:
        ValueError: on a bad ``alpha``, ``kappa``, ``noise``, or ``own_payoffs``, or if
            ``coop`` has the wrong number of levels, wrong shapes or values outside [0, 1].
    """
    r, coop = _check_inputs(tree, own_payoffs, coop, noise, alpha, kappa)
    T = tree.n_rounds
    # K[a, a~] = P(executed a~ | intended a).
    K = np.array([[1.0 - noise, noise], [noise, 1.0 - noise]])

    q: list[np.ndarray] = [np.zeros((0, 2))] * T
    policy: list[np.ndarray] = [np.zeros((0, 2))] * T
    v: list[np.ndarray] = [np.zeros(tree.size(t)) for t in range(T + 1)]
    for t in range(T - 1, -1, -1):
        n = tree.size(t)
        # X[h, a~, b~] = r(a~, b~) + V_{t+1}(4h + 2 a~ + b~)
        x = r[None, :, :] + v[t + 1].reshape(n, 2, 2)
        pb = np.stack([coop[t], 1.0 - coop[t]], axis=1)  # P(b~ | h), shape (n, 2)
        w = K[None, :, :, None] * pb[:, None, None, :]  # [h, a, a~, b~]
        w = w / w.sum(axis=(2, 3), keepdims=True)
        xs = x[:, None, :, :]  # broadcast over a
        if kappa == 0.0:
            qt = (w * xs).sum(axis=(2, 3))
        else:
            support = w > 0
            m = np.where(support, xs, -np.inf).max(axis=(2, 3), keepdims=True)  # finite
            diff = np.where(support, xs - m, 0.0)  # <= 0 on the support, 0 off it
            # s = sum w expm1(.) = (sum w exp(.)) - 1; masked entries give 0
            s = (w * np.expm1(kappa * diff / alpha)).sum(axis=(2, 3))
            # log1p(s) is accurate near 0 (small kappa); once s <= -1/2 the plain sum of
            # positive terms has no cancellation, and log1p(s) would round to log(0) when
            # the max outcome has a tiny weight and every other term underflows.
            direct = (w * np.exp(kappa * diff / alpha)).sum(axis=(2, 3))  # >= w at m
            log_ratio = np.where(
                s > -0.5, np.log1p(np.maximum(s, -0.5)), np.log(direct)
            )
            qt = m[:, :, 0, 0] + (alpha / kappa) * log_ratio
        vt = alpha * _log_mean_exp(qt / alpha, axis=1)
        pt = 0.5 * np.exp((qt - vt[:, None]) / alpha)
        pt /= pt.sum(axis=1, keepdims=True)  # remove round-off
        q[t], v[t], policy[t] = qt, vt, pt
    return TreeBackup(policy=policy, q=q, v=v)
