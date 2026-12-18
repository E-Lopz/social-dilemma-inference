"""A max-ent model of the other player, and exact Bayesian filtering of its type.

The other player's intended move ``b`` after history ``h`` is modelled by Jaynes' (1957)
maximum-entropy distribution with feature expectations fixed by a weight vector ``lam``
(a "type"): a log-linear model

    pi_lam(b | h) = exp(lam . phi(h, b)) / sum_b' exp(lam . phi(h, b')),
    P(b = C | h; lam) = sigma(z),   z = lam . (phi(h, C) - phi(h, D)).

Features ``phi_f(h, b)`` (``h`` has rounds ``0 .. t-1``; ``o_k`` is OUR move and ``x_k`` the
OTHER's executed move in round ``k``; ``r_other(o, x) = payoffs[1, o, x]``):

    opening     1[b = C] 1[t = 0]
    nice        1[b = C] 1[t > 0]
    reciprocal  1[b = o_{t-1}]                                    (0 at t = 0)
    wsls        1[b = x_{t-1}] if r_other(o_{t-1}, x_{t-1}) > aspiration else
                1[b != x_{t-1}]                                   (0 at t = 0)
    reputation  1[b = C] (2 mu_h - 1),
                mu_h = (1 + sum_{k<t} rho^(t-1-k) 1[o_k = C]) / (2 + sum_{k<t} rho^(t-1-k))

``opening`` is split from ``nice`` because tit-for-tat opens with C but answers our D with
D; one ``nice`` weight could not do both. ``reputation`` is the other's view of OUR record
(a Laplace estimate of how often we cooperated, forgetting at rate ``rho``).

Moves are executed with noise: each executed move is flipped with probability ``eps``
independently. The other's EXECUTED move ``x`` therefore has likelihood

    l_lam(C | h) = (1 - eps) sigma(z) + eps sigma(-z),   l_lam(D | h) = 1 - l_lam(C | h).

Filtering. With a prior ``p(lam)`` over a grid of types, after history ``h``

    p(lam | h x) is proportional to p(lam | h) l_lam(x | h).

Our own move carries no information about ``lam``: given ``h`` our intended move depends only
on ``h``, our execution noise is independent of ``lam``, and moves are simultaneous, so
``p(child | h, lam) = p(own executed move | h) l_lam(x | h)`` and the first factor cancels in
the normalisation. The predictive is ``P(x = C | h) = sum_lam p(lam | h) l_lam(C | h)``.

This is the posterior over the latent type in the graphical model of control as inference
(Levine 2018, arXiv:1805.00909, Secs. 2.3-2.4), computed by forward filtering on the tree of
histories of ``sdi.inference.history_tree``. Everything is in log space.
"""

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sdi.inference.history_tree import HistoryTree

FEATURES = ("opening", "nice", "reciprocal", "wsls", "reputation")
N_FEATURES = len(FEATURES)
_OPENING, _NICE, _RECIPROCAL, _WSLS, _REPUTATION = range(N_FEATURES)
C, D = 0, 1


@dataclass(frozen=True)
class FeatureConfig:
    """Knobs of the feature map.

    Attributes:
        rho: reputation forgetting rate in (0, 1]; 1 means no forgetting.
        aspiration: the other's last payoff must exceed this for WSLS to count it a "win".
            For the ``wsls`` feature to be win-stay-lose-shift, it must satisfy
            P <= aspiration < R (and so lie between S and T as well): the default 0 does
            for the donation game (R, S, T, P = 2, -1, 3, 0), but not for a PD with
            negative payoffs or for a stag hunt. Set it per game.
    """

    rho: float = 1.0
    aspiration: float = 0.0


@dataclass(frozen=True)
class Belief:
    """Result of ``filter_tree``.

    Attributes:
        log_post: T + 1 entries; ``log_post[t]`` has shape (4^t, J), logsumexp over J is 0.
        coop: T entries; ``coop[t]`` has shape (4^t,), P(other's executed move = C | h).
    """

    log_post: list[np.ndarray]
    coop: list[np.ndarray]


# --- helpers -----------------------------------------------------------------------------


def _check_payoffs(payoffs: np.ndarray) -> np.ndarray:
    payoffs = np.asarray(payoffs, dtype=float)
    if payoffs.shape != (2, 2, 2):
        raise ValueError(f"payoffs must have shape (2, 2, 2), got {payoffs.shape}")
    if not np.all(np.isfinite(payoffs)):
        raise ValueError("payoffs must be finite")
    if not np.array_equal(payoffs[1], payoffs[0].T):
        raise ValueError(
            "only symmetric two-action games are supported: need payoffs[1] == payoffs[0].T"
        )
    return payoffs


def _check_config(config: FeatureConfig) -> None:
    if not (np.isfinite(config.rho) and 0.0 < config.rho <= 1.0):
        raise ValueError(f"rho must be in (0, 1], got {config.rho}")
    if not np.isfinite(config.aspiration):
        raise ValueError(f"aspiration must be finite, got {config.aspiration}")


def _check_lambdas(lambdas: np.ndarray) -> np.ndarray:
    lambdas = np.asarray(lambdas, dtype=float)
    if lambdas.ndim != 2 or lambdas.shape[1] != N_FEATURES or lambdas.shape[0] < 1:
        raise ValueError(
            f"lambdas must have shape (J, {N_FEATURES}), got {lambdas.shape}"
        )
    if not np.all(np.isfinite(lambdas)):
        raise ValueError("lambdas must be finite")
    return lambdas


def _check_phi_t(phi_t: np.ndarray) -> np.ndarray:
    phi_t = np.asarray(phi_t, dtype=float)
    if phi_t.ndim != 3 or phi_t.shape[1:] != (2, N_FEATURES):
        raise ValueError(
            f"phi_t must have shape (N, 2, {N_FEATURES}), got {phi_t.shape}"
        )
    return phi_t


def _check_noise(noise: float) -> float:
    if not (np.isfinite(noise) and 0.0 <= noise <= 1.0):
        raise ValueError(f"noise must be in [0, 1], got {noise}")
    return float(noise)


def _check_phi(tree: HistoryTree, phi: list[np.ndarray]) -> None:
    if len(phi) != tree.n_rounds:
        raise ValueError(
            f"phi needs {tree.n_rounds} levels (one per round), got {len(phi)}"
        )
    for t, p in enumerate(phi):
        want = (HistoryTree.size(t), 2, N_FEATURES)
        if np.shape(p) != want:
            raise ValueError(f"phi[{t}] must have shape {want}, got {np.shape(p)}")


def _log(x: float) -> float:
    """Scalar log with log 0 = -inf, no warning."""
    return -math.inf if x <= 0.0 else math.log(x)


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    """logsumexp over ``axis``; an all ``-inf`` slice gives ``-inf`` (not NaN)."""
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis)


# --- features ----------------------------------------------------------------------------


def feature_table(
    tree: HistoryTree, payoffs: np.ndarray, config: FeatureConfig
) -> list[np.ndarray]:
    """Feature vectors ``phi[t][i, b, f]``, shape (4^t, 2, F), for t = 0 .. n_rounds - 1.

    ``i`` indexes histories in OUR view, ``b`` is the other's next (intended) move
    (0 = C, 1 = D). See the module docstring for the five features. ``payoffs`` is the
    stage game's (2, 2, 2) array, which must be symmetric.
    """
    payoffs = _check_payoffs(payoffs)
    _check_config(config)
    out = []
    moves = np.arange(2)
    for t in range(tree.n_rounds):
        n = HistoryTree.size(t)
        phi = np.zeros((n, 2, N_FEATURES))
        if t == 0:
            phi[:, C, _OPENING] = 1.0
        else:
            own, other = tree.own_moves(t), tree.other_moves(t)
            o_last, x_last = own[:, -1], other[:, -1]
            phi[:, C, _NICE] = 1.0
            phi[:, :, _RECIPROCAL] = moves[None, :] == o_last[:, None]
            win = payoffs[1, o_last, x_last] > config.aspiration
            stay = moves[None, :] == x_last[:, None]
            phi[:, :, _WSLS] = np.where(win[:, None], stay, ~stay)
            weights = config.rho ** np.arange(t - 1, -1, -1, dtype=float)
            coop_mass = (own == C).astype(float) @ weights
            mu = (1.0 + coop_mass) / (2.0 + weights.sum())
            phi[:, C, _REPUTATION] = 2.0 * mu - 1.0
        out.append(phi)
    return out


def make_grid(values: Mapping[str, Sequence[float]]) -> np.ndarray:
    """All weight vectors, shape (J, F): ``itertools.product`` over FEATURES, last fastest.

    Every feature needs a non-empty list of finite values; extra keys raise.
    """
    missing = [f for f in FEATURES if f not in values]
    extra = [k for k in values if k not in FEATURES]
    if missing:
        raise ValueError(f"grid is missing features {missing}")
    if extra:
        raise ValueError(f"grid has unknown features {extra}; known: {list(FEATURES)}")
    axes = []
    for f in FEATURES:
        v = np.asarray(values[f], dtype=float)
        if v.ndim != 1 or v.size == 0:
            raise ValueError(f"grid values of {f!r} must be a non-empty 1-D list")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"grid values of {f!r} must be finite")
        axes.append(v)
    return np.array(list(itertools.product(*axes)), dtype=float).reshape(-1, N_FEATURES)


# --- the log-linear model ----------------------------------------------------------------


def _logit(phi_t: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    return (phi_t[:, C, :] - phi_t[:, D, :]) @ lambdas.T


def coop_probability(phi_t: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """P(intended b = C | h; lam) = sigma(z), shape (N, J), for ``phi_t`` of shape (N, 2, F)."""
    phi_t = _check_phi_t(phi_t)
    lambdas = _check_lambdas(lambdas)
    z = _logit(phi_t, lambdas)
    return np.exp(-np.logaddexp(0.0, -z))


def log_observed_probs(
    phi_t: np.ndarray, lambdas: np.ndarray, noise: float
) -> np.ndarray:
    """Shape (N, 2, J): ``log l_lam(b~ | h)``, the log probability the EXECUTED move is b~.

        log l(C) = logaddexp(log(1 - eps) + log sigma(z), log eps + log sigma(-z)),
        log l(D) = the same with z -> -z,        log sigma(z) = -logaddexp(0, -z).

    log 0 terms (eps = 0 or 1) are -inf and raise no warning. Every entry is finite for
    finite ``lam`` and eps in [0, 1).
    """
    phi_t = _check_phi_t(phi_t)
    lambdas = _check_lambdas(lambdas)
    eps = _check_noise(noise)
    z = _logit(phi_t, lambdas)
    log_sig_pos = -np.logaddexp(0.0, -z)
    log_sig_neg = -np.logaddexp(0.0, z)
    log_keep, log_flip = _log(1.0 - eps), _log(eps)
    ll_c = np.logaddexp(log_keep + log_sig_pos, log_flip + log_sig_neg)
    ll_d = np.logaddexp(log_keep + log_sig_neg, log_flip + log_sig_pos)
    return np.stack([ll_c, ll_d], axis=1)


def observed_coop(p: np.ndarray, noise: float) -> np.ndarray:
    """(1 - eps) p + eps (1 - p): probability that the executed move is C."""
    eps = _check_noise(noise)
    p = np.asarray(p, dtype=float)
    return (1.0 - eps) * p + eps * (1.0 - p)


def memory_one_tables(
    lambdas: np.ndarray, payoffs: np.ndarray, config: FeatureConfig
) -> np.ndarray:
    """Each type as a memory-1 table ``pi[obs, a]`` in the OTHER player's own view.

    Shape (J, 5, 2), the convention of ``sdi.agents.fixed``: obs 0 is START, obs
    ``1 + 2 x + o`` has the other's last move ``x`` first, ours ``o`` second. Our joint
    ``j = 2 o + x`` is the same state with the two moves swapped (``HistoryTree.swap_joint``).
    START uses the t = 0 features, the four states the t = 1 features of last joint
    ``(o, x)``. The reputation feature is set to 0 (``mu = 1/2``); this is for comparing
    types with fixed strategies.
    """
    lambdas = _check_lambdas(lambdas)
    tree = HistoryTree(2)
    phi = feature_table(tree, payoffs, config)
    lam = lambdas.copy()
    lam[:, _REPUTATION] = 0.0
    p_start = coop_probability(phi[0], lam)[0]  # (J,)
    p_last = coop_probability(phi[1], lam)  # (4, J), row j = our joint code
    tables = np.zeros((lambdas.shape[0], 5, 2))
    tables[:, 0, 0] = p_start
    for j in range(4):
        s_other = 1 + int(HistoryTree.swap_joint(j))
        tables[:, s_other, 0] = p_last[j]
    tables[:, :, 1] = 1.0 - tables[:, :, 0]
    return tables


def type_tree_policy(
    tree: HistoryTree, phi: list[np.ndarray], lam: np.ndarray
) -> list[np.ndarray]:
    """The opponent of type ``lam`` (shape (F,)) as a tree policy in ITS OWN view.

    Entry ``k`` of level ``t`` is its intended ``(P(C), P(D))`` at our-view history
    ``swap(t)[k]``. Full features, reputation included.
    """
    _check_phi(tree, phi)
    lam = np.asarray(lam, dtype=float)
    if lam.shape != (N_FEATURES,) or not np.all(np.isfinite(lam)):
        raise ValueError(f"lam must be a finite vector of shape ({N_FEATURES},)")
    out = []
    for t in range(tree.n_rounds):
        p = coop_probability(phi[t], lam[None, :])[:, 0]
        ours = np.stack([p, 1.0 - p], axis=1)  # indexed by our-view history
        theirs = np.empty_like(ours)
        theirs[tree.swap(t)] = ours  # swap is an involution
        out.append(theirs)
    return out


# --- filtering ---------------------------------------------------------------------------


def _check_log_prior(log_prior: np.ndarray, n_types: int) -> np.ndarray:
    log_prior = np.asarray(log_prior, dtype=float)
    if log_prior.shape != (n_types,):
        raise ValueError(
            f"log_prior must have shape ({n_types},), got {log_prior.shape}"
        )
    if np.any(np.isnan(log_prior)) or np.any(log_prior == np.inf):
        raise ValueError("log_prior must not contain NaN or +inf")
    if np.all(log_prior == -np.inf):
        raise ValueError("log_prior is -inf everywhere: no type has positive prior")
    return log_prior


def filter_tree(
    tree: HistoryTree,
    phi: list[np.ndarray],
    lambdas: np.ndarray,
    log_prior: np.ndarray,
    noise: float,
) -> Belief:
    """Forward filtering of the other's type over every history.

    ``log_post[0] = log_prior - logsumexp(log_prior)`` and, for the child ``4 i + j`` of
    history ``i`` with the other's executed move ``x = j & 1``,

        log_post[t+1][4i + j] = normalise(log_post[t][i] + log l_lam(x | h_i)).

    Our own move is absent: it carries no information about ``lam`` (module docstring).
    ``coop[t][i] = sum_lam exp(log_post[t][i, lam]) l_lam(C | h_i)``. ``-inf`` prior entries
    stay ``-inf``; no NaN can appear because every ``log l`` is finite.
    """
    _check_phi(tree, phi)
    lambdas = _check_lambdas(lambdas)
    _check_noise(noise)
    log_prior = _check_log_prior(log_prior, lambdas.shape[0])
    log_post = [(log_prior - _logsumexp(log_prior, axis=0))[None, :]]
    coop = []
    x_of_j = np.array([0, 1, 0, 1])  # the other's executed move in joint code j
    for t in range(tree.n_rounds):
        ll = log_observed_probs(phi[t], lambdas, noise)  # (N, 2, J)
        coop.append(np.exp(_logsumexp(log_post[t] + ll[:, C, :], axis=1)))
        child = log_post[t][:, None, :] + ll[:, x_of_j, :]  # (N, 4, J)
        child = child - _logsumexp(child, axis=2)[:, :, None]
        log_post.append(child.reshape(-1, lambdas.shape[0]))
    return Belief(log_post=log_post, coop=coop)


def game_log_likelihoods(
    tree: HistoryTree,
    phi: list[np.ndarray],
    lambdas: np.ndarray,
    joints: np.ndarray,
    noise: float,
) -> np.ndarray:
    """``L[g, lam] = sum_t log l_lam(x_t | h_t)`` for recorded games, shape (G, J).

    ``joints`` has shape (G, T'), 1 <= T' <= n_rounds: executed joint codes per round in the
    observer's ("our") view. ``L`` is the log evidence of game ``g`` under type ``lam``
    (the factors for our own moves are the same for every type and are left out).
    """
    _check_phi(tree, phi)
    lambdas = _check_lambdas(lambdas)
    _check_noise(noise)
    joints = np.asarray(joints)
    if joints.ndim != 2 or joints.shape[0] < 1:
        raise ValueError(f"joints must have shape (G, T'), got {joints.shape}")
    n_played = joints.shape[1]
    if not 1 <= n_played <= tree.n_rounds:
        raise ValueError(f"joints needs 1 to {tree.n_rounds} rounds, got {n_played}")
    if not np.issubdtype(joints.dtype, np.integer):
        raise ValueError("joints must be an integer array")
    if joints.min() < 0 or joints.max() > 3:
        raise ValueError("joint codes must be in [0, 4)")
    total = np.zeros((joints.shape[0], lambdas.shape[0]))
    for t in range(n_played):
        idx = tree.index_of(joints[:, :t])  # (G,)
        x = joints[:, t] & 1
        used, inverse = np.unique(idx, return_inverse=True)
        ll = log_observed_probs(phi[t][used], lambdas, noise)  # (U, 2, J)
        total += ll[inverse, x, :]
    return total
