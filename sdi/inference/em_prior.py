"""Learning the prior over opponent types by expectation-maximisation (EM).

We have a grid of J opponent types (the mixture components, fixed) and G observed games.
``log_lik[g, j] = L_gj`` is the log-likelihood of game g under type j. The unknown is the
prior weight vector w (a distribution over the J types). The model is a mixture:

    p(game g) = sum_j w_j exp(L_gj).

EM (Dempster, Laird & Rubin 1977) alternates two steps, both exact here:

- E-step: the responsibility of type j for game g is
  ``r_gj = w_j exp(L_gj) / sum_k w_k exp(L_gk)``  (computed in log space).
- M-step: ``w_j = (sum_g r_gj + c) / (G + J c)``. With ``c = 0`` this is the maximum
  likelihood estimate. With ``c > 0`` it is the MAP estimate under a Dirichlet(1 + c)
  prior on w, which keeps every weight positive.

The objective is ``sum_g log sum_j w_j exp(L_gj) + c sum_j log w_j`` (the plain
log-likelihood when ``c = 0``). Each EM step never decreases it (Dempster et al. 1977).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EMResult:
    """Result of :func:`em_prior`.

    Attributes:
        weights: learned prior over the J types, shape (J,), sums to 1.
        objective: the MAP objective before and after each step, shape (steps + 1,).
        log_likelihood: ``sum_g log sum_j w_j exp(L_gj)`` at the final weights.
        responsibilities: ``r_gj`` at the final weights, shape (G, J); rows sum to 1.
    """

    weights: np.ndarray
    objective: np.ndarray
    log_likelihood: float
    responsibilities: np.ndarray


def _logsumexp_rows(a: np.ndarray) -> np.ndarray:
    """``log sum_j exp(a[g, j])`` for each row, safe with -inf entries."""
    m = a.max(axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return m[:, 0] + np.log(np.exp(a - m).sum(axis=1))


def _log(w: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(w)


def _e_step(log_lik: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
    """Responsibilities (G, J) and the log-likelihood at weights ``w``."""
    joint = log_lik + _log(w)[None, :]
    log_norm = _logsumexp_rows(joint)
    return np.exp(joint - log_norm[:, None]), float(log_norm.sum())


# If some p_g (a row's mixture probability relative to its best term) falls below this, the
# step is done in log space: 1 / p_g could overflow, and terms of the scaled likelihood that
# underflowed to 0 could then matter. Above it they change p_g by less than 1e-70.
_TINY = 1e-250


def _scaled_likelihood(log_lik: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``exp(L_gj - m_g)`` with ``m_g = max_j L_gj`` (finite: no row is all -inf), and m."""
    shift = log_lik.max(axis=1)
    with np.errstate(under="ignore"):
        return np.exp(log_lik - shift[:, None]), shift


def _step_stats(
    log_lik: np.ndarray, lik: np.ndarray, shift: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray]:
    """Log-likelihood and expected counts ``N_j = sum_g r_gj`` at weights ``w``.

    With ``p_g = sum_j w_j exp(L_gj - m_g)`` (one matrix-vector product), the log-likelihood
    is ``sum_g (log p_g + m_g)`` and ``N_j = w_j sum_g exp(L_gj - m_g) / p_g`` (another), so a
    step needs no exp. If some p_g is tiny, the log-space E-step is used instead.
    """
    p = lik @ w
    if np.all(p > _TINY):
        return float(np.log(p).sum() + shift.sum()), w * (lik.T @ (1.0 / p))
    resp, ll = _e_step(log_lik, w)
    return ll, resp.sum(axis=0)


def _objective(log_lik_total: float, w: np.ndarray, c: float) -> float:
    if c == 0.0:
        return log_lik_total
    return log_lik_total + c * float(_log(w).sum())


def _check_inputs(log_lik, n_iterations, tol, init, pseudocount):
    log_lik = np.asarray(log_lik, dtype=float)
    if log_lik.ndim != 2 or log_lik.shape[0] < 1 or log_lik.shape[1] < 1:
        raise ValueError(
            f"log_lik must have shape (G, J) with G, J >= 1, got {log_lik.shape}"
        )
    if np.any(np.isnan(log_lik)) or np.any(log_lik == np.inf):
        raise ValueError("log_lik entries must be finite or -inf (no NaN, no +inf)")
    if np.any(np.all(log_lik == -np.inf, axis=1)):
        raise ValueError(
            "log_lik has a row that is all -inf (a game no type can explain)"
        )
    if isinstance(n_iterations, bool) or not isinstance(
        n_iterations, (int, np.integer)
    ):
        raise ValueError(f"n_iterations must be an integer, got {n_iterations!r}")
    if n_iterations < 0:
        raise ValueError(f"n_iterations must be >= 0, got {n_iterations}")
    if not np.isfinite(pseudocount) or pseudocount < 0:
        raise ValueError(f"pseudocount must be finite and >= 0, got {pseudocount}")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}")
    n_types = log_lik.shape[1]
    if init is None:
        w = np.full(n_types, 1.0 / n_types)
    else:
        w = np.asarray(init, dtype=float)
        if w.shape != (n_types,):
            raise ValueError(f"init must have shape ({n_types},), got {w.shape}")
        if not np.all(np.isfinite(w)) or np.any(w <= 0) or not np.isclose(w.sum(), 1.0):
            raise ValueError("init must be a distribution with positive entries")
        w = w / w.sum()
    return log_lik, w


def em_prior(
    log_lik: np.ndarray,
    n_iterations: int,
    tol: float = 1e-9,
    init: np.ndarray | None = None,
    pseudocount: float = 0.0,
) -> EMResult:
    """Fit mixture weights over fixed components by EM (Dempster, Laird & Rubin 1977).

    E-step: ``r_gj = w_j exp(L_gj) / sum_k w_k exp(L_gk)``.
    M-step: ``w_j = (sum_g r_gj + c) / (G + J c)``, with c = ``pseudocount``
    (the MAP estimate under a Dirichlet(1 + c) prior).
    Objective: ``sum_g log sum_j w_j exp(L_gj) + c sum_j log w_j``; it never decreases.

    Args:
        log_lik: ``L_gj``, shape (G, J); entries finite or -inf, no row all -inf.
        n_iterations: maximum number of EM steps (>= 0).
        tol: stop when one step raises the objective by less than this.
        init: starting weights (positive distribution); uniform if None.
        pseudocount: c >= 0.

    Returns:
        EMResult; ``objective`` has (steps done + 1) entries.
    """
    log_lik, w = _check_inputs(log_lik, n_iterations, tol, init, pseudocount)
    n_games, n_types = log_lik.shape
    c = float(pseudocount)

    lik, shift = _scaled_likelihood(log_lik)
    ll, counts = _step_stats(log_lik, lik, shift, w)
    objective = [_objective(ll, w, c)]
    for _ in range(int(n_iterations)):
        w = (counts + c) / (n_games + n_types * c)
        ll, counts = _step_stats(log_lik, lik, shift, w)
        objective.append(_objective(ll, w, c))
        if objective[-1] - objective[-2] < tol:
            break
    resp, ll = _e_step(log_lik, w)  # exact, in log space, at the final weights
    return EMResult(
        weights=w,
        objective=np.array(objective),
        log_likelihood=ll,
        responsibilities=resp,
    )
