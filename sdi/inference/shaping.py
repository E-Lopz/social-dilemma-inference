"""Shaping a learning opponent: one game of look-ahead, exact on the history tree (torch).

The learning-game report (Sec. 4.5, Eq. 11) gives our objective when the opponent learns
from the game we play now: this game's value plus next game's, against the opponent as this
game will have taught it. With our belief over hypotheses ``(lam, eta)``
(``learning_opponent``), for our tree policy ``pi_theta`` (softmax of logits ``theta``):

    J(theta) = V_BA(theta) + beta sum_m w_m V(theta; lam_m + eta_m u_m(theta)),

- ``V_BA``: our soft value against the Bayes-adaptive predictive ``coop[t][h]``
  (``filter_tree``); its maximiser is ``tree_backup``'s policy at kappa = 0.
- ``V(theta; lam)``: our soft value against the fixed type ``lam``.
- ``u_m(theta) = E[g]``: the expected REINFORCE step of hypothesis m in this game, summed
  exactly over all ``4^T`` executed paths (``learning_opponent.learner_update``).

Our next-game policy is held at theta (report, assumption A5) and the mean step replaces
the sampled one (report Prop. 3 and C6: they agree to O(eta^2)). ``w_m`` are the top-M
hypotheses' weights, renormalised.

Soft value (Levine 2018, arXiv:1805.00909, Sec. 3, uniform action prior), for a policy pi
and the other's executed-move probability ``c(h)``, with ``V_T = 0``:

    Q_t(h, a) = sum_{a~, b~} K(a~ | a) P(b~ | h) [r(a~, b~) + V_{t+1}(4h + 2a~ + b~)],
    V_t(h)    = sum_a pi(a | h) [Q_t(h, a) - alpha log(2 pi(a | h))].
"""

import numpy as np
import torch

from sdi.inference.history_tree import HistoryTree

DTYPE = torch.float64


def _t(x) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(x, dtype=float), dtype=DTYPE)


def _kernel(noise: float) -> torch.Tensor:
    return _t([[1.0 - noise, noise], [noise, 1.0 - noise]])


def policy_value(
    logits: list[torch.Tensor],
    coop: list[torch.Tensor],
    own_payoffs: np.ndarray,
    noise: float,
    alpha: float,
) -> torch.Tensor:
    """Root soft value (module docstring), shape ``batch`` of ``coop``.

    ``logits[t]``: (4^t, 2). ``coop[t]``: (..., 4^t), P(other's executed move = C | h).
    """
    r = _t(own_payoffs)
    K = _kernel(noise)
    T = len(logits)
    batch = coop[0].shape[:-1]
    v = torch.zeros(*batch, 4**T, dtype=DTYPE)
    for t in range(T - 1, -1, -1):
        n = 4**t
        x = r + v.reshape(*batch, n, 2, 2)  # [..., h, a~, b~]
        pb = torch.stack([coop[t], 1.0 - coop[t]], dim=-1)  # [..., h, b~]
        q = torch.einsum("ae,...hb,...heb->...ha", K, pb, x)
        logp = torch.log_softmax(logits[t], dim=-1)
        v = (logp.exp() * (q - alpha * (logp + np.log(2.0)))).sum(-1)
    return v[..., 0]


def type_coop(
    dphi: list[torch.Tensor], lam: torch.Tensor, noise: float
) -> list[torch.Tensor]:
    """Executed-move cooperation of fixed types ``lam`` (M, F): list of (M, 4^t)."""
    out = []
    for d in dphi:
        p = torch.sigmoid(lam @ d.T)
        out.append((1.0 - noise) * p + noise * (1.0 - p))
    return out


class Paths:
    """Every executed game of T rounds, path ``k`` in ``0 .. 4^T - 1`` (base-4 digits are the
    joint codes, round 0 first). ``idx[t]``: index of the history before round t; ``o``,
    ``x``: (4^T, T) our and the other's executed moves; ``g2``: (4^T, T) the other's
    return-to-go."""

    def __init__(self, tree: HistoryTree, payoffs: np.ndarray) -> None:
        T = tree.n_rounds
        k = np.arange(4**T)
        joints = np.stack([(k // 4 ** (T - 1 - t)) % 4 for t in range(T)], axis=1)
        self.idx = [torch.as_tensor(k // 4 ** (T - t)) for t in range(T)]
        o, x = joints >> 1, joints & 1
        r2 = np.asarray(payoffs, dtype=float)[1, o, x]
        self.o = torch.as_tensor(o)
        self.x = torch.as_tensor(x)
        self.g2 = _t(np.cumsum(r2[:, ::-1], axis=1)[:, ::-1])
        self.n_rounds = T


def expected_update(
    logits: list[torch.Tensor],
    paths: Paths,
    dphi: list[torch.Tensor],
    lam: torch.Tensor,
    noise: float,
) -> torch.Tensor:
    """``E[g]`` for each type of ``lam`` (M, F) against our policy, shape (M, F).

    ``P(path) = prod_t P(o~_t | h_t) l_lam(x~_t | h_t)``, ``P(o~ | h) = sum_a pi(a | h) K(o~ | a)``,
    ``l_lam(C | h) = (1 - eps) sigma(z) + eps sigma(-z)``; ``g`` as in ``learner_update``.
    """
    K = _kernel(noise)
    n_paths = paths.idx[0].shape[0]
    log_p = torch.zeros(n_paths, lam.shape[0], dtype=DTYPE)
    g = torch.zeros(n_paths, lam.shape[0], lam.shape[1], dtype=DTYPE)
    for t in range(paths.n_rounds):
        i = paths.idx[t]
        own = torch.softmax(logits[t], dim=-1)[i] @ K  # (paths, o~)
        log_p = log_p + torch.log(own.gather(1, paths.o[:, t : t + 1]))
        d = dphi[t][i]  # (paths, F)
        sig = torch.sigmoid(d @ lam.T)  # (paths, M)
        lc = (1.0 - noise) * sig + noise * (1.0 - sig)
        is_c = (paths.x[:, t] == 0)[:, None]
        log_p = log_p + torch.log(torch.where(is_c, lc, 1.0 - lc))
        score = is_c.to(DTYPE) - sig
        g = g + (score * paths.g2[:, t : t + 1])[:, :, None] * d[:, None, :]
    return torch.einsum("pm,pmf->mf", log_p.exp(), g)


def shaping_objective(
    logits: list[torch.Tensor],
    coop_pred: list[torch.Tensor],
    paths: Paths,
    dphi: list[torch.Tensor],
    lam: torch.Tensor,
    eta: torch.Tensor,
    w: torch.Tensor,
    own_payoffs: np.ndarray,
    noise: float,
    alpha: float,
    beta: float,
    clip: float,
) -> torch.Tensor:
    """``J(theta)`` of the module docstring."""
    j = policy_value(logits, coop_pred, own_payoffs, noise, alpha)
    if beta == 0.0:
        return j
    lam_next = lam + eta[:, None] * expected_update(logits, paths, dphi, lam, noise)
    lam_next = torch.clamp(lam_next, -clip, clip)
    v_next = policy_value(
        logits, type_coop(dphi, lam_next, noise), own_payoffs, noise, alpha
    )
    return j + beta * (w * v_next).sum()


def optimize_policy(
    init_policy: list[np.ndarray],
    coop_pred: list[np.ndarray],
    paths: Paths,
    dphi: list[np.ndarray],
    lam: np.ndarray,
    eta: np.ndarray,
    w: np.ndarray,
    own_payoffs: np.ndarray,
    noise: float,
    alpha: float,
    beta: float,
    clip: float,
    steps: int,
    lr: float,
) -> list[np.ndarray]:
    """Adam ascent on ``J`` from ``init_policy``; returns the best policy seen.

    The logits start at ``log max(p, 1e-6)``: a near-deterministic soft-optimal policy has
    logit gaps of ``dQ / alpha`` (about 30), which Adam (steps of about ``lr``) could not
    cross; the floor keeps every move reachable. ``init_policy`` itself is a candidate, so
    the result never scores below it on ``J``.
    """
    with torch.no_grad():
        logits = [_t(np.log(np.clip(p, 1e-6, None))) for p in init_policy]
    for z in logits:
        z.requires_grad_()
    args = (
        [_t(c) for c in coop_pred],
        paths,
        [_t(d) for d in dphi],
        _t(lam),
        _t(eta),
        _t(np.asarray(w) / np.sum(w)),
        own_payoffs,
        noise,
        alpha,
        beta,
        clip,
    )
    with torch.no_grad():
        init = [_t(np.log(np.clip(p, 1e-300, None))) for p in init_policy]
        best_j = float(shaping_objective(init, *args))
        best = [torch.softmax(z, dim=-1).numpy() for z in init]
    opt = torch.optim.Adam(logits, lr=lr)
    for _ in range(steps + 1):
        opt.zero_grad()
        j = shaping_objective(logits, *args)
        if j.item() > best_j:
            best_j = j.item()
            best = [torch.softmax(z.detach(), dim=-1).numpy() for z in logits]
        (-j).backward()
        opt.step()
    return best
