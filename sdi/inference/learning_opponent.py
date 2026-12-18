"""An opponent that learns between games, and an exact belief about how it learns.

This is the update node of the learning-game model (report "Opponent shaping as inference
in a learning game", Sec. 4, factor F5): between games the opponent changes its policy from
the game it just played. The opponent plays the max-ent policy of ``maxent_opponent``,

    pi_lam(b = C | h) = sigma(z),   z = lam . dphi(h),   dphi(h) = phi(h, C) - phi(h, D),

and after each game takes one REINFORCE step on its own (undiscounted) return, from the
executed moves it saw (``o_t`` ours, ``x_t`` its own):

    lam <- clip(lam + eta g, -clip, clip),
    g = sum_t (1[x_t = C] - sigma(z_t)) dphi(h_t) G2_t,   G2_t = sum_{s >= t} r2(o_s, x_s),

since ``d log pi_lam(x | h) / d lam = (1[x = C] - sigma(z)) dphi(h)``. Without noise the
mean of ``g`` is ``grad_lam V2`` (the policy-gradient theorem, Williams 1992). ``eta`` is the
learning rate; ``eta = 0`` is a fixed type.

Belief. A hypothesis is a pair ``(lam_0, eta)``. We observe every executed move, so given a
hypothesis the opponent's current ``lam_k`` is known exactly: replay the update. Bayes'
rule then only reweights hypotheses, by each game's likelihood under ``lam_k``
(``maxent_opponent.game_log_likelihoods``):

    log w_{k+1}(i) = log w_k(i) + log p(game k | lam_k(i)) - normaliser,
    lam_{k+1}(i)   = update(lam_k(i), eta(i), game k).

This is exact filtering in a model whose latent state moves deterministically given the
observations. Pruning hypotheses far below the best is the only approximation.
"""

from dataclasses import dataclass

import numpy as np

from sdi.inference.history_tree import HistoryTree
from sdi.inference.maxent_opponent import N_FEATURES, game_log_likelihoods

C = 0


def delta_features(phi: list[np.ndarray]) -> list[np.ndarray]:
    """``dphi[t] = phi[t][:, C] - phi[t][:, D]``, shape (4^t, F) per level."""
    return [
        np.asarray(p, dtype=float)[:, 0, :] - np.asarray(p, dtype=float)[:, 1, :]
        for p in phi
    ]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


def learner_update(
    tree: HistoryTree,
    dphi: list[np.ndarray],
    lambdas: np.ndarray,
    etas: np.ndarray,
    joints: np.ndarray,
    payoffs: np.ndarray,
    clip: float,
) -> np.ndarray:
    """One REINFORCE step per hypothesis (module docstring), shape (P, F).

    Args:
        tree: history tree of T rounds.
        dphi: ``delta_features`` of the tree.
        lambdas: (P, F) current weights.
        etas: (P,) learning rates, >= 0.
        joints: (T,) executed joint codes ``2 o + x`` of one full game, our view.
        payoffs: (2, 2, 2) stage payoffs, ``payoffs[1, o, x]`` the opponent's.
        clip: bound on |lam|, > 0 (``np.inf`` for none).
    """
    lambdas = np.atleast_2d(np.asarray(lambdas, dtype=float))
    etas = np.broadcast_to(np.asarray(etas, dtype=float), (lambdas.shape[0],))
    joints = np.asarray(joints, dtype=np.int64)
    if lambdas.shape[1] != N_FEATURES:
        raise ValueError(f"lambdas must have shape (P, {N_FEATURES})")
    if joints.shape != (tree.n_rounds,):
        raise ValueError(
            f"joints must have shape ({tree.n_rounds},), got {joints.shape}"
        )
    if np.any(etas < 0) or not (clip > 0):
        raise ValueError("etas must be >= 0 and clip > 0")
    o, x = joints >> 1, joints & 1
    r2 = np.asarray(payoffs, dtype=float)[1, o, x]
    g2 = np.cumsum(r2[::-1])[::-1]
    grad = np.zeros_like(lambdas)
    for t in range(tree.n_rounds):
        d = dphi[t][int(tree.index_of(joints[:t]))]
        score = float(x[t] == C) - _sigmoid(lambdas @ d)
        grad += (score * g2[t])[:, None] * d[None, :]
    return np.clip(lambdas + etas[:, None] * grad, -clip, clip)


@dataclass(frozen=True)
class LearnerBelief:
    """Hypotheses ``(lam_0, eta)`` carried forward: current ``lambdas`` (P, F), ``etas``
    (P,), normalised ``log_w`` (P,), and ``start_index`` (P,) the index of the starting type
    on its grid (for read-outs)."""

    lambdas: np.ndarray
    etas: np.ndarray
    log_w: np.ndarray
    start_index: np.ndarray

    @classmethod
    def from_grid(
        cls,
        grid: np.ndarray,
        log_prior: np.ndarray,
        etas: np.ndarray,
        log_eta_prior: np.ndarray | None = None,
    ) -> "LearnerBelief":
        """Product prior ``p(lam_0) p(eta)``; ``log_eta_prior=None`` is uniform."""
        grid = np.asarray(grid, dtype=float)
        etas = np.asarray(etas, dtype=float)
        if log_eta_prior is None:
            log_eta_prior = np.full(etas.size, -np.log(etas.size))
        J, E = grid.shape[0], etas.size
        log_w = (
            np.asarray(log_prior, float)[:, None]
            + np.asarray(log_eta_prior, float)[None, :]
        ).ravel()
        keep = np.isfinite(log_w)
        log_w = log_w[keep] - np.logaddexp.reduce(log_w[keep])
        return cls(
            lambdas=np.repeat(grid, E, axis=0)[keep],
            etas=np.tile(etas, J)[keep],
            log_w=log_w,
            start_index=np.repeat(np.arange(J), E)[keep],
        )

    def observe(
        self,
        tree: HistoryTree,
        phi: list[np.ndarray],
        dphi: list[np.ndarray],
        joints: np.ndarray,
        payoffs: np.ndarray,
        noise: float,
        clip: float,
    ) -> "LearnerBelief":
        """Bayes' rule on one full game, then replay each hypothesis' update."""
        joints = np.asarray(joints, dtype=np.int64)
        ll = game_log_likelihoods(tree, phi, self.lambdas, joints[None, :], noise)[0]
        log_w = self.log_w + ll
        log_w = log_w - np.logaddexp.reduce(log_w)
        lambdas = learner_update(
            tree, dphi, self.lambdas, self.etas, joints, payoffs, clip
        )
        return LearnerBelief(lambdas, self.etas, log_w, self.start_index)

    def pruned(self, threshold: float) -> "LearnerBelief":
        """Drop hypotheses with ``log_w < max - threshold`` and renormalise."""
        keep = self.log_w >= self.log_w.max() - threshold
        log_w = self.log_w[keep] - np.logaddexp.reduce(self.log_w[keep])
        return LearnerBelief(
            self.lambdas[keep], self.etas[keep], log_w, self.start_index[keep]
        )

    def eta_posterior(self, eta_grid: np.ndarray) -> np.ndarray:
        """Posterior mass of each value of ``eta_grid``."""
        w = np.exp(self.log_w)
        return np.array(
            [w[np.isclose(self.etas, e)].sum() for e in np.asarray(eta_grid, float)]
        )

    def mean_lambda(self) -> np.ndarray:
        """Posterior mean of the current weights, shape (F,)."""
        return np.exp(self.log_w) @ self.lambdas
