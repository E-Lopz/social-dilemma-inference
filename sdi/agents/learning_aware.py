"""Agents for matches of many games against an opponent that learns between games.

``MaxEntLearner`` is the opponent of ``sdi.inference.learning_opponent``: a max-ent policy
that takes one REINFORCE step after each game. ``LearningAwareAgent`` is ours: it keeps the
exact belief ``LearnerBelief`` over (starting type, learning rate) across games and, before
each game, plans on the history tree:

- ``beta = 0`` (agent A): the Bayes-adaptive soft backup of ``bayes_adaptive.tree_backup``
  (kappa = 0) against the current hypotheses;
- ``beta > 0`` (agent B): that policy, improved by Adam on the look-ahead objective of
  ``sdi.inference.shaping`` (this game plus ``beta`` times next game, after the opponent
  has learned from this one).

``memory=False`` resets the belief every game (the original max-ent reputation agent);
an eta-grid of ``{0}`` assumes a fixed type remembered across games.

Interface used by ``sdi.evaluation.learning_match``: ``begin_game()``, ``act(joints, rng)``
with the executed joint codes of this game so far (``2 * seat0 + seat1``), and
``end_game(joints)`` with the whole game.
"""

from dataclasses import dataclass

import numpy as np

from sdi.inference.bayes_adaptive import tree_backup
from sdi.inference.history_tree import HistoryTree
from sdi.inference.learning_opponent import (
    LearnerBelief,
    delta_features,
    learner_update,
)
from sdi.inference.maxent_opponent import filter_tree
from sdi.inference.shaping import Paths, optimize_policy


def _sample(p_c: float, rng: np.random.Generator) -> int:
    """0 (C) with probability ``p_c``, else 1 (D)."""
    return int(rng.random() >= p_c)


class MaxEntLearner:
    """The learning opponent, in seat 1. It reads histories in its partner's view
    (``j = 2 * partner + own``), as the features of ``maxent_opponent`` are defined."""

    def __init__(
        self,
        tree: HistoryTree,
        phi: list[np.ndarray],
        payoffs: np.ndarray,
        lam: np.ndarray,
        eta: float,
        clip: float,
    ) -> None:
        self.tree, self.payoffs, self.eta, self.clip = tree, payoffs, float(eta), clip
        self.dphi = delta_features(phi)
        self.lam = np.asarray(lam, dtype=float).copy()

    def begin_game(self) -> None:
        pass

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        """Intended move after the executed joint codes ``joints`` (partner's view)."""
        t = len(joints)
        d = self.dphi[t][int(self.tree.index_of(np.asarray(joints, dtype=np.int64)))]
        return _sample(1.0 / (1.0 + np.exp(-(self.lam @ d))), rng)

    def end_game(self, joints: np.ndarray) -> None:
        self.lam = learner_update(
            self.tree,
            self.dphi,
            self.lam[None, :],
            np.array([self.eta]),
            joints,
            self.payoffs,
            self.clip,
        )[0]


@dataclass(frozen=True)
class LearningAwareConfig:
    """Settings of ``LearningAwareAgent``.

    Attributes:
        alpha: temperature (> 0).
        noise: execution noise the agent assumes.
        clip: the learner's |lam| bound (must match the model of the opponent).
        beta: weight of next game in the look-ahead; 0 = agent A.
        memory: keep the belief across games.
        prune: drop hypotheses below ``exp(-prune)`` of the best (``inf`` = exact).
        top_m: hypotheses used in the look-ahead term.
        steps, lr: Adam settings of the look-ahead.
    """

    alpha: float
    noise: float
    clip: float = 6.0
    beta: float = 0.0
    memory: bool = True
    prune: float = 25.0
    top_m: int = 20
    steps: int = 200
    lr: float = 0.2


class LearningAwareAgent:
    """Our agent in seat 0 (own-first view ``j = 2 * own + other``)."""

    def __init__(
        self,
        tree: HistoryTree,
        phi: list[np.ndarray],
        payoffs: np.ndarray,
        prior: LearnerBelief,
        config: LearningAwareConfig,
    ) -> None:
        self.tree, self.phi, self.payoffs, self.config = (
            tree,
            phi,
            np.asarray(payoffs, float),
            config,
        )
        self.dphi = delta_features(phi)
        self.prior = prior
        self.belief = prior
        self.paths = Paths(tree, self.payoffs) if config.beta > 0 else None
        self.policy: list[np.ndarray] = []

    def begin_game(self) -> None:
        c = self.config
        if not c.memory:
            self.belief = self.prior
        b = self.belief.pruned(c.prune)
        self.belief = b
        belief = filter_tree(self.tree, self.phi, b.lambdas, b.log_w, c.noise)
        policy = tree_backup(
            self.tree, self.payoffs[0], belief.coop, c.noise, c.alpha, 0.0
        ).policy
        if c.beta > 0:
            assert self.paths is not None
            top = np.argsort(b.log_w)[::-1][: c.top_m]
            policy = optimize_policy(
                policy,
                belief.coop,
                self.paths,
                self.dphi,
                b.lambdas[top],
                b.etas[top],
                np.exp(b.log_w[top]),
                self.payoffs[0],
                c.noise,
                c.alpha,
                c.beta,
                c.clip,
                c.steps,
                c.lr,
            )
        self.policy = policy

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        """Intended move after the executed joint codes ``joints`` (own-first view)."""
        t = len(joints)
        i = int(self.tree.index_of(np.asarray(joints, dtype=np.int64)))
        return _sample(float(self.policy[t][i, 0]), rng)

    def end_game(self, joints: np.ndarray) -> None:
        c = self.config
        self.belief = self.belief.observe(
            self.tree, self.phi, self.dphi, joints, self.payoffs, c.noise, c.clip
        )
