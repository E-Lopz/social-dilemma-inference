"""``TeachingAgent``: belief over learning rules + multi-game look-ahead (fix 4).

Keeps a ``RuleBelief`` (``sdi.inference.rule_belief``) over how the other player learns and,
before each game, plans our policy for this game by maximising our expected return over the
next ``H`` games (``sdi.inference.teaching``); after each game it updates the belief with the
executed moves. Interface of ``sdi.evaluation.learning_match``: ``begin_game()``,
``act(joints, rng)`` (joint codes ``2 * ours + theirs`` so far), ``end_game(joints)``.
"""

import numpy as np

from sdi.inference.bayes_adaptive import tree_backup
from sdi.inference.maxent_opponent import filter_tree
from sdi.inference.rule_belief import RuleBelief
from sdi.inference.teaching import Plan, TeachingConfig, plan


class TeachingAgent:
    """Our agent in seat 0.

    Args:
        belief: a fresh ``RuleBelief`` (prior over rules).
        config: planner settings.
        n_games: games in the match (the horizon is cut to the games left), or ``None``.
        tree, phi, payoffs: only for the Bayes-adaptive tree candidate (``use_tree``):
            the history tree, the max-ent feature table and the ``(2, 2, 2)`` payoffs.
        seed: seed of the planner's own random numbers (Monte Carlo draws, resampling).
    """

    def __init__(
        self,
        belief: RuleBelief,
        config: TeachingConfig,
        n_games: int | None = None,
        tree=None,
        phi=None,
        payoffs: np.ndarray | None = None,
        seed=0,
    ) -> None:
        self.belief, self.config, self.n_games = belief, config, n_games
        self.tree, self.phi, self.payoffs = tree, phi, payoffs
        self.rng = np.random.default_rng(seed)
        self.game_index = 0
        self.plan: Plan | None = None
        self.plans: list[Plan] = []

    def _tree_policy(self) -> list[np.ndarray] | None:
        """Bayes-adaptive policy against the max-ent hypotheses (``kappa = 0`` backup of
        ``bayes_adaptive.tree_backup``), or ``None`` if there is none."""
        c = self.config
        if not c.use_tree or self.tree is None:
            return None
        for fam, st, lw in zip(
            self.belief.families, self.belief.states, self.belief.log_w, strict=False
        ):
            if fam.name == "maxent" and fam.n:
                game = fam.game
                post = filter_tree(self.tree, self.phi, st["lam"], lw, game.noise)
                return tree_backup(
                    self.tree, self.payoffs[0], post.coop, game.noise, c.alpha, 0.0
                ).policy
        return None

    def begin_game(self) -> None:
        c = self.config
        h = c.horizon
        if self.n_games is not None:
            h = max(1, min(h, self.n_games - self.game_index))
        self.plan = plan(self.belief, c, self.rng, h, self._tree_policy())
        self.plans.append(self.plan)

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        """Intended move after the executed joint codes ``joints`` (own-first view)."""
        assert self.plan is not None
        t = len(joints)
        if self.plan.table is not None:
            if t == 0:
                s = 0
            else:
                j = int(joints[-1])
                s = 1 + 2 * (j >> 1) + (j & 1)
            p = float(self.plan.table[s])
        else:
            assert self.tree is not None and self.plan.tree_policy is not None
            idx = int(self.tree.index_of(np.asarray(joints, dtype=np.int64)))
            p = float(self.plan.tree_policy[t][idx, 0])
        return int(rng.random() >= p)

    def end_game(self, joints: np.ndarray) -> None:
        self.belief.observe(joints, self.config.prune)
        self.game_index += 1
