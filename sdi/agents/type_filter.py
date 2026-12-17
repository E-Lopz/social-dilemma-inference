"""An agent that filters the opponent's type and plans against what it believes.

The opponent is one of a finite list of types theta (fixed policy tables), unknown to the
agent. Two passes of the same graphical model (Levine 2018, arXiv:1805.00909) are put
together:

- backward, once before play: a soft Bellman backup against every type gives
  ``Q_t^theta(s, a)`` (``sdi.inference.soft_bellman.soft_backup``);
- forward, during play: the belief ``b_t(theta)`` over the types
  (``sdi.inference.forward_filter``).

Three rules turn the two into a policy; ``rule`` picks one.

``"exact"``: the exact posterior of the model with theta in it. Given theta the future
depends on the past only through the state, so the backward message is computed per
type and the belief weights the types:

    pi_t(a | history) ∝ sum_theta b_t(theta) exp(Q_t^theta(s_t, a) / alpha),

with Q the exact backup. Since exp(Q / alpha) = A pi^theta(a | s) exp(V^theta(s) / alpha),
this is also

    pi_t(a | history) = sum_theta w(theta) pi_t^theta(a | s_t),
    w(theta) ∝ b_t(theta) exp(V_t^theta(s_t) / alpha):

play the plan for a type drawn from the belief tilted towards the types that pay well.
That is the optimism of exact inference (Levine 2018, Sec. 2.3-2.4), here about who the
opponent is as well as about its moves and the noise.

``"sample"``: the same mixture with the tilt removed and the variational backup, which is
not optimistic about the moves and the noise either:

    pi_t(a | history) = sum_theta b_t(theta) pi_t^theta(a | s_t).

It is posterior (Thompson) sampling with a new draw every round (Strens 2000).

``"average"``: plan on the expected Q of the variational backup:

    pi_t(a | history) ∝ exp(sum_theta b_t(theta) Q_t^theta(s_t, a) / alpha).

This is QMDP (Littman, Cassandra and Kaelbling 1995): it values each action as if the
type were revealed right after it, so it never acts to find the type out. The policy it
approximates plans on the tree of histories, where the belief changes along the way;
the tests compute that one by brute force on short games.
"""

from collections.abc import Mapping

import numpy as np

from sdi.envs.iterated import START, IteratedMatrixGame
from sdi.inference.forward_filter import filter_step, log_prior, type_likelihood
from sdi.inference.soft_bellman import soft_backup

RULES = ("exact", "sample", "average")


def _log_sum_exp(x: np.ndarray, axis: int) -> np.ndarray:
    """``log sum exp(x)`` along ``axis``, max-shifted; -inf entries count as 0."""
    top = x.max(axis=axis, keepdims=True)
    return np.squeeze(top, axis=axis) + np.log(np.exp(x - top).sum(axis=axis))


class TypeFilterAgent:
    """Plays an iterated matrix game against an opponent of unknown type.

    It follows the shared agent interface (``reset``, ``act``) and works in either
    seat: its observation is the state from its own side, so it runs the model with
    itself as player 0. That needs a symmetric game.

    Args:
        env: the game the agent assumes, used for its tables only. Its ``noise`` is
            the error rate the agent assumes and need not be the real game's. With no
            noise a single move off a type's table rules the type out, and the agent
            stops with an error if that happens to every type.
        types: name to policy table ``pi[obs, action]``, shape (S, A): who the
            opponent might be.
        alpha: temperature of the backups, finite and > 0.
        rule: ``"exact"``, ``"sample"`` or ``"average"`` (module docstring).
        prior: probability of each type, in the order of ``types``; uniform if None.

    Attributes:
        type_names: the order of the last axis of ``beliefs``.
        q: ``Q[theta, t, s, a]``, the backup against each type: exact for the exact
            rule, variational for the other two.
        type_policies: ``pi[theta, t, s, a]``, the policy of each of those backups.
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        types: Mapping[str, np.ndarray],
        *,
        alpha: float,
        rule: str,
        prior: np.ndarray | None = None,
    ) -> None:
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
        if not types:
            raise ValueError("need at least one type")
        payoffs = np.asarray(env.stage.payoffs)
        if not np.array_equal(payoffs[1], payoffs[0].T):
            raise ValueError("the game must be symmetric")
        tables = np.array([np.asarray(table, dtype=float) for table in types.values()])

        self.env = env
        self.type_names = tuple(types)
        self.alpha = alpha
        self.rule = rule
        self._likelihood = type_likelihood(env, tables)  # [theta, s, a, s']
        self._log_prior = log_prior(prior, len(tables))
        method = "exact" if rule == "exact" else "variational"
        backups = [soft_backup(env, table, alpha, method) for table in tables]
        self.q = np.stack([backup.q for backup in backups])
        self.type_policies = np.stack([backup.policy for backup in backups])

        self._log_belief: np.ndarray | None = None  # [game, theta]
        self._round = 0
        self._last: tuple[np.ndarray, np.ndarray] | None = None  # (state, action)

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` games: beliefs back to the prior."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self._log_belief = np.tile(self._log_prior, (batch_size, 1))
        self._round = 0
        self._last = None

    @property
    def beliefs(self) -> np.ndarray:
        """``b[game, theta]``: probability that the opponent is of each type."""
        if self._log_belief is None:
            raise RuntimeError("call reset first")
        return np.exp(self._log_belief)

    def policy(self, log_belief: np.ndarray, t: int, state: np.ndarray) -> np.ndarray:
        """``pi[game, action]`` in round ``t``, by the agent's rule (module docstring).

        Args:
            log_belief: ``log b_t(theta)``, shape (B, n_types).
            t: the round, 0 .. n_rounds - 1.
            state: the agent's observation in each game, shape (B,).
        """
        q = self.q[:, t, state].transpose(1, 0, 2)  # [game, theta, a]
        if self.rule == "sample":
            each = self.type_policies[:, t, state].transpose(1, 0, 2)
            pi = np.einsum("gk,gka->ga", np.exp(log_belief), each)
        else:
            if self.rule == "exact":
                logits = _log_sum_exp(log_belief[:, :, None] + q / self.alpha, axis=1)
            else:
                logits = np.einsum("gk,gka->ga", np.exp(log_belief), q) / self.alpha
            pi = np.exp(logits - logits.max(axis=1, keepdims=True))
        return pi / pi.sum(axis=1, keepdims=True)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Update the belief with last round and choose this round's actions.

        ``obs[game]`` is this player's column of the env's observations. The belief
        update is ``filter_step`` with ``L[theta, s, a, s']`` for last round's
        observation s, our intended action a and the new observation s'.

        Returns:
            Intended actions, int array of shape (B,).
        """
        log_belief = self._log_belief
        if log_belief is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        if obs.shape != (len(log_belief),):
            raise ValueError(
                f"obs must have shape {(len(log_belief),)}, got {obs.shape}"
            )
        if self._round == self.env.n_rounds:
            raise RuntimeError("the episodes are over; call reset")
        if self._last is None:
            if np.any(obs != START):
                raise ValueError("the first observation of a game must be START")
        else:
            state, action = self._last
            seen = self._likelihood[:, state, action, obs].T  # [game, theta]
            log_belief = self._log_belief = filter_step(log_belief, seen)

        pi = self.policy(log_belief, self._round, obs)
        # Inverse CDF, as FixedAgent: only the first A - 1 cumulative sums are compared.
        cumulative = np.cumsum(pi, axis=1)[:, :-1]
        actions = (rng.random(len(obs))[:, None] >= cumulative).sum(axis=1)
        self._last = (obs.copy(), actions)
        self._round += 1
        return actions
