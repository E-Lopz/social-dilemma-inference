"""One agent for an unknown opponent: a belief over fixed types and learners.

It replaces the two earlier designs with one. The opponent is one entry of a list;
an entry is a fixed policy table (as in ``type_filter.py``) or a learner that counts
what the opponent does (``sdi.inference.opponent_models.CountingLearner``, in place of
``table_filter.py``). Putting learners on the list is how Albrecht, Crandall and
Ramamoorthy (2016, arXiv:1507.07688, Sec. 6.3) deal with an opponent that is none of
the hypothesised types: the learners take over when the fixed types fail.

Forward, during play. One weight per entry, multiplied each round by what the entry
said about the opponent's executed move x after it observed o
(``sdi.inference.opponent_models``, where the equations are derived):

    b_{t+1}(k) ∝ b_t(k) e_k[o, x],

and the learners also add the move to their counts.

Backward. Against one known opponent the backward pass is the soft Bellman backup,
with a value per state. When the opponent is unknown, the value also depends on what
we believe, and the same recursion runs over histories h instead of states (the
variational backup of Levine 2018, arXiv:1805.00909, Sec. 3.1-3.2, with the opponent's
identity as one more thing the world decides; Albrecht et al. 2016, Eqs. 15-16 write
the same tree with a max):

    Q_t(h, a) = sum_{s'} p(s' | h, a) (r(s') + V_{t+1}(h, a, s')),
    p(s' | h, a) = sum_k b_h(k) K(x0 | a) e_k[o, x1],
    V_t(h)    = alpha log sum_a (1 / A) exp(Q_t(h, a) / alpha),   V_T = 0.

Every (a, s') leads to a new history with its own belief, so the tree has 8 branches
per round in a two-action game and cannot be run to the end of a long game. The agent
runs it for ``depth`` rounds and then closes it with the backups against each entry,

    Q_t(h, a) = sum_k b_h(k) Q_t^k(s, a)   at the leaves,

which is the ``average`` rule of ``type_filter.py`` (QMDP, Littman, Cassandra and
Kaelbling 1995): it values a move as if the opponent were revealed right after it. So
``depth = 0`` is that rule, and each extra round of depth lets the agent count what a
move would reveal for one more round. With ``depth`` at least the rounds left there
are no leaves and the tree is the best policy for the soft return; the tests check
that against brute force.

Two approximations when a learner is on the list. Inside the tree a learner's weight
and its predictions follow the imagined moves, but ``Q^k`` at the leaves is the backup
against the table it has now, at the root. And that backup treats its table as fixed.

What the tree cannot do: it only fears what some entry of its list predicts. Against
an opponent that never forgives, a deeper tree helps only if such a type is listed.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from sdi.envs.iterated import START, IteratedMatrixGame
from sdi.inference.forward_filter import filter_step, log_prior
from sdi.inference.opponent_models import (
    CountingLearner,
    executed_moves,
    executed_table,
    noise_kernel,
    soft_q,
    soft_value,
)


class MixtureFilterAgent:
    """Plays an iterated matrix game against an opponent it has to work out.

    It follows the shared agent interface (``reset``, ``act``) and works in either
    seat, as ``TypeFilterAgent``; the game must be symmetric.

    Args:
        env: the game the agent assumes, used for its tables only. Its ``noise`` is
            the error rate the agent assumes.
        types: name to policy table ``pi[obs, action]``, shape (S, A): the fixed
            strategies the opponent might be. May be empty if there is a learner.
        learners: memories of the learners on the list, each one of ``"none"``,
            ``"reactive"`` and ``"one"``. A learner is named ``"learner:<memory>"``.
        alpha: temperature of the backups, finite and > 0.
        depth: rounds the tree looks ahead on the belief; 0 is the ``average`` rule.
        prior: probability of each entry, the types then the learners; uniform if
            None.

    Attributes:
        names: the order of the last axis of ``beliefs``.
        q: ``Q[game, action]`` of the last call to ``act``.
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        types: Mapping[str, np.ndarray],
        *,
        learners: Sequence[str] = (),
        alpha: float,
        depth: int = 0,
        prior: np.ndarray | None = None,
    ) -> None:
        if not types and not learners:
            raise ValueError("need at least one type or one learner")
        if not (np.isfinite(alpha) and alpha > 0):
            raise ValueError(f"alpha must be finite and positive, got {alpha}")
        if depth < 0:
            raise ValueError(f"depth must be at least 0, got {depth}")
        if len(set(learners)) != len(learners):
            raise ValueError(f"each learner can be listed once, got {list(learners)}")
        payoffs = np.asarray(env.stage.payoffs)
        if not np.array_equal(payoffs[1], payoffs[0].T):
            raise ValueError("the game must be symmetric")

        self.env = env
        self.alpha = alpha
        self.depth = depth
        self.names = (*types, *(f"learner:{memory}" for memory in learners))
        self._learners = [CountingLearner(env, memory) for memory in learners]
        shape = (0, env.n_states, env.n_actions)
        tables = np.array([np.asarray(t, dtype=float) for t in types.values()])
        self._fixed = executed_table(env, tables.reshape(-1, *shape[1:]))  # [k, o, x]
        self._fixed_q = soft_q(env, self._fixed, alpha)  # [k, t, s, a]
        self._log_prior = log_prior(prior, len(self.names))
        self._seen_by_other = env.observe(np.arange(env.n_states), 1)
        self._ours, self._theirs = executed_moves(env)
        self._slip = noise_kernel(env)
        self._paid = env.rewards[0, 0, 0, :, 0]  # r(s')

        self._log_belief: np.ndarray | None = None  # [game, entry]
        self._counts: list[np.ndarray] = []  # per learner, [game, context, x]
        self._round = 0
        self._last: np.ndarray | None = None  # last observation
        self.q: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` games: beliefs back to the prior, counts to 0."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self._log_belief = np.tile(self._log_prior, (batch_size, 1))
        self._counts = [learner.start(batch_size) for learner in self._learners]
        self._round = 0
        self._last = None
        self.q = None

    @property
    def beliefs(self) -> np.ndarray:
        """``b[game, entry]``: probability that the opponent is each entry."""
        if self._log_belief is None:
            raise RuntimeError("call reset first")
        return np.exp(self._log_belief)

    @property
    def expected_table(self) -> np.ndarray:
        """``e[game, o, x]``: the executed move the agent expects after each
        observation of the opponent, averaged over its belief."""
        tables = self._tables(self._counts)
        return np.einsum("gk,gkox->gox", self.beliefs, tables)

    def _tables(self, counts: list[np.ndarray]) -> np.ndarray:
        """Every entry's table now, ``e[game, entry, o, x]``."""
        games = len(counts[0]) if counts else len(self.beliefs)
        fixed = np.broadcast_to(self._fixed, (games, *self._fixed.shape))
        learned = [
            learner.table(c)[:, None]
            for learner, c in zip(self._learners, counts, strict=True)
        ]
        return np.concatenate([fixed, *learned], axis=1)

    def _predictions(self, counts: list[np.ndarray], seen: np.ndarray) -> np.ndarray:
        """What every entry says the opponent does after observing ``seen[game]``,
        ``e[game, entry, x]``."""
        fixed = self._fixed[:, seen].transpose(1, 0, 2)
        learned = [
            learner.predict(c, seen)[:, None]
            for learner, c in zip(self._learners, counts, strict=True)
        ]
        return np.concatenate([fixed, *learned], axis=1)

    def _lookahead(
        self,
        t: int,
        depth: int,
        state: np.ndarray,
        log_belief: np.ndarray,
        counts: list[np.ndarray],
        learner_q: np.ndarray,
        root: int,
    ) -> np.ndarray:
        """``Q_t(h, a)`` of the module docstring, shape (B, A), for the histories
        that end in ``state`` with belief ``log_belief`` and learner ``counts``.

        ``learner_q[game, learner, t - root, s, a]`` is the backup against each
        learner's table at the root, used at the leaves.
        """
        games = np.arange(len(state))
        belief = np.exp(log_belief)
        if t == self.env.n_rounds:
            return np.zeros((len(state), self.env.n_actions))
        if depth == 0:
            fixed = self._fixed_q[:, t, state].transpose(1, 0, 2)
            learned = learner_q[games, :, t - root, state]
            return np.einsum(
                "gk,gka->ga", belief, np.concatenate([fixed, learned], axis=1)
            )

        seen = self._seen_by_other[state]
        says = self._predictions(counts, seen)  # [game, entry, x]
        q = np.zeros((len(state), self.env.n_actions))
        for nxt in range(1, self.env.n_states):
            theirs = self._theirs[nxt]
            likelihood = says[:, :, theirs]  # [game, entry]
            p_theirs = (belief * likelihood).sum(axis=1)  # [game]
            # A move no entry allows is never reached; keep its belief as it is.
            can = p_theirs > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                after = np.where(
                    can[:, None],
                    log_belief + np.log(likelihood) - np.log(p_theirs)[:, None],
                    log_belief,
                )
            moved = np.full(len(state), theirs)
            after_counts = [
                learner.update(c, seen, moved)
                for learner, c in zip(self._learners, counts, strict=True)
            ]
            # The next belief does not depend on our own move, so one subtree serves
            # every action that can lead to this state.
            reach = self._slip[:, self._ours[nxt]]  # [a]
            if not reach.any() or not can.any():
                continue
            ahead = self._lookahead(
                t + 1,
                depth - 1,
                np.full(len(state), nxt),
                after,
                after_counts,
                learner_q,
                root,
            )
            value = self._paid[nxt] + soft_value(ahead, self.alpha)  # [game]
            q += np.where(can, p_theirs * value, 0.0)[:, None] * reach
        return q

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """``Q[game, action]`` this round, from the belief and the tree."""
        log_belief = self._log_belief
        if log_belief is None:
            raise RuntimeError("call reset first")
        t = self._round
        if self._learners:
            tables = np.stack(
                [
                    learner.table(c)
                    for learner, c in zip(self._learners, self._counts, strict=True)
                ],
                axis=1,
            )  # [game, learner, o, x]
            flat = soft_q(
                self.env, tables.reshape(-1, *tables.shape[2:]), self.alpha, t
            )
            learner_q = flat.reshape(*tables.shape[:2], *flat.shape[1:])
        else:
            shape = (self.env.n_rounds - t, self.env.n_states, self.env.n_actions)
            learner_q = np.zeros((len(state), 0, *shape))
        return self._lookahead(
            t, self.depth, state, log_belief, self._counts, learner_q, t
        )

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Update the belief with last round and choose this round's actions.

        ``obs[game]`` is this player's column of the env's observations. The update
        multiplies each entry's weight by what it said about the opponent's executed
        move, which ``obs`` records, after what the opponent observed last round.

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
            if np.any(obs == START):
                raise ValueError("only the first observation of a game is START")
            seen, moved = self._seen_by_other[self._last], self._theirs[obs]
            says = self._predictions(self._counts, seen)
            likelihood = says[np.arange(len(obs)), :, moved]  # [game, entry]
            log_belief = filter_step(log_belief, likelihood)
            self._log_belief = log_belief
            self._counts = [
                learner.update(c, seen, moved)
                for learner, c in zip(self._learners, self._counts, strict=True)
            ]

        self.q = q = self.q_values(obs)
        pi = np.exp((q - q.max(axis=1, keepdims=True)) / self.alpha)
        pi /= pi.sum(axis=1, keepdims=True)
        # Inverse CDF, as TypeFilterAgent.
        cumulative = np.cumsum(pi, axis=1)[:, :-1]
        actions = (rng.random(len(obs))[:, None] >= cumulative).sum(axis=1)
        self._last = obs.copy()
        self._round += 1
        return actions
