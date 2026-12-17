"""Belief update of the Bayesian Reciprocator (Kleiman-Weiner et al., 2025).

The reciprocator does not know what kind of player it faces. It keeps a probability
over a fixed list of types: "a reciprocator like me" and a set of memory-1 strategies.
This module is the filter that updates those probabilities from the actions played;
the agent that acts on them is built on top of it.

Two players, two actions. What is reproduced from the paper and what is ours:

- ``ReciprocatorBeliefs``: the donation game, where each round both players choose
  give (C, action 0) or keep (D, action 1), giving costs the giver ``cost`` and pays
  the other ``benefit`` (as a Prisoner's Dilemma, R, S, T, P = b - c, -c, b, 0).
  Simultaneous (``update``) and sequential (``update_one``) play. This follows the
  reference code (``third_party/evolution/agents.py``: ``ModelNode``,
  ``add_tremble``, ``Memory1PDAgent``) and the tests check it against beliefs
  exported from that code.
- ``SymmetricGameBeliefs``: any symmetric two-action game, such as the Stag Hunt.
  This is our extension. The paper does not define the reciprocator there, and there
  is no reference to check it against; its assumptions are in its docstring.

The model is written out in ``docs/bayesian_tom.md``.
"""

from collections.abc import Mapping

import numpy as np

from sdi.envs import START, MatrixGame

RECIPROCATOR = 0
"""Index of the reciprocator type in every belief vector."""


def execution_likelihood(intended: np.ndarray, noise: float) -> np.ndarray:
    """Distribution of the executed action, given the distribution of the intended one.

    An error replaces the intended action with a different one, uniform over the
    ``n - 1`` others (``add_tremble`` in the reference code):

        P(e) = (1 - noise) π(e) + noise / (n - 1) (1 - π(e))

    This is the ``noise`` of ``IteratedMatrixGame``. ``intended[..., a]`` is π(a).
    """
    n = intended.shape[-1]
    return (1.0 - noise) * intended + noise / (n - 1) * (1.0 - intended)


def reciprocator_expected_utilities(
    own: np.ndarray, weight: np.ndarray, fixed: np.ndarray, noise: float
) -> np.ndarray:
    """``EU[player, a, q_o, game]``: the expected utility of a reciprocator in seat
    ``player`` that intends action ``a`` (0 is cooperate), when a reciprocator partner
    intends to cooperate (``q_o = 1``) or to defect (``q_o = 0``).

    With ``A = own`` the payoffs ``A[own action, other's action]``, ``w_k`` the belief
    of player k that its partner o is a reciprocator, and K the action error
    (``execution_likelihood``):

        u_k(e_k, e_o)    = A[e_k, e_o] + w_k A[e_o, e_k]
        P(o intends C)   = w_k q_o + Σ_m B^o(m) π_m(C)
        EU_k(a | q_o)    = Σ_{e_k, e_o} K(e_k | a) P(e_o) u_k(e_k, e_o)

    EU is linear in q_o, so its values at 0 and 1 give it for any q_o. These are
    assumptions 1 to 3 of ``SymmetricGameBeliefs``.

    Args:
        own: ``A[own action, other's action]``, shape ``(2, 2)``.
        weight: ``w[game, player]``.
        fixed: ``fixed[game, player, a]``, the second term above: what the partner of
            ``player`` intends if it is one of the fixed types, weighted by the
            beliefs in those types.
        noise: the action error of both players; 0 for none.
    """
    kernel = execution_likelihood(np.eye(2), noise)  # K[intended, executed]
    eu = np.empty((2, 2, 2, len(weight)))
    for k in (0, 1):
        w = weight[:, k]
        # u[game, e_k, e_o] = A[e_k, e_o] + w A[e_o, e_k]
        u = own[None] + w[:, None, None] * own.T[None]
        for q_o in (0, 1):
            intends = fixed[:, k] + w[:, None] * np.eye(2)[1 - q_o]  # action 0 is C
            p_other = execution_likelihood(intends, noise)
            eu[k, :, q_o] = np.einsum("ae,geo,go->ag", kernel, u, p_other)
    return eu


def reciprocator_equilibrium(eu: np.ndarray) -> np.ndarray:
    """``q[game, player]``: the probability that a reciprocator in each seat intends
    to cooperate, from ``eu = reciprocator_expected_utilities(...)``.

    The two strategies (q_0, q_1) are an equilibrium: each maximises its EU given the
    other's. Among the pure equilibria, the one with the largest EU_0 + EU_1; if there
    is none, or the best is not unique, the mixed one, where each player makes the
    other indifferent. A player whose choice makes no difference to itself whatever
    the other does randomises evenly, as in the paper. These are assumptions 4 and 5
    of ``SymmetricGameBeliefs``.
    """
    # gain[k, q_o] = EU_k(C) - EU_k(D): how much player k prefers to cooperate.
    gain = eu[:, 0] - eu[:, 1]
    n = gain.shape[-1]

    # Pure equilibria, keeping the one with the largest joint utility.
    best = np.full(n, -np.inf)
    ties = np.zeros(n, dtype=int)  # pure equilibria sharing the best joint utility
    q = np.zeros((n, 2))
    for q0 in (1, 0):
        for q1 in (1, 0):
            g0, g1 = gain[0, q1], gain[1, q0]
            stable = (g0 >= 0 if q0 else g0 <= 0) & (g1 >= 0 if q1 else g1 <= 0)
            joint = eu[0, 1 - q0, q1] + eu[1, 1 - q1, q0]
            better = stable & (joint > best)
            ties = np.where(better, 1, ties + (stable & (joint == best)))
            best = np.where(better, joint, best)
            q[better] = (q0, q1)

    # No pure equilibrium, or no single best one: the mixed equilibrium, where
    # each player cooperates just often enough to make the other indifferent.
    # gain_k is linear in q_o, so the q_o that makes it zero is direct.
    slope = gain[:, 1] - gain[:, 0]
    mixed = (ties != 1) & (slope != 0).all(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.clip(-gain[:, 0] / slope, 0.0, 1.0)  # root[k] is q_o for k
    q = np.where(mixed[:, None], root[::-1].T, q)

    # A player for whom cooperating and defecting are worth the same whatever the
    # other does randomises evenly (the paper's tie rule), and the other then best
    # responds to that.
    flat = (gain == 0).all(axis=1)  # [player, game]
    for k in (0, 1):
        o = 1 - k
        response = (gain[o, 0] + gain[o, 1]) / 2  # gain_o at q_k = 0.5
        q[:, o] = np.where(
            flat[k] & ~flat[o], np.where(response > 0, 1.0, 0.0), q[:, o]
        )
        q[:, o] = np.where(flat[k] & ~flat[o] & (response == 0), 0.5, q[:, o])
    q = np.where(flat.T, 0.5, q)
    return q


class ReciprocatorBeliefs:
    """Beliefs about both players' types, for a batch of games.

    There is one belief per player, and it is shared: both players saw the same
    actions, so what I believe about my partner and what my partner believes about me
    come from the same update (the paper's common-knowledge shortcut). The belief
    about me is needed to judge my partner: what a reciprocator in their seat would do
    depends on what they think of me.

    Prior, the same for both players (K = number of strategies):

        B_0(reciprocator) = prior,   B_0(strategy) = (1 - prior) / K

    Update after a round with executed actions e_0, e_1, for each player k (paper
    Eq. 3), where h is the history before the round:

        B_t^k(θ) ∝ B_{t-1}^k(θ) P(e_k | θ, h)

    P(e | θ, h) is ``execution_likelihood`` of what type θ intends:

    - a reciprocator in seat k gives iff -cost + benefit B_{t-1}^{other}(reciprocator)
      is positive, and is indifferent at zero (paper Eq. 2);
    - a memory-1 strategy plays its table on last round's executed actions.

    Both players' likelihoods use the beliefs from before the round. Like the
    reference code, we store the sum of log-likelihoods and normalise from the prior.

    Args:
        strategies: the memory-1 strategies the reciprocator reasons about, name to
            policy table ``pi[obs, action]`` of shape ``(5, 2)`` (see ``memory_one``).
        benefit: what the receiver gets when a player gives.
        cost: what giving costs the giver. Needs ``benefit > cost > 0``.
        noise: probability of an action error assumed by the model, in (0, 1). It
            must be positive: with no errors a single unexpected action would rule a
            type out forever, and one that rules every type out has no posterior.
        prior: prior probability that a player is a reciprocator, in (0, 1).

    Attributes:
        type_names: ``("reciprocator", *strategies)``, the order of the last axis of
            ``beliefs``.
    """

    def __init__(
        self,
        strategies: Mapping[str, np.ndarray],
        *,
        benefit: float,
        cost: float,
        noise: float,
        prior: float,
    ) -> None:
        if not benefit > cost > 0:
            raise ValueError(f"need benefit > cost > 0, got {benefit} and {cost}")
        self.benefit = benefit
        self.cost = cost
        self._setup(strategies, noise, prior)

    def _setup(
        self, strategies: Mapping[str, np.ndarray], noise: float, prior: float
    ) -> None:
        """The part of the model that does not depend on the game's payoffs."""
        if not strategies:
            raise ValueError("need at least one strategy besides the reciprocator")
        if not 0.0 < noise < 1.0:
            raise ValueError(f"noise must be in (0, 1), got {noise}")
        if not 0.0 < prior < 1.0:
            raise ValueError(f"prior must be in (0, 1), got {prior}")
        tables = np.array([np.asarray(pi, dtype=float) for pi in strategies.values()])
        if tables.shape[1:] != (5, 2):
            raise ValueError(
                f"each strategy must have shape (5, 2), got {tables.shape[1:]}"
            )
        if np.any(tables < 0) or not np.allclose(tables.sum(axis=-1), 1.0):
            raise ValueError(
                "each row of a strategy must be a probability distribution"
            )

        self.type_names = ("reciprocator", *strategies)
        self.noise = noise
        self._strategies = tables  # [strategy, obs, action]
        k = len(tables)
        self._log_prior = np.log(np.array([prior] + [(1.0 - prior) / k] * k))

        # Each player's latest executed action, -1 before its first: [game, player].
        self._last: np.ndarray | None = None
        self._log_lik: np.ndarray | None = None  # [game, player, type]

    @property
    def state(self) -> np.ndarray | None:
        """The latest executed actions (player 0's, player 1's), numbered as the states
        of ``IteratedMatrixGame``: START until both have acted, then CC, CD, DC, DD.
        ``None`` before ``reset``."""
        if self._last is None:
            return None
        both = (self._last >= 0).all(axis=1)
        return np.where(both, 1 + self._last[:, 0] * 2 + self._last[:, 1], START)

    def reset(self, batch_size: int = 1) -> None:
        """Start ``batch_size`` games: beliefs back to the prior."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self._last = np.full((batch_size, 2), -1)
        self._log_lik = np.zeros((batch_size, 2, len(self.type_names)))

    @property
    def evidence(self) -> np.ndarray:
        """``[game, player, type]``: the sum of log-likelihoods so far (a copy). With
        the last executed actions it is all the model remembers; see ``resume``."""
        if self._log_lik is None:
            raise RuntimeError("call reset first")
        return self._log_lik.copy()

    def resume(self, last: np.ndarray, evidence: np.ndarray) -> None:
        """Continue games from a given point instead of from the start.

        Args:
            last: ``last[game, player]``, the latest executed actions, -1 for a player
                that has not acted yet.
            evidence: what ``evidence`` returned at that point. Copied.
        """
        last = np.array(last)
        evidence = np.array(evidence, dtype=float)
        if last.ndim != 2 or last.shape[1] != 2 or not np.isin(last, (-1, 0, 1)).all():
            raise ValueError("last must have shape (games, 2) and entries -1, 0 or 1")
        if evidence.shape != (len(last), 2, len(self.type_names)):
            raise ValueError(
                f"evidence must have shape {(len(last), 2, len(self.type_names))}, "
                f"got {evidence.shape}"
            )
        self._last, self._log_lik = last, evidence

    @property
    def beliefs(self) -> np.ndarray:
        """``B[game, player, type]``: probability that ``player`` is of ``type``."""
        if self._log_lik is None:
            raise RuntimeError("call reset first")
        log_post = self._log_prior + self._log_lik
        # Subtracting the largest term changes nothing after normalising, and keeps
        # exp from underflowing to all zeros in long games.
        post = np.exp(log_post - log_post.max(axis=-1, keepdims=True))
        return post / post.sum(axis=-1, keepdims=True)

    def reciprocator_policy(self, player: int) -> np.ndarray:
        """What a reciprocator in seat ``player`` intends, as ``pi[game, action]``.

        It values the other's payoff by the belief that the other is a reciprocator
        (paper Eq. 2), so with B = B^{other}(reciprocator):

            U(give) = -cost + benefit B,   U(keep) = 0

        It gives if U(give) > 0 and picks at random if U(give) = 0.
        """
        if player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player}")
        u_give = -self.cost + self.benefit * self.beliefs[:, 1 - player, RECIPROCATOR]
        p_give = np.where(u_give > 0, 1.0, np.where(u_give == 0, 0.5, 0.0))
        return np.stack([p_give, 1.0 - p_give], axis=1)  # action 0 is give

    def _check_actions(self, executed: np.ndarray, shape: tuple[int, ...]) -> None:
        if executed.shape != shape:
            raise ValueError(f"executed must have shape {shape}, got {executed.shape}")
        if (
            not np.issubdtype(executed.dtype, np.integer)
            or not np.isin(executed, (0, 1)).all()
        ):
            raise ValueError("executed actions must be 0 or 1")

    def _strategy_intentions(self, player: int) -> np.ndarray:
        """What each memory-1 strategy in seat ``player`` intends now, as
        ``pi[game, strategy, action]``.

        A strategy reads (its own latest action, the other's latest action). As
        ``Memory1PDAgent`` in the reference code:

        - until the other has acted, it plays its first move;
        - if the other has acted and it has not (the second mover of the first
          sequential round), it reacts as if its own latest action were its first
          move: Σ_own π(own | START) π(a | own, other's action).
        """
        last = self._last
        if last is None:
            raise RuntimeError("call reset first")
        own, other = last[:, player], last[:, 1 - player]
        tables = self._strategies
        first = tables[:, START]  # [strategy, action]
        # Rows CC, CD, DC, DD as [strategy, own, other, action].
        react = tables[:, 1:].reshape(len(tables), 2, 2, 2)

        intends = np.broadcast_to(first, (len(last), *first.shape)).copy()
        seen = other >= 0
        acted = seen & (own >= 0)
        intends[acted] = react[:, own[acted], other[acted]].transpose(1, 0, 2)
        new = seen & (own < 0)
        intends[new] = np.einsum("mo,moga->gma", first, react[:, :, other[new]])
        return intends

    def _log_likelihood(self, player: int, executed: np.ndarray) -> np.ndarray:
        """``log P(executed | type)`` for ``player``'s action, as ``[game, type]``."""
        intended = np.concatenate(
            [
                self.reciprocator_policy(player)[:, None, :],
                self._strategy_intentions(player),
            ],
            axis=1,
        )  # [game, type, action]
        likelihood = execution_likelihood(intended, self.noise)
        return np.log(likelihood[np.arange(len(executed)), :, executed])

    def update(self, executed: np.ndarray) -> None:
        """Condition on one simultaneous round, ``executed[game, player]``."""
        last, log_lik = self._last, self._log_lik
        if last is None or log_lik is None:
            raise RuntimeError("call reset first")
        executed = np.asarray(executed)
        self._check_actions(executed, (len(last), 2))
        # Both players are judged with the beliefs from before the round, so compute
        # both increments before applying either.
        log_lik += np.stack(
            [self._log_likelihood(player, executed[:, player]) for player in (0, 1)],
            axis=1,
        )
        self._last = executed.copy()

    def update_one(self, player: int, executed: np.ndarray) -> None:
        """Condition on one decision of ``player``, ``executed[game]``.

        For sequential play, where a decision is seen before the next one is made:
        the second mover is then judged with beliefs that already include the first
        mover's action, and its memory-1 hypotheses react to that action too.
        """
        last, log_lik = self._last, self._log_lik
        if last is None or log_lik is None:
            raise RuntimeError("call reset first")
        if player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player}")
        executed = np.asarray(executed)
        self._check_actions(executed, (len(last),))
        log_lik[:, player] += self._log_likelihood(player, executed)
        last[:, player] = executed


class SymmetricGameBeliefs(ReciprocatorBeliefs):
    """The same beliefs for any symmetric two-action game. Our extension of the paper.

    In the donation game what I should do does not depend on what my partner does
    this round, so the paper's reciprocator needs no prediction of it. In a game like
    the Stag Hunt it does, and a prediction of a reciprocator partner depends in turn
    on their prediction of me. We close that loop with an equilibrium.

    Assumptions (ours, see ``docs/decisions.md``):

    1. Utility, as in the paper (Eq. 2): own payoff plus the partner's weighted by the
       belief that the partner is a reciprocator. With ``A[own, other]`` the payoff
       matrix and w_k = B^{other}(reciprocator):

           u_k(e_k, e_o) = A[e_k, e_o] + w_k A[e_o, e_k]

    2. Prediction of the partner. With probability B^o(m) it is memory-1 strategy m and
       plays its table; with probability w_k it is a reciprocator and intends to
       cooperate with probability q_o:

           P(o intends C) = w_k q_o + Σ_m B^o(m) π_m(C | history)

    3. Expected utility of intending a, with both actions subject to the action error
       K (``execution_likelihood``):

           EU_k(a | q_o) = Σ_{e_k, e_o} K(e_k | a) P(e_o) u_k(e_k, e_o)

    4. The two reciprocators' strategies (q_0, q_1) are an equilibrium: each maximises
       its EU given the other's. Beliefs are common knowledge, so both players
       compute the same one.

    5. Selection: among the pure equilibria, the one with the largest EU_0 + EU_1. If
       there is none, or the best is not unique, the mixed one, where each player
       makes the other indifferent. A player whose choice makes no difference to
       itself whatever the other does randomises evenly, as in the paper.

    In the donation game the advantage of giving is (1 - 2 noise)(-cost + benefit w_k)
    whatever the partner does, so this reduces to ``ReciprocatorBeliefs``; a test
    checks that the two give the same beliefs and actions.

    Args:
        strategies, noise, prior: as ``ReciprocatorBeliefs``. ``noise`` must also be
            below 0.5, so that intending an action makes it the likelier one.
        game: a symmetric two-action ``MatrixGame`` (the two players' payoff matrices
            are each other's transpose).
    """

    def __init__(
        self,
        strategies: Mapping[str, np.ndarray],
        *,
        game: MatrixGame,
        noise: float,
        prior: float,
    ) -> None:
        payoffs = np.asarray(game.payoffs, dtype=float)
        if payoffs.shape != (2, 2, 2):
            raise ValueError(f"need a two-action game, got payoffs {payoffs.shape}")
        if not np.array_equal(payoffs[1], payoffs[0].T):
            raise ValueError("the game must be symmetric")
        if not noise < 0.5:
            raise ValueError(f"noise must be below 0.5, got {noise}")
        self._own = payoffs[0]  # A[own action, other's action]
        self._setup(strategies, noise, prior)

    def expected_utilities(self) -> np.ndarray:
        """``EU[player, a, q_o, game]`` of assumption 3: the expected utility of a
        reciprocator in seat ``player`` that intends action ``a``, when a reciprocator
        partner intends to cooperate (``q_o = 1``) or to defect (``q_o = 0``).

        EU is linear in q_o, so these two values give it for any q_o.
        """
        beliefs = self.beliefs
        if self.state is None:
            raise RuntimeError("call reset first")
        # For player k, about its partner o = 1 - k: the belief that o is a
        # reciprocator, and what o intends if it is one of the memory-1 strategies.
        weight = beliefs[:, ::-1, RECIPROCATOR]
        fixed = np.stack(
            [
                np.einsum("gm,gma->ga", beliefs[:, o, 1:], self._strategy_intentions(o))
                for o in (1, 0)
            ],
            axis=1,
        )
        return reciprocator_expected_utilities(self._own, weight, fixed, self.noise)

    def reciprocator_equilibrium(self) -> np.ndarray:
        """``q[game, player]``: probability that a reciprocator in each seat intends
        to cooperate, by assumptions 4 and 5 of the class docstring."""
        return reciprocator_equilibrium(self.expected_utilities())

    def reciprocator_policy(self, player: int) -> np.ndarray:
        """What a reciprocator in seat ``player`` intends, as ``pi[game, action]``:
        its side of ``reciprocator_equilibrium``."""
        if player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player}")
        q = self.reciprocator_equilibrium()[:, player]
        return np.stack([q, 1.0 - q], axis=1)


class BayesianReciprocator:
    """The Bayesian Reciprocator as a player of an iterated two-action game.

    Each round it reads its observation, updates its beliefs and plays what a
    reciprocator in its seat intends (``reciprocator_policy`` of its beliefs). In the
    donation game that is to give iff it believes enough that its partner is a
    reciprocator too:

        give iff -cost + benefit B^{partner}(reciprocator) > 0

    There is no planning: this is a one-round best response for a player who values
    the partner's payoff by that belief (paper Eq. 2). It never errs itself; the game
    applies the action errors.

    It works in either seat without being told which. Its observation is the last
    round as (own action, other's action), which is all the belief update needs, so
    it runs the update with itself as player 0. That needs a symmetric game, which
    both belief classes guarantee.

    Args:
        beliefs: a ``ReciprocatorBeliefs`` (donation game, as in the paper) or a
            ``SymmetricGameBeliefs`` (any symmetric two-action game, our extension).
            Its ``noise`` is the error rate the agent assumes when it interprets
            actions; it need not be the game's. In ``beliefs.beliefs``, player 0 is
            the agent and player 1 its partner.
    """

    def __init__(self, beliefs: ReciprocatorBeliefs) -> None:
        self.beliefs = beliefs

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` games: beliefs back to the prior."""
        self.beliefs.reset(batch_size)

    def observe(self, obs: np.ndarray) -> None:
        """Update the beliefs with last round, as this player saw it.

        ``obs[game]`` is this player's column of the env's observations: START before
        the first round, then (own action, other's action) as ``1 + own * 2 + other``.
        Call it once per round, before ``policy``; ``act`` does both.
        """
        obs = np.asarray(obs)
        if np.all(obs == START):
            if self.beliefs.state is None or np.any(self.beliefs.state != START):
                raise RuntimeError("START observed mid-game; call reset first")
            return
        if np.any(obs == START):
            raise ValueError("the games of a batch must be in the same round")
        self.beliefs.update(np.stack(np.divmod(obs - 1, 2), axis=1))

    def policy(self) -> np.ndarray:
        """``pi[game, action]``: what the agent intends to play this round."""
        return self.beliefs.reciprocator_policy(0)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Observe last round and choose this round's actions, shape ``(batch,)``.

        ``rng`` only decides when the agent mixes its actions (it is indifferent, or
        in a mixed equilibrium), but one number per game is drawn from it every call.
        """
        self.observe(obs)
        p_cooperate = self.policy()[:, 0]
        return np.where(rng.random(len(p_cooperate)) < p_cooperate, 0, 1)
