"""The learning game, exactly: control as inference against an opponent that learns.

One episode is Levine's graphical model (2018, arXiv:1805.00909) for an iterated matrix
game. We play a from pi(a | h), the opponent plays b from pi2(b | h), and h is the history
of executed joint actions. Our optimality variables are on with probability
exp((r1 - R_max) / alpha), and the episode goes on to its next round with probability
gamma (his Sec. 2.5).

With action errors, a is what we choose, but b is what we see the opponent do. We can't
see what it meant to do, so its errors are part of its policy pi2 (``with_errors``), as if
it chose them. Our own errors are part of the game.

What is new is the edge between episodes: the opponent learns. Its update is the same
inference from its side, with optimality variables of inverse temperature eta and its
current policy as the prior over its moves (``LearningGame.opponent_update``):

    pi2_{k+1}(b | h) ∝ pi2_k(b | h) exp(eta A2_k(h, b)).

We fit our policy as in Levine's Sec. 3.1: q keeps everything that we don't control,
which here is the opponent's moves and also how it learns. So q can't hope that the
opponent will happen to learn what suits us, but our policy still changes what it learns.
If the learning game goes on to its next episode with probability lambda, the evidence
lower bound is, up to constants,

    L(theta) = (1 - lambda) Σ_k lambda^k V1(theta, pi2_k(theta))            (Eq. 36).

``docs/sdi_agent.md`` gives the model and its equations, numbered as here. Everything in
this file is exact and differentiable, with no sampling and no critics. It is the ground
truth for the sdi-agent (``sdi/agents/sdi_agent.py``), which estimates the same gradients
from sampled episodes.
"""

from typing import Literal, NamedTuple

import numpy as np
import torch
from torch import Tensor

from sdi.envs.iterated import START, IteratedMatrixGame

# A policy, as one table of log-probabilities per round: policy[t][n, action], for every
# node n of round t (see LearningGame).
Policy = list[Tensor]


class Values(NamedTuple):
    """Both players' values under a pair of policies, with ours first.

    Attributes:
        q: ``q[t][n, a, b, i]``, player ``i``'s value of our ``a`` and the opponent's
            ``b`` at node ``n`` of round ``t``.
        v: ``v[t][n, i]``, player ``i``'s value of the node.
    """

    q: list[Tensor]
    v: list[Tensor]


class LearningGame:
    """An iterated matrix game from our seat, laid out round by round.

    A node is what has happened when a round starts. There are two kinds:

    - ``"states"``: the last executed joint action, so every round has ``1 + A^2``
      nodes. That is all that memory-1 policies use, and these values and updates then
      depend on nothing else either, so they are exact for games of any length.
    - ``"histories"``: every executed joint action so far, ``A^(2t)`` nodes in round
      ``t``, numbered like the episodes of ``every_episode``
      (``sdi/training/exact.py``). It fits every policy, such as a GRU, but only
      short games.

    Throughout, "we" are the player in ``seat``, our action ``a`` comes before the
    opponent's ``b``, and index 0 of a player axis is us. Everything is float64. The
    opponent's policies are those that we see, with its errors.

    Args:
        env: the game. Its execution noise gives both players' action errors.
        seat: our seat, 0 or 1.
        gamma: the probability that an episode goes on to its next round: the discount.
        alpha: the temperature of our optimality variables. The model needs
            ``alpha > 0``; 0 is the limit without an entropy bonus.
        nodes: ``"states"`` or ``"histories"``.

    Attributes:
        observations: ``observations[t][n, i]``, what player ``i`` sees last at node
            ``n`` of round ``t``.
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        seat: int,
        gamma: float,
        alpha: float,
        nodes: Literal["states", "histories"] = "states",
    ) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must not be negative, got {alpha}")
        if nodes not in ("states", "histories"):
            raise ValueError(f"nodes must be 'states' or 'histories', got {nodes!r}")
        n, n_joint = env.n_actions, env.n_actions**2
        # P(executed | chosen) for one player, summed over what the other one does. The
        # same stage game is played in every state, so START's row stands for all of them.
        joint = torch.tensor(env.transitions[START, :, 0, 1:])
        self._errors = joint.view(n, n, n).sum(dim=-1)
        # P(e | a, b), the executed joint action given the action that we choose and the
        # one that the opponent executes.
        certain = torch.eye(n, dtype=torch.float64)
        by_player = [self._errors if i == seat else certain for i in range(2)]
        executed = torch.einsum("ac,bd->abcd", *by_player).reshape(n, n, n_joint)
        payoffs = torch.tensor(env.stage.payoffs.reshape(2, n_joint).T)
        if seat == 1:  # our action and our payoff come first
            executed, payoffs = executed.transpose(0, 1), payoffs.flip(-1)
        self._executed, self._payoffs = executed, payoffs  # [a, b, e] and [e, i]
        self.n_rounds, self.gamma, self.alpha = env.n_rounds, gamma, alpha

        # _children[t][n, e]: the node of round t + 1 that follows node n after e.
        self._children: list[Tensor] = []
        self.observations: list[Tensor] = []
        for t in range(env.n_rounds):
            if nodes == "states":
                states = np.arange(env.n_states)
                children = np.broadcast_to(
                    1 + np.arange(n_joint), (len(states), n_joint)
                )
            else:
                states = 1 + np.arange(n_joint**t) % n_joint if t else np.array([START])
                children = np.arange(len(states) * n_joint).reshape(-1, n_joint)
            seen = [env.observe(states, player) for player in (seat, 1 - seat)]
            self.observations.append(torch.tensor(np.stack(seen, axis=-1)))
            self._children.append(torch.tensor(children))

    def memory_one(self, logits: Tensor, player: int) -> Policy:
        """A memory-1 policy at every node, from its table ``logits[obs, action]``.

        ``player`` is who plays it: 0 for us, 1 for the opponent, which gives its policy
        as we see it, with its errors.
        """
        log_probs = logits.double().log_softmax(dim=-1)
        if player == 1:
            log_probs = self.with_errors(log_probs)
        return [log_probs[seen[:, player]] for seen in self.observations]

    def with_errors(self, log_probs: Tensor) -> Tensor:
        """The opponent's policy as we see it, from the one that it chooses with.

        If it chooses c, its errors make it do b with probability P(b | c), so

            pi2(b | h) = Σ_c P(c | h) P(b | c).

        Both are log-probabilities of shape ``(..., A)``.
        """
        return torch.logsumexp(log_probs[..., None] + self._errors.log(), dim=-2)

    # --- one episode --------------------------------------------------------------------

    def values(self, ours: Policy, theirs: Policy) -> Values:
        """Both players' values, backwards from V = 0 after the last round (Eq. 3):

            Q^i(h, a, b) = Σ_e P(e | a, b) (r^i(e) + gamma V^i(h + e)),
            V1(h) = Σ_{a,b} pi(a | h) pi2(b | h) Q1(h, a, b) + alpha H(pi(. | h)),
            V2(h) = Σ_{a,b} pi(a | h) pi2(b | h) Q2(h, a, b).

        e is the executed joint action: the opponent's b, and our a unless we make an
        error. Our entropy in round t is in V1(h_t) but not in Q1(h_t, a, b), whose
        actions are already chosen. The opponent's value is its plain expected return.
        """
        q_values, values = [], []
        for t in reversed(range(self.n_rounds)):
            after = self._payoffs.expand(len(ours[t]), -1, -1)
            if values:
                after = after + self.gamma * values[-1][self._children[t]]
            q = torch.einsum("abe,nei->nabi", self._executed, after)
            probs = ours[t].exp()
            v = torch.einsum("na,nb,nabi->ni", probs, theirs[t].exp(), q)
            entropy = torch.special.entr(probs).sum(dim=-1)
            bonus = torch.stack([self.alpha * entropy, torch.zeros_like(entropy)], -1)
            q_values.append(q)
            values.append(v + bonus)
        return Values(q_values[::-1], values[::-1])

    def value(self, ours: Policy, theirs: Policy) -> Tensor:
        """V1(theta, pi2), our expected discounted soft return (Eq. 4)."""
        return self.values(ours, theirs).v[0][0, 0]

    def visits(self, ours: Policy, theirs: Policy) -> list[Tensor]:
        """w(h) = gamma^t P(h) for every node, shape ``[t][n]`` (Eq. 12).

        P(h) is the probability that the two policies reach the node.
        """
        weights = torch.zeros(len(ours[0]), dtype=torch.float64)
        weights[0] = 1.0  # START, or the empty history
        visits = [weights]
        for t in range(self.n_rounds - 1):
            probs = ours[t].exp(), theirs[t].exp()
            flow = torch.einsum("n,na,nb,abe->ne", visits[-1], *probs, self._executed)
            nodes = self._children[t].flatten()
            empty = torch.zeros(len(ours[t + 1]), dtype=torch.float64)
            visits.append(empty.index_add(0, nodes, self.gamma * flow.flatten()))
        return visits

    def move_advantages(self, ours: Policy, theirs: Policy) -> list[Tensor]:
        """What each move of the *opponent* is worth to both players (Eq. 5):

            Q^i(h, b) = Σ_a pi(a | h) Q^i(h, a, b),
            A^i(h, b) = Q^i(h, b) - Σ_b' pi2(b' | h) Q^i(h, b').

        Returns:
            ``[t][n, b, i]``: A1(h, b) says how much the opponent's move helps us, and
            A2(h, b) how much it helps the opponent.
        """
        advantages = []
        for q, our, their in zip(
            self.values(ours, theirs).q, ours, theirs, strict=True
        ):
            by_move = torch.einsum("na,nabi->nbi", our.exp(), q)
            mean = torch.einsum("nb,nbi->ni", their.exp(), by_move)
            advantages.append(by_move - mean[:, None])
        return advantages

    # --- the opponent learns ------------------------------------------------------------

    def opponent_update(self, ours: Policy, theirs: Policy, eta: float) -> Policy:
        """The opponent's policy after one episode of learning (Eq. 31):

            pi2_new(b | h) ∝ pi2(b | h) exp(eta A2(h, b)).

        It maximises E[Q2(h, b)] - KL(q || pi2) / eta, so the opponent moves towards
        what pays against our current policy, but not far from what it does now. For
        tables this is the natural policy gradient with learning rate ``eta``.
        """
        advantages = self.move_advantages(ours, theirs)
        return [
            (log_probs + eta * advantage[..., 1]).log_softmax(dim=-1)
            for log_probs, advantage in zip(theirs, advantages, strict=True)
        ]

    def alignment(self, ours: Policy, theirs: Policy) -> Tensor:
        """How much the opponent's learning helps us, to first order (Eq. 40):

            Align(theta) = Σ_h w(h) Σ_b pi2(b | h) A1(h, b) A2(h, b)
                         = Σ_h w(h) Cov_{b ~ pi2(. | h)}(Q1(h, b), Q2(h, b)).

        It is positive if the moves that pay for the opponent are the ones that help us.
        """
        pieces = zip(
            self.visits(ours, theirs),
            theirs,
            self.move_advantages(ours, theirs),
            strict=True,
        )
        return sum(
            (
                torch.einsum("n,nb,nb->", w, p.exp(), a.prod(dim=-1))
                for w, p, a in pieces
            ),
            start=torch.zeros((), dtype=torch.float64),
        )

    # --- our objectives -----------------------------------------------------------------

    def first_order(self, ours: Policy, theirs: Policy, beta: float) -> Tensor:
        """V1(theta, pi2) + beta Align(theta), what the sdi-agent maximises.

        With ``beta = eta lambda / (1 - lambda)`` this is ``elbo`` up to O(eta^2), and
        with ``beta = eta`` it is ``look_ahead`` up to O(eta^2) (Theorem 1). Gradients
        flow through our policy only if ``theirs`` doesn't depend on it.
        """
        return self.value(ours, theirs) + beta * self.alignment(ours, theirs)

    def look_ahead(self, ours: Policy, theirs: Policy, eta: float) -> Tensor:
        """J(theta) = V1(theta, pi2_new(theta)), our value after one update (Eq. 37)."""
        return self.value(ours, self.opponent_update(ours, theirs, eta))

    def elbo(
        self, ours: Policy, theirs: Policy, eta: float, survival: float, n_episodes: int
    ) -> Tensor:
        """L(theta) = (1 - lambda) Σ_k lambda^k V1(theta, pi2_k(theta)) (Eq. 36).

        ``survival`` is lambda, the probability that the learning game goes on to its
        next episode. The sum has no end, so the opponent stops learning after
        ``n_episodes`` updates here, and the rest of the weight, lambda^n_episodes,
        goes to its last policy.
        """
        total = torch.zeros((), dtype=torch.float64)
        for k in range(n_episodes):
            weight = (1 - survival) * survival**k
            total = total + weight * self.value(ours, theirs)
            theirs = self.opponent_update(ours, theirs, eta)
        return total + survival**n_episodes * self.value(ours, theirs)
