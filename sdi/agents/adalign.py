"""Advantage Alignment (AdAlign; Duque et al., 2024), exact and sampled.

It has two versions of the same idea:

- Exact: for short games, autograd differentiates the exact values of every possible
  episode. It needs no sampling and no critic, so it is the ground truth.
  ``sdi/training/exact.py`` trains with it.
- Sampled: for any game, advantage estimates become the weights of ``actor_loss``.
  This is the paper's algorithm. ``adalign_weights`` adds it to the same training code
  as the naive baseline.

Equation, section and table numbers refer to J. A. Duque et al., "Advantage Alignment
Algorithms", arXiv:2406.14662v3. Its agent 1 is the learner and its agent 2 is the other
player. Both of our players learn, so each takes both roles.
"""

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from sdi.agents.actor_critic import discounts, naive_weights

Weighting = Literal["eq8", "eq59", "derived"]


# --- exact values of any policy ---------------------------------------------------------


def exact_values(
    log_probs: Tensor, rewards: Tensor, gamma: float, n_joint: int
) -> tuple[Tensor, Tensor]:
    """Both players' exact values, from every possible episode of a short game.

    A policy can use its whole history, so there is one value for each history h_t:
    everything both players did before round t. Starting from V_T = 0, for
    t = T-1, ..., 0, player i's values are (Eq. 2, with histories as states)

        Q_t^i(h_t, a, b) = r_t^i(a, b) + gamma V_{t+1}^i(h_{t+1}),
        V_t^i(h_t) = Σ_{a,b} pi_0(a | h_t) pi_1(b | h_t) Q_t^i(h_t, a, b),

    where a and b are player 0's and player 1's actions, and h_{t+1} = (h_t, a, b).

    The N episodes are in the order of ``every_episode`` (``sdi/training/exact.py``):
    sorted by their joint actions, round 0's first. So the episodes that share their
    first t rounds are ``n_joint ** (T - t)`` neighbours, and one in every
    ``n_joint ** (T - 1 - t)`` episodes stands for each history of round t and its
    joint action. The backward pass works on those, then repeats each value for the
    episodes that share it.

    Gradients flow from the values back to ``log_probs``.

    Args:
        log_probs: ``log_probs[n, t, i]`` is the log-probability of player ``i``'s
            action in round ``t`` of episode ``n``, shape ``(N, T, 2)``.
        rewards: ``rewards[n, t, i]``, shape ``(N, T, 2)``.
        gamma: discount factor.
        n_joint: number of joint actions per round, so ``N = n_joint ** T``.

    Returns:
        ``V`` and ``Q``, each of shape ``(N, T, 2)``. ``V[n, t, i]`` is player ``i``'s
        value of episode ``n``'s history before round ``t``. ``Q[n, t, i]`` is its value
        once both players have also chosen episode ``n``'s actions for round ``t``. So
        ``Q - V`` is the joint advantage. The inputs are not modified.
    """
    n_rounds = rewards.shape[1]
    joint = log_probs.sum(dim=-1).exp()
    value = torch.zeros_like(rewards[:, 0])
    values, q_values = [], []
    for t in reversed(range(n_rounds)):
        # One episode per history of round t and joint action: every size-th one.
        size = n_joint ** (n_rounds - 1 - t)
        q = rewards[::size, t] + gamma * value
        # The n_joint joint actions after the same history are neighbours.
        value = (joint[::size, t, None] * q).view(-1, n_joint, 2).sum(dim=1)
        q_values.append(q.repeat_interleave(size, dim=0))
        values.append(value.repeat_interleave(size * n_joint, dim=0))
    # A new list for each round, so nothing that autograd saved is overwritten.
    return torch.stack(values[::-1], dim=1), torch.stack(q_values[::-1], dim=1)


# --- the opponent-shaping term, exactly -------------------------------------------------


def shaping_objective(
    log_probs: Tensor, rewards: Tensor, gamma: float, n_joint: int, learner: int
) -> Tensor:
    """A number whose gradient is the exact opponent-shaping term, without beta:

        S = E_τ[Σ_t gamma^t A_t^1 ∇ Q_t^2(h_t, a_t, b_t)].

    Player 1 here is the learner and player 2 is the other player. This is Eq. 7 with
    the other player's joint action-value in place of Q^2(s_t, b_t). App. A.1 makes the
    same change when it estimates Eq. 7 from single episodes: it treats the learner's
    action in round t as given, so only later rounds depend on the learner's policy.
    ``alignment_weights`` with ``"derived"`` is the estimate of this gradient from
    sampled episodes.

    As in ``actor_loss``, only the gradient matters, not the number itself. ∇ only
    differentiates Q^2, and only through the learner's policy. Everything else,
    including the other player's policy, is held fixed. This is also true when both
    players share one network, as in self-play, because the other player's
    log-probabilities are detached.

    Args:
        log_probs, rewards, gamma, n_joint: as in ``exact_values``.
        learner: the learner's seat, 0 or 1.

    Returns:
        A tensor with no dimensions. The inputs are not modified.
    """
    fixed = log_probs.detach()
    values, q_values = exact_values(fixed, rewards, gamma, n_joint)
    advantages = (q_values - values)[..., learner]
    # Only the learner's column keeps its gradient.
    only_learner = fixed.clone()
    only_learner[..., learner] = log_probs[..., learner]
    _, q_values = exact_values(only_learner, rewards, gamma, n_joint)
    # Each episode counts as much as its probability under the current policies.
    probs = fixed.sum(dim=(1, 2)).exp()
    weights = probs[:, None] * discounts(advantages, gamma) * advantages
    return (weights * q_values[..., 1 - learner]).sum()


# --- the weights for sampled episodes ---------------------------------------------------


def alignment_weights(
    own: Tensor, other: Tensor, gamma: float, weighting: Weighting
) -> Tensor:
    """Weights of the alignment term, without beta.

    As the weights of ``actor_loss``, they give the alignment term of the policy
    gradient. A1 is the learner's advantage (``own``) and A2 is the other player's
    (``other``). Round t combines the learner's *earlier* advantages with the other
    player's current one:

        "eq8":      gamma^(t+1) (Σ_{k<t} gamma^(t-k) A1_k) A2_t    (Eq. 8)
        "eq59":     1/(1+t) (Σ_{k<t} A1_k) A2_t                    (Eq. 59)
        "derived":  gamma^t (Σ_{k<t} A1_k) A2_t

    App. A.6 says that the paper's implementation uses Eq. 59. ``"derived"`` is the
    estimate of ``shaping_objective``'s gradient. Once the actions of round k are
    chosen, the other player's reward in round k doesn't depend on the learner's
    policy, so ∇Q^2_k = gamma ∇V^2_{k+1}. Eq. 3 for the other player's value, with the
    learner's policy as the one that changes, gives

        ∇V^2_{k+1} = E[Σ_{t>k} gamma^(t-k-1) A2_t ∇log pi^1(a_t | h_t)].

    So Σ_k gamma^k A1_k ∇Q^2_k = Σ_t gamma^t (Σ_{k<t} A1_k) A2_t ∇log pi^1(a_t | h_t),
    by swapping the two sums. It needs joint advantages, and histories as states.

    Each weighting takes time linear in T, with no double loop over t and k. "eq8"
    keeps a running sum, so it never divides by gamma^k: that would overflow float32
    in long episodes.

    Args:
        own: the learner's advantages A1, shape ``(B, T)``.
        other: the other player's advantages A2, shape ``(B, T)``.
        gamma: discount factor; not used by ``"eq59"``.
        weighting: which formula to use.

    Returns:
        Weights of shape ``(B, T)``, with the inputs' dtype and device. The inputs are
        not modified.
    """
    if weighting == "eq8":
        # past = Σ_{k<t} gamma^(t-k) A1_k, updated once per round.
        past, weights = torch.zeros_like(own[:, 0]), []
        for t in range(own.shape[1]):
            weights.append(gamma ** (t + 1) * past * other[:, t])
            past = gamma * (past + own[:, t])
        return torch.stack(weights, dim=1)
    if weighting == "eq59":
        past = F.pad(own.cumsum(dim=1)[:, :-1], (1, 0))
        rounds = torch.arange(own.shape[1], device=own.device)
        return past * other / (1 + rounds)
    if weighting == "derived":
        past = F.pad(own.cumsum(dim=1)[:, :-1], (1, 0))
        return discounts(own, gamma) * past * other
    raise ValueError(f"unknown weighting: {weighting!r}")


# --- adding AdAlign to training ---------------------------------------------------------


def adalign_weights(
    own: Tensor, other: Tensor, gamma: float, beta: float, weighting: Weighting
) -> Tensor:
    """AdAlign's weights: the policy gradient's (Eq. 3) plus beta times the alignment
    term's, as in Algorithm 1:

        w_t = gamma^t A1_t + beta * alignment_weights(A1, A2)_t.

    ``beta`` and ``weighting`` come from the config's ``weights`` section. Once they are
    filled in, this is a ``WeightsFn``, so it works with two players and in self-play.
    """
    naive = naive_weights(own, other, gamma)
    return naive + beta * alignment_weights(own, other, gamma, weighting)
