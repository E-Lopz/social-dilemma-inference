"""The sdi-agent: opponent shaping derived by control as inference in the learning game.

``sdi/inference/learning_game.py`` has the model, exactly, and ``docs/sdi_agent.md``
explains it. To first order in the opponent's learning rate, its evidence lower bound is

    V1(theta, pi2) + beta Align(theta),    beta = eta lambda / (1 - lambda)     (Eq. 41)

- V1 is our soft return against the opponent as it plays now.
- Align says how much the opponent's learning will help us.
- eta is the opponent's learning rate, and lambda the probability that the learning game
  goes on to its next episode. So beta is how much we care about what it learns.

This file estimates its gradient from sampled episodes (Theorem 3), for any policy
network. Critics estimate the values of pairs of actions, and ``action_values`` turns them
into one number f_t(a) for each of our actions in each round. If the critics are right,

    ∇(V1 + beta Align) = E[Σ_t gamma^t Σ_a f_t(a) ∇pi(a | h_t)].

The learner sees what AdAlign's learners see: what both players did, and their payoffs.
Nobody tells it the opponent's probabilities, or what the opponent meant to do before an
action error. Where the exact gradient averages over the opponent's moves, this one uses
the move that was executed, which is a sample from its policy, errors included.

"We" are the learner, and the opponent is the other player. If two of them train
together, each takes both roles. Then the model is wrong about one thing: it takes the
opponent for a plain learner, which doesn't shape us back.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdi.agents.actor_critic import discounts
from sdi.agents.networks import GRUNetwork
from sdi.envs import Env, FiniteEnv

# The three parts of the gradient of Align, each from one factor of
# Σ_h w(h) Σ_b pi2(b | h) A1(h, b) A2(h, b) (Eq. 46):
#   "q2": G_Q2, through Q2. Make the moves that help us pay for the opponent.
#   "q1": G_Q1, through Q1. Get more out of the moves that it is learning to play.
#   "w":  G_w, through w(h). Go where its learning helps us.
PARTS = ("q2", "q1", "w")


@dataclass(frozen=True)
class SDIConfig:
    """Hyperparameters. The files in ``configs/`` give their values and sources.

    Attributes:
        gamma: the probability that an episode goes on to its next round: the discount.
        alpha: the temperature of our optimality variables, which weighs our entropy.
            The graphical model needs ``alpha > 0``; 0 is its limit.
        beta: the weight of the opponent's learning, eta lambda / (1 - lambda). The
            first-order objective needs it to be small.
        parts: which of ``PARTS`` to use. All three give the gradient of Align, and none
            a naive max-ent learner, whatever ``beta`` is.
        critic_lambda: lambda of the critics' TD(lambda) targets. See ``critic_targets``.
        actor_lr, critic_lr: Adam learning rates.
        critic_updates: critic updates per iteration, all on the same batch.
        batch_size: episodes per iteration.
        iterations: number of learning steps.
        critic_warmup: critic-only updates before the first learning step.
        log_every: iterations between log entries.
    """

    gamma: float
    alpha: float
    beta: float
    parts: Sequence[str]
    critic_lambda: float
    actor_lr: float
    critic_lr: float
    critic_updates: int
    batch_size: int
    iterations: int
    critic_warmup: int
    log_every: int

    def __post_init__(self) -> None:
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must not be negative")
        unknown = set(self.parts) - set(PARTS)
        if unknown:
            raise ValueError(f"unknown parts {sorted(unknown)}; have {list(PARTS)}")


class Episodes(NamedTuple):
    """Whole episodes from one learner's side, as tensors on its device.

    This is all that it learns from. Wherever an axis is over the players, we come first
    and the opponent second.

    Attributes:
        inputs: our encoded observations, shape ``(B, T, ...)``.
        actions: the action that we chose and the one that the opponent executed, shape
            ``(B, T, 2)``. With action errors, the two can differ for each player. We know
            what we chose, but we only see what the opponent did.
        rewards: both players' payoffs, shape ``(B, T, 2)``.
        log_probs: the log-probabilities of all of *our* actions after what we had seen,
            shape ``(B, T, A)``. We don't know the opponent's.
    """

    inputs: Tensor
    actions: Tensor
    rewards: Tensor
    log_probs: Tensor


# --- joint critics ----------------------------------------------------------------------
# A joint critic maps whole episodes to three values k at every history:
#   0: Q1, our soft return, without the entropy of round t (Eq. 3);
#   1: Q2, the opponent's return;
#   2: QW(h, a, b) = A1(h, b) A2(h, b) + gamma W(h + (a, b)), the alignment from this
#      round on. Its average over both actions is W(h), and W at the start is Align.

N_VALUES = 3


class JointValues(NamedTuple):
    """What a joint critic returns for whole episodes.

    Attributes:
        pairs: the values of every pair of actions, our ``a`` and the opponent's ``b``:
            ``pairs[batch, t, k, a, b]``.
        means: their averages over both players' actions, ``means[batch, t, k]``. They
            would follow from ``pairs`` if we knew the opponent's probabilities. We
            don't, so the critic learns them too.
    """

    pairs: Tensor
    means: Tensor


class TabularJointCritic(nn.Module):
    """Tables ``pairs[t, o, k, a, b]`` and ``means[t, o, k]``, starting at 0.

    Its inputs are observation numbers. As in ``TabularCritic``, the round is an index,
    because values depend on how many rounds are left.
    """

    def __init__(self, n_rounds: int, n_obs: int, n_actions: int) -> None:
        super().__init__()
        shape = (n_rounds, n_obs, N_VALUES)
        self.pairs = nn.Parameter(torch.zeros(*shape, n_actions, n_actions))
        self.means = nn.Parameter(torch.zeros(shape))

    def forward(self, inputs: Tensor) -> JointValues:
        rounds = torch.arange(inputs.shape[1], device=inputs.device)
        return JointValues(self.pairs[rounds, inputs], self.means[rounds, inputs])


class GRUJointCritic(nn.Module):
    """A ``GRUNetwork`` with one output for each value, which also sees the round number,
    as ``GRUCritic`` does."""

    def __init__(
        self, input_shape: tuple[int, ...], n_actions: int, hidden_size: int
    ) -> None:
        super().__init__()
        self.n_actions = n_actions
        size = math.prod(input_shape) + 1
        n_outputs = N_VALUES * (n_actions**2 + 1)
        self.network = GRUNetwork((size,), n_outputs, hidden_size)

    def forward(self, inputs: Tensor) -> JointValues:
        observations = inputs.flatten(start_dim=2)
        rounds = torch.arange(observations.shape[1]).to(observations)
        rounds = rounds.expand(observations.shape[:2])[..., None]
        outputs, _ = self.network(torch.cat([observations, rounds], dim=-1))
        outputs = outputs.unflatten(-1, (N_VALUES, -1))
        pairs = outputs[..., 1:].unflatten(-1, (self.n_actions, self.n_actions))
        return JointValues(pairs, means=outputs[..., 0])


def tabular_joint_critic(env: FiniteEnv, init_std: float) -> TabularJointCritic:
    """The critic that goes with ``tabular_networks``, whose ``init_std`` is only for the
    policy."""
    return TabularJointCritic(env.n_rounds, env.n_states, env.n_actions)


def gru_joint_critic(env: Env, hidden_size: int) -> GRUJointCritic:
    """The critic that goes with ``gru_networks``."""
    return GRUJointCritic(env.input_shape, env.n_actions, hidden_size)


# By the names that ``NETWORKS`` uses, and with the same settings.
JOINT_CRITICS: dict[str, Callable[..., nn.Module]] = {
    "tabular": tabular_joint_critic,
    "rnn": gru_joint_critic,
}


# --- what the critics' values say -------------------------------------------------------


def entropy_bonus(log_probs: Tensor, alpha: float) -> Tensor:
    """alpha H(pi(. | h)) for V1, and 0 for V2 and W, shape ``(B, T, 3)``."""
    entropy = torch.special.entr(log_probs.exp()).sum(dim=-1)
    return F.pad(alpha * entropy[..., None], (0, N_VALUES - 1))


def against_played(pairs: Tensor, episodes: Episodes) -> Tensor:
    """Q(h_t, a, b_t), the values of our actions against the move b_t that the opponent
    executed, shape ``(B, T, 3, A)``.

    b_t is a sample from pi2(. | h_t), the opponent's policy with its errors, so their
    mean given h_t is Σ_b pi2(b | h_t) Q(h_t, a, b). That is why we don't need pi2 itself.
    """
    moves = episodes.actions[:, :, 1, None, None, None]
    return pairs.gather(-1, moves.expand(*pairs.shape[:-1], 1))[..., 0]


def move_advantages(values: JointValues, episodes: Episodes) -> Tensor:
    """What each move of the *opponent* was worth to both players (Eq. 5):

        A^i(h_t, b_t) = Σ_a pi(a | h_t) Q^i(h_t, a, b_t)
                        - Σ_{a, b} pi(a | h_t) pi2(b | h_t) Q^i(h_t, a, b),

    where the second sum is one of the critic's ``means``. AdAlign's advantages are for
    pairs of actions instead, so they also credit the opponent with the effect of our own
    move.

    Returns:
        Shape ``(B, T, 2)``, with ours first.
    """
    played = against_played(values.pairs, episodes)[:, :, :2]
    by_move = torch.einsum("nta,ntia->nti", episodes.log_probs.exp(), played)
    return by_move - values.means[:, :, :2]


def past_advantages(advantages: Tensor) -> Tensor:
    """g and g2, the sums of the advantages before each round (Eq. 47), ``(B, T, 2)``:

        g(h_t) = Σ_{k<t} A1(h_k, b_k),    g2(h_t) = Σ_{k<t} A2(h_k, b_k).

    g is how much the opponent's moves have helped us so far. ``1 + beta g2`` is how much
    likelier the opponent's learning makes the history h_t, to first order.
    """
    return advantages.cumsum(dim=1) - advantages


# --- learning from sampled episodes -----------------------------------------------------


def critic_targets(
    values: JointValues, episodes: Episodes, gamma: float, alpha: float, lam: float
) -> Tensor:
    """TD(lambda) targets for the values of the actions played, shape ``(B, T, 3)``.

    With r = (r1, r2, A1(h_t, b_t) A2(h_t, b_t)), backwards from 0 after the last round:

        y_t = r_t + gamma (e_{t+1} + (1 - lam) means(h_{t+1}) + lam y_{t+1}),

    where e_{t+1} is our entropy bonus for V1 and 0 for the others: round t + 1's bonus
    is part of what follows round t, but not of round t + 1's own action values. With
    ``lam = 0`` these are TD(0) targets, as in ``ActorCritic``, and with ``lam = 1`` they
    are the returns. The larger ``lam`` is, the less of the critic's own error they carry,
    and the more of the noise of single episodes.
    """
    alignment = move_advantages(values, episodes).prod(dim=-1, keepdim=True)
    rewards = torch.cat([episodes.rewards, alignment], dim=-1)
    bonus = entropy_bonus(episodes.log_probs, alpha)
    targets = torch.empty_like(rewards)
    future = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.shape[1])):
        targets[:, t] = rewards[:, t] + gamma * future
        future = bonus[:, t] + (1 - lam) * values.means[:, t] + lam * targets[:, t]
    return targets


def action_values(
    values: JointValues,
    episodes: Episodes,
    alpha: float,
    beta: float,
    parts: Sequence[str],
) -> Tensor:
    """f_t(a) for each of our actions in every round, shape ``(B, T, A)``.

    The policy gradient weights ∇pi(a | h_t) by f_t(a). This is Theorem 3, with the
    entropy of (c). If b_t is the move that the opponent executed,

        f_t(a) = Q1(h_t, a, b_t) - alpha log pi(a | h_t)                         ∇V1
            + beta (g(h_t) + A1(h_t, b_t)) Q2(h_t, a, b_t)                       "q2"
            + beta ((g2(h_t) + A2(h_t, b_t)) Q1(h_t, a, b_t)
                    - g2(h_t) alpha log pi(a | h_t))                             "q1"
            + beta QW(h_t, a, b_t).                                              "w"

    The "q2" part is reciprocity: g + A1 is how much the opponent's moves have helped us,
    this round's included. If they helped, we choose what is good for the opponent.

    We average over our own actions, as (a) does, because we know our own policy. For the
    opponent's we have one sample, as in (b). The average of f_t over b_t is that of (a):
    A1 Q2 and A2 Q1 become its s and s2 (Eq. 48). The report's forms also
    subtract baselines, which changes nothing, because Σ_a ∇pi(a | h) = 0.

    Args:
        values: a joint critic's, for these episodes.
        episodes: from our side.
        alpha, beta, parts: as in ``SDIConfig``.
    """
    q1, q2, qw = against_played(values.pairs, episodes).unbind(dim=2)
    advantages = move_advantages(values, episodes)
    g, g2 = past_advantages(advantages)[..., None].unbind(dim=2)
    a1, a2 = advantages[..., None].unbind(dim=2)
    entropy_term = alpha * episodes.log_probs
    shaping = torch.zeros_like(q1)
    if "q2" in parts:
        shaping = shaping + (g + a1) * q2
    if "q1" in parts:
        shaping = shaping + (g2 + a2) * q1 - g2 * entropy_term
    if "w" in parts:
        shaping = shaping + qw
    return q1 - entropy_term + beta * shaping


def policy_loss(logits: Tensor, values: Tensor, gamma: float) -> Tensor:
    """Loss for the policy gradient with all of our actions:

        L = -1/B Σ_n Σ_t gamma^t Σ_a pi(a | h[n, t]) f[n, t, a].

    The values f are data, so no gradient flows through them. Averaging over our actions,
    instead of weighting only the one played, is less noisy and has the same mean.

    Args:
        logits: the policy's output for whole episodes, shape ``(B, T, A)``.
        values: ``action_values``, shape ``(B, T, A)``.
    """
    objective = (logits.softmax(dim=-1) * values.detach()).sum(dim=-1)
    return -(discounts(objective, gamma) * objective).sum(dim=1).mean()


class Diagnostics(NamedTuple):
    """What to check in a batch of episodes besides the payoffs.

    Attributes:
        values: the critics' V1 and V2 at every visited history, shape ``(B, T, 2)``.
        alignment: the estimate of Align, the average over episodes of
            Σ_t gamma^t A1(h_t, b_t) A2(h_t, b_t). Positive if the opponent's learning
            helps us.
        negative_share: how often ``1 + beta g2(h_t)`` is negative, with round t weighted
            by gamma^t as in the gradient. It stands for a ratio of probabilities, which
            can't be negative, so a large share means that ``beta`` is too large for a
            first-order objective.
    """

    values: Tensor
    alignment: float
    negative_share: float


class SDILearner:
    """One player's policy and joint critic, each with its own Adam optimiser.

    Args:
        policy: the policy network, as in ``networks.py``.
        critic: one of ``JOINT_CRITICS``, with the same inputs.
        encode: turns the env's observations into the networks' inputs.
        config: the hyperparameters.
        device: where the networks live.
    """

    def __init__(
        self,
        policy: nn.Module,
        critic: nn.Module,
        encode: Callable[[np.ndarray], np.ndarray],
        config: SDIConfig,
        device: str = "cpu",
    ) -> None:
        self.policy = policy.to(device)
        self.critic = critic.to(device)
        self.encode = encode
        self.actor_optimizer = torch.optim.Adam(policy.parameters(), config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), config.critic_lr)
        self.config = config
        self.device = device

    @torch.no_grad()
    def log_probs(self, inputs: Tensor) -> Tensor:
        """log pi(a | h_t) of all the actions, for whole episodes: ``(B, T, A)``."""
        return self.policy(inputs)[0].log_softmax(dim=-1)

    def update_critic(self, episodes: Episodes) -> None:
        """One Adam step on the squared errors to ``critic_targets``.

        The targets use the critic as it is before the step. Given h_t and both actions,
        the mean of a target is the value of that pair, and given only h_t, it is the
        average over all pairs. So the same targets teach ``pairs`` and ``means``.
        """
        config = self.config
        values = self.critic(episodes.inputs)
        with torch.no_grad():
            targets = critic_targets(
                values, episodes, config.gamma, config.alpha, config.critic_lambda
            )
        ours, theirs = episodes.actions.unbind(dim=-1)
        rows = torch.arange(len(ours), device=ours.device)[:, None]
        rounds = torch.arange(ours.shape[1], device=ours.device)
        played = values.pairs[rows, rounds, :, ours, theirs]
        loss = F.mse_loss(played, targets) + F.mse_loss(values.means, targets)
        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()

    @torch.no_grad()
    def action_values(self, episodes: Episodes) -> Tensor:
        """``action_values`` with the current critic."""
        config = self.config
        values = self.critic(episodes.inputs)
        return action_values(values, episodes, config.alpha, config.beta, config.parts)

    def update_actor(self, episodes: Episodes, values: Tensor) -> None:
        """One Adam step on ``policy_loss``, with the ``action_values`` given."""
        logits, _ = self.policy(episodes.inputs)
        loss = policy_loss(logits, values, self.config.gamma)
        self.actor_optimizer.zero_grad()
        loss.backward()
        self.actor_optimizer.step()

    @torch.no_grad()
    def diagnose(self, episodes: Episodes) -> Diagnostics:
        """``Diagnostics`` for these episodes, with the current critic."""
        config = self.config
        values = self.critic(episodes.inputs)
        advantages = move_advantages(values, episodes)
        weights = discounts(advantages[..., 0], config.gamma)
        ratio = 1 + config.beta * past_advantages(advantages)[..., 1]
        negative = (weights * (ratio < 0)).sum(dim=1) / weights.sum()
        state_values = values.means + entropy_bonus(episodes.log_probs, config.alpha)
        return Diagnostics(
            values=state_values[..., :2],
            alignment=(weights * advantages.prod(dim=-1)).sum(dim=1).mean().item(),
            negative_share=negative.mean().item(),
        )
