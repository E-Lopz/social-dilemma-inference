"""LOQA: Learning with Opponent Q-Learning Awareness.

M. Aghajohari et al., ICLR 2024, arXiv:2405.01035. Code: github.com/MiladInk/loqa @
``32f50c9``, pinned in ``third_party/loqa``. Line numbers below refer to that commit.

This follows their README's IPD command (``README.md`` line 28): the ``loaded-dice``
opponent, ``TD0`` advantages and ``mean`` critic targets, with the current reward not
differentiable (``differentiable_current_reward: False``). That command does not give
the paper's IPD result; the paper's Table 3 setting does, and it uses the ``n_step``
opponent (N = 2), which is not implemented here (see ``docs/decisions.md``,
2026-12-02). Their other options (``loaded-ios``, ``argmax`` targets, ...) are not
implemented either.
"""

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdi.agents.networks import TabularPolicy
from sdi.agents.policy_agent import Agent
from sdi.envs import FiniteEnv


@dataclass(frozen=True)
class LOQAConfig:
    """Training settings. ``configs/loqa_*.yaml`` give their values and sources.

    Their names in LOQA's configs (``conf/ipd_conf``, ``conf/coin_conf``) are given in
    brackets. The README commands override those files, so the final values come from
    the commands (``README.md`` lines 28 and 35).

    Attributes:
        gamma: discount factor (``reward_discount``).
        dice_discount: how fast the credit that the opponent's return gives to our later
            actions fades, per round, on top of ``gamma``
            (``differentiable_opponent.discount``).
        softmax_temp: temperature of the softmax over the opponent's Q-values that
            models its policy (``op_softmax_temp``).
        opponent_weight: weight of the opponent-shaping term in the actor's loss
            (``opponent_differentiation_weight``).
        epsilon: probability that each player plays a uniformly random action instead
            of its policy's (``epsilon_greedy``). The Coin Game has none, so 0.
        actor_lr, critic_lr: Adam learning rates (``actor.train.lr_loss_actor``,
            ``qvalue.train.lr_loss_qvalue``).
        target_ema: how much of the target networks is kept at each critic update
            (``qvalue.train.target_ema_gamma``).
        entropy_coef: weight of the entropy bonus (``actor.train.entropy_beta``).
        max_grad_norm: clip the actor's gradient to this norm, or ``None`` for no
            clipping (``actor.train.clip_grad``).
        batch_size: episodes per iteration (``batch_size``).
        log_every: iterations between log entries (``eval_every``).
        copy_their_bug: reproduce LOQA's code exactly. Their ``TD0`` advantage is not
            detached (``ipd.py`` line 619; line 612 only detaches it for ``MC``) and
            their actor optimiser updates every parameter, the critic's too (lines 476
            and 499-500), so the actor's loss also changes the critic. ``False``
            detaches the advantage and leaves the critic to its own loss.
    """

    gamma: float
    dice_discount: float
    softmax_temp: float
    opponent_weight: float
    epsilon: float
    actor_lr: float
    critic_lr: float
    target_ema: float
    entropy_coef: float
    max_grad_norm: float | None
    batch_size: int
    log_every: int
    copy_their_bug: bool

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        for name in ("dice_discount", "epsilon"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0.0 <= self.target_ema < 1.0:
            raise ValueError("target_ema must be in [0, 1)")
        for name in ("softmax_temp", "actor_lr", "critic_lr"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name in ("opponent_weight", "entropy_coef"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive or None")
        for name in ("batch_size", "log_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")


# --- pieces of the losses ---------------------------------------------------------------


def magic_box(x: Tensor) -> Tensor:
    """The DiCE operator ``exp(x - sg(x))`` (Foerster et al., 2018): ``ipd.py`` lines 28-29.

    Its value is exactly 1 and its gradient is the gradient of ``x``. It lets a
    plain backward pass produce score-function gradients.
    """
    return torch.exp(x - x.detach())


def discounted_returns(rewards: Tensor, gamma: float) -> Tensor:
    """Discounted return of every round, with no bootstrap after the last one.

        G_t = r_t + gamma G_{t+1},    G_T = 0.

    ``ipd.py`` lines 804-810. Shapes ``(B, T) -> (B, T)``.
    """
    out = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.shape[1])):
        running = rewards[:, t] + gamma * running
        out[:, t] = running
    return out


def state_values(logits: Tensor, q: Tensor) -> Tensor:
    """The value of a state under the policy, from the critic's Q-values.

        V(s) = sum_a pi(a | s) Q(s, a),    pi = softmax(logits).

    ``ipd.py`` line 245. Shapes ``(B, L, A), (B, L, A) -> (B, L)``.
    """
    return (F.softmax(logits, dim=-1) * q).sum(dim=-1)


def td0_advantages(rewards: Tensor, values: Tensor, gamma: float) -> Tensor:
    """One-step advantages, ``A_t = r_t + gamma V_{t+1} - V_t``.

    ``ipd.py`` line 619. ``values`` has T+1 columns: the last one is V of the
    observation after the last round. LOQA does not treat the end of the episode as
    terminal, it bootstraps from there (we call this "round 51" after their IPD).
    Nothing is detached here, the caller decides.

    Shapes: ``rewards (B, T)``, ``values (B, T+1)`` -> ``(B, T)``.
    """
    return rewards + gamma * values[:, 1:] - values[:, :-1]


def opponent_q_estimates(
    op_rewards: Tensor,
    logps: Tensor,
    op_values: Tensor,
    gamma: float,
    dice_discount: float,
) -> Tensor:
    """The opponent's Q-values of the actions it took, as a function of OUR policy.

    ``ipd.py`` lines 568-589 (``differentiable_loaded_dice_returns``), then 664-668
    with ``differentiable_current_reward: False``. With ``G`` the opponent's discounted
    returns, ``V`` its values (constants), and ``logp_k`` our log-probability of the
    action we took in round k (differentiable):

        dice_t = magic_box(sum_{k<=t} logp_k) - magic_box(sum_{k<t} logp_k)
        c_t    = (G_t - V_t) dice_t + gamma * dice_discount * c_{t+1},    c_T = 0
        R_t    = G_t + c_t
        q_t    = r_t + gamma R_{t+1}   (t < T-1),      q_{T-1} = r_{T-1}.

    ``dice_t`` has value 0 and gradient ``grad logp_t``. So the value of ``q_t`` is
    ``G_t``, and its gradient says how our later actions change the opponent's
    return:

        d q_t / d logp_j = gamma (gamma dice_discount)^(j-t-1) (G_j - V_j)   for j > t,
        d q_t / d logp_j = 0                                               otherwise.

    Our action at round j can only change what the opponent sees after j, and each
    step further away counts ``gamma * dice_discount`` less. Their code prepends a 1
    before the cumulative sum, which changes nothing, since only differences enter.

    Shapes: ``op_rewards (B, T)``, ``logps (B, T)``, ``op_values (B, T+1)`` -> ``(B, T)``.
    """
    T = op_rewards.shape[1]
    returns = discounted_returns(op_rewards, gamma)
    prefix = torch.cat([torch.ones_like(logps[:, :1]), logps], dim=1).cumsum(dim=1)
    boxed = magic_box(prefix)  # (B, T+1)
    dice = boxed[:, 1:] - boxed[:, :-1]  # (B, T)
    gap = returns - op_values[:, :T]
    carry = torch.zeros_like(returns[:, 0])
    corrections = []
    for t in reversed(range(T)):
        carry = gap[:, t] * dice[:, t] + gamma * dice_discount * carry
        corrections.append(carry)
    corrected = returns + torch.stack(corrections[::-1], dim=1)  # R_t
    return torch.cat(
        [op_rewards[:, :-1] + gamma * corrected[:, 1:], op_rewards[:, -1:]], dim=1
    )


def actor_loss(
    logits: Tensor,
    actions: Tensor,
    rewards: Tensor,
    values: Tensor,
    op_rewards: Tensor,
    op_actions: Tensor,
    op_q: Tensor,
    op_values: Tensor,
    config: LOQAConfig,
) -> Tensor:
    """LOQA's actor loss: ``ipd.py`` lines 593-674, combined at 472 and 494.

        A_t            = r_t + gamma V_{t+1} - V_t                       (TD0, line 619)
        loss_agent     = -mean_t logp_t A_t                              (line 620)
        loss_entropy   = -mean_t H(pi(. | o_t))                          (line 624)
        modelled Q     = op_q, with the entry of the opponent's taken action
                         replaced by q_hat (``opponent_q_estimates``)    (line 671)
        loss_opponent  = -mean_t log softmax(modelled Q / temp)[a'_t] A_t (lines 672-674)
        loss = loss_agent + entropy_coef loss_entropy + opponent_weight loss_opponent.

    The last term is the opponent-shaping one. The opponent is modelled as a softmax
    policy over its Q-values, and ``q_hat`` depends on our policy, so the gradient
    shows how our policy changes the opponent's policy. Means are over (B, T), with
    no ``gamma^t`` factor.

    Args:
        logits: our policy at our first T observations, ``(B, T, A)``.
        actions, rewards: ours, ``(B, T)``.
        values: our V at all T+1 observations, ``(B, T+1)``. Detach it or not: see
            ``LOQAConfig.copy_their_bug``.
        op_rewards, op_actions: the opponent's, ``(B, T)``.
        op_q: the opponent's critic at its first T observations, ``(B, T, A)``.
        op_values: the opponent's V at its T+1 observations, ``(B, T+1)``.
        config: ``gamma``, ``dice_discount``, ``softmax_temp``, ``opponent_weight``,
            ``entropy_coef`` are used.
    """
    advantages = td0_advantages(rewards, values, config.gamma)
    logp_all = F.log_softmax(logits, dim=-1)
    logps = logp_all.gather(-1, actions[..., None]).squeeze(-1)
    loss_agent = -(logps * advantages).mean()
    entropy = -(logp_all.exp() * logp_all).sum(dim=-1)
    loss_entropy = -entropy.mean()

    q_hat = opponent_q_estimates(
        op_rewards, logps, op_values, config.gamma, config.dice_discount
    )
    taken = F.one_hot(op_actions, op_q.shape[-1]).bool()
    modelled = torch.where(taken, q_hat[..., None], op_q)  # no in-place write
    op_logp_all = F.log_softmax(modelled / config.softmax_temp, dim=-1)
    op_logps = op_logp_all.gather(-1, op_actions[..., None]).squeeze(-1)
    loss_opponent = -(op_logps * advantages).mean()
    return (
        loss_agent
        + config.entropy_coef * loss_entropy
        + config.opponent_weight * loss_opponent
    )


def critic_targets(
    actions: Tensor,
    rewards: Tensor,
    target_q: Tensor,
    target_logits: Tensor,
    gamma: float,
) -> Tensor:
    """The critic's regression targets (SARSA), without gradient.

        y_t     = r_t + gamma Q_target(s_{t+1}, a_{t+1})          for t < T-1
        y_{T-1} = r_{T-1} + gamma V_target(s_T),
        V_target(s) = sum_a softmax(target_logits)_a Q_target(s, a).

    The last round has no next action, and the episode end is not terminal ("round
    51", see ``td0_advantages``), so it bootstraps with the expected value instead.
    ``ipd.py`` lines 761-801 (``mean`` mode, 788-792).

    Shapes: ``actions, rewards (B, T)``, ``target_q, target_logits (B, T+1, A)``.
    """
    with torch.no_grad():
        T = actions.shape[1]
        next_q = target_q[:, 1:T].gather(-1, actions[:, 1:, None]).squeeze(-1)
        last_v = state_values(target_logits[:, -1:], target_q[:, -1:])[:, 0]
        next_value = torch.cat([next_q, last_v[:, None]], dim=1)
        return rewards + gamma * next_value


def critic_loss(
    q: Tensor,
    actions: Tensor,
    rewards: Tensor,
    target_q: Tensor,
    target_logits: Tensor,
    gamma: float,
) -> Tensor:
    """Huber loss (delta 1) between ``Q(s_t, a_t)`` and ``critic_targets``, averaged.

    ``q`` is our critic at the first T observations, ``(B, T, A)``. ``ipd.py`` lines
    761-801.
    """
    q_taken = q.gather(-1, actions[..., None]).squeeze(-1)
    targets = critic_targets(actions, rewards, target_q, target_logits, gamma)
    return F.huber_loss(q_taken, targets, delta=1.0)


# --- networks and agents ----------------------------------------------------------------


class QCritic(nn.Module):
    """LOQA's critic: an MLP from one observation and the round number to ``Q(s, a)``.

        Q(o_t, .) = MLP([encode(o_t), t]),

    with ReLU between the layers (``ipd.py`` lines 238 and 279-284). The raw round
    number ``t`` is not normalised. Their START observation is all zeros, ours is a
    one-hot category (a small deviation).

    Weights start like Flax's default ``Dense``: lecun-normal (truncated normal with
    std ``sqrt(1 / fan_in) / 0.8796...``, cut at 2 std) and zero biases. PyTorch's
    default is different, so we set them.

    Args:
        input_shape: shape of one encoded observation.
        n_actions: number of actions, the output size.
        hidden_sizes: widths of the hidden layers.
    """

    def __init__(
        self,
        input_shape: tuple[int, ...],
        n_actions: int,
        hidden_sizes: Sequence[int],
    ) -> None:
        super().__init__()
        sizes = [math.prod(input_shape) + 1, *hidden_sizes, n_actions]
        layers: list[nn.Module] = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            linear = nn.Linear(n_in, n_out)
            std = math.sqrt(1.0 / n_in) / 0.87962566103423978
            nn.init.trunc_normal_(linear.weight, std=std, a=-2 * std, b=2 * std)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        """``(B, L, *input_shape)`` float -> ``(B, L, A)``; round ``t`` is the index."""
        B, L = inputs.shape[:2]
        flat = inputs.reshape(B, L, -1)
        rounds = torch.arange(L, device=inputs.device, dtype=flat.dtype)
        rounds = rounds[None, :, None].expand(B, L, 1)
        return self.net(torch.cat([flat, rounds], dim=-1))


class EpsilonGreedy:
    """Wraps an agent: with probability ``epsilon``, plays a uniform random action.

    The choice is made per episode and round, and the random action may equal the
    inner one (``ipd.py`` lines 339-345). The inner agent always acts, so its memory
    stays consistent. All randomness comes from the ``rng`` passed to ``act``.
    """

    def __init__(self, agent: Agent, epsilon: float, n_actions: int) -> None:
        self.agent = agent
        self.epsilon = epsilon
        self.n_actions = n_actions

    def reset(self, batch_size: int) -> None:
        self.agent.reset(batch_size)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        actions = self.agent.act(obs, rng)
        explore = rng.random(actions.shape) < self.epsilon
        random = rng.integers(0, self.n_actions, size=actions.shape)
        return np.where(explore, random, actions)


class LOQASide(NamedTuple):
    """One player's side of a batch, as tensors on the learner's device.

    Attributes:
        policy_inputs: ``policy_encode(obs_with_last)``, ``(B, T+1, ...)``.
        critic_inputs: ``critic_encode(obs_with_last)``, float32, ``(B, T+1, ...)``.
        actions: ``(B, T)`` long.
        rewards: ``(B, T)`` float32.
    """

    policy_inputs: Tensor
    critic_inputs: Tensor
    actions: Tensor
    rewards: Tensor


class LOQALearner:
    """One LOQA player: policy, Q-critic, their target copies and two optimisers.

    The actor optimiser holds the policy's parameters, and also the critic's when
    ``config.copy_their_bug`` is set (``ipd.py`` lines 476 and 499-500). The target
    networks are copies of both policy and critic, moved by an exponential moving
    average (lines 754-756). In self-play LOQA trains one learner, on seat 0's side.
    Each iteration: ``update_actor``, then ``update_critic``, then ``update_targets``
    (``ipd.py`` lines 956, 976 and 987 for the initial copy and the Adam optimisers).

    Args:
        policy: maps ``policy_inputs`` to ``(logits, state)``, see ``networks.py``.
        critic: a ``QCritic``.
        policy_encode, critic_encode: turn env observations into network inputs.
        config: the settings.
        device: where the networks and batches live.
    """

    def __init__(
        self,
        policy: nn.Module,
        critic: QCritic,
        policy_encode: Callable[[np.ndarray], np.ndarray],
        critic_encode: Callable[[np.ndarray], np.ndarray],
        config: LOQAConfig,
        device: str = "cpu",
    ) -> None:
        self.policy = policy.to(device)
        self.critic = critic.to(device)
        self.target_policy = copy.deepcopy(self.policy).requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.policy_encode = policy_encode
        self.critic_encode = critic_encode
        self.config = config
        self.device = device
        actor_params = list(self.policy.parameters())
        if config.copy_their_bug:
            actor_params += list(self.critic.parameters())
        self.actor_optimizer = torch.optim.Adam(actor_params, lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr
        )

    def side(
        self, obs_with_last: np.ndarray, actions: np.ndarray, rewards: np.ndarray
    ) -> LOQASide:
        """Numpy ``(B, T+1)``, ``(B, T)``, ``(B, T)`` -> tensors on the device."""
        return LOQASide(
            policy_inputs=torch.as_tensor(
                self.policy_encode(obs_with_last), device=self.device
            ),
            critic_inputs=torch.as_tensor(
                self.critic_encode(obs_with_last),
                dtype=torch.float32,
                device=self.device,
            ),
            actions=torch.as_tensor(actions, dtype=torch.long, device=self.device),
            rewards=torch.as_tensor(rewards, dtype=torch.float32, device=self.device),
        )

    def actor_loss_value(
        self,
        side: LOQASide,
        op_side: LOQASide,
        opponent: "LOQALearner | None" = None,
    ) -> Tensor:
        """The actor loss of this learner on a batch, with its autograd graph.

        The opponent's Q-values and values come from ``opponent`` (default: this
        learner itself, as in self-play), applied to its observations, as constants.
        Our own values keep their gradient only if ``copy_their_bug``. ``op_side`` must
        be encoded with the opponent's encoders (built by ``opponent.side(...)`` when
        the opponent is a different learner).
        """
        T = side.actions.shape[1]
        logits_all, _ = self.policy(side.policy_inputs)
        q_all = self.critic(side.critic_inputs)
        values = state_values(logits_all, q_all)
        if not self.config.copy_their_bug:
            values = values.detach()
        other = opponent or self
        with torch.no_grad():
            op_logits_all, _ = other.policy(op_side.policy_inputs)
            op_q_all = other.critic(op_side.critic_inputs)
            op_values = state_values(op_logits_all, op_q_all)
        return actor_loss(
            logits_all[:, :T],
            side.actions,
            side.rewards,
            values,
            op_side.rewards,
            op_side.actions,
            op_q_all[:, :T],
            op_values,
            self.config,
        )

    def update_actor(
        self,
        side: LOQASide,
        op_side: LOQASide,
        opponent: "LOQALearner | None" = None,
    ) -> float:
        """One Adam step on the actor loss, clipped to ``max_grad_norm`` if set.

        ``op_side`` must be encoded with the opponent's encoders (built by
        ``opponent.side(...)`` when the opponent is a different learner).
        """
        loss = self.actor_loss_value(side, op_side, opponent)
        self.actor_optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm is not None:
            params = self.actor_optimizer.param_groups[0]["params"]
            nn.utils.clip_grad_norm_(params, self.config.max_grad_norm)
        self.actor_optimizer.step()
        return loss.item()

    def update_critic(self, side: LOQASide) -> float:
        """One Adam step on the critic loss, with targets from the target networks."""
        T = side.actions.shape[1]
        with torch.no_grad():
            target_q = self.target_critic(side.critic_inputs)
            target_logits, _ = self.target_policy(side.policy_inputs)
        q = self.critic(side.critic_inputs)[:, :T]
        loss = critic_loss(
            q, side.actions, side.rewards, target_q, target_logits, self.config.gamma
        )
        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()
        return loss.item()

    @torch.no_grad()
    def update_targets(self) -> None:
        """``target = ema * target + (1 - ema) * current``, for policy and critic."""
        ema = self.config.target_ema
        pairs = [
            (self.target_policy, self.policy),
            (self.target_critic, self.critic),
        ]
        for target, current in pairs:
            for t, c in zip(target.parameters(), current.parameters(), strict=True):
                t.lerp_(c, 1.0 - ema)


def loqa_tabular_networks(
    env: FiniteEnv, init_std: float, critic_hidden_sizes: Sequence[int]
) -> tuple[
    nn.Module,
    QCritic,
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
]:
    """A tabular policy (on observation numbers) and a ``QCritic`` (on one-hot ones).

    Returns ``(policy, critic, policy_encode, critic_encode)``.
    """
    policy = TabularPolicy(env.n_states, env.n_actions, init_std)
    critic = QCritic(env.input_shape, env.n_actions, critic_hidden_sizes)
    return policy, critic, _same, env.encode


def _same(obs: np.ndarray) -> np.ndarray:
    return obs
