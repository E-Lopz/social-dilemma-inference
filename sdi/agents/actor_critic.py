"""One player's actor-critic learner, and the naive baseline.

Equation, section, table and algorithm numbers refer to J. A. Duque et al., "Advantage
Alignment Algorithms", arXiv:2406.14662v3.

Every policy update is the same weighted policy gradient (``actor_loss``), so
algorithms differ only in their weights, given by a ``WeightsFn``. ``naive_weights`` is
the baseline: each player maximises its own return and treats the other player as part
of the environment. ``sdi/training/loop.py`` trains two learners together.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Categorical

from sdi.agents.networks import Networks

# weights_fn(own, other, gamma): the weights w[b, t] for one player's policy gradient,
# from its own and the other player's advantages. All have shape (B, T).
WeightsFn = Callable[[Tensor, Tensor, float], Tensor]

CriticLoss = Literal["mse", "huber"]


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters. The files in ``configs/`` give their values and sources.

    Attributes:
        gamma: discount factor.
        gae_lambda: lambda for ``gae``.
        actor_lr, critic_lr: Adam learning rates.
        entropy_coef: weight of the entropy bonus in ``actor_loss``.
        target_ema: how much of the target critic is kept at each critic update. 0
            means that the target is always the current critic.
        critic_loss: the loss on the critic's TD errors, ``"mse"`` or ``"huber"``.
            See ``td_loss``.
        critic_updates: critic updates per iteration, all on the same batch.
            Algorithm 1 has one.
        batch_size: episodes per iteration.
        iterations: number of learning steps.
        critic_warmup: critic-only updates before the first learning step.
        log_every: iterations between log entries.
    """

    gamma: float
    gae_lambda: float
    actor_lr: float
    critic_lr: float
    entropy_coef: float
    target_ema: float
    critic_loss: CriticLoss
    critic_updates: int
    batch_size: int
    iterations: int
    critic_warmup: int
    log_every: int


# --- losses and weights -----------------------------------------------------------------


def gae(rewards: Tensor, values: Tensor, gamma: float, lam: float) -> Tensor:
    """Generalized advantage estimation (Schulman et al., 2016, arXiv:1506.02438).

    With T rewards and T + 1 values v:

        delta_t = r_t + gamma v_{t+1} - v_t,
        A_t = Σ_{l=0}^{T-1-t} (gamma lam)^l delta_{t+l}.

    Computed backwards from A_T = 0, as A_t = delta_t + gamma lam A_{t+1}.

    Args:
        rewards: shape ``(B, T)``.
        values: shape ``(B, T + 1)``. The last column is the value after the last
            reward: 0 if the game is over.
        gamma: discount factor.
        lam: lambda, between 0 and 1.

    Returns:
        Advantage estimates, shape ``(B, T)``.
    """
    deltas = rewards + gamma * values[:, 1:] - values[:, :-1]
    advantages = torch.zeros_like(deltas)
    running = torch.zeros_like(deltas[:, 0])
    for t in reversed(range(deltas.shape[1])):
        running = deltas[:, t] + gamma * lam * running
        advantages[:, t] = running
    return advantages


def discounts(like: Tensor, gamma: float) -> Tensor:
    """gamma^t for every round t of ``like``, which has shape ``(B, T)``."""
    return gamma ** torch.arange(like.shape[1], device=like.device)


def td_loss(values: Tensor, targets: Tensor, kind: CriticLoss) -> Tensor:
    """The critic's loss on its TD errors x = values - targets, averaged over all of them:

        "mse":    x^2,
        "huber":  x^2 / 2 if |x| <= 1, and |x| - 1/2 otherwise.

    Squared error is smallest at the mean target, which is what V is. Huber's minimum
    can be off the mean when the targets spread by more than 1, but large errors move
    the critic less. LOQA (``huber_loss`` in ``ipd.py`` of github.com/MiladInk/loqa @
    ``32f50c9``) and the authors' own code (``train.py`` of
    github.com/jduquevan/advantage-alignment @ ``2065e43``) use Huber with a threshold
    of 1. The paper doesn't say.
    """
    if kind == "mse":
        return F.mse_loss(values, targets)
    if kind == "huber":
        return F.huber_loss(values, targets, delta=1.0)
    raise ValueError(f"unknown critic loss: {kind!r}")


def naive_weights(own: Tensor, other: Tensor, gamma: float) -> Tensor:
    """The policy gradient's weights (Eq. 3), which ignore the other player:

    w[b, t] = gamma^t A[b, t].
    """
    return discounts(own, gamma) * own


def actor_loss(
    logits: Tensor, actions: Tensor, weights: Tensor, gamma: float, entropy_coef: float
) -> Tensor:
    """Loss for a weighted policy gradient with an entropy bonus:

        L = -1/B Σ_b Σ_t (w[b, t] log pi(a[b, t] | h[b, t])
                          + entropy_coef gamma^t H(pi(. | h[b, t]))),

    where h[b, t] is what the policy has seen by round t, and H is the entropy. The
    weights are data, so no gradient flows through them.

    The bonus is discounted because the weights are (Eq. 3). Otherwise it would count
    for more in every later round, and players would get more random as the episode
    goes on. With both terms discounted, the bonus is as strong relative to the
    advantages in every round, as in LOQA (github.com/MiladInk/loqa @ ``32f50c9``),
    which discounts neither term. The paper does not say how it averages or discounts
    its bonus.

    Args:
        logits: the policy's output for whole episodes, shape ``(B, T, A)``.
        actions: the actions sampled, shape ``(B, T)``.
        weights: ``w``, shape ``(B, T)``.
        gamma: discount factor.
        entropy_coef: weight of the entropy bonus.
    """
    policy = Categorical(logits=logits)
    bonus = entropy_coef * discounts(actions, gamma) * policy.entropy()
    objective = weights.detach() * policy.log_prob(actions) + bonus
    return -objective.sum(dim=1).mean()


# --- learning ---------------------------------------------------------------------------


class ActorCritic:
    """One player's policy and critic, each with its own Adam optimiser.

    The methods take whole episodes, as tensors on the player's device: ``inputs``, made
    by ``encode``, shape ``(B, T, ...)``, and everything else ``(B, T)``.

    ``target_critic`` is a copy of the critic that moves more slowly. The critic's
    targets come from this copy, so they do not shift as soon as the critic changes.

    Args:
        networks: the policy, critic and encoding. See ``networks.py``.
        config: the hyperparameters.
        device: where the networks live.
    """

    def __init__(
        self, networks: Networks, config: TrainConfig, device: str = "cpu"
    ) -> None:
        self.policy = networks.policy.to(device)
        self.critic = networks.critic.to(device)
        self.encode = networks.encode
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(
            self.policy.parameters(), config.actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), config.critic_lr
        )
        self.config = config
        self.device = device

    def update_critic(self, inputs: Tensor, rewards: Tensor) -> None:
        """One Adam step on the TD(0) errors' ``td_loss``, then one target update:

            y_t = r_t + gamma V_target(h_{t+1}),    y_{T-1} = r_{T-1},
            target <- target_ema target + (1 - target_ema) critic.

        The last target has no next value because the game is over. Algorithm 1 only
        says "TD error", and Table 1 gives the target's EMA rate. Updating the target
        once per critic step follows LOQA.
        """
        with torch.no_grad():
            next_values = _with_final_zero(self.target_critic(inputs))[:, 1:]
            targets = rewards + self.config.gamma * next_values
        loss = td_loss(self.critic(inputs), targets, self.config.critic_loss)
        _adam_step(self.critic_optimizer, loss)
        with torch.no_grad():
            pairs = zip(
                self.target_critic.parameters(), self.critic.parameters(), strict=True
            )
            for target, current in pairs:
                target.lerp_(current, 1 - self.config.target_ema)

    def advantages(self, inputs: Tensor, rewards: Tensor) -> Tensor:
        """``estimate_advantages`` with the current critic."""
        return estimate_advantages(self.critic, inputs, rewards, self.config)

    def update_actor(self, inputs: Tensor, actions: Tensor, weights: Tensor) -> None:
        """One Adam step on ``actor_loss``."""
        logits, _ = self.policy(inputs)
        config = self.config
        loss = actor_loss(logits, actions, weights, config.gamma, config.entropy_coef)
        _adam_step(self.actor_optimizer, loss)


@torch.no_grad()
def estimate_advantages(
    critic: nn.Module, inputs: Tensor, rewards: Tensor, config: TrainConfig
) -> Tensor:
    """``gae`` with any critic, for whole episodes: ``(B, T, ...)`` and ``(B, T)``."""
    values = _with_final_zero(critic(inputs))
    return gae(rewards, values, config.gamma, config.gae_lambda)


def _with_final_zero(values: Tensor) -> Tensor:
    """Add the value after the last round, 0: ``(B, T)`` becomes ``(B, T + 1)``."""
    return F.pad(values, (0, 1))


def _adam_step(optimizer: torch.optim.Adam, loss: Tensor) -> None:
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
