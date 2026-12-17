"""Self-play: one learner against a replay buffer of its own past agents.

J. A. Duque et al., "Advantage Alignment Algorithms", arXiv:2406.14662v3, train their
IPD agents this way (App. B.1 and Table 1) and cite LOQA for the buffer. The paper gives
few details, so these follow LOQA's code: ``ipd.py`` and ``coin_train.py`` in
github.com/MiladInk/loqa @ ``32f50c9``.

- The learner always plays seat 0, and only learns from its own side of the episodes.
- Opponents are drawn from the buffer uniformly at random, with replacement. With as
  many opponents as episodes, every episode gets its own, as in LOQA.
- Past agents are saved with their critics. A past agent's own critic, which never
  changes, estimates the values of its side.
- The current agent is added to the buffer before the iteration's opponents are drawn.
  So the first one added is the initial agent.

Each update follows the order of Algorithm 1 in the paper: the critic, then the
advantages, then the policy. LOQA updates the policy before the critic.
"""

import copy
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from sdi.agents.actor_critic import (
    ActorCritic,
    TrainConfig,
    WeightsFn,
    estimate_advantages,
    naive_weights,
)
from sdi.agents.policy_agent import PolicyAgent
from sdi.agents.population import PopulationAgent
from sdi.envs import Env
from sdi.training.loop import LogEntry, Side, average_payoffs, critic_bias, one_side
from sdi.training.rollout import Rollout, play


@dataclass(frozen=True)
class SelfPlayConfig:
    """Settings for self-play. The files in ``configs/`` give their values and sources.

    Attributes:
        capacity: how many past agents the buffer holds. When it is full, the oldest is
            dropped.
        update_every: iterations between additions to the buffer. Iteration 0 adds the
            initial agent.
        n_opponents: opponents drawn per iteration. They play equal shares of the
            episodes, so this must divide the batch size. If they are equal, every
            episode gets its own opponent, as in LOQA.
        current_fraction: share of the opponents that are the current agent instead of
            past ones, rounded down.
    """

    capacity: int
    update_every: int
    n_opponents: int
    current_fraction: float

    def __post_init__(self) -> None:
        for name in ("capacity", "update_every", "n_opponents"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 0.0 <= self.current_fraction <= 1.0:
            raise ValueError("current_fraction must be between 0 and 1")


class SavedAgent(NamedTuple):
    """The ``state_dict``s of an agent's policy and critic."""

    policy: dict[str, Tensor]
    critic: dict[str, Tensor]


def save_agent(player: ActorCritic) -> SavedAgent:
    """A copy of the player's current parameters."""
    return SavedAgent(
        policy=copy.deepcopy(player.policy.state_dict()),
        critic=copy.deepcopy(player.critic.state_dict()),
    )


def _load(network: nn.Module, parameters: dict[str, Tensor]) -> nn.Module:
    """A new copy of ``network`` with the saved parameters, which are not trained."""
    loaded = copy.deepcopy(network)
    loaded.load_state_dict(parameters)
    return loaded.requires_grad_(False)


class Opponents:
    """Saved agents that play seat 1 in one batch, each in its own block of episodes.

    Args:
        player: the learner, whose networks have the same shape as the saved ones.
        agents: the saved agents, in the order of their blocks.
        sizes: how many episodes each one plays.

    Attributes:
        agent: plays seat 1.
        critics: each agent's saved critic.
        sizes: as above.
    """

    def __init__(
        self, player: ActorCritic, agents: Sequence[SavedAgent], sizes: Sequence[int]
    ) -> None:
        policies = [_load(player.policy, agent.policy) for agent in agents]
        self.agent = PopulationAgent(
            [PolicyAgent(policy, player.encode) for policy in policies], sizes
        )
        self.critics = [_load(player.critic, agent.critic) for agent in agents]
        self.sizes = list(sizes)
        self._config = player.config

    def advantages(self, side: Side) -> Tensor:
        """Advantages on the opponents' side, each block from its agent's own critic."""
        blocks = zip(
            self.critics,
            side.inputs.split(self.sizes),
            side.rewards.split(self.sizes),
            strict=True,
        )
        return torch.cat(
            [
                estimate_advantages(critic, inputs, rewards, self._config)
                for critic, inputs, rewards in blocks
            ]
        )

    @torch.no_grad()
    def values(self, side: Side) -> Tensor:
        """Values on the opponents' side, each block from its agent's own critic."""
        blocks = zip(self.critics, side.inputs.split(self.sizes), strict=True)
        return torch.cat([critic(inputs) for critic, inputs in blocks])


class PastAgents:
    """A replay buffer of one player's past agents.

    Attributes:
        agents: the saved agents, oldest first.
    """

    def __init__(self, config: SelfPlayConfig) -> None:
        self.config = config
        self.agents: deque[SavedAgent] = deque(maxlen=config.capacity)

    def add(self, player: ActorCritic) -> None:
        """Save the player as it is now, dropping the oldest agent if it is full."""
        self.agents.append(save_agent(player))

    def draw_opponents(
        self, player: ActorCritic, batch_size: int, rng: np.random.Generator
    ) -> Opponents:
        """Draw the opponents for one batch of episodes.

        Episodes are interchangeable, so a past agent that is drawn several times plays
        all its episodes in one block and is only loaded once.
        """
        share, remainder = divmod(batch_size, self.config.n_opponents)
        if remainder:
            raise ValueError(
                f"n_opponents ({self.config.n_opponents}) must divide the batch size "
                f"({batch_size})"
            )
        n_current = int(self.config.current_fraction * self.config.n_opponents)
        draws = rng.integers(len(self.agents), size=self.config.n_opponents - n_current)
        indices, times = np.unique(draws, return_counts=True)
        agents = [self.agents[i] for i in indices]
        sizes = [share * int(n) for n in times]
        if n_current:
            agents.append(save_agent(player))
            sizes.append(share * n_current)
        return Opponents(player, agents, sizes)


def self_play_step(
    player: ActorCritic, opponents: Opponents, batch: Rollout, weights_fn: WeightsFn
) -> None:
    """One iteration of Algorithm 1 for the learner, which played seat 0, in place.

    Its critic takes ``critic_updates`` steps on the batch.
    """
    side = one_side(batch, 0, player)
    for _ in range(player.config.critic_updates):
        player.update_critic(side.inputs, side.rewards)
    own = player.advantages(side.inputs, side.rewards)
    other = opponents.advantages(one_side(batch, 1, player))
    weights = weights_fn(own, other, player.config.gamma)
    player.update_actor(side.inputs, side.actions, weights)


def train_self_play(
    env: Env,
    player: ActorCritic,
    past_agents: PastAgents,
    config: TrainConfig,
    rng: np.random.Generator,
    weights_fn: WeightsFn = naive_weights,
) -> Iterator[LogEntry]:
    """Train one player against its past agents, in place.

    Every update uses a new batch of episodes. During the critic warm-up, the player
    plays itself. This is a generator: it only trains while you loop over it.

    Yields:
        A ``LogEntry`` every ``log_every`` iterations and after the last one, as in
        ``loop.train``. Here, the payoffs come from a separate batch in which the
        current policy plays itself. ``critic_bias`` comes from another, against
        opponents drawn from the buffer as in training: side 0 is the learner's critic,
        and side 1 the past agents' own critics. Without any iterations, the buffer is
        empty, so this batch is against the player itself, as in the critic warm-up.
        Both batches have random numbers of their own, so logging doesn't change the
        training.
    """
    evaluation_rng, bias_rng = rng.spawn(2)
    # Two agents with the same policy, because each remembers its own side.
    both = [PolicyAgent(player.policy, player.encode) for _ in range(2)]

    def log(iteration: int) -> LogEntry:
        payoffs = average_payoffs(play(env, both, config.batch_size, evaluation_rng))
        if past_agents.agents:
            opponents = past_agents.draw_opponents(player, config.batch_size, bias_rng)
        else:
            opponents = Opponents(player, [save_agent(player)], [config.batch_size])
        batch = play(env, [both[0], opponents.agent], config.batch_size, bias_rng)
        own, other = one_side(batch, 0, player), one_side(batch, 1, player)
        with torch.no_grad():
            own_values = player.critic(own.inputs)
        bias = [
            critic_bias(own_values, own.rewards, config.gamma),
            critic_bias(opponents.values(other), other.rewards, config.gamma),
        ]
        return LogEntry(iteration, payoffs, np.stack(bias))

    for _ in range(config.critic_warmup):
        side = one_side(play(env, both, config.batch_size, rng), 0, player)
        player.update_critic(side.inputs, side.rewards)
    for iteration in range(config.iterations):
        if iteration % past_agents.config.update_every == 0:
            past_agents.add(player)
        if iteration % config.log_every == 0:
            yield log(iteration)
        opponents = past_agents.draw_opponents(player, config.batch_size, rng)
        batch = play(env, [both[0], opponents.agent], config.batch_size, rng)
        self_play_step(player, opponents, batch, weights_fn)
    yield log(config.iterations)
