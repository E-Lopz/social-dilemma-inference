"""Playing every possible episode of a short game, and training on all of them.

Every episode counts as much as its probability, so values and gradients are exact. They
need no sampling and no critic, and they work for any policy, including GRUs. But this
only works for short games without noise: if each player has A actions, T rounds have
A^(2T) episodes. For the IPD, that is 4096 for 6 rounds and 4 billion for 16.

This is the ground truth for AdAlign on sampled episodes (``loop.py``).
"""

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical

from sdi.agents.adalign import exact_values, shaping_objective
from sdi.agents.networks import Networks
from sdi.envs import IteratedMatrixGame
from sdi.training.rollout import Rollout, play

MAX_EPISODES = 4**8


class _Scripted:
    """Plays given actions, ``actions[b, t]``, whatever it observes."""

    def __init__(self, actions: np.ndarray) -> None:
        self.actions = actions
        self.round = 0

    def reset(self, batch_size: int) -> None:
        self.round = 0

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        actions = self.actions[:, self.round]
        self.round += 1
        return actions


def every_episode(env: IteratedMatrixGame) -> Rollout:
    """Play every possible episode of a short game without noise, once each.

    The episodes are sorted by their joint actions: round 0's first, then round 1's, and
    so on. Within a round, player 1's action changes fastest. So with K joint actions
    per round, the episodes that share their first t rounds are ``K ** (T - t)``
    neighbours.

    Raises:
        ValueError: if the game has noise, or more than ``MAX_EPISODES`` episodes.
    """
    if env.noise > 0:
        raise ValueError("with noise, the actions do not decide the whole episode")
    n_episodes = env.n_actions ** (2 * env.n_rounds)
    if n_episodes > MAX_EPISODES:
        raise ValueError(f"{n_episodes} episodes are too many (max {MAX_EPISODES})")
    choices = itertools.product(range(env.n_actions), repeat=2 * env.n_rounds)
    actions = np.array(list(choices)).reshape(n_episodes, env.n_rounds, 2)
    agents = [_Scripted(actions[:, :, seat]) for seat in range(2)]
    # Nothing is random here, but ``play`` always needs a generator.
    return play(env, agents, n_episodes, np.random.default_rng(0))


def episode_log_probs(players: Sequence[Networks], batch: Rollout) -> Tensor:
    """The log-probability of each player's action in each round of each episode:

        log pi_i(a[n, t, i] | h[n, t, i]),

    where h[n, t, i] is what player ``i`` has seen by round ``t``. Gradients flow back
    to the policies' parameters. Shape ``(N, T, 2)``, on the CPU.
    """
    columns = []
    for seat, player in enumerate(players):
        inputs = torch.as_tensor(player.encode(batch.obs[:, :, seat]))
        logits, _ = player.policy(inputs)
        actions = torch.as_tensor(batch.actions[:, :, seat])
        columns.append(Categorical(logits=logits).log_prob(actions))
    return torch.stack(columns, dim=-1)


@dataclass(frozen=True)
class ExactConfig:
    """Settings for ``train_exact``.

    Attributes:
        gamma: discount factor.
        beta: weight of the opponent-shaping term. With 0, the players are naive.
        lr: Adam learning rate.
        iterations: number of learning steps.
        log_every: iterations between log entries.
    """

    gamma: float
    beta: float
    lr: float
    iterations: int
    log_every: int


def train_exact(
    env: IteratedMatrixGame, players: Sequence[Networks], config: ExactConfig
) -> Iterator[tuple[int, np.ndarray]]:
    """Train two players with AdAlign's exact gradients, in place.

    In every iteration, each player takes one Adam step to increase

        V^i(h_0) + beta * shaping_objective^i,

    which is its exact expected return plus the opponent-shaping term. Both players'
    gradients come from the policies at the start of the iteration. The players need
    separate networks, on the CPU, and their critics are not used.

    This is a generator: it only trains while you loop over it.

    Yields:
        ``(iteration, payoffs)`` every ``log_every`` iterations and after the last one,
        as in ``loop.train``. Here, the average payoffs per round are exact.
    """
    batch = every_episode(env)
    rewards = torch.as_tensor(batch.rewards, dtype=torch.float32)
    n_joint = env.n_actions**2
    optimizers = [
        torch.optim.Adam(player.policy.parameters(), config.lr) for player in players
    ]

    def average_payoffs(log_probs: Tensor) -> np.ndarray:
        probs = log_probs.detach().sum(dim=(1, 2)).exp()
        return torch.einsum("n,nti->i", probs, rewards).numpy() / env.n_rounds

    for iteration in range(config.iterations):
        log_probs = episode_log_probs(players, batch)
        if iteration % config.log_every == 0:
            yield iteration, average_payoffs(log_probs)
        values, _ = exact_values(log_probs, rewards, config.gamma, n_joint)
        for i, (player, optimizer) in enumerate(zip(players, optimizers, strict=True)):
            shaping = shaping_objective(log_probs, rewards, config.gamma, n_joint, i)
            objective = values[0, 0, i] + config.beta * shaping
            optimizer.zero_grad()
            parameters = list(player.policy.parameters())
            (-objective).backward(inputs=parameters, retain_graph=True)
        for optimizer in optimizers:
            optimizer.step()
    yield config.iterations, average_payoffs(episode_log_probs(players, batch))
