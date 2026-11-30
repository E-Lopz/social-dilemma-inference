"""Training two players together.

Each player is an ``ActorCritic``, with its own policy and critic. ``learning_step``
follows the order of Algorithm 1 in J. A. Duque et al., "Advantage Alignment
Algorithms", arXiv:2406.14662v3: update both critics, then estimate both players'
advantages, then update both policies.
"""

from collections.abc import Iterator, Sequence

import numpy as np

from sdi.agents.actor_critic import ActorCritic, TrainConfig, WeightsFn, naive_weights
from sdi.agents.networks import Env
from sdi.agents.policy_agent import PolicyAgent
from sdi.training.rollout import Rollout, play


def update_critics(players: Sequence[ActorCritic], batch: Rollout) -> None:
    """One critic update for each player."""
    for i, player in enumerate(players):
        player.update_critic(batch.obs[..., i], batch.rewards[..., i])


def learning_step(
    players: Sequence[ActorCritic], batch: Rollout, weights_fn: WeightsFn
) -> None:
    """One iteration of Algorithm 1 for both players, in place.

    Each step finishes for both players before the next one starts, so neither
    player's update uses the other's new policy or an old critic.
    """
    update_critics(players, batch)
    advantages = [
        player.advantages(batch.obs[..., i], batch.rewards[..., i])
        for i, player in enumerate(players)
    ]
    for i, player in enumerate(players):
        weights = weights_fn(advantages[i], advantages[1 - i], player.config.gamma)
        player.update_actor(batch.obs[..., i], batch.actions[..., i], weights)


def train(
    env: Env,
    players: Sequence[ActorCritic],
    config: TrainConfig,
    rng: np.random.Generator,
    weights_fn: WeightsFn = naive_weights,
) -> Iterator[tuple[int, np.ndarray]]:
    """Train two players against each other, in place.

    Every update uses a new batch of episodes. This is a generator: it only trains
    while you loop over it.

    Yields:
        ``(iteration, payoffs)`` every ``log_every`` iterations and after the last one.
        ``iteration`` counts learning steps so far, and ``payoffs[i]`` is player
        ``i``'s average payoff per round, undiscounted, in a batch played by the
        current policies.
    """
    device = next(players[0].policy.parameters()).device
    agents = [PolicyAgent(player.policy) for player in players]

    def new_batch() -> Rollout:
        batch = play(env, agents, config.batch_size, rng)
        return Rollout(
            batch.obs.to(device), batch.actions.to(device), batch.rewards.to(device)
        )

    for _ in range(config.critic_warmup):
        update_critics(players, new_batch())
    for iteration in range(config.iterations):
        batch = new_batch()
        if iteration % config.log_every == 0:
            yield iteration, average_payoffs(batch)
        learning_step(players, batch, weights_fn)
    yield config.iterations, average_payoffs(new_batch())


def average_payoffs(batch: Rollout) -> np.ndarray:
    """Each player's average payoff per round, undiscounted, shape ``(2,)``."""
    return batch.rewards.mean(dim=(0, 1)).cpu().numpy()
