"""Training one learner against a partner that never changes.

``sdi.training.loop.train`` trains two ``ActorCritic`` players together. ``train_against``
trains only the learner (seat 0). The partner (seat 1) can be any ``Agent``: a fixed
strategy, a Bayesian theory-of-mind agent, a frozen policy. It mirrors ``train`` step by
step, in the order of Algorithm 1 of J. A. Duque et al., "Advantage Alignment
Algorithms", arXiv:2406.14662v3: update the critics, estimate advantages, update the
learner's policy.
"""

from collections.abc import Iterator

import numpy as np
import torch

from sdi.agents.actor_critic import ActorCritic, TrainConfig, WeightsFn, naive_weights
from sdi.agents.policy_agent import Agent, PolicyAgent
from sdi.envs import Env
from sdi.training.loop import LogEntry, average_payoffs, critic_bias, one_side
from sdi.training.rollout import Rollout, play


def train_against(
    env: Env,
    learner: ActorCritic,
    partner: Agent,
    config: TrainConfig,
    rng: np.random.Generator,
    weights_fn: WeightsFn = naive_weights,
    partner_critic: ActorCritic | None = None,
) -> Iterator[LogEntry]:
    """Train ``learner`` (seat 0) in place against ``partner`` (seat 1), which never
    changes. This is a generator: it only trains while you loop over it.

    Each iteration plays a new batch, then the learner's weights are

        w = weights_fn(A_own, A_partner, learner.config.gamma),

    and the learner takes one policy step on them. Everything else is as in
    ``loop.train``: warm-up, logging every ``config.log_every`` iterations, and a last
    entry after the final iteration. Each critic takes its own
    ``.config.critic_updates`` steps per iteration.

    AdAlign's weights multiply the learner's advantages by the partner's, so they need
    ``partner_critic``. Without one, the partner's advantages are zeros and AdAlign
    reduces to the naive policy gradient. ``partner_critic``'s critic is trained on the
    partner's side of the batches, but its policy is never updated. A memory-1 tabular
    ``partner_critic`` cannot represent the values of a history-dependent partner
    exactly, so its advantages are only approximate.

    Args:
        env: the game.
        learner: the player that learns.
        partner: plays seat 1.
        config: batch size, iterations, warm-up and log schedule.
        rng: the only source of randomness.
        weights_fn: the learner's weights, as in ``loop.train``.
        partner_critic: an ``ActorCritic`` whose critic estimates the partner's
            advantages, or ``None``.

    Yields:
        A ``LogEntry`` as in ``loop.train``. ``critic_bias[1]`` is ``partner_critic``'s
        bias, or NaN if there is none.
    """
    agents = [PolicyAgent(learner.policy, learner.encode), partner]

    def log(iteration: int, batch: Rollout) -> LogEntry:
        n_rounds = batch.rewards.shape[1]
        biases = []
        for player in (learner, partner_critic):
            if player is None:
                biases.append(np.full(n_rounds, np.nan))
                continue
            seat = 0 if player is learner else 1
            side = one_side(batch, seat, player)
            with torch.no_grad():
                values = player.critic(side.inputs)
            biases.append(critic_bias(values, side.rewards, player.config.gamma))
        return LogEntry(iteration, average_payoffs(batch), np.stack(biases))

    critics = [(0, learner)]
    if partner_critic is not None:
        critics.append((1, partner_critic))

    for _ in range(config.critic_warmup):
        batch = play(env, agents, config.batch_size, rng)
        for seat, player in critics:
            side = one_side(batch, seat, player)
            player.update_critic(side.inputs, side.rewards)
    for iteration in range(config.iterations):
        batch = play(env, agents, config.batch_size, rng)
        if iteration % config.log_every == 0:
            yield log(iteration, batch)
        sides = {seat: one_side(batch, seat, player) for seat, player in critics}
        for seat, player in critics:
            for _ in range(player.config.critic_updates):
                player.update_critic(sides[seat].inputs, sides[seat].rewards)
        own = learner.advantages(sides[0].inputs, sides[0].rewards)
        if partner_critic is None:
            other = torch.zeros_like(own)
        else:
            other = partner_critic.advantages(sides[1].inputs, sides[1].rewards)
        weights = weights_fn(own, other, learner.config.gamma)
        learner.update_actor(sides[0].inputs, sides[0].actions, weights)
    yield log(config.iterations, play(env, agents, config.batch_size, rng))
