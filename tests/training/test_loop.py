"""The training loop: the order of updates, logging and what players learn."""

import copy
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from sdi.agents.actor_critic import TrainConfig, naive_weights
from sdi.agents.networks import gru_networks, tabular_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.training import experiment
from sdi.training.loop import average_payoffs, learning_step, train
from sdi.training.rollout import Rollout, play

# Arbitrary valid payoffs, not from any paper.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
BUILDERS = {
    "tabular": partial(tabular_networks, init_std=1.0),
    "gru": partial(gru_networks, hidden_size=8),
}
SMALL = TrainConfig(
    gamma=0.9,
    gae_lambda=0.5,
    actor_lr=0.01,
    critic_lr=0.02,
    entropy_coef=0.1,
    target_ema=0.9,
    batch_size=32,
    iterations=5,
    critic_warmup=2,
    log_every=2,
)


def make_players(env, build, config=SMALL, seed=0):
    return experiment.make_players(env, build, {}, config, seed, "cpu")


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_learning_step_updates_critics_then_uses_both_advantages(build):
    env = IteratedMatrixGame(PD, n_rounds=4)
    players = make_players(env, build)
    agents = [PolicyAgent(player.policy) for player in players]
    batch = play(env, agents, 32, np.random.default_rng(0))

    # What the players should see: advantages from critics that are already updated,
    # each on its own seat's data.
    reference = copy.deepcopy(players)
    for i, player in enumerate(reference):
        player.update_critic(batch.obs[..., i], batch.rewards[..., i])
    expected = [
        player.advantages(batch.obs[..., i], batch.rewards[..., i])
        for i, player in enumerate(reference)
    ]

    calls = []

    def recorder(own, other, gamma):
        calls.append((own, other, gamma))
        return naive_weights(own, other, gamma)

    learning_step(players, batch, recorder)
    assert len(calls) == 2
    for i, (own, other, gamma) in enumerate(calls):
        torch.testing.assert_close(own, expected[i])
        torch.testing.assert_close(other, expected[1 - i])
        assert gamma == SMALL.gamma

    # Then each policy takes one step on its own loss.
    for i, player in enumerate(reference):
        weights = naive_weights(expected[i], expected[1 - i], SMALL.gamma)
        player.update_actor(batch.obs[..., i], batch.actions[..., i], weights)
        for ours, true in zip(
            players[i].policy.parameters(), player.policy.parameters(), strict=True
        ):
            torch.testing.assert_close(ours, true)


def test_critic_warmup_leaves_the_policies_alone():
    env = IteratedMatrixGame(PD, n_rounds=3)
    config = replace(SMALL, iterations=0, critic_warmup=3)
    players = make_players(env, BUILDERS["gru"], config)
    policies = [copy.deepcopy(p.policy.state_dict()) for p in players]
    critics = [copy.deepcopy(p.critic.state_dict()) for p in players]
    list(train(env, players, config, np.random.default_rng(0)))
    for player, policy, critic in zip(players, policies, critics, strict=True):
        for name, value in player.policy.state_dict().items():
            assert torch.equal(value, policy[name])
        assert any(
            not torch.equal(value, critic[name])
            for name, value in player.critic.state_dict().items()
        )


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_training_is_reproducible_and_logs_on_schedule(build):
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)

    def run(seed):
        players = make_players(env, build, seed=seed)
        logs = list(train(env, players, SMALL, np.random.default_rng(seed)))
        return [i for i, _ in logs], np.array([payoffs for _, payoffs in logs])

    iterations, payoffs = run(0)
    assert iterations == [0, 2, 4, 5]
    assert payoffs.shape == (4, 2)
    np.testing.assert_array_equal(payoffs, run(0)[1])
    assert not np.array_equal(payoffs, run(1)[1])


def test_average_payoffs_are_per_player_and_per_round():
    empty = torch.zeros(2, 3, 2, dtype=torch.int64)
    rewards = torch.zeros(2, 3, 2)
    rewards[..., 0] = 1.0
    rewards[0, :, 1] = 4.0
    payoffs = average_payoffs(Rollout(empty, empty, rewards))
    assert payoffs.tolist() == [1.0, 2.0]


def prosocial_weights(own, other, gamma):
    """Maximise the sum of both players' returns."""
    return naive_weights(own + other, other, gamma)


@pytest.mark.parametrize(
    ("weights_fn", "expected"),
    [(naive_weights, -2.0), (prosocial_weights, -1.0)],
    ids=["naive-players-defect", "prosocial-players-cooperate"],
)
def test_the_weights_decide_what_players_learn(weights_fn, expected):
    # LOLA's IPD payoffs, as in configs/naive_tabular_ipd.yaml.
    env = IteratedMatrixGame(prisoners_dilemma(R=-1, S=-3, T=0, P=-2), n_rounds=8)
    config = TrainConfig(
        gamma=0.9,
        gae_lambda=0.0,
        actor_lr=0.05,
        critic_lr=0.2,
        entropy_coef=0.0,
        target_ema=0.0,
        batch_size=512,
        iterations=150,
        critic_warmup=50,
        log_every=150,
    )
    players = make_players(env, partial(tabular_networks, init_std=0.0), config)
    logs = list(train(env, players, config, np.random.default_rng(0), weights_fn))
    assert logs[-1][1] == pytest.approx([expected, expected], abs=0.1)


def test_entropy_bonus_gives_softmax_policies_in_every_round():
    """Naive GRU players learn the policy that the theory predicts, in every round.

    With LOLA's payoffs, defecting gains 1 whatever the other player does. If the
    players don't react to each other, the best policy with an entropy bonus of
    strength alpha has P(C) = 1 / (1 + exp(1 / alpha)) in every round. With an
    undiscounted bonus, P(C) would be 1 / (1 + exp(gamma^t / alpha)) instead: for
    gamma = alpha = 0.5, it would rise from 0.12 in round 0 to 0.44 in round 3.
    """
    env = IteratedMatrixGame(prisoners_dilemma(R=-1, S=-3, T=0, P=-2), n_rounds=4)
    config = TrainConfig(
        gamma=0.5,
        gae_lambda=0.0,
        actor_lr=0.003,
        critic_lr=0.01,
        entropy_coef=0.5,
        target_ema=0.0,
        batch_size=1024,
        iterations=250,
        critic_warmup=50,
        log_every=250,
    )
    players = make_players(env, partial(gru_networks, hidden_size=16), config)
    rng = np.random.default_rng(0)
    list(train(env, players, config, rng))
    agents = [PolicyAgent(player.policy) for player in players]
    final = play(env, agents, 10_000, rng)
    cooperation = (final.actions == 0).double().mean(dim=0)  # (T, 2)
    expected = torch.full_like(cooperation, 1 / (1 + np.exp(1 / 0.5)))
    torch.testing.assert_close(cooperation, expected, atol=0.05, rtol=0)
