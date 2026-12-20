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
from sdi.training import experiment, loop
from sdi.training.loop import (
    average_payoffs,
    critic_bias,
    learning_step,
    one_side,
    train,
)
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
    critic_loss="mse",
    critic_updates=1,
    batch_size=32,
    iterations=5,
    critic_warmup=2,
    log_every=2,
)


def make_players(env, build, config=SMALL, seed=0):
    return experiment.make_players(env, build, {}, config, seed, "cpu", 2)


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_learning_step_updates_critics_then_uses_both_advantages(build):
    env = IteratedMatrixGame(PD, n_rounds=4)
    players = make_players(env, build)
    agents = [PolicyAgent(player.policy, player.encode) for player in players]
    batch = play(env, agents, 32, np.random.default_rng(0))

    # What the players should see: advantages from critics that are already updated,
    # each on its own seat's data.
    reference = copy.deepcopy(players)
    sides = [one_side(batch, seat, player) for seat, player in enumerate(reference)]
    for player, side in zip(reference, sides, strict=True):
        player.update_critic(side.inputs, side.rewards)
    expected = [
        player.advantages(side.inputs, side.rewards)
        for player, side in zip(reference, sides, strict=True)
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
        player.update_actor(sides[i].inputs, sides[i].actions, weights)
        for ours, true in zip(
            players[i].policy.parameters(), player.policy.parameters(), strict=True
        ):
            torch.testing.assert_close(ours, true)


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_critics_take_all_their_updates_before_the_advantages(build):
    env = IteratedMatrixGame(PD, n_rounds=4)
    players = make_players(env, build, replace(SMALL, critic_updates=3))
    agents = [PolicyAgent(player.policy, player.encode) for player in players]
    batch = play(env, agents, 32, np.random.default_rng(0))

    reference = copy.deepcopy(players)
    sides = [one_side(batch, seat, player) for seat, player in enumerate(reference)]
    for player, side in zip(reference, sides, strict=True):
        for _ in range(3):
            player.update_critic(side.inputs, side.rewards)
    expected = [
        player.advantages(side.inputs, side.rewards)
        for player, side in zip(reference, sides, strict=True)
    ]

    seen = []

    def recorder(own, other, gamma):
        seen.append(own)
        return naive_weights(own, other, gamma)

    learning_step(players, batch, recorder)
    for own, true in zip(seen, expected, strict=True):
        torch.testing.assert_close(own, true)
    for player, true in zip(players, reference, strict=True):
        for ours, theirs in zip(
            player.critic.parameters(), true.critic.parameters(), strict=True
        ):
            torch.testing.assert_close(ours, theirs)


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_one_side_is_a_players_own_data_ready_for_its_networks(build, seat):
    env = IteratedMatrixGame(PD, n_rounds=4)
    player = make_players(env, build)[seat]
    rng = np.random.default_rng(0)
    batch = Rollout(
        obs=rng.integers(5, size=(3, 4, 2)),
        actions=rng.integers(2, size=(3, 4, 2)),
        executed=rng.integers(2, size=(3, 4, 2)),
        rewards=rng.normal(size=(3, 4, 2)),
    )
    side = one_side(batch, seat, player)
    expected = player.encode(batch.obs[:, :, seat])
    np.testing.assert_array_equal(side.inputs.numpy(), expected)
    np.testing.assert_array_equal(side.actions.numpy(), batch.actions[:, :, seat])
    np.testing.assert_allclose(side.rewards.numpy(), batch.rewards[:, :, seat])
    assert side.rewards.dtype == torch.float32


def test_critic_warmup_only_updates_each_critic_on_its_players_side():
    env = IteratedMatrixGame(PD, n_rounds=3)
    config = replace(SMALL, iterations=0, critic_warmup=3)
    players = make_players(env, BUILDERS["gru"], config)
    reference = copy.deepcopy(players)

    # The policies stay the same, so the same seed gives the same episodes.
    rng = np.random.default_rng(0)
    for _ in range(config.critic_warmup):
        agents = [PolicyAgent(player.policy, player.encode) for player in reference]
        batch = play(env, agents, config.batch_size, rng)
        for seat, player in enumerate(reference):
            side = one_side(batch, seat, player)
            player.update_critic(side.inputs, side.rewards)

    policies = [copy.deepcopy(player.policy.state_dict()) for player in players]
    list(train(env, players, config, np.random.default_rng(0)))
    for player, policy, expected in zip(players, policies, reference, strict=True):
        for name, value in player.policy.state_dict().items():
            assert torch.equal(value, policy[name])
        for name, value in player.critic.state_dict().items():
            torch.testing.assert_close(value, expected.critic.state_dict()[name])


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_training_is_reproducible_and_logs_on_schedule(build):
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)

    def run(seed):
        players = make_players(env, build, seed=seed)
        logs = list(train(env, players, SMALL, np.random.default_rng(seed)))
        return [entry.iteration for entry in logs], np.array(
            [entry.payoffs for entry in logs]
        )

    iterations, payoffs = run(0)
    assert iterations == [0, 2, 4, 5]
    assert payoffs.shape == (4, 2)
    np.testing.assert_array_equal(payoffs, run(0)[1])
    assert not np.array_equal(payoffs, run(1)[1])


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_log_entries_come_from_the_latest_batch_and_the_current_critics(
    build, monkeypatch
):
    env = IteratedMatrixGame(PD, n_rounds=4)
    players = make_players(env, build)
    batches = []

    def spy(env, agents, batch_size, rng):
        batches.append(play(env, agents, batch_size, rng))
        return batches[-1]

    monkeypatch.setattr(loop, "play", spy)
    played = []
    # The loop pauses at each entry, before the players learn from that batch.
    for entry in train(env, players, SMALL, np.random.default_rng(0)):
        played.append(len(batches))
        expected = []
        for seat, player in enumerate(players):
            side = one_side(batches[-1], seat, player)
            with torch.no_grad():
                values = player.critic(side.inputs)
            expected.append(critic_bias(values, side.rewards, SMALL.gamma))
        np.testing.assert_array_equal(entry.critic_bias, np.stack(expected))
        np.testing.assert_array_equal(entry.payoffs, average_payoffs(batches[-1]))
    # Two warm-up batches, then the batches of iterations 0, 2 and 4, and a new one
    # after the last iteration.
    assert played == [3, 5, 7, 8]


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_logging_does_not_change_the_training(build):
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)

    def final_parameters(log_every):
        config = replace(SMALL, log_every=log_every)
        players = make_players(env, build, config)
        list(train(env, players, config, np.random.default_rng(0)))
        return [
            parameter
            for player in players
            for parameter in [*player.policy.parameters(), *player.critic.parameters()]
        ]

    for often, rarely in zip(final_parameters(1), final_parameters(100), strict=True):
        assert torch.equal(often, rarely)


def test_critic_bias_is_the_values_minus_the_discounted_returns():
    rewards = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 4.0]])
    values = torch.tensor([[3.0, 3.0, 3.0], [1.0, 2.0, 3.0]])
    # With gamma 0.5, the returns from each round are 2.75, 3.5 and 3 in the first
    # episode, and 1, 2 and 4 in the second.
    bias = critic_bias(values, rewards, gamma=0.5)
    np.testing.assert_allclose(bias, [(0.25 + 0) / 2, (-0.5 + 0) / 2, (0 - 1) / 2])


def test_average_payoffs_are_per_player_and_per_round():
    empty = np.zeros((2, 3, 2), dtype=int)
    rewards = np.zeros((2, 3, 2))
    rewards[..., 0] = 1.0
    rewards[0, :, 1] = 4.0
    payoffs = average_payoffs(Rollout(empty, empty, empty, rewards))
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
        critic_loss="mse",
        critic_updates=1,
        batch_size=512,
        iterations=150,
        critic_warmup=50,
        log_every=150,
    )
    players = make_players(env, partial(tabular_networks, init_std=0.0), config)
    logs = list(train(env, players, config, np.random.default_rng(0), weights_fn))
    assert logs[-1].payoffs == pytest.approx([expected, expected], abs=0.1)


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
        critic_loss="mse",
        critic_updates=1,
        batch_size=1024,
        iterations=250,
        critic_warmup=50,
        log_every=250,
    )
    players = make_players(env, partial(gru_networks, hidden_size=16), config)
    rng = np.random.default_rng(0)
    list(train(env, players, config, rng))
    agents = [PolicyAgent(player.policy, player.encode) for player in players]
    final = play(env, agents, 10_000, rng)
    cooperation = (final.actions == 0).mean(axis=0)  # (T, 2)
    expected = 1 / (1 + np.exp(1 / 0.5))
    np.testing.assert_allclose(cooperation, expected, atol=0.05, rtol=0)
