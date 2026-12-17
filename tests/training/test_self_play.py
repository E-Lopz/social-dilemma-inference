"""Self-play against a replay buffer of past agents."""

import copy
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from sdi.agents.actor_critic import TrainConfig, gae, naive_weights
from sdi.agents.networks import gru_networks, tabular_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.agents.population import PopulationAgent
from sdi.envs import COOPERATE as C
from sdi.envs import DEFECT as D
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.training import experiment, self_play
from sdi.training.loop import average_payoffs, critic_bias, one_side
from sdi.training.rollout import play
from sdi.training.self_play import (
    PastAgents,
    SelfPlayConfig,
    self_play_step,
    train_self_play,
)

# Arbitrary valid payoffs, not from any paper.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
BUILDERS = {
    "tabular": partial(tabular_networks, init_std=1.0),
    "gru": partial(gru_networks, hidden_size=8),
}
BOTH = pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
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


def settings(**changes):
    defaults = SelfPlayConfig(
        capacity=10, update_every=1, n_opponents=4, current_fraction=0.0
    )
    return replace(defaults, **changes)


def make_player(env, build, config=SMALL, seed=0):
    (player,) = experiment.make_players(env, build, {}, config, seed, "cpu", 1)
    return player


def randomise(player, seed):
    """Give the player new random parameters, and return copies of them."""
    generator = torch.Generator().manual_seed(seed)
    parameters = [*player.policy.parameters(), *player.critic.parameters()]
    for parameter in parameters:
        parameter.data.normal_(generator=generator)
    return [parameter.detach().clone() for parameter in parameters]


def loaded_parameters(opponents):
    """The parameters of every opponent, in order."""
    policies = [agent.policy for agent in opponents.agent.agents]
    return [
        [*policy.parameters(), *critic.parameters()]
        for policy, critic in zip(policies, opponents.critics, strict=True)
    ]


def same(first, second):
    return all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_settings_are_checked():
    for name in ("capacity", "update_every", "n_opponents"):
        with pytest.raises(ValueError, match=name):
            settings(**{name: 0})
    for fraction in (-0.1, 1.1):
        with pytest.raises(ValueError, match="current_fraction"):
            settings(current_fraction=fraction)
    assert settings(current_fraction=1.0).current_fraction == 1.0


@BOTH
def test_buffer_keeps_the_newest_agents_and_draws_them_evenly(build):
    env = IteratedMatrixGame(PD, n_rounds=2)
    player = make_player(env, build)
    past_agents = PastAgents(settings(capacity=3, n_opponents=900))
    versions = []
    for seed in range(5):
        versions.append(randomise(player, seed))
        past_agents.add(player)
    randomise(player, seed=99)  # saved agents must not change with the player
    assert len(past_agents.agents) == 3

    opponents = past_agents.draw_opponents(player, 1800, np.random.default_rng(0))
    loaded = loaded_parameters(opponents)
    assert len(loaded) == 3  # drawn many times, but loaded once each
    for parameters, version in zip(loaded, versions[2:], strict=True):
        assert same(parameters, version)
    assert sum(opponents.sizes) == 1800
    # Each of the 900 draws plays 2 episodes; allow 4 standard errors.
    draws = np.array(opponents.sizes) / 2
    assert np.all(np.abs(draws - 300) < 4 * np.sqrt(900 * (1 / 3) * (2 / 3)))


def test_every_episode_can_have_its_own_opponent():
    env = IteratedMatrixGame(PD, n_rounds=2)
    player = make_player(env, BUILDERS["tabular"])
    past_agents = PastAgents(settings(capacity=1000, n_opponents=32))
    for seed in range(1000):
        randomise(player, seed)
        past_agents.add(player)
    opponents = past_agents.draw_opponents(player, 32, np.random.default_rng(0))
    assert sum(opponents.sizes) == 32
    assert len(opponents.sizes) > 25  # almost no repeats among 32 draws from 1000


@pytest.mark.parametrize(
    ("fraction", "n_current"), [(0.0, 0), (0.3, 1), (0.5, 2), (1.0, 4)]
)
def test_current_fraction_of_the_opponents_is_the_current_agent(fraction, n_current):
    env = IteratedMatrixGame(PD, n_rounds=2)
    player = make_player(env, BUILDERS["gru"])
    past_agents = PastAgents(settings(current_fraction=fraction))
    old = randomise(player, seed=0)
    past_agents.add(player)
    current = randomise(player, seed=1)

    opponents = past_agents.draw_opponents(player, 32, np.random.default_rng(0))
    expected = [(old, 8 * (4 - n_current)), (current, 8 * n_current)]
    expected = [(version, size) for version, size in expected if size > 0]
    assert opponents.sizes == [size for _, size in expected]
    for parameters, (version, _) in zip(
        loaded_parameters(opponents), expected, strict=True
    ):
        assert same(parameters, version)


def test_opponents_must_divide_the_batch():
    env = IteratedMatrixGame(PD, n_rounds=2)
    player = make_player(env, BUILDERS["tabular"])
    past_agents = PastAgents(settings(n_opponents=5))
    past_agents.add(player)
    with pytest.raises(ValueError, match="must divide the batch size"):
        past_agents.draw_opponents(player, 32, np.random.default_rng(0))


def test_each_opponent_plays_its_own_policy_in_its_own_episodes():
    env = IteratedMatrixGame(PD, n_rounds=3)
    player = make_player(env, BUILDERS["tabular"])
    past_agents = PastAgents(settings(n_opponents=32))
    for action in (C, D):
        player.policy.table.data = torch.eye(2)[[action] * 5].log()
        past_agents.add(player)
    player.policy.table.data = torch.zeros(5, 2)

    opponents = past_agents.draw_opponents(player, 32, np.random.default_rng(0))
    learner = PolicyAgent(player.policy, player.encode)
    batch = play(env, [learner, opponents.agent], 32, np.random.default_rng(0))
    cooperators, defectors = opponents.sizes
    assert cooperators > 0 and defectors > 0
    assert np.all(batch.actions[:cooperators, :, 1] == C)
    assert np.all(batch.actions[cooperators:, :, 1] == D)


def play_against_past_agents(env, build):
    """A player, two past agents and a batch played between them."""
    player = make_player(env, build)
    past_agents = PastAgents(settings(n_opponents=32))
    for seed in range(2):
        randomise(player, seed)
        past_agents.add(player)
    randomise(player, seed=2)
    opponents = past_agents.draw_opponents(player, 32, np.random.default_rng(0))
    learner = PolicyAgent(player.policy, player.encode)
    batch = play(env, [learner, opponents.agent], 32, np.random.default_rng(1))
    return player, opponents, batch


@BOTH
def test_each_opponents_own_critic_estimates_its_side(build):
    env = IteratedMatrixGame(PD, n_rounds=4)
    player, opponents, batch = play_against_past_agents(env, build)
    side = one_side(batch, 1, player)
    expected, start = [], 0
    for critic, size in zip(opponents.critics, opponents.sizes, strict=True):
        episodes = slice(start, start + size)
        values = torch.zeros(size, env.n_rounds + 1)  # 0 after the last round
        values[:, :-1] = critic(side.inputs[episodes]).detach()
        rewards = side.rewards[episodes]
        expected.append(gae(rewards, values, SMALL.gamma, SMALL.gae_lambda))
        start += size
    advantages = opponents.advantages(side)
    torch.testing.assert_close(advantages, torch.cat(expected))
    current = player.advantages(side.inputs, side.rewards)
    assert not torch.allclose(advantages, current)  # not the learner's critic


@BOTH
def test_each_opponents_own_critic_gives_the_values_of_its_side(build):
    env = IteratedMatrixGame(PD, n_rounds=4)
    player, opponents, batch = play_against_past_agents(env, build)
    side = one_side(batch, 1, player)
    expected, start = [], 0
    with torch.no_grad():
        for critic, size in zip(opponents.critics, opponents.sizes, strict=True):
            expected.append(critic(side.inputs[start : start + size]))
            start += size
        current = player.critic(side.inputs)
    values = opponents.values(side)
    torch.testing.assert_close(values, torch.cat(expected))
    assert not torch.allclose(values, current)  # not the learner's critic


@BOTH
def test_the_learner_only_learns_from_its_own_side(build):
    env = IteratedMatrixGame(PD, n_rounds=4)
    player, opponents, batch = play_against_past_agents(env, build)
    before = [[p.clone() for p in ps] for ps in loaded_parameters(opponents)]

    # What should happen: the critic, then the advantages, then the policy.
    reference = copy.deepcopy(player)
    side = one_side(batch, 0, reference)
    reference.update_critic(side.inputs, side.rewards)
    own = reference.advantages(side.inputs, side.rewards)
    other = opponents.advantages(one_side(batch, 1, reference))
    reference.update_actor(
        side.inputs, side.actions, naive_weights(own, other, SMALL.gamma)
    )

    calls = []

    def recorder(own, other, gamma):
        calls.append((own, other, gamma))
        return naive_weights(own, other, gamma)

    self_play_step(player, opponents, batch, recorder)
    ((seen_own, seen_other, gamma),) = calls
    torch.testing.assert_close(seen_own, own)
    torch.testing.assert_close(seen_other, other)
    assert gamma == SMALL.gamma
    for network in ("policy", "critic", "target_critic"):
        ours, theirs = getattr(player, network), getattr(reference, network)
        for a, b in zip(ours.parameters(), theirs.parameters(), strict=True):
            torch.testing.assert_close(a, b)

    for parameters, old in zip(loaded_parameters(opponents), before, strict=True):
        assert same(parameters, old)
        assert not any(parameter.requires_grad for parameter in parameters)


@BOTH
def test_the_critic_takes_all_its_updates_before_the_advantages(build):
    env = IteratedMatrixGame(PD, n_rounds=4)
    player, opponents, batch = play_against_past_agents(env, build)
    player.config = replace(player.config, critic_updates=3)

    reference = copy.deepcopy(player)
    side = one_side(batch, 0, reference)
    for _ in range(3):
        reference.update_critic(side.inputs, side.rewards)
    own = reference.advantages(side.inputs, side.rewards)

    seen = []

    def recorder(own, other, gamma):
        seen.append(own)
        return naive_weights(own, other, gamma)

    self_play_step(player, opponents, batch, recorder)
    (seen_own,) = seen
    torch.testing.assert_close(seen_own, own)
    for a, b in zip(
        player.critic.parameters(), reference.critic.parameters(), strict=True
    ):
        torch.testing.assert_close(a, b)


def test_buffer_saves_the_agents_from_the_right_iterations():
    env = IteratedMatrixGame(PD, n_rounds=3)
    config = replace(SMALL, critic_warmup=0, log_every=1)
    player = make_player(env, BUILDERS["gru"], config)
    past_agents = PastAgents(settings(update_every=2))
    rng = np.random.default_rng(0)
    iterations, versions = [], []
    for entry in train_self_play(env, player, past_agents, config, rng):
        iterations.append(entry.iteration)
        versions.append(copy.deepcopy(player.policy.state_dict()))
    assert iterations == [0, 1, 2, 3, 4, 5]
    for t in range(config.iterations):  # every iteration changes the policy
        assert not same(versions[t].values(), versions[t + 1].values())

    saved = [agent.policy for agent in past_agents.agents]
    for policy, t in zip(saved, [0, 2, 4], strict=True):
        assert same(policy.values(), versions[t].values())


def test_logs_on_schedule():
    env = IteratedMatrixGame(PD, n_rounds=3)
    player = make_player(env, BUILDERS["gru"])
    past_agents = PastAgents(settings())
    logs = train_self_play(env, player, past_agents, SMALL, np.random.default_rng(0))
    assert [entry.iteration for entry in logs] == [0, 2, 4, 5]


def test_training_plays_past_agents_and_evaluation_plays_itself(monkeypatch):
    env = IteratedMatrixGame(PD, n_rounds=3)
    player = make_player(env, BUILDERS["gru"])
    config = replace(SMALL, iterations=3, log_every=100)
    matches = []

    def spy(env, agents, batch_size, rng):
        matches.append(agents)
        return play(env, agents, batch_size, rng)

    monkeypatch.setattr(self_play, "play", spy)
    past_agents = PastAgents(settings())
    list(train_self_play(env, player, past_agents, config, np.random.default_rng(0)))

    against_itself = [isinstance(seat1, PolicyAgent) for _, seat1 in matches]
    # Two warm-up batches, then a log entry (an evaluation, and a batch for the critics'
    # bias), three training batches, and a final log entry.
    assert against_itself == [True] * 3 + [False] * 4 + [True, False]
    for seat0, seat1 in matches:
        assert seat0 is not seat1
        assert isinstance(seat0, PolicyAgent) and seat0.policy is player.policy
        if isinstance(seat1, PolicyAgent):
            assert seat1.policy is player.policy
        else:
            assert isinstance(seat1, PopulationAgent)
            policies = [agent.policy for agent in seat1.agents]
            assert all(policy is not player.policy for policy in policies)


def spy_on_play(monkeypatch):
    """Record the agents and the batch of every episode that self-play plays."""
    matches = []

    def spy(env, agents, batch_size, rng):
        matches.append((agents, play(env, agents, batch_size, rng)))
        return matches[-1][1]

    monkeypatch.setattr(self_play, "play", spy)
    return matches


def bias_of(critics, batch, player, gamma):
    """``critic_bias`` of each seat's critic on its side of the batch."""
    bias = []
    for seat, critic in enumerate(critics):
        side = one_side(batch, seat, player)
        with torch.no_grad():
            bias.append(critic_bias(critic(side.inputs), side.rewards, gamma))
    return np.stack(bias)


def test_log_entries_measure_both_critics_against_past_agents(monkeypatch):
    env = IteratedMatrixGame(PD, n_rounds=3)
    config = replace(SMALL, iterations=3, log_every=1)
    player = make_player(env, BUILDERS["gru"], config)
    # The buffer holds one agent, which is replaced every other iteration. So at odd
    # iterations it is an older agent, with an older critic.
    past_agents = PastAgents(settings(capacity=1, update_every=2))
    matches = spy_on_play(monkeypatch)
    older = []
    # The loop pauses at each entry, right after it played the entry's batches.
    for entry in train_self_play(
        env, player, past_agents, config, np.random.default_rng(0)
    ):
        (evaluators, evaluation), (agents, batch) = matches[-2:]
        assert isinstance(evaluators[1], PolicyAgent)  # the player plays itself
        np.testing.assert_array_equal(entry.payoffs, average_payoffs(evaluation))

        assert isinstance(agents[1], PopulationAgent)  # the player plays a past agent
        (past,) = past_agents.agents
        past_critic = copy.deepcopy(player.critic)
        past_critic.load_state_dict(past.critic)
        expected = bias_of([player.critic, past_critic], batch, player, config.gamma)
        # Close, not equal: the buffer's critics are frozen, and a frozen GRU takes
        # another code path in PyTorch, which can round the last bit differently.
        np.testing.assert_allclose(entry.critic_bias, expected, rtol=1e-5, atol=1e-6)
        older.append(not same(past_critic.parameters(), player.critic.parameters()))
    assert older == [False, True, False, True]


def test_without_iterations_the_bias_is_measured_against_the_player_itself(
    monkeypatch,
):
    env = IteratedMatrixGame(PD, n_rounds=3)
    config = replace(SMALL, iterations=0)
    player = make_player(env, BUILDERS["gru"], config)
    matches = spy_on_play(monkeypatch)
    (entry,) = train_self_play(
        env, player, PastAgents(settings()), config, np.random.default_rng(0)
    )
    agents, batch = matches[-1]
    (opponent,) = agents[1].agents
    assert same(opponent.policy.parameters(), player.policy.parameters())
    expected = bias_of([player.critic, player.critic], batch, player, config.gamma)
    np.testing.assert_allclose(entry.critic_bias, expected, rtol=1e-5, atol=1e-6)


def test_warmup_only_updates_the_critic():
    env = IteratedMatrixGame(PD, n_rounds=3)
    config = replace(SMALL, iterations=0, critic_warmup=3)
    player = make_player(env, BUILDERS["gru"], config)
    reference = copy.deepcopy(player)

    # The policy stays the same, so the same seed gives the same episodes.
    rng = np.random.default_rng(0)
    twins = [PolicyAgent(reference.policy, reference.encode) for _ in range(2)]
    for _ in range(config.critic_warmup):
        side = one_side(play(env, twins, config.batch_size, rng), 0, reference)
        reference.update_critic(side.inputs, side.rewards)

    past_agents = PastAgents(settings())
    list(train_self_play(env, player, past_agents, config, np.random.default_rng(0)))
    assert len(past_agents.agents) == 0
    assert same(player.policy.parameters(), reference.policy.parameters())
    for a, b in zip(
        player.critic.parameters(), reference.critic.parameters(), strict=True
    ):
        torch.testing.assert_close(a, b)


def run(build, seed=0, **changes):
    """Train briefly, and return the final parameters and the logged payoffs."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    config = replace(SMALL, **changes)
    player = make_player(env, build, config, seed)
    past_agents = PastAgents(settings(current_fraction=0.25))
    rng = np.random.default_rng(seed)
    logs = list(train_self_play(env, player, past_agents, config, rng))
    parameters = [*player.policy.parameters(), *player.critic.parameters()]
    return parameters, np.array([entry.payoffs for entry in logs])


@BOTH
def test_training_is_reproducible(build):
    parameters, payoffs = run(build)
    parameters_again, payoffs_again = run(build)
    assert same(parameters, parameters_again)
    np.testing.assert_array_equal(payoffs, payoffs_again)
    assert not same(parameters, run(build, seed=1)[0])


@BOTH
def test_logging_does_not_change_the_training(build):
    often, _ = run(build, log_every=1)
    rarely, _ = run(build, log_every=100)
    assert same(often, rarely)


def prosocial_weights(own, other, gamma):
    """Maximise the sum of both players' returns."""
    return naive_weights(own + other, other, gamma)


@pytest.mark.parametrize(
    ("weights_fn", "expected"),
    [(naive_weights, -2.0), (prosocial_weights, -1.0)],
    ids=["naive-players-defect", "prosocial-players-cooperate"],
)
def test_the_weights_decide_what_the_player_learns(weights_fn, expected):
    # LOLA's IPD payoffs, as in configs/naive_rnn_ipd_self_play.yaml.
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
    player = make_player(env, partial(tabular_networks, init_std=0.0), config)
    past_agents = PastAgents(settings(capacity=1000, n_opponents=16))
    rng = np.random.default_rng(0)
    logs = list(train_self_play(env, player, past_agents, config, rng, weights_fn))
    assert logs[-1].payoffs == pytest.approx([expected, expected], abs=0.1)
