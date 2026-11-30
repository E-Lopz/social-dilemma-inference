"""Policies and critics: shapes, memory and inputs."""

from functools import partial

import numpy as np
import pytest
import torch

from sdi.agents.networks import (
    GRUNetwork,
    TabularCritic,
    TabularPolicy,
    gru_networks,
    observation_features,
    tabular_networks,
)
from sdi.envs import CoinGame, IteratedMatrixGame, prisoners_dilemma

# Arbitrary valid payoffs, not from any paper.
IPD = IteratedMatrixGame(prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5), n_rounds=4)
COIN = CoinGame(2, 2, n_rounds=3, penalty=2.0)
ENVS = pytest.mark.parametrize("env", [IPD, COIN], ids=["ipd", "coin-game"])
BUILDERS = pytest.mark.parametrize(
    "build",
    [partial(tabular_networks, init_std=1.0), partial(gru_networks, hidden_size=8)],
    ids=["tabular", "gru"],
)


@pytest.fixture(autouse=True)
def fixed_initial_weights():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        yield


def random_obs(env, batch_size=5):
    rng = np.random.default_rng(0)
    return torch.from_numpy(rng.integers(env.n_states, size=(batch_size, env.n_rounds)))


@ENVS
@BUILDERS
def test_output_shapes(env, build):
    policy, critic = build(env)
    obs = random_obs(env)
    logits, _ = policy(obs)
    assert logits.shape == (*obs.shape, env.n_actions)
    assert critic(obs).shape == obs.shape


@ENVS
@BUILDERS
def test_acting_one_round_at_a_time_matches_whole_episodes(env, build):
    policy, _ = build(env)
    obs = random_obs(env)
    state, rounds = None, []
    for t in range(env.n_rounds):
        logits, state = policy(obs[:, t : t + 1], state)
        rounds.append(logits)
    whole, _ = policy(obs)
    torch.testing.assert_close(torch.cat(rounds, dim=1), whole)


def test_gru_networks_depend_on_the_past_but_not_the_future():
    policy, critic = gru_networks(IPD, hidden_size=8)
    obs = random_obs(IPD)
    other = obs.clone()
    other[:, 1] = (other[:, 1] + 1) % IPD.n_states  # change only what round 1 saw
    for outputs, changed in [
        (policy(obs)[0], policy(other)[0]),
        (critic(obs)[..., None], critic(other)[..., None]),
    ]:
        torch.testing.assert_close(outputs[:, 0], changed[:, 0])
        for t in range(1, IPD.n_rounds):
            assert not torch.allclose(outputs[:, t], changed[:, t])


def test_gru_networks_apply_a_relu_before_the_gru():
    network = GRUNetwork(torch.eye(3), n_outputs=2, hidden_size=4)
    # Each observation gives the ReLU a different negative input, so it always
    # outputs 0 and the network cannot tell the observations apart.
    network.encoder.weight.data[:] = -torch.tensor([1.0, 2.0, 3.0])
    network.encoder.bias.data[:] = 0
    outputs, _ = network(torch.tensor([[0], [1], [2]]))
    torch.testing.assert_close(outputs[0], outputs[1])
    torch.testing.assert_close(outputs[0], outputs[2])


def test_tabular_policy_returns_its_rows():
    policy = TabularPolicy(n_obs=3, n_actions=2, init_std=0.0)
    policy.table.data = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    logits, _ = policy(torch.tensor([[2, 0]]))
    assert logits.tolist() == [[[5.0, 6.0], [1.0, 2.0]]]


def test_tabular_critic_has_one_row_per_round():
    critic = TabularCritic(n_rounds=2, n_obs=3)
    critic.table.data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert critic(torch.tensor([[2, 2], [0, 1]])).tolist() == [[3.0, 6.0], [1.0, 5.0]]


def test_tabular_gradients_are_the_same_every_time():
    """Also with several threads, for a batch big enough for PyTorch to use them."""
    env = IteratedMatrixGame(IPD.stage, n_rounds=16)
    policy, critic = tabular_networks(env, init_std=1.0)
    obs = random_obs(env, batch_size=4096)
    scale = torch.randn(*obs.shape, env.n_actions)

    def gradients():
        total = (policy(obs)[0] * scale).sum() + (critic(obs) * scale[..., 0]).sum()
        tables = [*policy.parameters(), *critic.parameters()]
        return torch.autograd.grad(total, tables)

    first = gradients()
    for _ in range(20):
        for grad, again in zip(first, gradients(), strict=True):
            assert torch.equal(grad, again)


def test_init_std_sets_the_initial_logits():
    assert torch.all(TabularPolicy(5, 2, init_std=0.0).table == 0)
    table = TabularPolicy(1000, 10, init_std=0.5).table
    assert table.std().item() == pytest.approx(0.5, rel=0.05)


def test_observation_features_are_one_hot_or_the_envs_encoding():
    torch.testing.assert_close(observation_features(IPD), torch.eye(5))
    features = observation_features(COIN)
    obs = np.random.default_rng(0).integers(COIN.n_states, size=20)
    expected = torch.from_numpy(COIN.encode(obs)).reshape(20, -1)
    torch.testing.assert_close(features[obs], expected)


def test_features_are_neither_trained_nor_saved():
    network = GRUNetwork(observation_features(IPD), n_outputs=2, hidden_size=8)
    assert "features" not in dict(network.named_parameters())
    assert "features" not in network.state_dict()
    assert "features" in dict(network.named_buffers())  # so .to(device) moves it
