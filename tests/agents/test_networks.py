"""Policies and critics: shapes, memory and inputs."""

from functools import partial

import numpy as np
import pytest
import torch

from sdi.agents.networks import (
    GRUCritic,
    GRUNetwork,
    TabularCritic,
    TabularPolicy,
    gru_networks,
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
    return rng.integers(env.n_states, size=(batch_size, env.n_rounds))


@ENVS
def test_tables_use_observation_numbers_and_grus_use_the_envs_encoding(env):
    obs = random_obs(env)
    tabular = tabular_networks(env, init_std=1.0)
    np.testing.assert_array_equal(tabular.encode(obs), obs)
    gru = gru_networks(env, hidden_size=8)
    np.testing.assert_array_equal(gru.encode(obs), env.encode(obs))


@ENVS
@BUILDERS
def test_output_shapes(env, build):
    networks = build(env)
    obs = random_obs(env)
    inputs = torch.as_tensor(networks.encode(obs))
    logits, _ = networks.policy(inputs)
    assert logits.shape == (*obs.shape, env.n_actions)
    assert networks.critic(inputs).shape == obs.shape


@ENVS
@BUILDERS
def test_acting_one_round_at_a_time_matches_whole_episodes(env, build):
    networks = build(env)
    inputs = torch.as_tensor(networks.encode(random_obs(env)))
    state, rounds = None, []
    for t in range(env.n_rounds):
        logits, state = networks.policy(inputs[:, t : t + 1], state)
        rounds.append(logits)
    whole, _ = networks.policy(inputs)
    torch.testing.assert_close(torch.cat(rounds, dim=1), whole)


@ENVS
def test_gru_networks_depend_on_the_past_but_not_the_future(env):
    networks = gru_networks(env, hidden_size=8)
    inputs = torch.as_tensor(networks.encode(random_obs(env)))
    other = inputs.clone()
    other[:, 1] = 1 - other[:, 1]  # change only what round 1 saw
    for outputs, changed in [
        (networks.policy(inputs)[0], networks.policy(other)[0]),
        (networks.critic(inputs)[..., None], networks.critic(other)[..., None]),
    ]:
        torch.testing.assert_close(outputs[:, 0], changed[:, 0])
        for t in range(1, env.n_rounds):
            assert not torch.allclose(outputs[:, t], changed[:, t])


@ENVS
def test_gru_policy_and_critic_are_separate_networks_of_the_given_size(env):
    networks = gru_networks(env, hidden_size=8)
    inputs = int(np.prod(env.input_shape))
    for network, prefix, n_inputs, outputs in [
        (networks.policy, "", inputs, env.n_actions),
        (networks.critic, "network.", inputs + 1, 1),  # and the round number
    ]:
        shapes = {name: tuple(p.shape) for name, p in network.named_parameters()}
        assert shapes[f"{prefix}input_layer.1.weight"] == (8, n_inputs)
        assert shapes[f"{prefix}gru.weight_hh_l0"] == (3 * 8, 8)
        assert shapes[f"{prefix}head.weight"] == (outputs, 8)
    policy_ids = {id(p) for p in networks.policy.parameters()}
    assert policy_ids.isdisjoint(id(p) for p in networks.critic.parameters())


def test_gru_critic_also_sees_the_round_number():
    critic = GRUCritic(input_shape=(2, 3), hidden_size=4)
    inputs = torch.rand(5, 4, 2, 3)
    rounds = torch.arange(4.0).expand(5, 4)[..., None]
    expected, _ = critic.network(torch.cat([inputs.flatten(start_dim=2), rounds], -1))
    torch.testing.assert_close(critic(inputs), expected.squeeze(-1))


def test_gru_networks_apply_a_relu_before_the_gru():
    network = GRUNetwork(input_shape=(3,), n_outputs=2, hidden_size=4)
    # Each one-hot input gives the ReLU a different negative number, so it always
    # outputs 0 and the network cannot tell the inputs apart.
    parameters = dict(network.named_parameters())
    parameters["input_layer.1.weight"].data[:] = -torch.tensor([1.0, 2.0, 3.0])
    parameters["input_layer.1.bias"].data[:] = 0
    outputs, _ = network(torch.eye(3)[:, None])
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


def test_init_std_sets_the_initial_logits():
    assert torch.all(TabularPolicy(5, 2, init_std=0.0).table == 0)
    table = TabularPolicy(1000, 10, init_std=0.5).table
    assert table.std().item() == pytest.approx(0.5, rel=0.05)
