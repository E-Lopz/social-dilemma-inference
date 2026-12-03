"""The agent that plays a policy network."""

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from sdi.agents.networks import TabularPolicy, gru_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import START, CoinGame, IteratedMatrixGame, prisoners_dilemma

# Arbitrary valid payoffs, not from any paper.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)


class Recorder(nn.Module):
    """A uniform policy that keeps the inputs it was given."""

    def __init__(self, n_actions: int) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_actions))
        self.seen: list[Tensor] = []

    def forward(self, inputs: Tensor, state: None = None) -> tuple[Tensor, None]:
        self.seen.append(inputs)
        return self.logits.expand(len(inputs), 1, -1), None


@pytest.mark.parametrize(
    "env",
    [IteratedMatrixGame(PD, n_rounds=4), CoinGame(2, 3, n_rounds=4, penalty=2.0)],
    ids=["ipd", "coin-game"],
)
def test_the_policy_gets_one_encoded_round_per_episode(env):
    policy = Recorder(env.n_actions)
    agent = PolicyAgent(policy, env.encode)
    obs = np.random.default_rng(0).integers(env.n_states, size=6)
    agent.reset(len(obs))
    actions = agent.act(obs, np.random.default_rng(0))
    assert actions.shape == (6,)
    (inputs,) = policy.seen
    assert inputs.shape == (6, 1, *env.input_shape)
    np.testing.assert_array_equal(inputs[:, 0].numpy(), env.encode(obs))


def test_reset_clears_the_memory():
    env = IteratedMatrixGame(PD, n_rounds=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        networks = gru_networks(env, hidden_size=8)
    player = PolicyAgent(networks.policy, networks.encode)
    obs = np.full(1000, START)

    def first_actions():
        player.reset(len(obs))
        return player.act(obs, np.random.default_rng(0))

    fresh = first_actions()
    remembered = player.act(obs, np.random.default_rng(0))
    assert np.array_equal(first_actions(), fresh)
    assert not np.array_equal(remembered, fresh)  # without a reset, memory matters


def test_broken_policies_raise_an_error():
    policy = TabularPolicy(n_obs=5, n_actions=2, init_std=0.0)
    policy.table.data[:] = torch.nan
    broken = PolicyAgent(policy, encode=lambda obs: obs)
    with pytest.raises(ValueError):
        broken.act(np.zeros(3, dtype=int), np.random.default_rng(0))
