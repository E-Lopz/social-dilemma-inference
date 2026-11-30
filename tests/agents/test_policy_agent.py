"""The agent that plays a policy network."""

import numpy as np
import pytest
import torch

from sdi.agents.networks import TabularPolicy, gru_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma

# Arbitrary valid payoffs, not from any paper.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)


def test_reset_clears_the_memory():
    env = IteratedMatrixGame(PD, n_rounds=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        player = PolicyAgent(gru_networks(env, hidden_size=8)[0])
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
    broken = PolicyAgent(policy)
    with pytest.raises(ValueError):
        broken.act(np.zeros(3, dtype=int), np.random.default_rng(0))
