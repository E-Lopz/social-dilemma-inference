"""Several agents that share one seat."""

import numpy as np
import pytest
import torch

from sdi.agents.networks import gru_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.agents.population import PopulationAgent
from sdi.envs import IteratedMatrixGame, prisoners_dilemma

# Arbitrary valid payoffs, not from any paper.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)


class Constant:
    """Always plays the same action, and keeps what it was given."""

    def __init__(self, action):
        self.action = action
        self.seen = []

    def reset(self, batch_size):
        self.batch_size = batch_size

    def act(self, obs, rng):
        self.seen.append(obs)
        return np.full(len(obs), self.action)


def test_each_agent_plays_its_own_block():
    agents = [Constant(7), Constant(8), Constant(9)]
    population = PopulationAgent(agents, sizes=[1, 3, 2])
    population.reset(6)
    assert [agent.batch_size for agent in agents] == [1, 3, 2]
    obs = np.array([10, 20, 30, 40, 50, 60])
    actions = population.act(obs, np.random.default_rng(0))
    assert actions.tolist() == [7, 8, 8, 8, 9, 9]
    seen = [agent.seen[0].tolist() for agent in agents]
    assert seen == [[10], [20, 30, 40], [50, 60]]


def test_each_agent_remembers_its_own_episodes():
    env = IteratedMatrixGame(PD, n_rounds=3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        networks = [gru_networks(env, hidden_size=8) for _ in range(2)]

    def make_agents():
        return [PolicyAgent(player.policy, player.encode) for player in networks]

    obs = np.random.default_rng(1).integers(env.n_states, size=(3, 500))
    population = PopulationAgent(make_agents(), sizes=[200, 300])
    population.reset(500)
    rng = np.random.default_rng(2)
    shared = [population.act(obs[t], rng) for t in range(3)]

    first, second = make_agents()
    first.reset(200)
    second.reset(300)
    rng = np.random.default_rng(2)
    for t in range(3):
        alone = [first.act(obs[t, :200], rng), second.act(obs[t, 200:], rng)]
        np.testing.assert_array_equal(shared[t], np.concatenate(alone))


def test_sizes_must_match_the_agents_and_the_batch():
    with pytest.raises(ValueError, match="1 agents but 2 sizes"):
        PopulationAgent([Constant(0)], sizes=[1, 2])
    with pytest.raises(ValueError, match="3 episodes, not 4"):
        PopulationAgent([Constant(0), Constant(1)], sizes=[1, 2]).reset(4)
