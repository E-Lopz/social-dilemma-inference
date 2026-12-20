"""A learning-game policy played in the env pays what the exact backup says."""

import numpy as np
import pytest

from sdi.agents import FixedAgent
from sdi.agents.fixed import WSLS
from sdi.agents.state_agent import StateAgent
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.inference.learning_game import backward, learning_game, softmax
from sdi.training.rollout import play


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("memory", ["full", "last_count"])
def test_sampled_payoffs_match_the_exact_values(seat, memory):
    env = IteratedMatrixGame(
        prisoners_dilemma(2.0, -1.0, 3.0, 0.0), n_rounds=5, noise=0.1
    )
    game = learning_game(
        env, memory=memory, gamma=1.0, alpha=1e-12, eta=1.0, opponent=WSLS, floor=0.0
    )
    pi = softmax(np.random.default_rng(0).normal(size=game.phi0.shape) * 2)
    expected = backward(game, pi, softmax(game.phi0)).v[0]
    agents = [StateAgent(pi, game.next_state), FixedAgent(WSLS)]
    rewards = play(
        env, agents[:: 1 - 2 * seat], 20_000, np.random.default_rng(1)
    ).rewards
    totals = rewards.sum(axis=1)[:, :: 1 - 2 * seat]
    error = totals.std(axis=0) / np.sqrt(len(totals))
    assert np.all(np.abs(totals.mean(axis=0) - expected) < 4 * error)
