"""Every game follows the shared interface."""

import numpy as np
import pytest

from sdi.envs import (
    CoinGame,
    Env,
    FiniteEnv,
    IteratedMatrixGame,
    MatrixGame,
    prisoners_dilemma,
)

# Arbitrary valid payoffs, not from any paper.
IPD = IteratedMatrixGame(prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5), n_rounds=4)
THREE_ACTIONS = IteratedMatrixGame(
    MatrixGame(payoffs=np.zeros((2, 3, 3)), action_names=("A", "B", "C")), n_rounds=4
)
GAMES = [IPD, THREE_ACTIONS, CoinGame(2, 3, n_rounds=4, penalty=2.0)]
EVERY_GAME = pytest.mark.parametrize("env", GAMES, ids=["ipd", "3-actions", "coin"])


@EVERY_GAME
def test_games_use_the_shared_interface(env):
    assert isinstance(env, FiniteEnv) and isinstance(env, Env)
    states = np.arange(env.n_states)
    for player in (0, 1):  # each player's view is a renumbering of the states
        assert sorted(env.observe(states, player)) == list(states)
    uniform = np.full((env.n_states, env.n_actions), 1 / env.n_actions)
    assert env.expected_returns(uniform, uniform, gamma=0.9).shape == (2,)


@EVERY_GAME
def test_playing_a_whole_episode(env):
    rng = np.random.default_rng(0)
    obs = env.reset(seed=0, batch_size=5)
    for t in range(env.n_rounds):
        assert obs.shape == (5, 2)
        assert obs.min() >= 0 and obs.max() < env.n_states
        actions = rng.integers(env.n_actions, size=(5, 2))
        obs, rewards, done, info = env.step(actions)
        assert rewards.shape == (5, 2) and isinstance(info, dict)
        assert done == (t == env.n_rounds - 1)


@EVERY_GAME
@pytest.mark.parametrize("leading", [(), (5,), (4, 3), (2, 3, 2)])
def test_encode_keeps_the_leading_axes(env, leading):
    obs = np.random.default_rng(0).integers(env.n_states, size=leading)
    encoded = env.encode(obs)
    assert encoded.shape == (*leading, *env.input_shape)
    assert encoded.dtype == np.float32


def test_matrix_games_encode_observations_as_one_hot():
    for env in (IPD, THREE_ACTIONS):
        np.testing.assert_array_equal(
            env.encode(np.arange(env.n_states)), np.eye(env.n_states)
        )
