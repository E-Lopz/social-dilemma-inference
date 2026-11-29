"""Tests for the sparse tables.

The IPD, written in sparse form here in the test, is a second game with known exact
returns, so the sparse code is checked against it.
"""

import numpy as np
import pytest

from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.envs.tables import SparseTables, expected_returns, noise_kernel

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)


def random_policy(rng, n_obs=5, n_actions=2):
    return rng.dirichlet(np.ones(n_actions), size=n_obs)


def ipd_as_sparse(game):
    """The IPD in sparse form: after the executed joint action (e0, e1) the next
    state is certain, 1 + e0 * n + e1, and the payoff is payoffs[:, e0, e1]."""
    n, S = game.stage.n_actions, game.n_states
    e0, e1 = np.divmod(np.arange(n * n), n)
    next_state = (1 + e0 * n + e1).reshape(n, n)
    initial = np.zeros(S)
    initial[START] = 1.0
    return SparseTables(
        initial=initial,
        action_noise=noise_kernel(n, game.noise),
        next_states=np.broadcast_to(next_state[..., None], (S, n, n, 1)),
        next_probs=np.ones((S, n, n, 1)),
        rewards=np.broadcast_to(np.moveaxis(game.stage.payoffs, 0, -1), (S, n, n, 2)),
    )


@pytest.mark.parametrize("noise", [0.0, 0.2])
@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_expected_returns_match_the_ipd(noise, gamma):
    rng = np.random.default_rng(0)
    game = IteratedMatrixGame(PD, n_rounds=6, noise=noise)
    states = np.arange(game.n_states)
    pi0, pi1 = random_policy(rng), random_policy(rng)
    obs0, obs1 = game.observe(states, 0), game.observe(states, 1)
    tables = ipd_as_sparse(game)
    np.testing.assert_allclose(
        expected_returns(tables, pi0, pi1, obs0, obs1, game.n_rounds, gamma),
        game.expected_returns(pi0, pi1, gamma),
    )


def tiny_tables(next_states, next_probs):
    """Two states, two actions, no noise, no rewards; every row has these successors."""
    return SparseTables(
        initial=np.array([1.0, 0.0]),
        action_noise=noise_kernel(2, 0.0),
        next_states=np.broadcast_to(next_states, (2, 2, 2, len(next_states))),
        next_probs=np.broadcast_to(next_probs, (2, 2, 2, len(next_probs))),
        rewards=np.zeros((2, 2, 2, 2)),
    )


@pytest.mark.parametrize(
    ("next_states", "next_probs"),
    [([0, 1], [0.5, 0.6]), ([0, 2], [0.5, 0.5]), ([0, -1], [0.5, 0.5])],
    ids=["probs-do-not-sum-to-1", "state-too-large", "negative-state"],
)
def test_rejects_invalid_tables(next_states, next_probs):
    with pytest.raises(ValueError):
        tiny_tables(next_states, next_probs)


def test_tables_are_read_only():
    tables = tiny_tables(next_states=[1], next_probs=[1.0])
    with pytest.raises(ValueError):
        tables.next_probs[0, 0, 0, 0] = 0.5
