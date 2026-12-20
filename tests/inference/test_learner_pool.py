"""The pool of learners: autograd on the average, and the old filter and planner."""

import dataclasses

import numpy as np
import pytest
import torch
from test_learning_game import PD, definition, randomised, small

from sdi.agents.fixed import ALLC, ALLD, TFT, WSLS
from sdi.envs import IteratedMatrixGame
from sdi.inference.history_planner import history_tree, plan
from sdi.inference.learner_pool import pool
from sdi.inference.learning_game import (
    MEMORIES,
    learning_game,
    objective,
    shaped_backup,
    softmax,
    solve,
)
from sdi.inference.opponent_types import TableType


@pytest.mark.parametrize("etas", [(1.0, 1.0, 1.0), (0.0, 0.3, 1.0)])
@pytest.mark.parametrize("memory", MEMORIES)
def test_pool_gradient_is_autograd_of_the_average(memory, etas):
    prior = [0.5, 0.2, 0.3]
    base = randomised(small(memory, noise=0.1, weights=(0.2, 0.3, 0.5)), 0)
    rng = np.random.default_rng(1)
    games = [
        dataclasses.replace(base, phi0=rng.normal(size=base.phi0.shape), eta=eta)
        for eta in etas
    ]
    logits = rng.normal(size=base.phi0.shape)
    theta = torch.tensor(logits, requires_grad=True)
    value = sum(p * definition(g, theta) for p, g in zip(prior, games, strict=True))
    (expected,) = torch.autograd.grad(value, theta)
    together, pi = pool(games, prior), softmax(logits)
    ours = shaped_backup(together, pi)
    assert ours.value == pytest.approx(value.item(), abs=1e-12)
    assert objective(together, pi) == pytest.approx(value.item(), abs=1e-12)
    np.testing.assert_allclose(ours.gradient(together, pi), expected, atol=1e-12)


def test_a_pool_that_does_not_learn_is_the_old_filter_and_planner():
    """Bayes' rule is nowhere in ``pool``, but it must come out of it."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.05)
    tables, prior = [TFT, ALLC, ALLD, WSLS], np.array([0.4, 0.3, 0.2, 0.1])
    games = [
        learning_game(
            env,
            memory="full",
            gamma=1.0,
            alpha=0.3,
            eta=1.0,
            weights=(1.0,),
            opponent=table,
            floor=1e-9,
        )
        for table in tables
    ]
    tree = history_tree(env, [TableType(env, table) for table in tables], prior)
    policy, _ = plan(env, tree, alpha=0.3, care=np.zeros(4))
    together = pool(games, prior)
    solution = solve(together, seed=0, n_starts=1)
    assert solution.converged
    n = shaped_backup(together, solution.pi).n
    for s, expected in zip(games[0].rounds, policy, strict=True):
        error = np.abs(solution.pi[s] - expected).max(axis=1)
        assert (n[s] * error).max() < 1e-5


def test_a_pool_of_one_learner_twice_is_that_learner():
    game = small("last_count", n_rounds=5)
    pi = softmax(np.random.default_rng(0).normal(size=game.phi0.shape))
    one, two = (
        shaped_backup(game, pi),
        shaped_backup(pool([game, game], [0.3, 0.7]), pi),
    )
    np.testing.assert_allclose(two.n_q, one.n_q, atol=1e-12)
    assert two.value == pytest.approx(one.value)


def test_a_pool_refuses_different_games():
    with pytest.raises(ValueError, match="only in the learner"):
        pool([small(n_rounds=2), small(n_rounds=3)], [0.5, 0.5])
