"""The sampled learners' mean steps against their closed forms, from the exact messages."""

import dataclasses

import numpy as np
import pytest

from sdi.agents.fixed import memory_one
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.episode_learners import learn
from sdi.inference.learning_game import (
    backward,
    learning_game,
    reach,
    softmax,
)

START = memory_one(0.6, 0.7, 0.4, 0.5, 0.3)


def setup(noise=0.0):
    env = IteratedMatrixGame(
        prisoners_dilemma(2.0, -1.0, 3.0, 0.0), n_rounds=4, noise=noise
    )
    game = learning_game(
        env, memory="last_count", gamma=0.9, alpha=0.2, eta=1.0, opponent=START
    )
    return game, softmax(np.random.default_rng(0).normal(size=game.phi0.shape))


@pytest.mark.parametrize("kind", ["counting", "reinforce"])
def test_the_mean_step_is_the_closed_form(kind):
    game, pi = setup()
    pi2 = softmax(game.phi0)
    q2 = np.einsum("xa,xab->xb", pi, backward(game, pi, pi2).q[..., 1])
    a2 = q2 - (pi2 * q2).sum(axis=1, keepdims=True)
    w = reach(game, pi, pi2)
    if kind == "counting":
        rounds = np.concatenate(
            [np.full(s.stop - s.start, t) for t, s in enumerate(game.rounds)]
        )
        expected = (w / game.gamma**rounds)[:, None] * a2
    else:
        expected = np.zeros((5, 2))
        np.add.at(expected, game.last, w[:, None] * pi2 * a2)

    copies = 200
    run = learn(
        game,
        pi,
        kind,
        episodes=1000,
        updates=1,
        copies=copies,
        rng=np.random.default_rng(1),
    )
    start = np.zeros_like(expected)
    start[np.arange(len(pi2)) if kind == "counting" else game.last] = np.log(pi2)
    steps = run.phi - start
    error = steps.std(axis=0) / np.sqrt(copies)
    assert np.all(np.abs(steps.mean(axis=0) - expected) < 4.5 * error + 1e-9)
    assert np.abs(expected).max() > 20 * error.max()  # the check has teeth


def test_payoffs_before_learning_are_the_exact_ones():
    game, pi = setup()
    plain = learning_game(
        IteratedMatrixGame(prisoners_dilemma(2.0, -1.0, 3.0, 0.0), n_rounds=4),
        memory="last_count", gamma=1.0, alpha=1e-12, eta=1.0, opponent=START,
    )  # fmt: skip
    exact = backward(plain, pi, softmax(plain.phi0)).v[0] / 4
    run = learn(
        game,
        pi,
        "reinforce",
        episodes=500,
        updates=0,
        copies=200,
        rng=np.random.default_rng(2),
    )
    for sampled, value in zip((run.ours, run.theirs), exact, strict=True):
        assert sampled.mean() == pytest.approx(
            value, abs=4 * sampled.std() / np.sqrt(200)
        )


@pytest.mark.filterwarnings("error")
def test_a_move_that_became_impossible_is_not_a_nan():
    """Big steps push a move's chance to exactly 0; its 0 / 0 once made the learner NaN,
    which then always played move 0."""
    game, pi = setup()
    fast = dataclasses.replace(game, eta=1000.0)
    run = learn(
        fast,
        pi,
        "counting",
        episodes=8,
        updates=20,
        copies=20,
        rng=np.random.default_rng(3),
    )
    assert (softmax(run.phi) == 0).any()  # it did happen


def test_action_errors_are_refused():
    game, pi = setup(noise=0.1)
    with pytest.raises(ValueError, match="without action errors"):
        learn(
            game,
            pi,
            "reinforce",
            episodes=1,
            updates=1,
            copies=1,
            rng=np.random.default_rng(0),
        )
