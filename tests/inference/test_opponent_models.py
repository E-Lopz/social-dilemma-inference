"""Tests for the opponent models of the forward filter.

Fixed tables are checked against the earlier, tested code (``type_likelihood`` and
``soft_backup``). The learner is checked against the integral it stands for: a prior
over the opponent's executed-move probability q, here Beta(1/2, 1/2). For that prior
Gauss-Chebyshev quadrature is exact on polynomials, so a learner equals a finite list
of fixed opponents, one per node, as long as the game is short.
"""

import itertools

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, TFT, WSLS, gtft
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.forward_filter import type_likelihood
from sdi.inference.opponent_models import (
    CountingLearner,
    executed_moves,
    executed_table,
    noise_kernel,
    soft_q,
    world,
)
from sdi.inference.soft_bellman import soft_backup

PD = prisoners_dilemma(R=-1.0, S=-3.0, T=0.0, P=-2.0)
TABLES = np.array([ALLC, ALLD, TFT, WSLS, gtft(0.3)])


def chebyshev_nodes(n):
    """Nodes of Gauss-Chebyshev quadrature on [0, 1], equal weights 1 / n: exact for
    the Beta(1/2, 1/2) average of any polynomial of degree below 2 n."""
    return 0.5 * (1.0 + np.cos((2 * np.arange(1, n + 1) - 1) * np.pi / (2 * n)))


def node_tables(env, memory, n):
    """Every opponent a learner stands for, as executed-move tables ``e[k, o, x]``:
    one node value per context, all combinations."""
    contexts = CountingLearner(env, memory).contexts
    nodes = chebyshev_nodes(n)
    tables = []
    for values in itertools.product(nodes, repeat=int(contexts.max()) + 1):
        q = np.array(values)[contexts]
        tables.append(np.stack([q, 1.0 - q], axis=1))
    return np.array(tables)


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_noise_kernel_and_executed_moves_read_the_env(noise):
    env = IteratedMatrixGame(PD, n_rounds=2, noise=noise)
    assert noise_kernel(env) == pytest.approx(
        np.array([[1 - noise, noise], [noise, 1 - noise]])
    )
    ours, theirs = executed_moves(env)
    assert list(ours) == [-1, 0, 0, 1, 1]  # START, CC, CD, DC, DD
    assert list(theirs) == [-1, 0, 1, 0, 1]


@pytest.mark.parametrize("noise", [0.0, 0.05, 0.3])
def test_world_of_a_fixed_table_is_the_likelihood_of_the_type_filter(noise):
    """p(s' | s, a, type) splits into our slip times the opponent's executed move."""
    env = IteratedMatrixGame(PD, n_rounds=2, noise=noise)
    w = world(env, executed_table(env, TABLES))
    assert w == pytest.approx(type_likelihood(env, TABLES), abs=1e-14)
    assert w.sum(axis=-1) == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [0.3, 1.0])
def test_soft_q_is_the_variational_backup(alpha):
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.1)
    q = soft_q(env, executed_table(env, TABLES), alpha)
    for k, table in enumerate(TABLES):
        expected = soft_backup(env, table, alpha, "variational").q
        assert q[k] == pytest.approx(expected, abs=1e-12)
    # Starting later returns the later rounds.
    late = soft_q(env, executed_table(env, TABLES), alpha, start=3)
    assert late == pytest.approx(q[:, 3:], abs=1e-12)


def test_learner_contexts():
    env = IteratedMatrixGame(PD, n_rounds=2)
    # The opponent observes START, then (its move, ours): CC, CD, DC, DD.
    assert list(CountingLearner(env, "none").contexts) == [0, 0, 0, 0, 0]
    assert list(CountingLearner(env, "reactive").contexts) == [0, 1, 2, 1, 2]
    assert list(CountingLearner(env, "one").contexts) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="memory must be one of"):
        CountingLearner(env, "two")


def test_learner_counts_per_context_and_predicts_by_the_kt_rule():
    env = IteratedMatrixGame(PD, n_rounds=2)
    learner = CountingLearner(env, "reactive")
    counts = learner.start(2)
    # Game 0: after we cooperated (it saw CC, then DC) it defected twice.
    # Game 1: after we defected (it saw CD) it cooperated once.
    first = learner.update(counts, np.array([1, 2]), np.array([1, 0]))
    second = learner.update(first, np.array([3, 2]), np.array([1, 1]))
    assert counts.sum() == 0  # the input is not changed
    assert first.sum() == 2
    # Game 0, after we cooperate: 2 defections of 2.
    assert learner.predict(second, np.array([1, 1]))[0] == pytest.approx(
        [0.5 / 3, 2.5 / 3]
    )
    # Game 1, after we defect: 1 cooperation, 1 defection.
    assert learner.predict(second, np.array([4, 4]))[1] == pytest.approx([0.5, 0.5])
    # A context never seen: 1/2 each.
    assert learner.predict(second, np.array([START, START])) == pytest.approx(0.5)
    table = learner.table(second)
    for o in range(env.n_states):
        assert table[:, o] == pytest.approx(learner.predict(second, np.array([o, o])))


@pytest.mark.parametrize("memory", ["none", "reactive", "one"])
def test_a_learner_is_the_average_over_the_opponents_it_stands_for(memory):
    """The probability a learner gives a whole game, the product of its predictions,
    is the Beta(1/2, 1/2) average of the probability under each fixed q."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    learner = CountingLearner(env, memory)
    tables = node_tables(env, memory, n=3)  # exact up to 5 moves per context
    seen_by_other = env.observe(np.arange(env.n_states), 1)
    _, theirs = executed_moves(env)
    states = range(1, env.n_states)
    for path in itertools.product(states, repeat=4):
        counts = learner.start(1)
        said, under_each = 1.0, np.ones(len(tables))
        for s, nxt in zip((START, *path), path, strict=False):
            seen, moved = np.array([seen_by_other[s]]), np.array([theirs[nxt]])
            said *= learner.predict(counts, seen)[0, moved[0]]
            under_each *= tables[:, seen[0], moved[0]]
            counts = learner.update(counts, seen, moved)
        assert said == pytest.approx(under_each.mean(), abs=1e-13)
