"""Checks of the learning opponent, its belief and the shaping objective (plan_learning_opponent)."""

import numpy as np
import pytest
import torch

from sdi.envs import IteratedMatrixGame
from sdi.evaluation.tree_eval import evaluate_match, soft_return
from sdi.inference.bayes_adaptive import tree_backup
from sdi.inference.history_tree import HistoryTree
from sdi.inference.learning_opponent import (
    LearnerBelief,
    delta_features,
    learner_update,
)
from sdi.inference.maxent_opponent import (
    FeatureConfig,
    feature_table,
    filter_tree,
    game_log_likelihoods,
    type_tree_policy,
)
from sdi.inference.shaping import (
    Paths,
    expected_update,
    policy_value,
    shaping_objective,
    type_coop,
)

OWN = np.array([[2.0, -1.0], [3.0, 0.0]])
PAY = np.stack([OWN, OWN.T])
T = 3


def _game(noise: float) -> IteratedMatrixGame:
    from sdi.envs.matrix_game import MatrixGame

    return IteratedMatrixGame(MatrixGame(PAY, ("C", "D")), n_rounds=T, noise=noise)


@pytest.fixture(scope="module")
def setup():
    tree = HistoryTree(T)
    phi = feature_table(tree, PAY, FeatureConfig())
    rng = np.random.default_rng(0)
    lambdas = rng.uniform(-2, 2, size=(6, 5))
    return tree, phi, delta_features(phi), lambdas


def _t(x):
    return [
        torch.as_tensor(np.ascontiguousarray(a, dtype=float), dtype=torch.float64)
        for a in x
    ]


def test_eta_zero_is_identity(setup):
    tree, _, dphi, lam = setup
    out = learner_update(tree, dphi, lam, np.zeros(6), np.array([0, 3, 1]), PAY, np.inf)
    np.testing.assert_array_equal(out, lam)


def test_fixed_type_belief_equals_static_filter(setup):
    tree, phi, dphi, lam = setup
    games = np.array([[0, 1, 3], [2, 0, 0], [3, 3, 1]])
    b = LearnerBelief.from_grid(lam, np.zeros(6), np.array([0.0]))
    for g in games:
        b = b.observe(tree, phi, dphi, g, PAY, 0.05, np.inf)
    ll = game_log_likelihoods(tree, phi, lam, games, 0.05).sum(axis=0)
    want = ll - np.logaddexp.reduce(ll)
    np.testing.assert_allclose(b.log_w, want, atol=1e-12)


def test_true_hypothesis_tracks_the_learner(setup):
    tree, phi, dphi, lam = setup
    etas = np.array([0.0, 0.2])
    b = LearnerBelief.from_grid(lam, np.zeros(6), etas)
    true = lam[2].copy()
    for g in ([0, 1, 3], [2, 0, 0], [1, 1, 2]):
        b = b.observe(tree, phi, dphi, np.array(g), PAY, 0.05, 6.0)
        true = learner_update(tree, dphi, true, np.array([0.2]), np.array(g), PAY, 6.0)[
            0
        ]
    i = np.flatnonzero((b.start_index == 2) & (b.etas == 0.2))[0]
    np.testing.assert_allclose(b.lambdas[i], true, atol=1e-12)


def test_policy_value_matches_backup_and_soft_return(setup):
    tree, phi, dphi, lam = setup
    belief = filter_tree(tree, phi, lam, np.zeros(6), 0.05)
    bk = tree_backup(tree, OWN, belief.coop, 0.05, 0.1, 0.0)
    logits = _t([np.log(p) for p in bk.policy])
    v = policy_value(logits, _t(belief.coop), OWN, 0.05, 0.1)
    assert float(v) == pytest.approx(bk.v[0][0], abs=1e-10)
    # against one fixed type: the exact match evaluation of tree_eval
    coop = type_coop(_t(dphi), torch.as_tensor(lam[:1]), 0.05)
    v1 = policy_value(logits, coop, OWN, 0.05, 0.1)[0]
    want = soft_return(
        tree, _game(0.05), bk.policy, type_tree_policy(tree, phi, lam[0]), 0.1
    )
    assert float(v1) == pytest.approx(want, abs=1e-10)


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_expected_update_is_the_enumerated_mean(setup, noise):
    tree, phi, dphi, lam = setup
    rng = np.random.default_rng(1)
    policy = [rng.dirichlet([1, 1], size=4**t) for t in range(T)]
    got = expected_update(
        _t([np.log(p) for p in policy]),
        Paths(tree, PAY),
        _t(dphi),
        torch.as_tensor(lam),
        noise,
    )
    # brute force: probability of every executed path times its REINFORCE step
    stats = evaluate_match(
        tree, _game(noise), policy, type_tree_policy(tree, phi, lam[3])
    )
    want = np.zeros(5)
    for k, p in enumerate(stats.reach[T]):
        joints = np.array([(k // 4 ** (T - 1 - t)) % 4 for t in range(T)])
        step = (
            learner_update(tree, dphi, lam[3], np.array([1.0]), joints, PAY, np.inf)[0]
            - lam[3]
        )
        want += p * step
    np.testing.assert_allclose(got[3].numpy(), want, atol=1e-10)


def test_expected_update_is_the_policy_gradient_without_noise(setup):
    tree, phi, dphi, lam = setup
    rng = np.random.default_rng(2)
    policy = [rng.dirichlet([1, 1], size=4**t) for t in range(T)]
    got = expected_update(
        _t([np.log(p) for p in policy]),
        Paths(tree, PAY),
        _t(dphi),
        torch.as_tensor(lam[:1]),
        0.0,
    )[0]

    def v2(x):
        return evaluate_match(
            tree, _game(0.0), policy, type_tree_policy(tree, phi, x)
        ).returns[1]

    h = 1e-6
    fd = [(v2(lam[0] + h * e) - v2(lam[0] - h * e)) / (2 * h) for e in np.eye(5)]
    np.testing.assert_allclose(got.numpy(), fd, atol=1e-6)


def test_shaping_gradient(setup):
    tree, phi, dphi, lam = setup
    belief = filter_tree(tree, phi, lam, np.zeros(6), 0.05)
    bk = tree_backup(tree, OWN, belief.coop, 0.05, 0.1, 0.0)
    args = (
        _t(belief.coop),
        Paths(tree, PAY),
        _t(dphi),
        torch.as_tensor(lam[:3]),
        torch.tensor([0.0, 0.1, 0.3], dtype=torch.float64),
        torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64),
        OWN,
        0.05,
        0.1,
    )
    # beta = 0: the backup policy is a stationary point of J
    logits = [z.requires_grad_() for z in _t([np.log(p) for p in bk.policy])]
    shaping_objective(logits, *args, 0.0, 6.0).backward()
    assert max(float(z.grad.abs().max()) for z in logits) < 1e-9
    # beta = 1: autograd equals finite differences at a random point
    rng = np.random.default_rng(3)
    base = [rng.normal(size=(4**t, 2)) for t in range(T)]
    logits = [z.requires_grad_() for z in _t(base)]
    shaping_objective(logits, *args, 1.0, 6.0).backward()
    h = 1e-6
    for t, i, a in [(0, 0, 0), (1, 2, 1), (2, 13, 0)]:
        plus = [b.copy() for b in base]
        minus = [b.copy() for b in base]
        plus[t][i, a] += h
        minus[t][i, a] -= h
        fd = (
            float(shaping_objective(_t(plus), *args, 1.0, 6.0))
            - float(shaping_objective(_t(minus), *args, 1.0, 6.0))
        ) / (2 * h)
        assert float(logits[t].grad[i, a]) == pytest.approx(fd, abs=1e-6)
