"""Tests of the match loop and the learning-aware agent (sdi.evaluation.learning_match)."""

import numpy as np

from sdi.agents.fixed import ALLD, TFT, WSLS
from sdi.agents.learning_aware import LearningAwareAgent, LearningAwareConfig
from sdi.agents.maxent_reputation import MaxEntReputationConfig, MaxEntReputationPlanner
from sdi.envs import IteratedMatrixGame
from sdi.envs.matrix_game import MatrixGame
from sdi.evaluation.learning_match import MemoryOnePlayer, match_stats, play_match
from sdi.inference.history_tree import HistoryTree
from sdi.inference.learning_opponent import LearnerBelief
from sdi.inference.maxent_opponent import FeatureConfig, feature_table, make_grid

OWN = np.array([[3.0, 0.0], [5.0, 1.0]])
PAY = np.stack([OWN, OWN.T])


def _j(a0, a1):
    return 2 * a0 + a1


def test_memory_one_rows_both_seats():
    rng = np.random.default_rng(0)
    for seat in (0, 1):
        for table in (TFT, WSLS):
            p = MemoryOnePlayer(table, seat)
            assert p.act(np.array([], dtype=int), rng) == 0
            for own in (0, 1):
                for partner in (0, 1):
                    a = (own, partner) if seat == 0 else (partner, own)
                    got = p.act(np.array([_j(*a)]), rng)
                    assert got == int(table[1 + 2 * own + partner, 0] < 0.5)
    # TFT copies the partner, WSLS repeats after CC/DC
    assert (
        MemoryOnePlayer(TFT, 1).act(np.array([_j(1, 0)]), rng) == 1
    )  # partner (seat 0) played D


def test_play_match_shapes_and_determinism():
    rng = np.random.default_rng(1)
    j = play_match(
        MemoryOnePlayer(TFT, 0), MemoryOnePlayer(ALLD, 1), PAY, 4, 3, 0.0, rng
    )
    assert j.shape == (3, 4)
    # TFT opens C, then copies AllD's D; AllD always D
    assert (j[:, 0] == _j(0, 1)).all() and (j[:, 1:] == _j(1, 1)).all()
    s = match_stats(j, PAY)
    assert s["return0"].shape == (3,) and np.allclose(s["return0"], 0 + 3 * 1)
    assert np.allclose(s["return1"], 5 + 3 * 1)
    j2 = play_match(
        MemoryOnePlayer(TFT, 0), MemoryOnePlayer(WSLS, 1), PAY, 4, 2, 0.0, rng
    )
    j3 = play_match(
        MemoryOnePlayer(TFT, 0), MemoryOnePlayer(WSLS, 1), PAY, 4, 2, 0.0, rng
    )
    assert (j2 == j3).all() and (j2 == _j(0, 0)).all()


def test_memoryless_fixed_agent_matches_reputation_planner():
    T, noise, alpha = 3, 0.05, 0.5
    grid_cfg = {
        "opening": [-2.0, 2.0],
        "nice": [-1.0, 1.0],
        "reciprocal": [0.0, 2.0],
        "wsls": [0.0],
        "reputation": [0.0, 1.0],
    }
    tree = HistoryTree(T)
    phi = feature_table(tree, PAY, FeatureConfig())
    grid = make_grid(grid_cfg)
    log_prior = np.full(grid.shape[0], -np.log(grid.shape[0]))
    prior = LearnerBelief.from_grid(grid, log_prior, np.array([0.0]))
    agent = LearningAwareAgent(
        tree,
        phi,
        PAY,
        prior,
        LearningAwareConfig(
            alpha=alpha, noise=noise, beta=0.0, memory=False, prune=np.inf
        ),
    )
    agent.begin_game()
    game = IteratedMatrixGame(MatrixGame(PAY, ("C", "D")), n_rounds=T, noise=noise)
    planner = MaxEntReputationPlanner(
        game, MaxEntReputationConfig(alpha=alpha, kappa=0.0, grid=grid_cfg, noise=noise)
    )
    for t in range(T):
        assert np.allclose(agent.policy[t], planner.backup.policy[t], atol=1e-9)
    # after a game, memory=False resets the belief to the prior at the next game
    agent.end_game(np.array([0, 3, 1]))
    agent.begin_game()
    for t in range(T):
        assert np.allclose(agent.policy[t], planner.backup.policy[t], atol=1e-9)
