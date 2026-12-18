"""Tests of the multi-game look-ahead planner (sdi.inference.teaching)."""

import itertools

import numpy as np
import pytest

from sdi.agents.teaching import TeachingAgent
from sdi.inference.history_tree import HistoryTree
from sdi.inference.rule_belief import Game, build_rule_belief
from sdi.inference.teaching import (
    NAMED,
    ReactivePolicies,
    TeachingConfig,
    plan,
    policy_values,
)

OWN = np.array([[2.0, -1.0], [3.0, 0.0]])
PAY = np.stack([OWN, OWN.T])
TFT_TABLE = [1, 1, 0, 1, 0]


def one_hypothesis_belief(game: Game, family: str, spec: dict, p0):
    cfg = {"rule_belief": {"starts": {"s": p0}, family: spec}}
    return build_rule_belief(cfg, game)


def enumerate_value(game: Game, ours, theirs, noise: float) -> float:
    """Exact expected return of ours (a table, 5 numbers) against a STATIC learner
    (table ``theirs`` over its own-view states), by enumerating every executed history."""
    T = game.n_rounds
    total = 0.0
    for js in itertools.product(range(4), repeat=T):
        prob, ret, s_o, s_l = 1.0, 0.0, 0, 0
        for j in js:
            a, x = j >> 1, j & 1
            po = noise + (1 - 2 * noise) * ours[s_o]  # P(our executed move = C)
            pl = noise + (1 - 2 * noise) * theirs[s_l]
            prob *= (po if a == 0 else 1 - po) * (pl if x == 0 else 1 - pl)
            ret += PAY[0, a, x]
            s_o, s_l = 1 + 2 * a + x, 1 + 2 * x + a
        total += prob * ret
    return total


def test_h1_value_matches_brute_force_enumeration():
    """H = 1, T = 3, a single static hypothesis: the Monte Carlo value equals the exact
    expectation (no noise and deterministic policies: exactly; with noise: to MC error)."""
    T = 3
    game = Game(PAY, T, 0.0, HistoryTree(T), None)
    belief = one_hypothesis_belief(
        game, "reinforce_table", {"eta": [0.0], "v_lr": 0.3, "clip": 20.0}, TFT_TABLE
    )
    sel = belief.select(10, None, "top")
    u = np.random.default_rng(0).random((1, T, 2, 64))
    tables = np.array(
        [[1, 0, 0, 0, 0], [1, 1, 1, 1, 1], [0, 1, 1, 0, 0], TFT_TABLE], float
    )
    vals = policy_values(belief, sel, ReactivePolicies(tables), 1, u)
    theirs = np.array(TFT_TABLE, float)
    for v, tab in zip(vals, tables, strict=False):
        assert v == pytest.approx(enumerate_value(game, tab, theirs, 0.0), abs=1e-3)
    # noise and a stochastic policy: exact enumeration vs a large Monte Carlo sample
    noise = 0.1
    game_n = Game(PAY, T, noise, HistoryTree(T), None)
    belief_n = one_hypothesis_belief(
        game_n, "reinforce_table", {"eta": [0.0], "v_lr": 0.3, "clip": 20.0}, TFT_TABLE
    )
    tab = np.array([[0.9, 0.7, 0.2, 0.5, 0.1]])
    u = np.random.default_rng(1).random((1, T, 2, 40000))
    v = policy_values(
        belief_n, belief_n.select(10, None, "top"), ReactivePolicies(tab), 1, u
    )[0]
    assert v == pytest.approx(enumerate_value(game_n, tab[0], theirs, noise), abs=0.03)


def test_horizon_adds_games_for_a_learner_that_does_not_learn():
    """Against a static opponent the H-game value is H times the one-game value."""
    T = 3
    game = Game(PAY, T, 0.0, HistoryTree(T), None)
    belief = one_hypothesis_belief(
        game, "reinforce_table", {"eta": [0.0], "v_lr": 0.3, "clip": 20.0}, TFT_TABLE
    )
    sel = belief.select(10, None, "top")
    pol = ReactivePolicies(np.array([TFT_TABLE], float))
    u = np.random.default_rng(0).random((4, T, 2, 8))
    v1 = policy_values(belief, sel, pol, 1, u[:1])
    v4 = policy_values(belief, sel, pol, 4, u)
    assert v4[0] == pytest.approx(4 * v1[0], abs=1e-3)


def fp_belief(T=6, noise=0.05):
    game = Game(PAY, T, noise, HistoryTree(T), None)
    cfg = {
        "rule_belief": {
            "starts": {"defecting": [0.2] * 5},
            "fictitious_play": {"kappa": [2.0], "tau": [0.5]},
        }
    }
    return build_rule_belief(cfg, game)


def test_against_fictitious_play_a_long_horizon_prefers_reciprocity_to_unconditional_cooperation():
    """Behavioural sanity check (not a tuned result): a fictitious-play learner that opens
    as a near-defector best-responds to what it sees. Unconditional cooperation teaches it
    to defect; copying its last move shows it that cooperation is answered."""
    belief = fp_belief()
    sel = belief.select(10, None, "top")
    u = np.random.default_rng(0).random((5, 6, 2, 64))
    pols = ReactivePolicies(
        np.array([NAMED["AllC"], NAMED["TFT"], NAMED["AllD"]], float)
    )
    v_allc, v_tft, v_alld = policy_values(belief, sel, pols, 5, u)
    assert v_tft > v_allc
    # and the planner's own choice answers the learner's move (positive legibility)
    cfg = TeachingConfig(horizon=5, top_m=10, n_samples=32, use_tree=False)
    p = plan(belief, cfg, np.random.default_rng(0), 5)
    assert p.table is not None
    after_c, after_d = p.table[[1, 3]].mean(), p.table[[2, 4]].mean()
    assert after_c - after_d > 0.3, p.table
    assert (
        p.value >= max(v_tft, v_allc, v_alld) - 0.5
    )  # at least as good as the library


def test_agent_plays_a_match_and_updates_its_belief():
    from sdi.agents.learners import FictitiousPlayLearner
    from sdi.evaluation.learning_match import play_match

    T = 4
    game = Game(PAY, T, 0.05, HistoryTree(T), None)
    cfg = {
        "rule_belief": {
            "starts": {"d": [0.2] * 5, "r": [0.8, 0.8, 0.2, 0.8, 0.2]},
            "fictitious_play": {"kappa": [2.0], "tau": [0.5]},
            "q_learning": {"alpha_q": [0.1], "tau": [1.0], "gamma": 0.9},
        }
    }
    belief = build_rule_belief(cfg, game)
    agent = TeachingAgent(
        belief,
        TeachingConfig(horizon=2, top_m=8, n_samples=8, use_tree=False),
        n_games=4,
        seed=0,
    )
    learner = FictitiousPlayLearner(PAY, np.array([0.2] * 5), 2.0, 0.5, 0.05, T)
    joints = play_match(agent, learner, PAY, T, 4, 0.05, np.random.default_rng(0))
    assert joints.shape == (4, T)
    assert len(agent.plans) == 4 and agent.game_index == 4
    assert np.isclose(sum(belief.family_posterior().values()), 1.0)


def test_learning_hypothesis_value_matches_play_match_at_h2():
    """H = 2, a LEARNING hypothesis (Q-learning updating inside and between games, and the
    REINFORCE table updating between games): the simulated two-game value of a fixed
    stochastic table equals the average of real ``play_match`` runs against the scalar learner."""
    from sdi.agents.learners import QLearner, ReinforceTableLearner
    from sdi.evaluation.learning_match import MemoryOnePlayer, play_match

    T, noise = 4, 0.05
    p0 = np.array([0.8, 0.8, 0.2, 0.8, 0.2])
    ours = np.array([0.9, 0.8, 0.3, 0.7, 0.2])
    table = np.stack([ours, 1 - ours], axis=1)
    cases = [
        (
            "q_learning",
            {"alpha_q": [0.3], "tau": [1.0], "gamma": 0.9},
            lambda: QLearner(PAY, p0, 0.3, 0.9, 1.0),
        ),
        (
            "reinforce_table",
            {"eta": [0.3], "v_lr": 0.3, "clip": 6.0},
            lambda: ReinforceTableLearner(PAY, p0, 0.3, 0.3, 6.0),
        ),
    ]
    game = Game(PAY, T, noise, HistoryTree(T), None)
    for family, spec, make in cases:
        belief = one_hypothesis_belief(game, family, spec, p0)
        u = np.random.default_rng(0).random((2, T, 2, 30000))
        sim = policy_values(
            belief, belief.select(5, None, "top"), ReactivePolicies(ours[None]), 2, u
        )[0]
        tot = []
        for seed in range(3000):
            j = play_match(
                MemoryOnePlayer(table, 0),
                make(),
                PAY,
                T,
                2,
                noise,
                np.random.default_rng(seed),
            )
            tot.append(PAY[0][j >> 1, j & 1].sum())
        assert sim == pytest.approx(np.mean(tot), abs=0.2), family
