"""Tests of the unmodeled learners (sdi.agents.learners)."""

import numpy as np
import pytest

from sdi.agents.learners import (
    FictitiousPlayLearner,
    NaturalGradientLearner,
    QLearner,
    make_learner,
)
from sdi.evaluation.learning_match import MemoryOnePlayer, play_match

OWN = np.array([[2.0, -1.0], [3.0, 0.0]])
PAY = np.stack([OWN, OWN.T])
HALF = np.full(5, 0.5)


def j(a0, a1):
    return 2 * a0 + a1


def test_state_and_reward_follow_the_seat():
    joints = np.array([j(0, 1)])  # seat 0 cooperated, seat 1 defected
    for seat in (0, 1):
        lr = NaturalGradientLearner(PAY, HALF, 0.1, seat=seat)
        # own view: seat 0 is (own C, partner D) = state 2; seat 1 is (own D, partner C) = 3
        assert lr._state(joints) == (2 if seat == 0 else 3)
        assert lr._state(joints, 0) == 0
        assert lr._reward(j(0, 1)) == (-1.0 if seat == 0 else 3.0)


def test_natural_gradient_update_by_hand():
    lr = NaturalGradientLearner(PAY, HALF, eta=0.5, v_lr=0.5, clip=6.0)
    # seat 1. Game 1: CC, (seat0 D, seat1 C), DD. Rewards of seat 1: 2, -1, 0; G = [1, -1, 0].
    # States visited: 0, CC (1), (own C, partner D) (2). First visits: advantage 0, V = G.
    lr.end_game(np.array([j(0, 0), j(1, 0), j(1, 1)]))
    assert np.allclose(lr.logits, 0.0)
    assert np.allclose(lr.v[[0, 1, 2]], [1.0, -1.0, 0.0])
    # Game 2: CC, CC, (seat0 C, seat1 D). Rewards of seat 1: 2, 2, 3; G = [7, 5, 3].
    # t0: s=0, own C: 7 - 1 = 6.  t1: s=CC, own C: 5 - (-1) = 6.  t2: s=CC, own D: 3 - (-1) = 4.
    lr.end_game(np.array([j(0, 0), j(0, 0), j(0, 1)]))
    assert np.allclose(lr.logits[0], [3.0, 0.0])  # eta * 6
    assert np.allclose(lr.logits[1], [3.0, 2.0])  # eta * 6, eta * 4
    # Values after: s0: 1 + .5 * (7 - 1) = 4; s1: -1 -> 2 (G = 5) -> 2.5 (G = 3).
    assert np.allclose(lr.v[[0, 1]], [4.0, 2.5])


def test_natural_gradient_policy_is_the_exponentiated_advantage():
    lr = NaturalGradientLearner(PAY, np.array([0.3] * 5), eta=0.2)
    p = np.array([lr.p_coop(1), 1 - lr.p_coop(1)])
    lr.seen[1], lr.v[1] = True, 0.0
    # State CC visited at t=1 (own C, G = 2 + 3 = 5) and t=2 (own C then... joints below):
    # joints: t0 (C, C), t1 (C, C) from CC, t2 (C, D): the second CC visit plays own D, G = 3
    lr.end_game(np.array([j(0, 0), j(0, 0), j(0, 1)]))
    want = p * np.exp(0.2 * np.array([5.0, 3.0]))  # advantages 5 (C) and 3 (D) vs V = 0
    want /= want.sum()
    assert lr.p_coop(1) == pytest.approx(want[0])


def test_q_learning_update_by_hand_and_terminal():
    q = QLearner(PAY, HALF, alpha_q=0.5, gamma=0.9, tau=1.0)
    assert np.allclose(q.q, 0.0)
    rng = np.random.default_rng(0)
    q.act(np.array([], dtype=int), rng)
    # Round 0 was (C, C): reward 2, s = 0 -> s' = CC. Q[0, C] = 0.5 * (2 + 0.9 * 0) = 1.
    q.act(np.array([j(0, 0)]), rng)
    assert q.q[0, 0] == pytest.approx(1.0)
    # Round 1 was (seat0 C, seat1 D): reward 3, s = CC, own D, s' = (own D, partner C) = 3.
    q.q[3, :] = [1.0, 2.0]
    q.act(np.array([j(0, 0), j(0, 1)]), rng)
    assert q.q[1, 1] == pytest.approx(0.5 * (3.0 + 0.9 * 2.0))
    # Terminal: the target of the last round is the reward alone.
    q2 = QLearner(PAY, HALF, 0.5, 0.9, 1.0)
    q2.q[1, :] = [10.0, 10.0]
    q2.end_game(np.array([j(0, 0), j(0, 0)]))  # last round from CC, own C, reward 2
    assert q2.q[1, 0] == pytest.approx(10.0 + 0.5 * (2.0 - 10.0))


def test_fictitious_play_best_response_and_counts():
    fp = FictitiousPlayLearner(PAY, HALF, kappa=2.0, tau=0.05, noise=0.0, n_rounds=1)
    fp.counts[:] = [[100.0, 0.0]] * 5  # the other cooperates: C gives 2, D gives 3
    assert fp.q_values(0, 1) == pytest.approx([2.0, 3.0], abs=0.05)
    fp.counts[:] = [[0.0, 100.0]] * 5  # the other defects: C gives -1, D gives 0
    assert fp.q_values(0, 1) == pytest.approx([-1.0, 0.0], abs=0.05)
    # counts hold the OTHER player's executed move, by the learner's own state
    fp = FictitiousPlayLearner(PAY, HALF, 1e-4, 1.0, 0.0, 3)
    fp.counts[:] = 0.0
    fp.end_game(np.array([j(0, 0), j(1, 0), j(1, 1)]))
    assert fp.counts[0].tolist() == [1.0, 0.0]  # start: other played C
    assert fp.counts[1].tolist() == [0.0, 1.0]  # after CC: other played D
    assert fp.counts[2].tolist() == [
        0.0,
        1.0,
    ]  # after (own C, partner D): other played D


def test_fictitious_play_cooperates_against_a_tit_for_tat_model_with_horizon():
    fp = FictitiousPlayLearner(PAY, HALF, kappa=1e-4, tau=1.0, noise=0.0, n_rounds=6)
    for s, pc in enumerate(
        [1, 1, 1, 0, 0]
    ):  # the other is TFT: it copies OUR last move
        fp.counts[s] = [pc + 1e-9, 1 - pc + 1e-9]
    q = fp.q_values(0, 6)
    assert q[0] > q[1]  # long horizon: cooperate
    q1 = fp.q_values(0, 1)
    assert q1[1] > q1[0]  # last round: defect


@pytest.mark.parametrize(
    "kind,spec,attr",
    [
        ("natural_gradient", {"eta": 0.1, "v_lr": 0.3, "clip": 6.0}, "logits"),
        ("q_learning", {"alpha_q": 0.1, "gamma": 0.9, "tau": 1.0}, "q"),
        ("fictitious_play", {"kappa": 2.0, "tau": 0.5}, "counts"),
    ],
)
def test_persistence_and_determinism(kind, spec, attr):
    p0 = np.array([0.8, 0.8, 0.2, 0.8, 0.2])

    def match(seed):
        lr = make_learner(kind, spec, p0, PAY, 6, 0.05)
        rng = np.random.default_rng(seed)
        coin = MemoryOnePlayer(np.full((5, 2), 0.5), 0)
        return lr, play_match(coin, lr, PAY, 6, 5, 0.05, rng)

    lr1, out1 = match(3)
    lr2, out2 = match(3)
    assert np.array_equal(out1, out2)
    assert np.allclose(getattr(lr1, attr), getattr(lr2, attr))
    fresh = make_learner(kind, spec, p0, PAY, 6, 0.05)
    assert not np.allclose(getattr(lr1, attr), getattr(fresh, attr))  # it learned
    if kind == "fictitious_play":  # counts persist over the 5 games: 30 observations
        assert lr1.counts.sum() == pytest.approx(fresh.counts.sum() + 5 * 6)


def test_starts_set_initial_cooperation():
    p0 = np.array([0.9, 0.9, 0.1, 0.9, 0.1])
    ng = NaturalGradientLearner(PAY, p0, 0.1)
    assert [round(ng.p_coop(s), 3) for s in range(5)] == p0.tolist()
    ql = QLearner(PAY, p0, 0.1, 0.9, 2.0)
    for s in range(5):
        pc = 1 / (1 + np.exp(-(ql.q[s, 0] - ql.q[s, 1]) / 2.0))
        assert pc == pytest.approx(p0[s], abs=1e-6)
