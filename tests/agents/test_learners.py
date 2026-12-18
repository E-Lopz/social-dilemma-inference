"""Tests of the unmodeled learners (sdi.agents.learners)."""

import itertools

import numpy as np
import pytest

from sdi.agents.fixed import TFT
from sdi.agents.learners import (
    N_STATES,
    BushMostellerLearner,
    FictitiousPlayLearner,
    KLNaturalLearner,
    QLearner,
    ReinforceTableLearner,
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
        lr = ReinforceTableLearner(PAY, HALF, 0.1, seat=seat)
        # own view: seat 0 is (own C, partner D) = state 2; seat 1 is (own D, partner C) = 3
        assert lr._state(joints) == (2 if seat == 0 else 3)
        assert lr._state(joints, 0) == 0
        assert lr._reward(j(0, 1)) == (-1.0 if seat == 0 else 3.0)


def test_reinforce_table_update_by_hand():
    lr = ReinforceTableLearner(PAY, HALF, eta=0.5, v_lr=0.5, clip=6.0)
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


def test_reinforce_table_sums_visit_advantages_with_a_nonzero_baseline():
    lr = ReinforceTableLearner(PAY, np.array([0.3] * 5), eta=0.2)
    before = lr.logits.copy()
    lr.seen[1], lr.v[1] = True, 1.0
    # seat 1; joints (seat0, seat1): t0 (C, C) -> s=0; t1 (C, C) from CC: own C;
    # t2 (C, D) from CC: own D; t3 (D, C) from (own D, partner C): s=3, own C; t4 as t1 from s=3
    joints = np.array([j(0, 0), j(0, 0), j(0, 1), j(1, 0), j(0, 0)])
    # rewards of seat 1: 2, 2, 3, -1, 2 -> G = [8, 6, 4, 1, 2]
    lr.end_game(joints)
    # state CC (1) visited at t1 (own C, G=6) and t2 (own D, G=4), baseline 1: A(C)=5, A(D)=3
    assert lr.logits[1, 0] - before[1, 0] == pytest.approx(0.2 * 5.0)
    assert lr.logits[1, 1] - before[1, 1] == pytest.approx(0.2 * 3.0)
    # state 0 first visit: advantage 0; unvisited state 4 untouched
    assert np.allclose(lr.logits[0], before[0]) and np.allclose(lr.logits[4], before[4])
    # state 3 visited at t3 and t4, both first-visit within the game history: t3 sets nothing
    # because seen[3] was False before the game, so its advantages are 0 and V[3] = G at t3
    assert np.allclose(lr.logits[3], before[3])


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


def test_fictitious_play_does_not_count_noise_twice():
    # one round left, the other cooperated in 90% of the observed (executed) moves; noise 0.2
    # only affects our own move: Q(C) = 0.8*(0.9*2 + 0.1*-1) + 0.2*(0.9*3 + 0.1*0)
    fp = FictitiousPlayLearner(PAY, HALF, kappa=1.0, tau=1.0, noise=0.2, n_rounds=1)
    fp.counts[:] = [[90.0, 10.0]] * 5
    q = fp.q_values(0, 1)
    assert q[0] == pytest.approx(0.8 * (0.9 * 2 - 0.1) + 0.2 * (0.9 * 3))
    assert q[1] == pytest.approx(0.8 * (0.9 * 3) + 0.2 * (0.9 * 2 - 0.1))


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
        ("reinforce_table", {"eta": 0.1, "v_lr": 0.3, "clip": 6.0}, "logits"),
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
    ng = ReinforceTableLearner(PAY, p0, 0.1)
    assert [round(ng.p_coop(s), 3) for s in range(5)] == p0.tolist()
    ql = QLearner(PAY, p0, 0.1, 0.9, 2.0)
    for s in range(5):
        pc = 1 / (1 + np.exp(-(ql.q[s, 0] - ql.q[s, 1]) / 2.0))
        assert pc == pytest.approx(p0[s], abs=1e-6)


# --- KL / natural-gradient learner (report Eq. 8, Prop. 2) --------------------------------


def test_kl_learner_update_by_hand():
    """Two games, advantages by hand (pi = 1/2 gives importance weights +-1, then
    pi = sigmoid(+-1) gives 1/pi - 1 = e^{-1} and e)."""
    e = np.e
    lr = KLNaturalLearner(PAY, HALF, eta=0.5, v_lr=0.5, clip=6.0)
    # Game 1 (seat 1 rewards 2, -1, 0; G = [1, -1, 0]); no baseline yet (c = 0), pi = 1/2.
    # s0: own C -> A(C) = 1, A(D) = -1. s1 (CC): own C, G = -1 -> A(C) = -1, A(D) = 1.
    # s2 (own C, partner D): own D, G = 0 -> 0.
    lr.end_game(np.array([j(0, 0), j(1, 0), j(1, 1)]))
    assert np.allclose(lr.logits[0], [0.5, -0.5])
    assert np.allclose(lr.logits[1], [-0.5, 0.5])
    assert np.allclose(lr.logits[2], 0.0)
    assert np.allclose(lr.base, [1.0, -1.0, 0.0])
    # Game 2: CC, CC, (C, D); rewards 2, 2, 3; G = [7, 5, 3]; baseline c = [1, -1, 0], so
    # G - c = [6, 6, 3]. pi(C | s0) = sigmoid(1), pi(C | s1) = sigmoid(-1).
    before = lr.logits.copy()
    lr.end_game(np.array([j(0, 0), j(0, 0), j(0, 1)]))
    # s0 (one visit, own C): A(C) = (1/pi - 1) 6 = 6/e, A(D) = -6
    assert np.allclose(lr.logits[0] - before[0], 0.5 * np.array([6 / e, -6.0]))
    # s1 (two visits: own C with G - c = 6, own D with G - c = 3):
    #   A(C) = ((1/pi_C - 1) 6 - 3) / 2 = (6e - 3) / 2,  A(D) = (-6 + (1/pi_D - 1) 3) / 2
    #   with pi_D(s1) = sigmoid(1): 1/pi_D - 1 = 1/e
    want = 0.5 * np.array([(6 * e - 3) / 2, (-6 + 3 / e) / 2])
    # visits of s1 are rounds 2 and 3 of game 2 (state after CC): both have G - c = 6 and 3
    assert np.allclose(lr.logits[1] - before[1], want)
    assert np.allclose(lr.base, [1.0 + 0.5 * 6, -1.0 + 0.5 * 6, 0.0 + 0.5 * 3])


def _true_advantages_two_rounds(p_learner, q_ours):
    """Exact A(s, b) = Q(s, b) - V(s) of the learner (seat 1) for T = 2, noise 0: our move
    is C w.p. ``q_ours`` in every state, the learner's is C w.p. ``p_learner[s]``."""

    def r(b, a):  # a = ours, b = the learner's
        return PAY[1][a, b]

    pa = np.array([q_ours, 1 - q_ours])

    def v1(s):  # value of the last round
        pb = np.array([p_learner[s], 1 - p_learner[s]])
        return sum(pb[b] * pa[a] * r(b, a) for b in (0, 1) for a in (0, 1))

    q0 = np.array(
        [sum(pa[a] * (r(b, a) + v1(1 + 2 * b + a)) for a in (0, 1)) for b in (0, 1)]
    )
    pb0 = np.array([p_learner[0], 1 - p_learner[0]])
    adv0 = q0 - pb0 @ q0
    adv1 = {}
    for s in range(1, 5):
        q1 = np.array([sum(pa[a] * r(b, a) for a in (0, 1)) for b in (0, 1)])
        pb = np.array([p_learner[s], 1 - p_learner[s]])
        adv1[s] = q1 - pb @ q1
    return adv0, adv1


def test_kl_advantage_estimate_is_unbiased_by_enumeration():
    """E[A_hat(s0, b)] = A(s0, b) and E[A_hat(s, b) 1(s visited in round 2)] = P(s) A(s, b)
    for T = 2 and no noise, with a baseline that does not read the learner's move."""
    p_l, q_o = np.random.default_rng(0).uniform(0.15, 0.85, N_STATES), 0.35
    lr = KLNaturalLearner(PAY, np.full(5, 0.5), eta=0.1, p_min=1e-9)
    g = np.log(p_l / (1 - p_l)) / 2
    lr.logits = np.stack([g, -g], axis=1)
    lr.base = np.array([3.7, -2.1])  # any numbers: they must not move the mean
    adv0, adv1 = _true_advantages_two_rounds(p_l, q_o)
    mean0, mean1, p_visit = np.zeros(2), np.zeros((N_STATES, 2)), np.zeros(N_STATES)
    for b0, a0, b1, a1 in itertools.product((0, 1), repeat=4):
        pb0 = p_l[0] if b0 == 0 else 1 - p_l[0]
        pa0 = q_o if a0 == 0 else 1 - q_o
        s1 = 1 + 2 * b0 + a0
        pb1 = p_l[s1] if b1 == 0 else 1 - p_l[s1]
        pa1 = q_o if a1 == 0 else 1 - q_o
        prob = pb0 * pa0 * pb1 * pa1
        a_hat = lr.advantage_estimate(np.array([j(a0, b0), j(a1, b1)]))
        mean0 += prob * a_hat[0]
        mean1[s1] += prob * a_hat[s1]
        p_visit[s1] += prob
    assert np.allclose(mean0, adv0)
    for s in range(1, 5):
        assert np.allclose(mean1[s], p_visit[s] * adv1[s])


def test_held_out_learners_run_and_are_deterministic_given_the_rng():
    specs = [
        ("fictitious_play_m2", {"kappa": 2.0, "tau": 0.5}),
        ("q_epsilon_m2", {"alpha_q": 0.3, "gamma": 0.9, "eps": 0.1}),
        ("bush_mosteller", {"lr": 0.2, "beta": 1.0, "aspiration": 1.0}),
        ("kl_natural", {"eta": 0.1}),
    ]
    for kind, spec in specs:
        out = []
        for _ in range(2):
            lrn = make_learner(
                kind, spec, np.array([0.8, 0.8, 0.2, 0.8, 0.2]), PAY, 6, 0.05
            )
            joints = play_match(
                MemoryOnePlayer(TFT, 0), lrn, PAY, 6, 5, 0.05, np.random.default_rng(3)
            )
            out.append(joints)
            assert 0.0 <= lrn.last_p <= 1.0
        assert np.array_equal(out[0], out[1])


def test_bush_mosteller_update_by_hand():
    def fresh():
        return BushMostellerLearner(
            PAY, np.full(5, 0.5), lr=0.5, beta=1.0, aspiration=1.0
        )

    # seat 1 plays C and gets 2 (CC): sigma = tanh(1) > 0: p += 0.5 tanh(1) (1 - p)
    lr = fresh()
    lr.end_game(np.array([j(0, 0)]))
    assert lr.p[0] == pytest.approx(0.5 + 0.5 * np.tanh(1.0) * 0.5)
    # plays D and gets 3: sigma = tanh(2): the probability of D rises
    lr = fresh()
    lr.end_game(np.array([j(0, 1)]))
    assert lr.p[0] == pytest.approx(1 - (0.5 + 0.5 * np.tanh(2.0) * 0.5))
    # plays D and gets 0 < A: sigma = tanh(-1) < 0: pD += 0.5 sigma pD
    lr = fresh()
    lr.end_game(np.array([j(1, 1)]))
    assert lr.p[0] == pytest.approx(1 - (0.5 + 0.5 * np.tanh(-1.0) * 0.5))
