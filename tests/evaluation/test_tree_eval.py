"""Tests for exact matches on the history tree.

The ground truth never calls the module under test. ``enumerate_trajectories`` walks every
(intended a, intended b, executed a~, executed b~) per round, with the noise kernel
K(e | a) = 1 - eps if e == a else eps, and looks up each policy by the history *in its
owner's view*, built here from tuples of joint codes (no ``HistoryTree``).
"""

import itertools

import numpy as np
import pytest

from sdi.agents.fixed import (
    ALLC,
    ALLD,
    FORGIVER,
    GRIM,
    RANDOM,
    TFT,
    WSLS,
    FixedAgent,
    extortion,
    gtft,
)
from sdi.envs import IteratedMatrixGame, MatrixGame, prisoners_dilemma, stag_hunt
from sdi.evaluation.tree_eval import (
    evaluate_match,
    memory_one_to_tree,
    recovery,
    recovery_slip,
    sample_histories,
    soft_return,
)
from sdi.inference.history_tree import HistoryTree
from sdi.training.rollout import play

DONATION = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
STRATEGIES = {
    "ALLC": ALLC,
    "ALLD": ALLD,
    "TFT": TFT,
    "WSLS": WSLS,
    "GRIM": GRIM,
    "RANDOM": RANDOM,
    "FORGIVER": FORGIVER,
    "GTFT03": gtft(0.3),
    "EXTORT2": extortion(2.0, -1.0, 3.0, 0.0, 2.0),
}


def make_game(n_rounds, noise, stage=DONATION):
    return IteratedMatrixGame(stage, n_rounds=n_rounds, noise=noise)


def random_tree_policy(tree, rng):
    return [rng.dirichlet([1.0, 1.0], size=tree.size(t)) for t in range(tree.n_rounds)]


def own_index(joints):
    """Base-4 index of a tuple of joint codes, first round most significant."""
    i = 0
    for j in joints:
        i = 4 * i + j
    return i


def swap_code(j):
    return 2 * (j % 2) + j // 2


# --- brute-force ground truth ----------------------------------------------------------


def enumerate_trajectories(game, n_rounds, policy0, policy1):
    """All trajectories as (prob, rounds), rounds = [(a, b, a_exec, b_exec), ...].

    Player 0's policy is read at its own history, player 1's at the swapped history.
    """
    eps = game.noise
    payoffs = game.stage.payoffs
    out = []

    def K(e, a):
        return 1 - eps if e == a else eps

    def rec(prob, rounds, joints):
        t = len(joints)
        if t == n_rounds:
            out.append((prob, list(rounds), tuple(joints)))
            return
        h0 = own_index(joints)
        h1 = own_index([swap_code(j) for j in joints])
        for a, b, ae, be in itertools.product((0, 1), repeat=4):
            p = policy0[t][h0][a] * policy1[t][h1][b] * K(ae, a) * K(be, b)
            if p == 0:
                continue
            rounds.append((a, b, ae, be))
            joints.append(2 * ae + be)
            rec(prob * p, rounds, joints)
            joints.pop()
            rounds.pop()

    rec(1.0, [], [])
    assert payoffs.shape == (2, 2, 2)
    return out


def brute_stats(game, n_rounds, policy0, policy1):
    trajs = enumerate_trajectories(game, n_rounds, policy0, policy1)
    payoffs = game.stage.payoffs
    reach = [np.zeros(4**t) for t in range(n_rounds + 1)]
    per_round = np.zeros((n_rounds, 2))
    joint_probs = np.zeros((n_rounds, 4))
    for prob, rounds, joints in trajs:
        for t in range(n_rounds + 1):
            reach[t][own_index(joints[:t])] += prob
        for t, (_, _, ae, be) in enumerate(rounds):
            per_round[t] += prob * payoffs[:, ae, be]
            joint_probs[t, 2 * ae + be] += prob
    return reach, per_round.sum(axis=0), per_round, joint_probs


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_brute_force_random_history_dependent_policies(noise):
    n_rounds = 3
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, noise)
    rng = np.random.default_rng(3)
    p0, p1 = random_tree_policy(tree, rng), random_tree_policy(tree, rng)
    stats = evaluate_match(tree, game, p0, p1)
    reach, returns, per_round, joint_probs = brute_stats(game, n_rounds, p0, p1)
    assert len(stats.reach) == n_rounds + 1
    for t in range(n_rounds + 1):
        np.testing.assert_allclose(stats.reach[t], reach[t], atol=1e-12)
    np.testing.assert_allclose(stats.returns, returns, atol=1e-12)
    np.testing.assert_allclose(stats.per_round, per_round, atol=1e-12)
    np.testing.assert_allclose(stats.joint_probs, joint_probs, atol=1e-12)


def test_brute_force_stag_hunt_asymmetric_policies():
    n_rounds = 3
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, 0.1, stag_hunt(R=4.0, S=-1.0, T=3.0, P=0.0))
    rng = np.random.default_rng(8)
    p0, p1 = random_tree_policy(tree, rng), random_tree_policy(tree, rng)
    stats = evaluate_match(tree, game, p0, p1)
    _, returns, per_round, _ = brute_stats(game, n_rounds, p0, p1)
    np.testing.assert_allclose(stats.returns, returns, atol=1e-12)
    np.testing.assert_allclose(stats.per_round, per_round, atol=1e-12)


def test_reach_sums_to_one_per_level():
    tree = HistoryTree(5)
    rng = np.random.default_rng(0)
    stats = evaluate_match(
        tree,
        make_game(5, 0.07),
        random_tree_policy(tree, rng),
        random_tree_policy(tree, rng),
    )
    for t, r in enumerate(stats.reach):
        assert r.shape == (4**t,)
        assert r.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(stats.joint_probs.sum(axis=1), 1.0, atol=1e-12)


# --- symmetry ---------------------------------------------------------------------------


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_swapping_players_reverses_returns_and_reach(noise):
    n_rounds = 4
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, noise)
    rng = np.random.default_rng(5)
    p0, p1 = random_tree_policy(tree, rng), random_tree_policy(tree, rng)
    a = evaluate_match(tree, game, p0, p1)
    b = evaluate_match(tree, game, p1, p0)
    np.testing.assert_allclose(b.returns, a.returns[::-1], atol=1e-12)
    np.testing.assert_allclose(b.per_round, a.per_round[:, ::-1], atol=1e-12)
    for t in range(n_rounds + 1):
        np.testing.assert_allclose(b.reach[t], a.reach[t][tree.swap(t)], atol=1e-12)
    # CD and DC trade places; CC and DD stay.
    np.testing.assert_allclose(
        b.joint_probs, a.joint_probs[:, [0, 2, 1, 3]], atol=1e-12
    )


def test_identical_policies_give_symmetric_returns():
    tree = HistoryTree(4)
    rng = np.random.default_rng(9)
    p = random_tree_policy(tree, rng)
    stats = evaluate_match(tree, make_game(4, 0.1), p, p)
    assert stats.returns[0] == pytest.approx(stats.returns[1], abs=1e-12)


# --- memory-1 agreement with the env ----------------------------------------------------


def test_memory_one_to_tree_lookup():
    tree = HistoryTree(3)
    table = np.arange(10, dtype=float).reshape(5, 2)
    table = table / table.sum(axis=1, keepdims=True)
    pol = memory_one_to_tree(tree, table)
    assert [p.shape for p in pol] == [(1, 2), (4, 2), (16, 2)]
    np.testing.assert_array_equal(pol[0][0], table[0])
    for j in range(4):
        np.testing.assert_array_equal(pol[1][j], table[1 + j])
    for i in range(16):
        np.testing.assert_array_equal(pol[2][i], table[1 + i % 4])


@pytest.mark.parametrize("n_rounds", [1, 3, 5])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_memory_one_pairs_match_env_expected_returns(n_rounds, noise):
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, noise)
    for (_, t0), (_, t1) in itertools.product(STRATEGIES.items(), repeat=2):
        stats = evaluate_match(
            tree, game, memory_one_to_tree(tree, t0), memory_one_to_tree(tree, t1)
        )
        np.testing.assert_allclose(
            stats.returns, game.expected_returns(t0, t1), atol=1e-10
        )


# --- Monte Carlo against the simulator --------------------------------------------------


@pytest.mark.parametrize("seat0, seat1", [("TFT", "EXTORT2"), ("EXTORT2", "WSLS")])
def test_monte_carlo_matches_exact(seat0, seat1):
    n_rounds, noise, batch = 5, 0.1, 20000
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, noise)
    stats = evaluate_match(
        tree,
        game,
        memory_one_to_tree(tree, STRATEGIES[seat0]),
        memory_one_to_tree(tree, STRATEGIES[seat1]),
    )
    agents = [FixedAgent(STRATEGIES[seat0]), FixedAgent(STRATEGIES[seat1])]
    ro = play(game, agents, batch, np.random.default_rng(11))
    totals = ro.rewards.sum(axis=1)  # (B, 2)
    se = totals.std(axis=0, ddof=1) / np.sqrt(batch)
    assert np.all(np.abs(totals.mean(axis=0) - stats.returns) < 4 * se)


# --- soft return ------------------------------------------------------------------------


@pytest.mark.parametrize("noise", [0.0, 0.1])
@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
def test_soft_return_by_brute_force(noise, alpha):
    n_rounds = 3
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, noise)
    rng = np.random.default_rng(21)
    p0, p1 = random_tree_policy(tree, rng), random_tree_policy(tree, rng)
    expect = 0.0
    payoffs = game.stage.payoffs
    for prob, rounds, joints in enumerate_trajectories(game, n_rounds, p0, p1):
        value = 0.0
        for t, (a, _, ae, be) in enumerate(rounds):
            h0 = own_index(joints[:t])
            value += payoffs[0, ae, be] - alpha * np.log(2 * p0[t][h0][a])
        expect += prob * value
    assert soft_return(tree, game, p0, p1, alpha) == pytest.approx(expect, abs=1e-10)


def test_soft_return_special_cases():
    n_rounds = 4
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, 0.1)
    rng = np.random.default_rng(2)
    p1 = random_tree_policy(tree, rng)
    uniform = [np.full((tree.size(t), 2), 0.5) for t in range(n_rounds)]
    # Uniform policy: KL is 0, soft return is the plain return.
    plain = evaluate_match(tree, game, uniform, p1).returns[0]
    assert soft_return(tree, game, uniform, p1, 2.0) == pytest.approx(plain)
    # Deterministic policy (0 log 0 = 0): KL is log 2 per round, no NaN.
    alld = memory_one_to_tree(tree, ALLD)
    plain = evaluate_match(tree, game, alld, p1).returns[0]
    val = soft_return(tree, game, alld, p1, 0.5)
    assert np.isfinite(val)
    assert val == pytest.approx(plain - 0.5 * n_rounds * np.log(2))


# --- recovery ---------------------------------------------------------------------------


def brute_recovery(game, n_rounds, p0, p1, k):
    """(recovery, per-t slip recovery, pooled slip recovery) by enumeration."""
    n_rounds = int(n_rounds)
    trajs = enumerate_trajectories(game, n_rounds, p0, p1)
    num = den = 0.0
    s_num = np.zeros(n_rounds)
    s_den = np.zeros(n_rounds)
    for prob, rounds, joints in trajs:
        for t in range(1, n_rounds - k):
            cc_later = joints[t + k] == 0
            if joints[t - 1] == 0 and joints[t] in (1, 2):
                den += prob
                num += prob * cc_later
            a, b, ae, be = rounds[t]
            slip0, slip1 = (a == 0 and ae == 1), (b == 0 and be == 1)
            if joints[t - 1] == 0 and ((slip0 and be == 0) or (slip1 and ae == 0)):
                if slip0 != slip1 or not (slip0 and slip1):
                    s_den[t] += prob
                    s_num[t] += prob * cc_later
    per_t = np.where(s_den > 0, s_num / np.where(s_den > 0, s_den, 1), np.nan)
    ts = [t for t in range(1, n_rounds - k) if t + k <= n_rounds - 2]
    pd_ = s_den[ts].sum()
    pooled = s_num[ts].sum() / pd_ if pd_ > 0 else np.nan
    return (num / den if den > 0 else np.nan), per_t, pooled


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("noise", [0.1, 0.25])
def test_recovery_and_recovery_slip_by_brute_force(k, noise):
    n_rounds = 4
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, noise)
    rng = np.random.default_rng(40 + k)
    p0, p1 = random_tree_policy(tree, rng), random_tree_policy(tree, rng)
    stats = evaluate_match(tree, game, p0, p1)
    rec, per_t, pooled = brute_recovery(game, n_rounds, p0, p1, k)
    assert recovery(stats, k) == pytest.approx(rec, abs=1e-12)
    got_t, got_pooled = recovery_slip(tree, game, p0, p1, k)
    assert got_t.shape == (n_rounds,)
    np.testing.assert_allclose(got_t, per_t, atol=1e-12)  # NaNs match too
    if np.isnan(pooled):
        assert np.isnan(got_pooled)
    else:
        assert got_pooled == pytest.approx(pooled, abs=1e-12)


def test_recovery_slip_defined_and_nan_pattern():
    tree = HistoryTree(4)
    game = make_game(4, 0.1)
    rng = np.random.default_rng(1)
    p0, p1 = random_tree_policy(tree, rng), random_tree_policy(tree, rng)
    per_t, pooled = recovery_slip(tree, game, p0, p1, 1)
    assert np.isnan(per_t[0]) and np.isnan(per_t[3])
    assert np.all(np.isfinite(per_t[1:3]))
    assert np.isfinite(pooled)
    # k = 2: only t = 1 exists, and t + k = 3 > T - 2, so the pool is empty.
    per_t, pooled = recovery_slip(tree, game, p0, p1, 2)
    assert np.isfinite(per_t[1]) and np.isnan(pooled)


def test_recovery_without_noise_and_unbreakable_pair():
    tree = HistoryTree(5)
    game = make_game(5, 0.0)
    allc = memory_one_to_tree(tree, ALLC)
    stats = evaluate_match(tree, game, allc, allc)
    assert np.isnan(recovery(stats, 1))  # CC forever: no break to recover from
    per_t, pooled = recovery_slip(tree, game, allc, allc, 1)
    assert np.all(np.isnan(per_t)) and np.isnan(pooled)


@pytest.mark.parametrize("noise", [0.05])
def test_wsls_recovers_more_than_tft(noise):
    n_rounds, k = 6, 2
    tree = HistoryTree(n_rounds)
    game = make_game(n_rounds, noise)
    tft, wsls = (memory_one_to_tree(tree, x) for x in (TFT, WSLS))
    s_tft = evaluate_match(tree, game, tft, tft)
    s_wsls = evaluate_match(tree, game, wsls, wsls)
    assert recovery(s_wsls, k) > recovery(s_tft, k) + 0.2
    _, pooled_tft = recovery_slip(tree, game, tft, tft, k)
    _, pooled_wsls = recovery_slip(tree, game, wsls, wsls, k)
    assert pooled_wsls > pooled_tft + 0.2
    # A slip by TFT-TFT leads to alternating CD, DC: CC two rounds on needs another error.
    assert pooled_tft < 0.2


# --- sampling ---------------------------------------------------------------------------


def test_sample_histories_matches_reach():
    n_rounds, n = 3, 200000
    tree = HistoryTree(n_rounds)
    rng = np.random.default_rng(6)
    stats = evaluate_match(
        tree,
        make_game(n_rounds, 0.1),
        random_tree_policy(tree, rng),
        random_tree_policy(tree, rng),
    )
    draws = sample_histories(stats, n, np.random.default_rng(7))
    assert draws.shape == (n, n_rounds)
    assert draws.min() >= 0 and draws.max() <= 3
    freq = np.bincount(tree.index_of(draws), minlength=4**n_rounds) / n
    p = stats.reach[n_rounds]
    se = np.sqrt(p * (1 - p) / n)
    assert np.all(np.abs(freq - p) < 4 * se + 1e-12)
    # Same seed, same draws.
    again = sample_histories(stats, 50, np.random.default_rng(7))
    np.testing.assert_array_equal(
        again, sample_histories(stats, 50, np.random.default_rng(7))
    )


def test_sample_histories_never_draws_impossible_history():
    tree = HistoryTree(3)
    game = make_game(3, 0.0)
    stats = evaluate_match(
        tree, game, memory_one_to_tree(tree, ALLD), memory_one_to_tree(tree, TFT)
    )
    draws = sample_histories(stats, 100, np.random.default_rng(0))
    # ALLD vs TFT, no noise: rounds are DC (own D, other C) then DD, DD.
    assert np.all(draws == [2, 3, 3])
    assert sample_histories(stats, 0, np.random.default_rng(0)).shape == (0, 3)


# --- errors -----------------------------------------------------------------------------


def test_errors():
    tree = HistoryTree(3)
    game = make_game(3, 0.1)
    good = memory_one_to_tree(tree, TFT)

    with pytest.raises(ValueError, match="rounds"):
        evaluate_match(tree, make_game(4, 0.1), good, good)

    asym = MatrixGame(
        payoffs=np.stack([[[2.0, -1.0], [3.0, 0.0]], [[2.0, 3.0], [-1.0, 1.0]]]),
        action_names=("C", "D"),
    )
    with pytest.raises(ValueError, match="symmetric"):
        evaluate_match(tree, IteratedMatrixGame(asym, 3, 0.1), good, good)

    three = MatrixGame(payoffs=np.zeros((2, 3, 3)), action_names=("a", "b", "c"))
    with pytest.raises(ValueError, match="two-action"):
        evaluate_match(tree, IteratedMatrixGame(three, 3, 0.1), good, good)

    with pytest.raises(ValueError, match="levels"):
        evaluate_match(tree, game, good[:2], good)
    wrong_shape = [p.copy() for p in good]
    wrong_shape[2] = wrong_shape[2][:4]
    with pytest.raises(ValueError, match="shape"):
        evaluate_match(tree, game, good, wrong_shape)
    bad_sum = [p.copy() for p in good]
    bad_sum[1][0] = [0.5, 0.6]
    with pytest.raises(ValueError, match="sum to 1"):
        evaluate_match(tree, game, bad_sum, good)
    negative = [p.copy() for p in good]
    negative[1][0] = [1.5, -0.5]
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_match(tree, game, good, negative)

    with pytest.raises(ValueError, match="alpha"):
        soft_return(tree, game, good, good, -1.0)
    with pytest.raises(ValueError, match="shape"):
        memory_one_to_tree(tree, np.full((4, 2), 0.5))
    with pytest.raises(ValueError, match="sum to 1"):
        memory_one_to_tree(tree, np.full((5, 2), 0.7))

    stats = evaluate_match(tree, game, good, good)
    for k in (0, -1, 1.5):
        with pytest.raises(ValueError, match="k must"):
            recovery(stats, k)
        with pytest.raises(ValueError, match="k must"):
            recovery_slip(tree, game, good, good, k)
    with pytest.raises(ValueError, match="n must"):
        sample_histories(stats, -1, np.random.default_rng(0))
