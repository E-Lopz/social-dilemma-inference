"""Independent validation of ``sdi.evaluation.tree_eval`` (adversarial, by a second author).

Ground truths here share no code with the module or with ``test_tree_eval.py``:

- a vectorised simulator that records intended and executed moves and tracks each player's
  own-view history index by hand, for Monte Carlo checks of ``recovery`` and
  ``recovery_slip`` (standard errors clustered by episode);
- an enumeration over tuples of joint codes with hand-written payoff tables;
- an explicit tuple-keyed decoding of ``sample_histories``.
"""

import itertools
import time

import numpy as np
import pytest

from sdi.envs import IteratedMatrixGame, prisoners_dilemma, stag_hunt
from sdi.evaluation.tree_eval import (
    evaluate_match,
    memory_one_to_tree,
    recovery,
    recovery_slip,
    sample_histories,
    soft_return,
)
from sdi.inference.history_tree import HistoryTree

DONATION = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
# Hand-written stag hunt, rows = own move (Stag = C, Hare = D), columns = other's move.
SH_OWN = np.array([[5.0, -2.0], [3.0, 1.0]])
STAG_HUNT = stag_hunt(R=5.0, S=-2.0, T=3.0, P=1.0)


def histories(t):
    """Every history of length t as a tuple of joint codes, in index order."""
    return list(itertools.product(range(4), repeat=t))


def tuple_index(h):
    return sum(j * 4 ** (len(h) - 1 - k) for k, j in enumerate(h))


def other_view(h):
    """Player 1's view: swap own and other in every joint code (CD <-> DC)."""
    return tuple(2 * (j % 2) + j // 2 for j in h)


def tuple_policy(n_rounds, rng, low=0.0, high=1.0):
    """A history-dependent policy as {history tuple: P(C)}."""
    return {h: rng.uniform(low, high) for t in range(n_rounds) for h in histories(t)}


def to_tree(policy, n_rounds):
    """{tuple: P(C)} as a tree policy (row = history index in the owner's own view)."""
    out = []
    for t in range(n_rounds):
        level = np.zeros((4**t, 2))
        for h in histories(t):
            level[tuple_index(h)] = [policy[h], 1.0 - policy[h]]
        out.append(level)
    return out


# --- Monte Carlo of recovery and recovery_slip -----------------------------------------


def simulate(n_rounds, eps, p0, p1, n, rng):
    """Play n episodes; return intended (a, b) and executed (ae, be) moves, each (n, T).

    ``p0``, ``p1`` are tree policies in their owners' views; each player's own-view index
    is updated by hand (own move first), with no call to ``HistoryTree``.
    """
    h0 = np.zeros(n, dtype=np.int64)
    h1 = np.zeros(n, dtype=np.int64)
    a = np.zeros((n, n_rounds), dtype=np.int64)
    b, ae, be = a.copy(), a.copy(), a.copy()
    for t in range(n_rounds):
        a[:, t] = rng.random(n) >= p0[t][h0, 0]  # 0 = C with prob P(C)
        b[:, t] = rng.random(n) >= p1[t][h1, 0]
        ae[:, t] = np.where(rng.random(n) < eps, 1 - a[:, t], a[:, t])
        be[:, t] = np.where(rng.random(n) < eps, 1 - b[:, t], b[:, t])
        h0 = 4 * h0 + 2 * ae[:, t] + be[:, t]
        h1 = 4 * h1 + 2 * be[:, t] + ae[:, t]
    return a, b, ae, be


def clustered_ratio(succ, events):
    """Ratio sum(succ) / sum(events) and its delta-method SE, clustered by episode.

    ``succ`` and ``events`` are (n_episodes,) counts summed over the pooled rounds.
    """
    total = events.sum()
    r = succ.sum() / total
    se = np.sqrt(((succ - r * events) ** 2).sum()) / total
    return r, se


@pytest.mark.parametrize("k", [1, 2])
def test_recovery_and_slip_by_monte_carlo(k):
    n_rounds, eps, n = 5, 0.1, 400_000
    tree = HistoryTree(n_rounds)
    game = IteratedMatrixGame(DONATION, n_rounds=n_rounds, noise=eps)
    prng = np.random.default_rng(100 + k)
    # Cooperative-leaning random policies so that CC histories, and breaks, are common.
    p0 = to_tree(tuple_policy(n_rounds, prng, 0.35, 0.97), n_rounds)
    p1 = to_tree(tuple_policy(n_rounds, prng, 0.35, 0.97), n_rounds)
    a, b, ae, be = simulate(n_rounds, eps, p0, p1, n, np.random.default_rng(7 + k))
    joint = 2 * ae + be  # player 0's view

    # recovery: A_t = CC at t-1, CD or DC at t; success = CC at t + k; 1 <= t, t+k <= T-1.
    ev = np.zeros(n)
    su = np.zeros(n)
    for t in range(1, n_rounds - k):
        brk = (joint[:, t - 1] == 0) & np.isin(joint[:, t], (1, 2))
        ev += brk
        su += brk & (joint[:, t + k] == 0)
    r, se = clustered_ratio(su, ev)
    stats = evaluate_match(tree, game, p0, p1)
    assert abs(recovery(stats, k) - r) < 4 * se

    # recovery_slip: exactly one slip (intended C, executed D), the other's EXECUTED move C.
    per_t, pooled = recovery_slip(tree, game, p0, p1, k)
    slip0 = (a == 0) & (ae == 1)
    slip1 = (b == 0) & (be == 1)
    event = (slip0 ^ slip1) & ((slip0 & (be == 0)) | (slip1 & (ae == 0)))
    ev = np.zeros(n)
    su = np.zeros(n)
    for t in range(n_rounds):
        if not (t >= 1 and t + k <= n_rounds - 1):
            assert np.isnan(per_t[t])
            continue
        e_t = event[:, t] & (joint[:, t - 1] == 0)
        s_t = e_t & (joint[:, t + k] == 0)
        m = e_t.sum()
        p_hat = s_t.sum() / m
        assert m > 1000
        assert abs(per_t[t] - p_hat) < 4 * np.sqrt(p_hat * (1 - p_hat) / m)
        if t + k <= n_rounds - 2:
            ev += e_t
            su += s_t
    r, se = clustered_ratio(su, ev)
    assert abs(pooled - r) < 4 * se


def test_slip_excludes_reverse_slips_and_counts_other_flip_to_c():
    """The other's executed C includes its intended D flipped to C (a reverse slip).

    ALLD for player 1 at eps: player 1 executes C only by a flip. With player 0 ALLC,
    the round-t event S_t (player 0 slipped, player 1 executed C) has probability
    P(CC at t-1) * eps * eps. If the code demanded the other's *intended* C, P(S_t) would
    be 0 and every per-t value NaN; if it ignored the other's move, the recovery would
    mix in DD children. The exact answer is checked by hand at T = 3, k = 1, t = 1:
    after (CC, DC) at rounds 0-1, round 2 is CC with prob (1 - eps) * eps.
    """
    n_rounds, eps = 3, 0.2
    tree = HistoryTree(n_rounds)
    game = IteratedMatrixGame(DONATION, n_rounds=n_rounds, noise=eps)
    allc = [np.tile([1.0, 0.0], (4**t, 1)) for t in range(n_rounds)]
    alld = [np.tile([0.0, 1.0], (4**t, 1)) for t in range(n_rounds)]
    per_t, pooled = recovery_slip(tree, game, allc, alld, 1)
    assert per_t[1] == pytest.approx((1 - eps) * eps, abs=1e-12)
    assert np.isnan(per_t[0]) and np.isnan(per_t[2])
    assert np.isnan(pooled)  # t + k <= T - 2 = 1 has no t >= 1


# --- explicit-tuple brute force of evaluate_match, stag hunt, T = 4 ---------------------


@pytest.mark.parametrize("eps", [0.0, 0.1])
def test_evaluate_match_tuple_brute_force_stag_hunt(eps):
    n_rounds = 4
    assert np.array_equal(STAG_HUNT.payoffs[0], SH_OWN)  # our hand table is the game's
    tree = HistoryTree(n_rounds)
    game = IteratedMatrixGame(STAG_HUNT, n_rounds=n_rounds, noise=eps)
    prng = np.random.default_rng(55)
    pol0, pol1 = tuple_policy(n_rounds, prng), tuple_policy(n_rounds, prng)

    def kern(e, x):
        return 1 - eps if e == x else eps

    reach = [{h: 0.0 for h in histories(t)} for t in range(n_rounds + 1)]
    per_round = np.zeros((n_rounds, 2))
    joint_probs = np.zeros((n_rounds, 4))
    soft = 0.0
    alpha = 0.4
    reach[0][()] = 1.0
    for t in range(n_rounds):
        for h in histories(t):
            ph = reach[t][h]
            c0, c1 = pol0[h], pol1[other_view(h)]
            for x0, x1, e0, e1 in itertools.product((0, 1), repeat=4):
                pa = c0 if x0 == 0 else 1 - c0
                pb = c1 if x1 == 0 else 1 - c1
                p = ph * pa * pb * kern(e0, x0) * kern(e1, x1)
                reach[t + 1][(*h, 2 * e0 + e1)] += p
                joint_probs[t, 2 * e0 + e1] += p
                # Executed moves pay: player 1 gets SH_OWN[its move, player 0's move].
                per_round[t] += p * np.array([SH_OWN[e0, e1], SH_OWN[e1, e0]])
                if pa > 0:
                    soft += p * (SH_OWN[e0, e1] - alpha * np.log(2 * pa))

    stats = evaluate_match(tree, game, to_tree(pol0, n_rounds), to_tree(pol1, n_rounds))
    for t in range(n_rounds + 1):
        for h, p in reach[t].items():
            assert stats.reach[t][tuple_index(h)] == pytest.approx(p, abs=1e-13)
    np.testing.assert_allclose(stats.joint_probs, joint_probs, atol=1e-13)
    np.testing.assert_allclose(stats.per_round, per_round, atol=1e-12)
    np.testing.assert_allclose(stats.returns, per_round.sum(axis=0), atol=1e-12)
    got = soft_return(
        tree, game, to_tree(pol0, n_rounds), to_tree(pol1, n_rounds), alpha
    )
    assert got == pytest.approx(soft, abs=1e-11)


def test_memory_one_lookup_in_player_one_seat():
    """A memory-1 table in seat 1 reads its own view: CD and DC swap relative to seat 0.

    Player 0 plays C, then D forever. Player 1 cooperates after START, CC and CD (own C,
    other D) and defects after DC and DD. No noise: round 0 is CC, round 1 is DC in
    player 0's view, which player 1 sees as CD, so it cooperates again in round 2. A
    lookup without the swap would read DC and defect.
    """
    n_rounds = 3
    tree = HistoryTree(n_rounds)
    game = IteratedMatrixGame(DONATION, n_rounds=n_rounds, noise=0.0)
    p0 = [
        np.array([[1.0, 0.0]]),
        np.tile([0.0, 1.0], (4, 1)),
        np.tile([0.0, 1.0], (16, 1)),
    ]
    table = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    stats = evaluate_match(tree, game, p0, memory_one_to_tree(tree, table))
    # Rounds in player 0's view: CC, DC, then player 0 D and player 1 C (its obs CD) -> DC.
    assert stats.reach[3][tuple_index((0, 2, 2))] == pytest.approx(1.0)


# --- sample_histories decoding -----------------------------------------------------------


def test_sample_histories_decoding_vs_tuple_enumeration():
    n_rounds, n = 3, 120_000
    tree = HistoryTree(n_rounds)
    game = IteratedMatrixGame(DONATION, n_rounds=n_rounds, noise=0.1)
    prng = np.random.default_rng(31)
    pol0, pol1 = tuple_policy(n_rounds, prng), tuple_policy(n_rounds, prng)
    stats = evaluate_match(tree, game, to_tree(pol0, n_rounds), to_tree(pol1, n_rounds))
    draws = sample_histories(stats, n, np.random.default_rng(32))
    counts = {}
    for row in map(tuple, draws.tolist()):
        counts[row] = counts.get(row, 0) + 1
    for h in histories(n_rounds):
        p = stats.reach[n_rounds][tuple_index(h)]  # round 0 most significant
        freq = counts.get(h, 0) / n
        assert abs(freq - p) < 4 * np.sqrt(p * (1 - p) / n) + 1e-12


def test_sample_histories_inverse_cdf_is_exact():
    """A stub generator pins u; the drawn history is the one whose CDF interval holds u."""
    n_rounds = 2
    tree = HistoryTree(n_rounds)
    game = IteratedMatrixGame(DONATION, n_rounds=n_rounds, noise=0.1)
    prng = np.random.default_rng(4)
    pol0, pol1 = tuple_policy(n_rounds, prng), tuple_policy(n_rounds, prng)
    stats = evaluate_match(tree, game, to_tree(pol0, n_rounds), to_tree(pol1, n_rounds))
    p = np.array([stats.reach[2][tuple_index(h)] for h in histories(2)])
    mids = np.cumsum(p) - p / 2  # the middle of each history's CDF interval

    class Stub:
        def random(self, size):
            assert size == len(mids)
            return mids.copy()

    draws = sample_histories(stats, len(mids), Stub())
    assert [tuple(r) for r in draws.tolist()] == histories(2)


def test_sample_histories_never_returns_zero_probability_last_history():
    """Round-off can leave the CDF's last entry below the largest ``rng.random`` value.

    Then the clip used to return the last history even when its probability is 0.
    """
    n_rounds = 4
    tree = HistoryTree(n_rounds)
    game = IteratedMatrixGame(DONATION, n_rounds=n_rounds, noise=0.0)
    rng = np.random.default_rng(9)
    p0 = [rng.dirichlet([1, 1], size=4**t) for t in range(n_rounds)]
    p0[0] = np.array([[1.0, 0.0]])  # player 0 opens with C: no history starts with D
    p1 = [rng.dirichlet([1, 1], size=4**t) for t in range(n_rounds)]
    stats = evaluate_match(tree, game, p0, p1)
    p = stats.reach[-1]
    assert np.cumsum(p / p.sum())[-1] < np.nextafter(1.0, 0.0)  # the round-off case

    class Top:
        def random(self, size):
            return np.full(size, np.nextafter(1.0, 0.0))  # largest value random() gives

    draws = sample_histories(stats, 3, Top())
    assert np.all(p[tree.index_of(draws)] > 0)


# --- speed --------------------------------------------------------------------------------


def test_speed_at_seven_rounds():
    n_rounds = 7
    tree = HistoryTree(n_rounds)
    game = IteratedMatrixGame(DONATION, n_rounds=n_rounds, noise=0.05)
    rng = np.random.default_rng(0)
    p0 = [rng.dirichlet([1, 1], size=4**t) for t in range(n_rounds)]
    p1 = memory_one_to_tree(tree, np.full((5, 2), 0.5))
    start = time.perf_counter()
    stats = evaluate_match(tree, game, p0, p1)
    soft_return(tree, game, p0, p1, 0.1)
    for k in (1, 2):
        recovery(stats, k)
        recovery_slip(tree, game, p0, p1, k)
    sample_histories(stats, 10_000, rng)
    assert time.perf_counter() - start < 5.0
