"""Adversarial validation of ``sdi.inference.maxent_opponent``.

Independent of ``test_maxent_opponent.py``: histories are explicit tuples of
``(own, other)`` moves, the reputation sum is built by a recursion (not a power sum), the
opponent's policy is computed from ITS OWN view (its own payoff ``payoffs[0, a, y]``,
copying OUR last move ``y``), and the posterior is a depth-first product of likelihoods.
"""

import math
import time
import warnings

import numpy as np
import pytest

from sdi.inference.history_tree import HistoryTree
from sdi.inference.maxent_opponent import (
    FEATURES,
    FeatureConfig,
    feature_table,
    filter_tree,
    game_log_likelihoods,
    log_observed_probs,
    make_grid,
    memory_one_tables,
    type_tree_policy,
)

C, D = 0, 1
F = len(FEATURES)


def game(R, S, T, P):
    a = np.array([[R, S], [T, P]], dtype=float)
    return np.stack([a, a.T])


DONATION = game(2, -1, 3, 0)
STAG = game(4, 0, 3, 2)  # with aspiration 1, mutual D (P = 2) is a "win"
GAMES = {"donation": DONATION, "stag": STAG}


# --- independent ground truth ------------------------------------------------------------


def our_view_features(hist, b, payoffs, rho, asp):
    """Features of the other's next move b; hist = ((own, other), ...) in OUR view."""
    t = len(hist)
    opening = 1.0 if (t == 0 and b == C) else 0.0
    nice = 1.0 if (t > 0 and b == C) else 0.0
    recip = wsls = 0.0
    if t:
        o, x = hist[-1]
        recip = 1.0 if b == o else 0.0
        other_payoff = payoffs[1][o][x]  # the other's payoff, from our seat
        wsls = (
            (1.0 if b == x else 0.0) if other_payoff > asp else (1.0 if b != x else 0.0)
        )
    coop_mass = total = 0.0  # recursion: s <- rho s + new
    for o, _ in hist:
        coop_mass = rho * coop_mass + (1.0 if o == C else 0.0)
        total = rho * total + 1.0
    mu = (1.0 + coop_mass) / (2.0 + total)
    rep = (2.0 * mu - 1.0) if b == C else 0.0
    return (opening, nice, recip, wsls, rep)


def eye_features(own_hist, b, payoffs, rho, asp):
    """The opponent's features from ITS OWN view: own_hist = ((its move a, our move y), ...)."""
    t = len(own_hist)
    f = [0.0] * F
    if b == C:
        f[0 if t == 0 else 1] = 1.0
    if t:
        a, y = own_hist[-1]
        f[2] = float(b == y)  # copies its "other" = us
        if payoffs[0][a][y] > asp:  # its OWN payoff, from its own seat
            f[3] = float(b == a)
        else:
            f[3] = float(b != a)
    num, den = 1.0, 2.0
    for k, (_, y) in enumerate(own_hist):  # OUR record
        w = rho ** (t - 1 - k)
        num += w * (y == C)
        den += w
    if b == C:
        f[4] = 2.0 * num / den - 1.0
    return f


def log_sigmoid(z):
    return -math.log1p(math.exp(-z)) if z >= 0 else z - math.log1p(math.exp(z))


def log_ell(hist, lam, payoffs, rho, asp, eps):
    """(log l(C), log l(D)) for the other's EXECUTED move."""
    z = sum(
        w * (a - b)
        for w, a, b in zip(
            lam,
            our_view_features(hist, C, payoffs, rho, asp),
            our_view_features(hist, D, payoffs, rho, asp),
            strict=True,
        )
    )
    pc, pd = log_sigmoid(z), log_sigmoid(-z)

    def mix(keep, flip):
        terms = []
        if eps < 1:
            terms.append(math.log(1 - eps) + keep)
        if eps > 0:
            terms.append(math.log(eps) + flip)
        m = max(terms)
        return m + math.log(sum(math.exp(t - m) for t in terms))

    return mix(pc, pd), mix(pd, pc)


def index_of(hist):
    i = 0
    for o, x in hist:
        i = 4 * i + 2 * o + x
    return i


def all_histories(t):
    if t == 0:
        yield ()
        return
    for h in all_histories(t - 1):
        for o in (C, D):
            for x in (C, D):
                yield (*h, (o, x))


def lse(v):
    v = [a for a in v if a != -math.inf]
    m = max(v)
    return m + math.log(sum(math.exp(a - m) for a in v))


# --- filtering against a depth-first posterior --------------------------------------------


@pytest.mark.parametrize("name", list(GAMES))
def test_filter_against_depth_first_posterior(name):
    payoffs = GAMES[name]
    T, rho, asp, eps = 5, 0.7, 1.0, 0.05
    rng = np.random.default_rng(11)
    lam = np.concatenate(
        [
            rng.integers(-3, 4, size=(8, F)).astype(float),
            rng.normal(scale=3.0, size=(3, F)),
            [[20.0, -20.0, 20.0, -20.0, 20.0]],
        ]
    )
    J = lam.shape[0]
    log_prior = rng.normal(size=J)
    log_prior[[1, 7]] = -np.inf
    tree = HistoryTree(T)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        phi = feature_table(tree, payoffs, FeatureConfig(rho=rho, aspiration=asp))
        belief = filter_tree(tree, phi, lam, log_prior, eps)
    assert len(belief.log_post) == T + 1 and len(belief.coop) == T

    norm = lse(list(log_prior))
    stack = [((), [lp - norm for lp in log_prior])]
    seen = 0
    while stack:
        hist, lp = stack.pop()
        t, i = len(hist), index_of(hist)
        got = belief.log_post[t][i]
        for k in range(J):
            if lp[k] == -math.inf:
                assert got[k] == -np.inf
            else:
                assert got[k] == pytest.approx(lp[k], abs=1e-9)
        seen += 1
        if t == T:
            continue
        ells = [log_ell(hist, lam[k], payoffs, rho, asp, eps) for k in range(J)]
        pred = sum(math.exp(lp[k] + ells[k][C]) for k in range(J) if lp[k] > -math.inf)
        assert belief.coop[t][i] == pytest.approx(pred, abs=1e-12)
        for o in (C, D):
            for x in (C, D):
                child = [lp[k] + ells[k][x] for k in range(J)]
                z = lse(child)
                stack.append(((*hist, (o, x)), [c - z for c in child]))
    assert seen == tree.n_nodes
    for lp in belief.log_post:
        assert not np.any(np.isnan(lp))


@pytest.mark.parametrize("eps", [0.0, 0.05])
def test_game_log_likelihoods_short_games(eps):
    """T' < T, int32 joints: L equals the explicit per-round sum, our view."""
    payoffs, rho, asp = STAG, 0.7, 1.0
    rng = np.random.default_rng(3)
    lam = rng.integers(-3, 4, size=(5, F)).astype(float)
    tree = HistoryTree(5)
    phi = feature_table(tree, payoffs, FeatureConfig(rho=rho, aspiration=asp))
    for n_played in (1, 3, 5):
        joints = rng.integers(0, 4, size=(9, n_played)).astype(np.int32)
        L = game_log_likelihoods(tree, phi, lam, joints, eps)
        for g in range(9):
            hist = tuple((int(j) >> 1, int(j) & 1) for j in joints[g])
            for k in range(5):
                want = sum(
                    log_ell(hist[:t], lam[k], payoffs, rho, asp, eps)[hist[t][1]]
                    for t in range(n_played)
                )
                assert L[g, k] == pytest.approx(want, abs=1e-10)


def test_log_observed_probs_noise_edges():
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(6, 2, F))
    lam = rng.normal(scale=30.0, size=(4, F))
    z = (phi[:, C] - phi[:, D]) @ lam.T
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        ll0 = log_observed_probs(phi, lam, 0.0)
        ll1 = log_observed_probs(phi, lam, 1.0)
    want_c = np.vectorize(log_sigmoid)(z)
    want_d = np.vectorize(log_sigmoid)(-z)
    np.testing.assert_allclose(ll0[:, C], want_c, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ll0[:, D], want_d, rtol=1e-12, atol=1e-12)
    # eps = 1: every move is flipped
    np.testing.assert_allclose(ll1[:, C], want_d, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ll1[:, D], want_c, rtol=1e-12, atol=1e-12)


# --- the opponent's own view ---------------------------------------------------------------


@pytest.mark.parametrize("name", list(GAMES))
@pytest.mark.parametrize("asp", [0.0, 1.0, 2.5])
def test_type_tree_policy_against_opponents_eye(name, asp):
    payoffs, rho, T = GAMES[name], 0.7, 4
    tree = HistoryTree(T)
    phi = feature_table(tree, payoffs, FeatureConfig(rho=rho, aspiration=asp))
    for lam in ([1.5, -2.0, 3.0, -1.0, 2.0], [-1.0, 0.5, -2.5, 3.0, -3.0]):
        pol = type_tree_policy(tree, phi, np.array(lam))
        for t in range(T):
            for own_hist in all_histories(t):  # (its move, our move) pairs
                k = index_of(own_hist)  # its own-view index
                logit = sum(
                    w * (a - b)
                    for w, a, b in zip(
                        lam,
                        eye_features(own_hist, C, payoffs, rho, asp),
                        eye_features(own_hist, D, payoffs, rho, asp),
                        strict=True,
                    )
                )
                p = 1.0 / (1.0 + math.exp(-logit))
                np.testing.assert_allclose(pol[t][k], [p, 1 - p], atol=1e-13)


@pytest.mark.parametrize("name", list(GAMES))
@pytest.mark.parametrize("asp", [0.0, 1.0, 2.5])
def test_memory_one_tables_against_opponents_eye(name, asp):
    payoffs = GAMES[name]
    rng = np.random.default_rng(7)
    lam = rng.normal(scale=2.0, size=(6, F))
    tab = memory_one_tables(lam, payoffs, FeatureConfig(rho=0.6, aspiration=asp))
    for k in range(6):
        no_rep = list(lam[k, :4]) + [0.0]

        def p_c(own_hist, no_rep=no_rep):
            z = sum(
                w * (a - b)
                for w, a, b in zip(
                    no_rep,
                    eye_features(own_hist, C, payoffs, 1.0, asp),
                    eye_features(own_hist, D, payoffs, 1.0, asp),
                    strict=True,
                )
            )
            return 1.0 / (1.0 + math.exp(-z))

        assert tab[k, 0, 0] == pytest.approx(p_c(()), abs=1e-13)
        for a in (C, D):  # its own last move first, as in sdi.agents.fixed
            for y in (C, D):
                s = 1 + 2 * a + y
                assert tab[k, s, 0] == pytest.approx(p_c(((a, y),)), abs=1e-13)
                assert tab[k, s, 1] == pytest.approx(1 - p_c(((a, y),)), abs=1e-13)


# --- self-play: tree policy versus memory-1 table ------------------------------------------


def reach_tree(pol, T, eps):
    """Reach probabilities in seat 0's view when both seats play tree policy ``pol``."""
    reach = [np.ones(1)]
    for t in range(T):
        nxt = np.zeros(4 ** (t + 1))
        for i in range(4**t):
            hist = [((i // 4 ** (t - 1 - k)) % 4) for k in range(t)]
            swapped = 0
            for j in hist:
                swapped = 4 * swapped + 2 * (j & 1) + (j >> 1)
            p0, p1 = pol[t][i, C], pol[t][swapped, C]
            q0 = (1 - eps) * p0 + eps * (1 - p0)
            q1 = (1 - eps) * p1 + eps * (1 - p1)
            for o in (C, D):
                for x in (C, D):
                    pr = (q0 if o == C else 1 - q0) * (q1 if x == C else 1 - q1)
                    nxt[4 * i + 2 * o + x] += reach[t][i] * pr
        reach.append(nxt)
    return reach


def reach_table(tab, T, eps):
    """The same with the memory-1 table (obs 0 START, 1 + 2 own + other)."""
    reach = [np.ones(1)]
    for t in range(T):
        nxt = np.zeros(4 ** (t + 1))
        for i in range(4**t):
            if t == 0:
                s0 = s1 = 0
            else:
                o, x = (i % 4) >> 1, (i % 4) & 1
                s0, s1 = 1 + 2 * o + x, 1 + 2 * x + o
            q0 = (1 - eps) * tab[s0, C] + eps * tab[s0, D]
            q1 = (1 - eps) * tab[s1, C] + eps * tab[s1, D]
            for o in (C, D):
                for x in (C, D):
                    pr = (q0 if o == C else 1 - q0) * (q1 if x == C else 1 - q1)
                    nxt[4 * i + 2 * o + x] += reach[t][i] * pr
        reach.append(nxt)
    return reach


@pytest.mark.parametrize("name", list(GAMES))
def test_self_play_tree_policy_matches_memory_one_without_reputation(name):
    payoffs, T, eps = GAMES[name], 4, 0.05
    cfg = FeatureConfig(rho=0.7, aspiration=1.0)
    tree = HistoryTree(T)
    phi = feature_table(tree, payoffs, cfg)
    rng = np.random.default_rng(2)
    for _ in range(4):
        lam = rng.normal(scale=2.0, size=F)
        lam[4] = 0.0
        pol = type_tree_policy(tree, phi, lam)
        tab = memory_one_tables(lam[None, :], payoffs, cfg)[0]
        for a, b in zip(reach_tree(pol, T, eps), reach_table(tab, T, eps), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-14)
        # and node by node, in the policy owner's own view
        for t in range(1, T):
            last = tree.last_joint(t)
            np.testing.assert_allclose(pol[t], tab[1 + last], atol=1e-14)
    # with a reputation weight the tree policy is no longer memory-1
    lam = np.array([1.0, 0.0, 1.0, 1.0, 3.0])
    pol = type_tree_policy(tree, phi, lam)
    tab = memory_one_tables(lam[None, :], payoffs, cfg)[0]
    assert not np.allclose(pol[3], tab[1 + tree.last_joint(3)])


# --- size ----------------------------------------------------------------------------------


def test_default_grid_seven_rounds_is_fast():
    grid = make_grid(
        {
            "opening": [-3, 0, 3],
            "nice": [-3, -2, -1, 0, 1, 2, 3],
            "reciprocal": [0, 1, 2, 3],
            "wsls": [0, 1, 2, 3],
            "reputation": [0, 1, 2, 3],
        }
    )
    assert grid.shape == (1344, F)
    tree = HistoryTree(7)
    start = time.perf_counter()
    phi = feature_table(tree, DONATION, FeatureConfig(rho=0.7))
    belief = filter_tree(tree, phi, grid, np.zeros(1344), 0.05)
    elapsed = time.perf_counter() - start
    assert elapsed < 15.0, f"filtering took {elapsed:.1f} s"
    last = belief.log_post[7]
    assert last.shape == (4**7, 1344)
    assert not np.any(np.isnan(last))
    # spot-check normalisation on a few rows (the full array is 22M entries)
    rows = last[:: 4**7 // 16]
    np.testing.assert_allclose(np.exp(rows).sum(axis=1), 1.0, atol=1e-10)
