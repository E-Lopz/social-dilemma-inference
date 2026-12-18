"""Tests for the max-ent opponent model and its filtering.

The ground truth is written with plain loops over moves and histories and never calls the
module under test except the function being checked.
"""

import itertools
import math
import warnings

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, FORGIVER, GRIM, RANDOM, TFT, WSLS
from sdi.inference.history_tree import HistoryTree
from sdi.inference.maxent_opponent import (
    FEATURES,
    Belief,
    FeatureConfig,
    coop_probability,
    feature_table,
    filter_tree,
    game_log_likelihoods,
    log_observed_probs,
    make_grid,
    memory_one_tables,
    observed_coop,
    type_tree_policy,
)

C, D = 0, 1
F = len(FEATURES)


def game(R, S, T, P):
    """(2, 2, 2) symmetric payoffs: payoffs[p, own, other]."""
    a = np.array([[R, S], [T, P]], dtype=float)
    return np.stack([a, a.T])


DONATION = game(2, -1, 3, 0)
PD = game(-1, -3, 0, -2)  # the PD of test_soft_bellman.py
STAG = game(4, 0, 3, 2)  # stag hunt (symmetric)
GAMES = {"donation": DONATION, "pd": PD, "stag": STAG}


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


# --- direct implementations ---------------------------------------------------------------


def direct_phi(hist, b, payoffs, rho, aspiration):
    """hist: list of (own, other) pairs, b: the other's next move. Returns a length-5 list."""
    t = len(hist)
    out = [0.0] * F
    out[0] = float(b == C and t == 0)
    out[1] = float(b == C and t > 0)
    if t > 0:
        o, x = hist[-1]
        out[2] = float(b == o)
        if payoffs[1, o, x] > aspiration:
            out[3] = float(b == x)
        else:
            out[3] = float(b != x)
    num = 1.0 + sum(rho ** (t - 1 - k) * (hist[k][0] == C) for k in range(t))
    den = 2.0 + sum(rho ** (t - 1 - k) for k in range(t))
    mu = num / den
    out[4] = float(b == C) * (2 * mu - 1)
    return out


def hist_of(code, t):
    """Joint codes of a history index, as (own, other) pairs, first round first."""
    js = [(code // 4 ** (t - 1 - k)) % 4 for k in range(t)]
    return [(j // 2, j % 2) for j in js]


def direct_ell(hist, lam, payoffs, rho, asp, eps):
    """(l(C), l(D)) of the other's executed move after hist, for type lam."""
    pc = [
        sum(
            w * f
            for w, f in zip(lam, direct_phi(hist, b, payoffs, rho, asp), strict=True)
        )
        for b in (C, D)
    ]
    p = math.exp(pc[0]) / (math.exp(pc[0]) + math.exp(pc[1]))
    lc = (1 - eps) * p + eps * (1 - p)
    return lc, 1 - lc


# --- features ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(GAMES))
@pytest.mark.parametrize("rho", [1.0, 0.6])
@pytest.mark.parametrize("asp", [0.0, 1.5])
def test_feature_table_matches_direct(name, rho, asp):
    payoffs = GAMES[name]
    tree = HistoryTree(4)
    phi = feature_table(tree, payoffs, FeatureConfig(rho=rho, aspiration=asp))
    assert len(phi) == 4
    for t in range(4):
        assert phi[t].shape == (4**t, 2, F)
        for i in range(4**t):
            h = hist_of(i, t)
            for b in (C, D):
                want = direct_phi(h, b, payoffs, rho, asp)
                np.testing.assert_allclose(phi[t][i, b], want, atol=1e-14)


def test_reputation_explicit():
    tree = HistoryTree(3)
    phi = feature_table(tree, DONATION, FeatureConfig())
    # we cooperated once (joint CC = 0 or CD = 1): mu = 2/3, feature 1/3
    assert phi[1][0, C, 4] == pytest.approx(1 / 3)
    assert phi[1][1, C, 4] == pytest.approx(1 / 3)
    # we defected once (joints DC = 2, DD = 3): mu = 1/3, feature -1/3
    assert phi[1][2, C, 4] == pytest.approx(-1 / 3)
    assert phi[1][3, C, 4] == pytest.approx(-1 / 3)
    assert np.all(phi[1][:, D, 4] == 0)
    assert np.all(phi[0][:, :, 4] == 0)
    # rho = 0.5, history (D, C): mu = (1 + 0.5*0 + 1)/(2 + 1.5) = 2/3.5, feature 3/7
    phi5 = feature_table(tree, DONATION, FeatureConfig(rho=0.5))
    assert phi5[2][tree.index_of(np.array([2, 0])), C, 4] == pytest.approx(
        2 * 2 / 3.5 - 1
    )


def test_feature_table_errors():
    tree = HistoryTree(2)
    asym = np.stack([np.array([[2.0, -1], [3, 0]]), np.array([[2.0, 3], [-1, 1]])])
    with pytest.raises(ValueError, match="symmetric"):
        feature_table(tree, asym, FeatureConfig())
    with pytest.raises(ValueError, match="shape"):
        feature_table(tree, np.zeros((2, 2)), FeatureConfig())
    for rho in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="rho"):
            feature_table(tree, DONATION, FeatureConfig(rho=rho))
    with pytest.raises(ValueError, match="aspiration"):
        feature_table(tree, DONATION, FeatureConfig(aspiration=float("inf")))


# --- grid --------------------------------------------------------------------------------


def test_make_grid_order_and_shape():
    vals = {
        "opening": [0.0, 1.0],
        "nice": [5.0],
        "reciprocal": [-1.0, 0.0, 1.0],
        "wsls": [7.0],
        "reputation": [2.0, 3.0],
    }
    g = make_grid(vals)
    assert g.shape == (2 * 1 * 3 * 1 * 2, F)
    want = [
        list(c)
        for c in itertools.product(
            vals["opening"],
            vals["nice"],
            vals["reciprocal"],
            vals["wsls"],
            vals["reputation"],
        )
    ]
    np.testing.assert_array_equal(g, np.array(want))
    assert list(g[0]) == [0, 5, -1, 7, 2] and list(g[1]) == [
        0,
        5,
        -1,
        7,
        3,
    ]  # last fastest


def test_make_grid_default_size():
    g = make_grid(DEFAULT_GRID)
    assert g.shape == (1344, F)


def test_make_grid_errors():
    ok = {f: [0.0, 1.0] for f in FEATURES}
    make_grid(ok)
    with pytest.raises(ValueError, match="missing"):
        make_grid({k: v for k, v in ok.items() if k != "nice"})
    with pytest.raises(ValueError, match="unknown"):
        make_grid({**ok, "extra": [1.0]})
    with pytest.raises(ValueError, match="non-empty"):
        make_grid({**ok, "wsls": []})
    with pytest.raises(ValueError, match="finite"):
        make_grid({**ok, "wsls": [float("nan")]})
    with pytest.raises(ValueError, match="finite"):
        make_grid({**ok, "wsls": [float("inf")]})


DEFAULT_GRID = {
    "opening": [-3, 0, 3],
    "nice": [-3, -2, -1, 0, 1, 2, 3],
    "reciprocal": [0, 1, 2, 3],
    "wsls": [0, 1, 2, 3],
    "reputation": [0, 1, 2, 3],
}


# --- the log-linear model ----------------------------------------------------------------


def random_phi_lambdas(seed, n=7, j=5):
    rng = np.random.default_rng(seed)
    phi = rng.normal(size=(n, 2, F))
    lam = rng.normal(scale=2.0, size=(j, F))
    return phi, lam


def test_coop_probability_matches_softmax():
    phi, lam = random_phi_lambdas(0)
    got = coop_probability(phi, lam)
    assert got.shape == (7, 5)
    for i in range(7):
        for k in range(5):
            e = [
                math.exp(sum(lam[k, f] * phi[i, b, f] for f in range(F)))
                for b in (C, D)
            ]
            assert got[i, k] == pytest.approx(e[0] / (e[0] + e[1]), abs=1e-13)


@pytest.mark.parametrize("eps", [0.0, 0.1, 0.4])
def test_log_observed_probs_matches_direct(eps):
    phi, lam = random_phi_lambdas(1)
    got = log_observed_probs(phi, lam, eps)
    assert got.shape == (7, 2, 5)
    for i in range(7):
        for k in range(5):
            z = sum(lam[k, f] * (phi[i, C, f] - phi[i, D, f]) for f in range(F))
            p = sigmoid(z)
            lc = (1 - eps) * p + eps * (1 - p)
            assert got[i, C, k] == pytest.approx(math.log(lc), abs=1e-12)
            assert got[i, D, k] == pytest.approx(math.log(1 - lc), abs=1e-12)
    np.testing.assert_allclose(np.exp(got).sum(axis=1), 1.0, atol=1e-12)


def test_log_observed_probs_extreme_weights_finite_without_warnings():
    phi, _ = random_phi_lambdas(2)
    lam = np.array([[50.0] * F, [-50.0] * F, [50.0, -50.0, 50.0, -50.0, 50.0]])
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        for eps in (0.0, 0.05):
            got = log_observed_probs(phi, lam, eps)
            assert np.all(np.isfinite(got))
            np.testing.assert_allclose(np.exp(got).sum(axis=1), 1.0, atol=1e-12)
        # eps = 1: the executed move is always the flip; log 0 handled, no warning
        got = log_observed_probs(phi, lam, 1.0)
        assert not np.any(np.isnan(got))


def test_observed_coop():
    p = np.array([0.0, 0.25, 1.0])
    np.testing.assert_allclose(
        observed_coop(p, 0.1), [0.1, 0.9 * 0.25 + 0.1 * 0.75, 0.9]
    )
    with pytest.raises(ValueError, match="noise"):
        observed_coop(p, 1.5)


def test_model_shape_errors():
    phi, lam = random_phi_lambdas(3)
    with pytest.raises(ValueError, match="phi_t"):
        coop_probability(phi[:, :, :4], lam)
    with pytest.raises(ValueError, match="lambdas"):
        coop_probability(phi, lam[:, :4])
    with pytest.raises(ValueError, match="finite"):
        coop_probability(phi, np.full_like(lam, np.nan))
    with pytest.raises(ValueError, match="noise"):
        log_observed_probs(phi, lam, -0.1)


# --- corners -----------------------------------------------------------------------------

CORNERS = {
    # name: (weights, logits CC, CD, DC, DD, fixed table)
    "ALLC": ([3, 3, 0, 0, 0], [3, 3, 3, 3], ALLC),
    "ALLD": ([-3, -3, 0, 0, 0], [-3, -3, -3, -3], ALLD),
    "TFT": ([3, 0, 3, 0, 0], [3, -3, 3, -3], TFT),
    "WSLS": ([3, 0, 0, 3, 0], [3, -3, -3, 3], WSLS),
    "GRIM": ([3, -3, 3, 3, 0], [3, -9, -3, -3], GRIM),
    "FORGIVER": ([3, 3, 3, 3, 0], [9, -3, 3, 3], FORGIVER),
    "RANDOM": ([0, 0, 0, 0, 0], [0, 0, 0, 0], RANDOM),
}


@pytest.mark.parametrize("name", list(CORNERS))
def test_corners_are_fixed_strategies(name):
    weights, logits, fixed = CORNERS[name]
    grid = make_grid(DEFAULT_GRID)
    k = np.flatnonzero(np.all(grid == np.array(weights, dtype=float), axis=1))
    assert k.size == 1, "corner must be a grid point"
    tab = memory_one_tables(grid, DONATION, FeatureConfig())
    assert tab.shape == (1344, 5, 2)
    mine = tab[k[0]]
    np.testing.assert_allclose(mine.sum(axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(mine, np.asarray(fixed), atol=0.05)
    # logits of C in states CC, CD, DC, DD (own view of the other)
    p = mine[1:, 0]
    with np.errstate(divide="ignore"):
        got = np.log(p / (1 - p))
    np.testing.assert_allclose(got, logits, atol=1e-9)


def test_memory_one_tables_all_grid_points_close_or_valid():
    """Every grid point is a valid table with rows summing to 1."""
    grid = make_grid(DEFAULT_GRID)
    tab = memory_one_tables(grid, DONATION, FeatureConfig())
    assert np.all((tab >= 0) & (tab <= 1))
    np.testing.assert_allclose(tab.sum(axis=2), 1.0, atol=1e-14)


# --- filtering ---------------------------------------------------------------------------


def direct_posterior(hist, lambdas, log_prior, payoffs, rho, asp, eps):
    """Posterior over types given the history, and predictive P(next executed move = C)."""
    w = np.exp(log_prior)
    for t in range(len(hist)):
        for k, lam in enumerate(lambdas):
            lc, ld = direct_ell(hist[:t], lam, payoffs, rho, asp, eps)
            w[k] *= lc if hist[t][1] == C else ld
    post = w / w.sum()
    pred = sum(
        post[k] * direct_ell(hist, lam, payoffs, rho, asp, eps)[0]
        for k, lam in enumerate(lambdas)
    )
    return post, pred


@pytest.mark.parametrize("eps", [0.0, 0.1])
@pytest.mark.parametrize("seed", [0, 1])
def test_filter_matches_direct(eps, seed):
    rng = np.random.default_rng(seed)
    lam = rng.integers(-3, 4, size=(6, F)).astype(float)
    log_prior = np.log(rng.dirichlet(np.ones(6)) + 0.05)
    log_prior[2] = -np.inf  # a type with zero prior mass
    cfg = FeatureConfig(rho=0.8, aspiration=0.5)
    tree = HistoryTree(4)
    phi = feature_table(tree, DONATION, cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        belief = filter_tree(tree, phi, lam, log_prior, eps)
    assert isinstance(belief, Belief)
    assert len(belief.log_post) == 5 and len(belief.coop) == 4
    for t in range(5):
        assert belief.log_post[t].shape == (4**t, 6)
        assert not np.any(np.isnan(belief.log_post[t]))
        assert np.all(belief.log_post[t][:, 2] == -np.inf)
        np.testing.assert_allclose(
            np.exp(belief.log_post[t]).sum(axis=1), 1.0, atol=1e-12
        )
        for i in range(4**t):
            h = hist_of(i, t)
            post, pred = direct_posterior(h, lam, log_prior, DONATION, 0.8, 0.5, eps)
            np.testing.assert_allclose(np.exp(belief.log_post[t][i]), post, atol=1e-12)
            if t < 4:
                assert belief.coop[t][i] == pytest.approx(pred, abs=1e-12)


def test_filter_no_nan_with_extreme_weights():
    lam = np.array([[50.0] * F, [-50.0] * F, [0.0] * F])
    tree = HistoryTree(4)
    phi = feature_table(tree, DONATION, FeatureConfig())
    for eps in (0.0, 0.1):
        b = filter_tree(tree, phi, lam, np.array([0.0, -np.inf, 0.0]), eps)
        for lp in b.log_post:
            assert not np.any(np.isnan(lp))
            assert np.all(lp[:, 1] == -np.inf)
        for c in b.coop:
            assert np.all((c >= 0) & (c <= 1))


# --- evidence ----------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [0.0, 0.1])
def test_game_log_likelihoods_and_evidence(eps):
    rng = np.random.default_rng(5)
    lam = rng.integers(-3, 4, size=(7, F)).astype(float)
    log_prior = np.log(rng.dirichlet(np.ones(7)))
    log_prior[0] = -np.inf
    log_prior -= np.log(np.exp(log_prior).sum())  # a proper prior: evidence is P(x)
    cfg = FeatureConfig(rho=0.7)
    tree = HistoryTree(5)
    phi = feature_table(tree, DONATION, cfg)
    belief = filter_tree(tree, phi, lam, log_prior, eps)
    joints = rng.integers(0, 4, size=(6, 4))
    L = game_log_likelihoods(tree, phi, lam, joints, eps)
    assert L.shape == (6, 7)
    for g in range(6):
        h = [(j // 2, j % 2) for j in joints[g]]
        # L against the direct per-type sum
        for k in range(7):
            want = 0.0
            for t in range(4):
                lc, ld = direct_ell(h[:t], lam[k], DONATION, 0.7, 0.0, eps)
                want += math.log(lc if h[t][1] == C else ld)
            assert L[g, k] == pytest.approx(want, abs=1e-11)
        # evidence = product of predictives of the filter
        z = log_prior + L[g]
        zmax = z.max()
        log_ev = zmax + math.log(np.exp(z - zmax).sum())
        seq = 0.0
        idx = 0
        for t in range(4):
            c = belief.coop[t][idx]
            seq += math.log(c if h[t][1] == C else 1 - c)
            idx = 4 * idx + int(joints[g, t])
        assert log_ev == pytest.approx(seq, abs=1e-10)
        # posterior after the game
        post = np.exp(z - log_ev)
        np.testing.assert_allclose(
            np.exp(belief.log_post[4][tree.index_of(joints[g])]), post, atol=1e-12
        )


def test_game_log_likelihoods_errors():
    lam = np.zeros((2, F))
    tree = HistoryTree(3)
    phi = feature_table(tree, DONATION, FeatureConfig())
    with pytest.raises(ValueError, match="rounds"):
        game_log_likelihoods(tree, phi, lam, np.zeros((2, 4), dtype=int), 0.0)
    with pytest.raises(ValueError, match="rounds"):
        game_log_likelihoods(tree, phi, lam, np.zeros((2, 0), dtype=int), 0.0)
    with pytest.raises(ValueError, match="joints"):
        game_log_likelihoods(tree, phi, lam, np.zeros(3, dtype=int), 0.0)
    with pytest.raises(ValueError, match="codes"):
        game_log_likelihoods(tree, phi, lam, np.full((2, 2), 4), 0.0)


# --- type_tree_policy --------------------------------------------------------------------


def test_type_tree_policy_matches_direct_in_other_view():
    lam = np.array([1.5, -2.0, 3.0, -1.0, 2.0])
    rho, asp = 0.7, 0.5
    tree = HistoryTree(4)
    phi = feature_table(tree, DONATION, FeatureConfig(rho=rho, aspiration=asp))
    pol = type_tree_policy(tree, phi, lam)
    assert len(pol) == 4
    for t in range(4):
        assert pol[t].shape == (4**t, 2)
        for k in range(4**t):
            # history k in the opponent's own view: (its move, our move) pairs
            theirs = hist_of(k, t)  # (its move, our move) per round
            our_view = [(ours, its) for its, ours in theirs]
            fv = [direct_phi(our_view, b, DONATION, rho, asp) for b in (C, D)]
            e = [
                math.exp(sum(a * f for a, f in zip(lam, fv[b], strict=True)))
                for b in (C, D)
            ]
            np.testing.assert_allclose(
                pol[t][k], [e[0] / sum(e), e[1] / sum(e)], atol=1e-13
            )


# --- errors ------------------------------------------------------------------------------


def _setup():
    tree = HistoryTree(2)
    phi = feature_table(tree, DONATION, FeatureConfig())
    return tree, phi, np.zeros((3, F))


def test_filter_errors():
    tree, phi, lam = _setup()
    with pytest.raises(ValueError, match="-inf everywhere"):
        filter_tree(tree, phi, lam, np.full(3, -np.inf), 0.0)
    with pytest.raises(ValueError, match="NaN"):
        filter_tree(tree, phi, lam, np.array([0.0, np.nan, 0.0]), 0.0)
    with pytest.raises(ValueError, match="inf"):
        filter_tree(tree, phi, lam, np.array([0.0, np.inf, 0.0]), 0.0)
    with pytest.raises(ValueError, match="log_prior"):
        filter_tree(tree, phi, lam, np.zeros(4), 0.0)
    with pytest.raises(ValueError, match="phi"):
        filter_tree(tree, phi[:1], lam, np.zeros(3), 0.0)
    with pytest.raises(ValueError, match="phi"):
        filter_tree(tree, [phi[0], phi[0]], lam, np.zeros(3), 0.0)
    with pytest.raises(ValueError, match="lambdas"):
        filter_tree(tree, phi, np.zeros((3, 4)), np.zeros(3), 0.0)
    with pytest.raises(ValueError, match="noise"):
        filter_tree(tree, phi, lam, np.zeros(3), 2.0)


def test_asymmetric_payoffs_everywhere():
    asym = np.stack([np.array([[2.0, -1], [3, 0]]), np.array([[2.0, 3], [-1, 1]])])
    with pytest.raises(ValueError, match="symmetric"):
        memory_one_tables(np.zeros((1, F)), asym, FeatureConfig())
    with pytest.raises(ValueError, match="rho"):
        memory_one_tables(np.zeros((1, F)), DONATION, FeatureConfig(rho=0.0))
