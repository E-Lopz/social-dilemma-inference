"""Adversarial checks of ``tree_backup`` (independent validation).

The references here never use the module under test nor the base-4 helpers of
``HistoryTree``: histories are explicit tuples of executed ``(own, other)`` moves, and the
array index of a tuple is computed by hand. Equations as in the module docstring:

    X(a~, b~) = r(a~, b~) + V_{t+1}(h + ((a~, b~),)),   w = K(a~ | a) P(b~ | h)
    Q = sum w X (kappa = 0),   Q = (alpha / kappa) log sum w exp(kappa X / alpha) (kappa > 0)
    V = alpha log (1/2) sum_a exp(Q / alpha)
"""

import itertools
import math
import time
from functools import cache

import numpy as np
import pytest

from sdi.inference.bayes_adaptive import tree_backup
from sdi.inference.history_tree import HistoryTree

ASYM = np.array([[5.0, -2.0], [1.0, 0.5]])  # not a PD, own_payoffs[own, other]
DONATION = np.array([[2.0, -1.0], [3.0, 0.0]])


def histories(t):
    return list(itertools.product(itertools.product(range(2), range(2)), repeat=t))


def index(h):
    """Array index of a tuple history: base 4, first round most significant."""
    i = 0
    for own, other in h:
        i = 4 * i + 2 * own + other
    return i


def coop_arrays(coop_of, T):
    """Arrays coop[t] filled from a dict {history tuple: P(other's executed move = C)}."""
    out = []
    for t in range(T):
        arr = np.full(4**t, np.nan)
        for h in histories(t):
            arr[index(h)] = coop_of[h]
        out.append(arr)
    return out


def random_coop_dict(T, rng, extremes=False):
    coop_of = {}
    for t in range(T):
        for h in histories(t):
            if extremes and rng.random() < 0.5:
                coop_of[h] = float(rng.integers(0, 2))
            else:
                coop_of[h] = float(rng.uniform(0, 1))
    return coop_of


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def reference(coop_of, payoffs, noise, alpha, kappa, T):
    """Recursion over tuple histories; log domain so large kappa / alpha stays exact."""

    def k(e, a):
        return 1.0 - noise if e == a else noise

    @cache
    def node(h):
        t = len(h)
        if t == T:
            return 0.0, None
        qs = []
        for a in range(2):
            outcomes = []  # (w, X) with w > 0
            for ae in range(2):
                for be in range(2):
                    pb = coop_of[h] if be == 0 else 1.0 - coop_of[h]
                    w = k(ae, a) * pb
                    if w > 0:
                        x = payoffs[ae][be] + node(h + ((ae, be),))[0]
                        outcomes.append((w, x))
            if kappa == 0:
                qs.append(sum(w * x for w, x in outcomes))
            else:
                lse = logsumexp([math.log(w) + kappa * x / alpha for w, x in outcomes])
                qs.append(alpha / kappa * lse)
        v = alpha * (logsumexp([q / alpha for q in qs]) + math.log(0.5))
        return v, tuple(qs)

    return node


@pytest.mark.parametrize("kappa", [0.0, 0.3, 1.0, 2.0])
@pytest.mark.parametrize("noise", [0.0, 0.15, 1.0])
@pytest.mark.parametrize("payoffs", [ASYM, DONATION], ids=["asym", "donation"])
@pytest.mark.parametrize("extremes", [False, True])
def test_matches_tuple_recursion(kappa, noise, payoffs, extremes):
    T, alpha = 3, 0.6
    rng = np.random.default_rng(int(10 * kappa + 100 * noise) + 7 * extremes)
    coop_of = random_coop_dict(T, rng, extremes)
    tb = tree_backup(
        HistoryTree(T), payoffs, coop_arrays(coop_of, T), noise, alpha, kappa
    )
    node = reference(coop_of, payoffs.tolist(), noise, alpha, kappa, T)
    for t in range(T + 1):
        for h in histories(t):
            v, qs = node(h)
            i = index(h)
            assert tb.v[t][i] == pytest.approx(v, abs=1e-10)
            if t < T:
                np.testing.assert_allclose(tb.q[t][i], qs, atol=1e-10, rtol=0)
                pi = 0.5 * np.exp((np.array(qs) - v) / alpha)
                np.testing.assert_allclose(tb.policy[t][i], pi, atol=1e-10, rtol=0)


@pytest.mark.parametrize("noise", [0.0, 0.25])
@pytest.mark.parametrize("alpha", [0.4, 1.5])
def test_evidence_and_soft_return_asymmetric_payoffs(noise, alpha):
    """kappa = 1: alpha log sum_tau p(tau) e^{R/alpha}; kappa = 0: J(pi), by enumeration."""
    T = 3
    rng = np.random.default_rng(42)
    coop_of = random_coop_dict(T, rng)
    coop = coop_arrays(coop_of, T)
    tree = HistoryTree(T)
    k1 = tree_backup(tree, ASYM, coop, noise, alpha, 1.0)
    k0 = tree_backup(tree, ASYM, coop, noise, alpha, 0.0)

    evidence, j = 0.0, 0.0
    # every round: intended a, executed a~, executed b~ (both players' noise via coop)
    for rounds in itertools.product(itertools.product(range(2), repeat=3), repeat=T):
        h, R, world, q_pi, pen = (), 0.0, 1.0, 1.0, 0.0
        for a, ae, be in rounds:
            pb = coop_of[h] if be == 0 else 1.0 - coop_of[h]
            world *= (1.0 - noise if ae == a else noise) * pb
            p = k0.policy[len(h)][index(h), a]
            q_pi *= p
            pen += math.log(2 * p)
            R += ASYM[ae, be]
            h = h + ((ae, be),)
        evidence += 0.5**T * world * math.exp(R / alpha)
        j += world * q_pi * (R - alpha * pen)
    assert k1.v[0][0] == pytest.approx(alpha * math.log(evidence), abs=1e-10)
    assert k0.v[0][0] == pytest.approx(j, abs=1e-10)


@pytest.mark.parametrize(
    ("c", "noise"),
    [
        (1e-20, 0.0),  # the other almost surely defects; C would be far better for us
        (1e-300, 0.0),
        (1e-17, 0.05),
        (0.5, 1e-20),  # our flip almost never happens but would pay more
    ],
)
@pytest.mark.parametrize("kappa", [1.0, 5.0])
def test_tiny_weight_on_the_best_outcome_large_kappa_over_alpha(c, noise, kappa):
    """The max over the support can carry a tiny weight; Q must stay finite and right.

    Here kappa / alpha >= 1000 so exp(kappa (X - m) / alpha) underflows to 0 for every
    other outcome: sum w expm1(...) rounds to -1 and log1p would give -inf.
    """
    T, alpha = 2, 1e-3
    tree = HistoryTree(T)
    coop_of = {h: c for t in range(T) for h in histories(t)}
    payoffs = DONATION if noise == 0.0 else ASYM
    tb = tree_backup(tree, payoffs, coop_arrays(coop_of, T), noise, alpha, kappa)
    node = reference(coop_of, payoffs.tolist(), noise, alpha, kappa, T)
    for t in range(T + 1):
        for h in histories(t):
            v, qs = node(h)
            assert np.isfinite(tb.v[t][index(h)])
            assert tb.v[t][index(h)] == pytest.approx(v, abs=1e-9)
            if t < T:
                np.testing.assert_allclose(tb.q[t][index(h)], qs, atol=1e-9, rtol=0)
                assert np.all(np.isfinite(tb.policy[t][index(h)]))


@pytest.mark.parametrize("kappa", [0.0, 1e-6, 1.0, 50.0])
@pytest.mark.parametrize("alpha", [1e-3, 1.0, 100.0])
def test_extremes_finite_and_normalised(kappa, alpha):
    """Random coop with exact 0s and 1s, eps > 0 and eps in {0, 1}."""
    T = 4
    tree = HistoryTree(T)
    rng = np.random.default_rng(3)
    coop = coop_arrays(random_coop_dict(T, rng, extremes=True), T)
    for noise in (0.0, 0.1, 1.0):
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            tb = tree_backup(tree, DONATION, coop, noise, alpha, kappa)
        for t in range(T):
            assert np.all(np.isfinite(tb.q[t]))
            assert np.all((tb.policy[t] >= 0) & (tb.policy[t] <= 1))
            np.testing.assert_allclose(tb.policy[t].sum(axis=1), 1.0, atol=1e-12)
        for t in range(T + 1):
            assert np.all(np.isfinite(tb.v[t]))


def test_six_rounds_fast_and_finite():
    T = 6
    tree = HistoryTree(T)
    rng = np.random.default_rng(0)
    coop = [rng.uniform(0, 1, size=4**t) for t in range(T)]
    coop[3][::7] = 0.0
    coop[5][::5] = 1.0
    start = time.perf_counter()
    for kappa in (0.0, 0.5, 1.0):
        tb = tree_backup(tree, DONATION, coop, 0.05, 0.1, kappa)
        for arr in (*tb.q, *tb.v, *tb.policy):
            assert np.all(np.isfinite(arr))
    assert time.perf_counter() - start < 5.0
    assert tb.v[0].shape == (1,)
    assert tb.policy[5].shape == (4**5, 2)


def test_values_bounded_by_best_and_worst_return():
    """kappa = 0, 1 or 3: T min r - alpha T log 2 <= V_0 <= T max r."""
    T, alpha = 3, 0.5
    tree = HistoryTree(T)
    coop = coop_arrays(random_coop_dict(T, np.random.default_rng(9)), T)
    for kappa in (0.0, 1.0, 3.0):
        v0 = tree_backup(tree, ASYM, coop, 0.1, alpha, kappa).v[0][0]
        assert T * ASYM.min() - alpha * T * math.log(2) - 1e-12 <= v0
        assert v0 <= T * ASYM.max() + 1e-12


def test_inputs_not_mutated():
    T = 2
    tree = HistoryTree(T)
    coop = coop_arrays(random_coop_dict(T, np.random.default_rng(1)), T)
    copies = [c.copy() for c in coop]
    pay = ASYM.copy()
    tree_backup(tree, pay, coop, 0.1, 0.5, 1.0)
    for c, d in zip(coop, copies, strict=True):
        np.testing.assert_array_equal(c, d)
    np.testing.assert_array_equal(pay, ASYM)
