"""Adversarial checks for sdi.inference.em_prior (independent validator).

Ground truths here never call the module's helpers: a pure-Python reference EM, invariances
(row shifts, column permutations, duplicated columns), the optimality (KKT) conditions of the
concave MAP problem, planted-weight recovery, -inf handling and a speed check at the grid's size.
"""

import math
import time

import numpy as np
import pytest

from sdi.inference.em_prior import em_prior


def _reference_em(log_lik, n_iterations, tol, init, c):
    """Plain-Python EM on lists, row-shifted so exp never underflows the row's best term."""
    n_games, n_types = len(log_lik), len(log_lik[0])
    shift = [max(x for x in row if x != -math.inf) for row in log_lik]
    lik = [
        [0.0 if x == -math.inf else math.exp(x - s) for x in row]
        for row, s in zip(log_lik, shift, strict=True)
    ]
    w = list(init)

    def mix(w):
        return [sum(a * b for a, b in zip(row, w, strict=True)) for row in lik]

    def objective(w):
        ll = sum(math.log(p) + s for p, s in zip(mix(w), shift, strict=True))
        prior = c * sum(math.log(x) for x in w) if c > 0 else 0.0
        return ll + prior, ll

    objs = [objective(w)[0]]
    for _ in range(n_iterations):
        p = mix(w)
        counts = [
            sum(lik[g][j] * w[j] / p[g] for g in range(n_games)) for j in range(n_types)
        ]
        w = [(counts[j] + c) / (n_games + n_types * c) for j in range(n_types)]
        objs.append(objective(w)[0])
        if objs[-1] - objs[-2] < tol:
            break
    p = mix(w)
    resp = [[lik[g][j] * w[j] / p[g] for j in range(n_types)] for g in range(n_games)]
    return np.array(w), np.array(objs), objective(w)[1], np.array(resp)


@pytest.mark.parametrize("c", [0.0, 0.3, 1.0 / 4])
@pytest.mark.parametrize("seed", range(3))
def test_matches_pure_python_reference(seed, c):
    rng = np.random.default_rng(100 + seed)
    log_lik = rng.normal(-4.0, 3.0, size=(7, 4))
    log_lik[rng.random(log_lik.shape) < 0.25] = -np.inf
    log_lik[:, rng.integers(4)] = rng.normal(-4.0, 3.0, size=7)  # no row all -inf
    init = rng.dirichlet(np.ones(4))
    w, objs, ll, resp = _reference_em(log_lik.tolist(), 25, 1e-12, init, c)
    res = em_prior(log_lik, 25, tol=1e-12, init=init, pseudocount=c)
    assert res.objective.shape == objs.shape
    np.testing.assert_allclose(res.objective, objs, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.weights, w, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(res.responsibilities, resp, rtol=1e-10, atol=1e-14)
    assert res.log_likelihood == pytest.approx(ll, rel=1e-12)


def test_row_shift_invariance_far_outside_exp_range():
    """Adding b_g to row g leaves the weights alone and shifts the log-likelihood by sum b."""
    rng = np.random.default_rng(1)
    log_lik = rng.normal(-3.0, 2.0, size=(50, 6))
    log_lik[3, 2] = -np.inf
    b = rng.choice([-5000.0, -800.0, 0.0, 700.0, 3000.0], size=50)
    a = em_prior(log_lik, 40, tol=0.0, pseudocount=0.2)
    s = em_prior(log_lik + b[:, None], 40, tol=0.0, pseudocount=0.2)
    np.testing.assert_allclose(s.weights, a.weights, rtol=1e-9)
    np.testing.assert_allclose(s.responsibilities, a.responsibilities, atol=1e-12)
    np.testing.assert_allclose(s.objective, a.objective + b.sum(), rtol=1e-12)
    assert s.log_likelihood == pytest.approx(a.log_likelihood + b.sum(), rel=1e-12)


def test_column_permutation_equivariance():
    rng = np.random.default_rng(2)
    log_lik = rng.normal(-3.0, 2.0, size=(40, 7))
    init = rng.dirichlet(np.ones(7))
    perm = rng.permutation(7)
    a = em_prior(log_lik, 30, tol=0.0, init=init, pseudocount=0.1)
    p = em_prior(log_lik[:, perm], 30, tol=0.0, init=init[perm], pseudocount=0.1)
    np.testing.assert_allclose(p.weights, a.weights[perm], rtol=1e-10)
    np.testing.assert_allclose(p.objective, a.objective, rtol=1e-12)


def test_duplicated_column_splits_its_weight():
    """Two identical types share the mass one copy would get (c = 0, uniform start)."""
    rng = np.random.default_rng(3)
    log_lik = rng.normal(-3.0, 2.0, size=(60, 4))
    dup = np.concatenate([log_lik, log_lik[:, [1]]], axis=1)
    a = em_prior(log_lik, 300, tol=0.0, init=np.array([0.2, 0.4, 0.2, 0.2]))
    d = em_prior(dup, 300, tol=0.0, init=np.full(5, 0.2))
    assert d.weights[1] == pytest.approx(d.weights[4], rel=1e-12)
    np.testing.assert_allclose(
        [d.weights[0], d.weights[1] + d.weights[4], d.weights[2], d.weights[3]],
        a.weights,
        rtol=1e-8,
        atol=1e-12,
    )


def _gradient(log_lik, w):
    lik = np.exp(log_lik)  # well-scaled inputs only
    return (lik / (lik @ w)[:, None]).sum(axis=0)


@pytest.mark.parametrize("c", [0.0, 0.5, 1.0 / 5])
def test_converged_weights_satisfy_kkt(c):
    """The MAP objective is concave on the simplex, so KKT = global optimum.

    c > 0: d/dw_j [sum_g log p_g + c sum log w] = G + J c for every j.
    c = 0: sum_g e^{L_gj} / p_g <= G, with equality where w_j > 0.
    """
    rng = np.random.default_rng(4)
    log_lik = rng.normal(-2.0, 1.5, size=(200, 5))
    log_lik[:20, 3] = -np.inf
    res = em_prior(log_lik, 20000, tol=1e-13, pseudocount=c)
    w = res.weights
    g, j = log_lik.shape
    grad = _gradient(log_lik, w)
    if c > 0:
        np.testing.assert_allclose(grad + c / w, g + j * c, rtol=1e-4)
    else:
        assert np.all(grad <= g * (1 + 1e-4))
        np.testing.assert_allclose(grad[w > 1e-4], g, rtol=1e-4)
    # And no random point of the simplex does better.
    lik = np.exp(log_lik)
    for v in rng.dirichlet(np.ones(j), size=300):
        val = np.log(lik @ v).sum() + (c * np.log(v).sum() if c > 0 else 0.0)
        assert val <= res.objective[-1] + 1e-9


def test_planted_recovery_with_deterministic_components():
    """Components with zero-probability moves (L = -inf) and noisy ones, 6 binary rounds."""
    rng = np.random.default_rng(5)
    p_coop = np.array([1.0, 0.0, 0.5, 0.8, 0.2])
    w_true = np.array([0.35, 0.25, 0.1, 0.2, 0.1])
    n_games, n_rounds = 8000, 6
    comp = rng.choice(5, size=n_games, p=w_true)
    k = rng.binomial(n_rounds, p_coop[comp])
    with np.errstate(divide="ignore", invalid="ignore"):
        lc, ld = np.log(p_coop), np.log(1 - p_coop)
        log_lik = np.where(k[:, None] > 0, k[:, None] * lc, 0.0) + np.where(
            (n_rounds - k)[:, None] > 0, (n_rounds - k)[:, None] * ld, 0.0
        )
    assert np.isneginf(log_lik).any()
    res = em_prior(log_lik, 3000, tol=1e-10)
    assert np.abs(res.weights - w_true).max() < 0.03
    # Games with all C can only come from components 0, 2, 3, 4; never from ALLD.
    assert np.all(res.responsibilities[k == n_rounds, 1] == 0.0)


def test_weight_underflow_to_zero_without_nan_or_warnings():
    """c = 0: a type 1000 nats worse everywhere gets weight exactly 0; nothing becomes NaN."""
    rng = np.random.default_rng(6)
    log_lik = rng.normal(-3.0, 1.0, size=(30, 3))
    log_lik[:, 1] -= 1000.0
    # Underflow to 0 is the intended behaviour; divide, invalid and overflow are bugs.
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        res = em_prior(log_lik, 50, tol=0.0)
    assert res.weights[1] == 0.0
    assert np.all(np.isfinite(res.objective))
    assert np.all(np.diff(res.objective) >= -1e-9)
    assert np.all(np.isfinite(res.responsibilities))
    assert res.weights.sum() == pytest.approx(1.0)


def test_single_finite_column_rows_keep_their_mass():
    """A game only type j explains has r_gj = 1, so w_j >= (number of such games) / G."""
    rng = np.random.default_rng(7)
    log_lik = rng.normal(-3.0, 1.0, size=(40, 4))
    log_lik[:, 0] += 30.0
    log_lik[:5, :] = -np.inf
    log_lik[:5, 3] = -50.0
    res = em_prior(log_lik, 500, tol=0.0)
    assert res.weights[3] >= 5 / 40 - 1e-12
    np.testing.assert_array_equal(res.responsibilities[:5, 3], 1.0)


def test_tiny_pseudocount_keeps_weights_positive():
    rng = np.random.default_rng(8)
    log_lik = rng.normal(-3.0, 1.0, size=(100, 4))
    log_lik[:, 1] -= 2000.0
    res = em_prior(log_lik, 300, tol=0.0, pseudocount=1e-12)
    assert np.all(res.weights > 0)
    assert np.all(np.isfinite(res.objective))
    assert np.all(np.diff(res.objective) >= -1e-9)


def test_far_below_underflow_rows_use_exact_values():
    """A tiny start weight on a row's best type, others e^-800 below: still exact."""
    log_lik = np.array([[0.0, -800.0], [-1.0, 0.0]])
    init = np.array([1e-300, 1.0])
    res = em_prior(log_lik, 0, init=init / init.sum())
    # Row 0: log terms -690.78 (type 0) and -800 (type 1).
    a, b = math.log(1e-300), -800.0
    m = max(a, b)
    norm0 = m + math.log(math.exp(a - m) + math.exp(b - m))
    norm1 = math.log(1e-300 * math.exp(-1.0) + 1.0)
    assert res.log_likelihood == pytest.approx(norm0 + norm1, rel=1e-12)
    assert res.responsibilities[0, 1] == pytest.approx(math.exp(b - norm0), rel=1e-9)
    res1 = em_prior(log_lik, 1, tol=0.0, init=init / init.sum())
    assert np.all(np.isfinite(res1.weights)) and np.all(np.isfinite(res1.objective))
    assert res1.weights[0] == pytest.approx((1.0 + 1e-300 * math.exp(-1.0)) / 2)


def test_subnormal_start_weight_on_best_type():
    """p_g below the smallest normal float (1 / p_g overflows) must not produce NaN."""
    log_lik = np.array([[0.0, -900.0], [-np.inf, 0.0], [-np.inf, 0.0], [-np.inf, 0.0]])
    init = np.array([1e-310, 1.0 - 1e-310])
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        res = em_prior(log_lik, 1, tol=0.0, init=init)
    # Exact: r_00 = 1e-310 / (1e-310 + e^-900) = 1 to double precision, so w_0 = 1/4.
    np.testing.assert_allclose(res.weights, [0.25, 0.75], rtol=1e-12)
    assert np.all(np.isfinite(res.objective))


def test_zero_tolerance_continues_on_flat_objective():
    """Stop only when the rise is strictly less than tol: a zero rise with tol = 0 goes on."""
    res = em_prior(np.zeros((5, 3)), 4, tol=0.0)
    assert len(res.objective) == 5


def test_one_type_and_one_game():
    res = em_prior(np.array([[-2.0], [-3.0], [-1.0]]), 10)
    np.testing.assert_allclose(res.weights, [1.0])
    assert res.log_likelihood == pytest.approx(-6.0)
    assert len(res.objective) == 2
    one = em_prior(np.array([[-1.0, -np.inf, -2.0]]), 100, tol=0.0)
    np.testing.assert_allclose(one.weights, [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(one.responsibilities.sum(axis=1), 1.0)


def test_stopping_rule_exact():
    rng = np.random.default_rng(9)
    log_lik = rng.normal(-3.0, 2.0, size=(80, 6))
    tol = 1e-3
    res = em_prior(log_lik, 1000, tol=tol, pseudocount=0.1)
    d = np.diff(res.objective)
    assert np.all(d[:-1] >= tol)
    assert d[-1] < tol
    capped = em_prior(log_lik, 3, tol=0.0)
    assert len(capped.objective) == 4


def test_inputs_not_mutated_and_list_input():
    rng = np.random.default_rng(10)
    log_lik = rng.normal(-3.0, 2.0, size=(10, 3))
    init = np.array([0.2, 0.3, 0.5])
    keep_l, keep_i = log_lik.copy(), init.copy()
    res = em_prior(log_lik, 5, init=init, pseudocount=0.1)
    np.testing.assert_array_equal(log_lik, keep_l)
    np.testing.assert_array_equal(init, keep_i)
    res_list = em_prior(
        log_lik.tolist(), np.int64(5), init=init.tolist(), pseudocount=0.1
    )
    np.testing.assert_allclose(res_list.weights, res.weights)
    assert np.all(res.weights >= 0) and res.weights.sum() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(log_lik=np.zeros((0, 2)), n_iterations=1),
        dict(log_lik=np.zeros((2, 0)), n_iterations=1),
        dict(log_lik=np.zeros((2, 2, 1)), n_iterations=1),
        dict(log_lik=np.zeros((2, 2)), n_iterations=True),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, tol=np.nan),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, tol=-1e-3),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, pseudocount=np.nan),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, pseudocount=np.inf),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, init=np.array([np.nan, 1.0])),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, init=np.array([-0.5, 1.5])),
    ],
)
def test_more_input_errors(kwargs):
    with pytest.raises(ValueError):
        em_prior(**kwargs)


def test_speed_at_grid_size():
    """G = 20,000 games, J = 1,344 types (the default grid): 30 steps in a few seconds."""
    rng = np.random.default_rng(11)
    log_lik = rng.normal(-8.0, 3.0, size=(20000, 1344))
    start = time.perf_counter()
    res = em_prior(log_lik, 30, tol=0.0, pseudocount=1 / 1344)
    elapsed = time.perf_counter() - start
    assert len(res.objective) == 31
    assert np.all(np.diff(res.objective) >= -1e-6)
    assert elapsed < 8.0, f"30 EM steps took {elapsed:.1f} s"
