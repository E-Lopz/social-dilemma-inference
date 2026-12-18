"""Tests for sdi.inference.em_prior."""

import numpy as np
import pytest

from sdi.inference.em_prior import em_prior


def _random_log_lik(rng, g=40, j=6):
    return rng.normal(-3.0, 2.0, size=(g, j))


@pytest.mark.parametrize("c", [0.0, 0.5])
@pytest.mark.parametrize("seed", range(5))
def test_objective_never_decreases(seed, c):
    rng = np.random.default_rng(seed)
    res = em_prior(_random_log_lik(rng), 60, tol=0.0, pseudocount=c)
    assert np.all(np.diff(res.objective) >= -1e-9)
    assert 2 <= len(res.objective) <= 61


def test_planted_weights_recovered():
    rng = np.random.default_rng(0)
    p = np.array([0.1, 0.4, 0.7, 0.9])  # Bernoulli components
    w_true = np.array([0.1, 0.2, 0.3, 0.4])
    g, n = 20000, 30
    comp = rng.choice(4, size=g, p=w_true)
    k = rng.binomial(n, p[comp])
    log_lik = (
        k[:, None] * np.log(p)[None, :] + (n - k)[:, None] * np.log(1 - p)[None, :]
    )
    res = em_prior(log_lik, 500)
    assert np.abs(res.weights - w_true).max() < 0.02


def test_single_component_concentrates():
    rng = np.random.default_rng(1)
    log_lik = rng.normal(-5.0, 1.0, size=(30, 4))
    log_lik[:, 2] += 20.0
    res = em_prior(log_lik, 100)
    assert res.weights[2] > 0.999
    assert res.weights.sum() == pytest.approx(1.0)


def test_pseudocount_keeps_weights_positive():
    rng = np.random.default_rng(2)
    log_lik = rng.normal(-5.0, 1.0, size=(30, 4))
    log_lik[:, 0] += 50.0
    res = em_prior(log_lik, 200, pseudocount=0.25)
    assert np.all(res.weights > 0)
    assert res.weights.sum() == pytest.approx(1.0)


def test_responsibility_rows_sum_to_one():
    rng = np.random.default_rng(3)
    log_lik = _random_log_lik(rng)
    log_lik[0, 1] = -np.inf
    res = em_prior(log_lik, 20)
    assert res.responsibilities.shape == log_lik.shape
    np.testing.assert_allclose(res.responsibilities.sum(axis=1), 1.0)
    assert res.responsibilities[0, 1] == 0.0


def test_matches_direct_implementation():
    rng = np.random.default_rng(4)
    log_lik = rng.normal(-2.0, 1.0, size=(8, 3))
    c, steps = 0.5, 7
    lik = np.exp(log_lik)
    w = np.full(3, 1 / 3)
    for _ in range(steps):
        r = lik * w
        r /= r.sum(axis=1, keepdims=True)
        w = (r.sum(axis=0) + c) / (8 + 3 * c)
    res = em_prior(log_lik, steps, tol=0.0, pseudocount=c)
    np.testing.assert_allclose(res.weights, w, rtol=1e-10)
    assert res.log_likelihood == pytest.approx(np.log(lik @ w).sum())
    assert res.objective[-1] == pytest.approx(
        np.log(lik @ w).sum() + c * np.log(w).sum()
    )


def test_init_and_zero_iterations():
    rng = np.random.default_rng(5)
    log_lik = _random_log_lik(rng, 10, 3)
    init = np.array([0.2, 0.3, 0.5])
    res = em_prior(log_lik, 0, init=init)
    np.testing.assert_allclose(res.weights, init)
    assert len(res.objective) == 1


def test_stops_early_on_tolerance():
    log_lik = np.zeros((5, 3))
    res = em_prior(log_lik, 100, tol=1e-9)
    assert len(res.objective) == 2
    np.testing.assert_allclose(res.weights, 1 / 3)


def test_no_warnings_with_neg_inf():
    log_lik = np.array([[0.0, -np.inf], [-np.inf, 0.0], [0.0, 0.0]])
    with np.errstate(all="raise"):
        res = em_prior(log_lik, 50)
    assert np.all(np.isfinite(res.weights))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(log_lik=np.zeros(3), n_iterations=1),
        dict(log_lik=np.array([[0.0, np.nan]]), n_iterations=1),
        dict(log_lik=np.array([[0.0, np.inf]]), n_iterations=1),
        dict(log_lik=np.array([[0.0, 0.0], [-np.inf, -np.inf]]), n_iterations=1),
        dict(log_lik=np.zeros((2, 2)), n_iterations=-1),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1.5),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, pseudocount=-0.1),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, init=np.array([1.0, 0.0])),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, init=np.array([0.5, 0.6])),
        dict(log_lik=np.zeros((2, 2)), n_iterations=1, init=np.array([1 / 3] * 3)),
    ],
)
def test_input_errors(kwargs):
    with pytest.raises(ValueError):
        em_prior(**kwargs)
