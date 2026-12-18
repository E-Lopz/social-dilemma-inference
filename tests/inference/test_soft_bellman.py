"""Tests for the soft Bellman backup (exact and variational) on the iterated PD.

The ground truth never calls the module under test. It enumerates every trajectory
``tau = (s_0, a_0, b_0, s_1, ..., s_T)`` from ``env.transitions``, ``env.rewards``,
``env.observe`` and the opponent table, and recomputes the quantities of the graphical
model (Levine 2018, arXiv:1805.00909, Secs. 2.2-2.4 and 3):

    p(tau) = prod_t (1/A) opp(b_t | o1(s_t)) P(s_{t+1} | s_t, a_t, b_t)
    R(tau) = sum_t r(s_t, a_t, b_t, s_{t+1}, 0)

Exact: v_0 = alpha log sum_tau p(tau) exp(R/alpha), policy = posterior of a_t given s_t.
Variational: J(pi) = E_{q_pi}[R - alpha sum_t log(A pi_t(a_t|s_t))], q_pi the true world.
"""

import itertools
import math
import warnings
from functools import cache

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, FORGIVER, GRIM, RANDOM, TFT, WSLS, gtft
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.soft_bellman import (
    SoftBackup,
    soft_backup,
    soft_return,
    state_distribution,
    world_kernel,
)

C, D = 0, 1
PD = prisoners_dilemma(R=-1.0, S=-3.0, T=0.0, P=-2.0)
OPPS = {
    "ALLC": ALLC,
    "ALLD": ALLD,
    "TFT": TFT,
    "GRIM": GRIM,
    "WSLS": WSLS,
    "RANDOM": RANDOM,
    "FORGIVER": FORGIVER,
    "GTFT03": gtft(0.3),
}
METHODS = ["exact", "variational"]


@cache
def make_env(n_rounds: int, noise: float) -> IteratedMatrixGame:
    return IteratedMatrixGame(PD, n_rounds=n_rounds, noise=noise)


@cache
def backup(n_rounds: int, noise: float, opp: str, alpha: float, method: str):
    return soft_backup(make_env(n_rounds, noise), OPPS[opp], alpha, method)


# --- brute-force ground truth (independent of the module under test) --------------------


@cache
def enumerate_trajectories(n_rounds: int, noise: float, opp: str) -> dict:
    """All trajectories with positive world probability.

    Returns arrays over trajectories: ``s`` (N, T+1), ``a`` (N, T), ``worldp`` (N,) =
    prod opp(b|o1(s)) P(s'|s,a,b) (no action prior), ``R`` (N,).
    """
    env, table = make_env(n_rounds, noise), OPPS[opp]
    S, A = env.n_states, env.n_actions
    o1 = env.observe(np.arange(S), 1)
    s = np.zeros((1, 1), dtype=int)
    a = np.zeros((1, 0), dtype=int)
    worldp, R = np.ones(1), np.zeros(1)
    grid = np.meshgrid(np.arange(A), np.arange(A), np.arange(S), indexing="ij")
    ga, gb, gs = (x.ravel() for x in grid)
    for _ in range(n_rounds):
        N, K = len(worldp), len(ga)
        rep = np.repeat(np.arange(N), K)
        ta, tb, ts = np.tile(ga, N), np.tile(gb, N), np.tile(gs, N)
        cur = s[rep, -1]
        p = worldp[rep] * table[o1[cur], tb] * env.transitions[cur, ta, tb, ts]
        keep = p > 0
        rep, ta, tb, ts, cur, p = (x[keep] for x in (rep, ta, tb, ts, cur, p))
        R = R[rep] + env.rewards[cur, ta, tb, ts, 0]
        s = np.concatenate([s[rep], ts[:, None]], axis=1)
        a = np.concatenate([a[rep], ta[:, None]], axis=1)
        worldp = p
    return {"s": s, "a": a, "worldp": worldp, "R": R}


def logsumexp(x: np.ndarray) -> float:
    m = x.max()
    return float(m + np.log(np.exp(x - m).sum()))


def exact_quantities(n_rounds, noise, opp, alpha):
    """Return (v0, posterior over trajectories, trajectories), by enumeration."""
    tr = enumerate_trajectories(n_rounds, noise, opp)
    A = make_env(n_rounds, noise).n_actions
    logw = np.log(tr["worldp"]) - n_rounds * np.log(A) + tr["R"] / alpha
    lz = logsumexp(logw)
    return alpha * lz, np.exp(logw - lz), tr


def conditional(post, tr, t, s, A):
    """p(a_t | s_t = s, O) from the posterior over trajectories, and the mass of s_t = s."""
    mask = tr["s"][:, t] == s
    mass = post[mask].sum()
    if mass <= 0:
        return None, 0.0
    cond = np.array([post[mask & (tr["a"][:, t] == x)].sum() for x in range(A)])
    return cond / mass, mass


def policy_probs(pi, tr):
    """prod_t pi[t, s_t, a_t] and sum_t log(A pi_t(a_t|s_t)) for each trajectory."""
    T = tr["a"].shape[1]
    A = pi.shape[-1]
    taken = np.stack([pi[t, tr["s"][:, t], tr["a"][:, t]] for t in range(T)], axis=1)
    safe = np.where(taken > 0, taken, 1.0)
    return taken.prod(axis=1), np.log(A * safe).sum(axis=1)


def j_enum(pi, n_rounds, noise, opp, alpha):
    """J(pi) = sum_tau q_pi(tau) [R - alpha sum_t log(A pi_t)] under the true world."""
    tr = enumerate_trajectories(n_rounds, noise, opp)
    prod, pen = policy_probs(pi, tr)
    return float((tr["worldp"] * prod * (tr["R"] - alpha * pen)).sum())


def future_paths(n_rounds, noise, opp, t0, s0, a0):
    """Enumerate rounds t0..T-1 from s_t0 = s0 and a_t0 = a0, every later a free.

    Returns per-path arrays: s (N, T-t0+1), a (N, T-t0), worldp (N,), R (N,).
    Uses only env.transitions, env.rewards, env.observe and the opponent table.
    """
    env, table = make_env(n_rounds, noise), OPPS[opp]
    S, A = env.n_states, env.n_actions
    o1 = env.observe(np.arange(S), 1)
    paths = [([s0], [], 1.0, 0.0)]
    for t in range(t0, n_rounds):
        nxt = []
        for ss, aa, p, R in paths:
            cur = ss[-1]
            acts = [a0] if t == t0 else range(A)
            for a, b, s2 in itertools.product(acts, range(A), range(S)):
                q = p * table[o1[cur], b] * env.transitions[cur, a, b, s2]
                if q > 0:
                    r = env.rewards[cur, a, b, s2, 0]
                    nxt.append((ss + [s2], aa + [a], q, R + r))
        paths = nxt
    return (
        np.array([x[0] for x in paths]),
        np.array([x[1] for x in paths]),
        np.array([x[2] for x in paths]),
        np.array([x[3] for x in paths]),
    )


def random_policy(rng, env):
    return rng.dirichlet(np.ones(env.n_actions), size=(env.n_rounds, env.n_states))


# --- validate the helpers on hand examples (no module call) -----------------------------


def test_helpers_two_round_tft_by_hand():
    alpha = 1.0
    v0, post, tr = exact_quantities(2, 0.0, "TFT", alpha)
    Z = math.exp(-2) + math.exp(-1) + math.exp(-3) + math.exp(-2)
    assert v0 == pytest.approx(math.log(Z / 4))
    pc = (math.exp(-2) + math.exp(-1)) / Z
    marg = [post[tr["a"][:, 0] == x].sum() for x in (C, D)]
    assert marg == pytest.approx([pc, 1 - pc])


def test_helpers_one_round_random_by_hand():
    tr = enumerate_trajectories(1, 0.0, "RANDOM")
    # Q(START, D) = log sum_b opp(b) exp(r(D, b)): reward 0 against C, -2 against D.
    mask = tr["a"][:, 0] == D
    q_d = math.log((tr["worldp"][mask] * np.exp(tr["R"][mask])).sum())
    assert q_d == pytest.approx(math.log(0.5 * (1 + math.exp(-2))))
    assert q_d == pytest.approx(-0.5662, abs=1e-4)


# --- 1. contract ------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_rounds", [1, 3])
def test_contract_shapes_and_distributions(method, n_rounds):
    env = make_env(n_rounds, 0.1)
    b = soft_backup(env, TFT, 0.5, method)
    assert isinstance(b, SoftBackup)
    S, A = env.n_states, env.n_actions
    assert b.policy.shape == (n_rounds, S, A)
    assert b.q.shape == (n_rounds, S, A)
    assert b.v.shape == (n_rounds + 1, S)
    assert np.all(b.v[n_rounds] == 0)
    assert np.all(b.policy >= 0)
    np.testing.assert_allclose(b.policy.sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(np.isfinite(b.q)) and np.all(np.isfinite(b.v))


def test_world_kernel_is_a_distribution_and_matches_tables():
    env = make_env(3, 0.1)
    w, r = world_kernel(env, WSLS)
    assert w.shape == env.transitions.shape
    np.testing.assert_allclose(w.sum(axis=(2, 3)), 1.0, atol=1e-12)
    np.testing.assert_array_equal(r, env.rewards[..., 0])


@pytest.mark.parametrize("method", METHODS)
def test_contract_value_errors(method):
    env = make_env(2, 0.0)
    for alpha in (0.0, -1.0):
        with pytest.raises(ValueError):
            soft_backup(env, TFT, alpha, method)
    with pytest.raises(ValueError):
        soft_backup(env, TFT, 1.0, "bogus")
    with pytest.raises(ValueError):
        soft_backup(env, np.full((3, 2), 0.5), 1.0, method)
    with pytest.raises(ValueError):
        soft_backup(env, np.full((5, 3), 1 / 3), 1.0, method)
    with pytest.raises(ValueError):
        soft_backup(env, np.full((5, 2), 0.3), 1.0, method)


# --- 2. no randomness: exact == variational ---------------------------------------------


@pytest.mark.parametrize("alpha", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("opp", ["ALLC", "ALLD", "TFT", "GRIM", "WSLS", "FORGIVER"])
def test_deterministic_world_exact_equals_variational(opp, alpha):
    e = backup(4, 0.0, opp, alpha, "exact")
    v = backup(4, 0.0, opp, alpha, "variational")
    np.testing.assert_allclose(e.policy, v.policy, atol=1e-10)
    np.testing.assert_allclose(e.q, v.q, atol=1e-10)
    np.testing.assert_allclose(e.v, v.v, atol=1e-10)


# --- 3. known answers -------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "opp, expected", [("TFT", -9.0), ("GRIM", -9.0), ("ALLD", -20.0), ("ALLC", 0.0)]
)
def test_known_returns_ten_rounds(method, opp, expected):
    env = make_env(10, 0.0)
    b = backup(10, 0.0, opp, 0.01, method)
    got = env.expected_returns(b.policy, OPPS[opp])[0]
    assert got == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("opp", ["TFT", "GRIM"])
def test_defects_in_last_round_after_cooperating(method, opp):
    b = backup(10, 0.0, opp, 0.01, method)
    CC = 1  # on the path (C, C, ..., C, D) the last round starts in state CC
    assert b.policy[9, CC, D] > 0.99
    assert b.policy[0, START, C] > 0.99


@pytest.mark.parametrize("method", METHODS)
def test_two_round_tft_hand_example(method):
    b = soft_backup(make_env(2, 0.0), TFT, 1.0, method)
    weights = np.exp([-2.0, -1.0, -3.0, -2.0])  # (C,C), (C,D), (D,C), (D,D)
    Z = weights.sum()
    # The world is deterministic, so both methods agree with the hand answer.
    assert b.policy[0, START, C] == pytest.approx((weights[0] + weights[1]) / Z)
    assert b.v[0, START] == pytest.approx(math.log(Z / 4))


def test_one_round_random_hand_example():
    env = make_env(1, 0.0)
    e = soft_backup(env, RANDOM, 1.0, "exact")
    v = soft_backup(env, RANDOM, 1.0, "variational")
    assert e.q[0, START, D] == pytest.approx(math.log(0.5 * (1 + math.exp(-2))))
    assert e.q[0, START, C] == pytest.approx(
        math.log(0.5 * (math.exp(-1) + math.exp(-3)))
    )
    assert v.q[0, START, D] == pytest.approx(-1.0)
    assert v.q[0, START, C] == pytest.approx(-2.0)


# --- grid for brute-force checks --------------------------------------------------------

GRID = list(
    itertools.product([0.0, 0.1], ["TFT", "RANDOM", "GTFT03", "WSLS"], [0.3, 1.0])
)
GRID_IDS = [f"noise{n}-{o}-alpha{a}" for n, o, a in GRID]
T3 = 3


# --- 4. exact inference vs enumeration --------------------------------------------------


@pytest.mark.parametrize("noise, opp, alpha", GRID, ids=GRID_IDS)
def test_exact_matches_enumeration(noise, opp, alpha):
    v0, post, tr = exact_quantities(T3, noise, opp, alpha)
    b = backup(T3, noise, opp, alpha, "exact")
    A = 2
    assert b.v[0, START] == pytest.approx(v0, abs=1e-10)
    marg = np.array([post[tr["a"][:, 0] == x].sum() for x in range(A)])
    np.testing.assert_allclose(b.policy[0, START], marg, atol=1e-10)
    # The posterior is Markov: p(a_t | s_t = s, O) does not depend on the earlier path.
    for t in (1, 2):
        checked = 0
        for s in range(make_env(T3, noise).n_states):
            cond, mass = conditional(post, tr, t, s, A)
            if mass > 1e-12:
                np.testing.assert_allclose(b.policy[t, s], cond, atol=1e-9)
                checked += 1
        assert checked > 0


# --- 5. variational inference vs enumeration --------------------------------------------


@pytest.mark.parametrize("noise, opp, alpha", GRID, ids=GRID_IDS)
def test_variational_value_is_its_objective(noise, opp, alpha):
    b = backup(T3, noise, opp, alpha, "variational")
    assert j_enum(b.policy, T3, noise, opp, alpha) == pytest.approx(
        b.v[0, START], abs=1e-10
    )


@pytest.mark.parametrize("noise, opp, alpha", GRID, ids=GRID_IDS)
def test_soft_return_matches_enumeration(noise, opp, alpha):
    env = make_env(T3, noise)
    rng = np.random.default_rng(0)
    for _ in range(3):
        pi = random_policy(rng, env)
        assert soft_return(env, pi, OPPS[opp], alpha) == pytest.approx(
            j_enum(pi, T3, noise, opp, alpha), abs=1e-10
        )
    # A policy with exact zeros uses the convention 0 log 0 = 0.
    pi = np.zeros((T3, env.n_states, 2))
    pi[..., C] = 1.0
    assert soft_return(env, pi, OPPS[opp], alpha) == pytest.approx(
        j_enum(pi, T3, noise, opp, alpha), abs=1e-10
    )


@pytest.mark.parametrize("noise, opp, alpha", GRID, ids=GRID_IDS)
def test_variational_policy_is_optimal(noise, opp, alpha):
    env = make_env(T3, noise)
    pi_var = backup(T3, noise, opp, alpha, "variational").policy
    pi_exact = backup(T3, noise, opp, alpha, "exact").policy
    best = j_enum(pi_var, T3, noise, opp, alpha)
    rng = np.random.default_rng(1)
    for _ in range(50):
        assert best >= j_enum(random_policy(rng, env), T3, noise, opp, alpha) - 1e-12
    assert best >= j_enum(pi_exact, T3, noise, opp, alpha) - 1e-12


# --- 6. optimism of exact inference -----------------------------------------------------


@pytest.mark.parametrize("noise, opp, alpha", GRID, ids=GRID_IDS)
def test_exact_is_optimistic(noise, opp, alpha):
    env = make_env(T3, noise)
    e = backup(T3, noise, opp, alpha, "exact")
    v = backup(T3, noise, opp, alpha, "variational")
    assert e.v[0, START] >= v.v[0, START] - 1e-12
    assert np.all(e.q >= v.q - 1e-12)
    assert e.v[0, START] >= soft_return(env, e.policy, OPPS[opp], alpha) - 1e-12


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_exact_strictly_optimistic_against_random(noise):
    env = make_env(T3, noise)
    e = backup(T3, noise, "RANDOM", 0.3, "exact")
    v = backup(T3, noise, "RANDOM", 0.3, "variational")
    assert e.v[0, START] > v.v[0, START] + 1e-3
    assert e.v[0, START] > soft_return(env, e.policy, RANDOM, 0.3) + 1e-3


# --- 7. alpha -> 0 ----------------------------------------------------------------------


@cache
def best_deterministic_return(noise: float, opp: str) -> float:
    """Max expected return over all deterministic time-varying Markov policies, T = 3.

    START is only visited in round 0, so only pi_0(START) and pi_t(s >= 1) for t >= 1
    matter: 2^(1 + 4 + 4) = 512 policies (the unreachable entries are fixed to C).
    """
    env = make_env(T3, noise)
    S = env.n_states
    free = [(0, START)] + [(t, s) for t in (1, 2) for s in range(1, S)]
    best = -np.inf
    for bits in itertools.product([C, D], repeat=len(free)):
        pi = np.zeros((T3, S, 2))
        pi[..., C] = 1.0
        for (t, s), x in zip(free, bits, strict=True):
            pi[t, s] = np.eye(2)[x]
        best = max(best, env.expected_returns(pi, OPPS[opp])[0])
    return float(best)


@pytest.mark.parametrize("opp", ["TFT", "RANDOM"])
def test_variational_small_alpha_is_best_expected_return(opp):
    alpha = 1e-3
    best = best_deterministic_return(0.1, opp)
    v0 = backup(T3, 0.1, opp, alpha, "variational").v[0, START]
    # Upper: J <= E[R] <= best. Lower: the best deterministic policy has
    # J = best - alpha T log 2 (each round KL(deterministic || uniform) = log 2).
    assert v0 <= best + 1e-9
    assert v0 >= best - alpha * T3 * math.log(2) - 1e-9


@pytest.mark.parametrize("opp", ["TFT", "RANDOM"])
def test_exact_small_alpha_is_best_possible_trajectory(opp):
    alpha = 1e-3
    tr = enumerate_trajectories(T3, 0.1, opp)
    rmax = tr["R"].max()
    # v = alpha log sum p exp(R/alpha) <= rmax, and >= rmax + alpha log p(best tau).
    p_best = tr["worldp"][tr["R"] >= rmax - 1e-12].max() / 2**T3
    v0 = backup(T3, 0.1, opp, alpha, "exact").v[0, START]
    assert v0 <= rmax + 1e-9
    assert v0 >= rmax + alpha * math.log(p_best) - 1e-9


# --- 8. state distribution --------------------------------------------------------------


@pytest.mark.parametrize("noise", [0.0, 0.1])
@pytest.mark.parametrize("opp", ["TFT", "RANDOM", "GTFT03"])
def test_state_distribution(noise, opp):
    env = make_env(T3, noise)
    pi = random_policy(np.random.default_rng(2), env)
    d = state_distribution(env, pi, OPPS[opp])
    assert d.shape == (T3 + 1, env.n_states)
    np.testing.assert_allclose(d.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(d[0], np.eye(env.n_states)[START])
    tr = enumerate_trajectories(T3, noise, opp)
    prod, _ = policy_probs(pi, tr)
    q = tr["worldp"] * prod
    for t in range(T3 + 1):
        brute = np.bincount(tr["s"][:, t], weights=q, minlength=env.n_states)
        np.testing.assert_allclose(d[t], brute, atol=1e-12)


# --- 9. every round and state, input validation, numerics -------------------------------


@pytest.mark.parametrize("noise", [0.0, 0.1])
@pytest.mark.parametrize("opp", ["TFT", "RANDOM", "GTFT03"])
@pytest.mark.parametrize("alpha", [0.3, 1.0])
def test_q_and_v_every_round_and_state_match_enumeration(noise, opp, alpha):
    """Q_t(s, a) and V_t(s) for every t and reachable s (not only V_0(START))."""
    env = make_env(T3, noise)
    A = env.n_actions
    e = backup(T3, noise, opp, alpha, "exact")
    v = backup(T3, noise, opp, alpha, "variational")
    for t in range(T3):
        for s in [START] if t == 0 else range(1, env.n_states):
            for a in range(A):
                ss, aa, wp, R = future_paths(T3, noise, opp, t, s, a)
                k = T3 - t - 1  # free actions after round t
                # exact: Q = alpha log E_{world, uniform a_{>t}}[exp(R / alpha)]
                q_e = alpha * np.log((wp * A**-k * np.exp(R / alpha)).sum())
                np.testing.assert_allclose(e.q[t, s, a], q_e, atol=1e-10)
                # variational: Q = E_{world, pi_var}[R - alpha sum_{k>t} log(A pi_k)]
                pr, pen = np.ones(len(wp)), np.zeros(len(wp))
                for j in range(1, T3 - t):
                    taken = v.policy[t + j, ss[:, j], aa[:, j]]
                    pr *= taken
                    pen += np.log(A * np.where(taken > 0, taken, 1.0))
                q_v = (wp * pr * (R - alpha * pen)).sum()
                np.testing.assert_allclose(v.q[t, s, a], q_v, atol=1e-10)
            for b in (e, v):
                v_ts = alpha * np.log(np.mean(np.exp(b.q[t, s] / alpha)))
                np.testing.assert_allclose(b.v[t, s], v_ts, atol=1e-10)


def test_soft_return_and_state_distribution_validate_inputs():
    env = make_env(2, 0.0)
    good = np.full((2, env.n_states, 2), 0.5)
    for bad in (np.full((2, env.n_states, 2), 0.3), np.full((env.n_states, 2), 0.5)):
        with pytest.raises(ValueError):
            soft_return(env, bad, TFT, 1.0)
        with pytest.raises(ValueError):
            state_distribution(env, bad, TFT)
    for alpha in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError):
            soft_return(env, good, TFT, alpha)


def test_opponent_with_negative_entry_is_rejected():
    env = make_env(2, 0.0)
    opp = np.tile([1.5, -0.5], (env.n_states, 1))  # rows sum to 1, not a distribution
    for method in METHODS:
        with pytest.raises(ValueError):
            soft_backup(env, opp, 1.0, method)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("alpha", [np.inf, np.nan])
def test_non_finite_alpha_is_rejected(method, alpha):
    with pytest.raises(ValueError):
        soft_backup(make_env(2, 0.0), TFT, alpha, method)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("opp", ["GRIM", "TFT"])
@pytest.mark.parametrize("n_rounds", [10, 20])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_small_alpha_long_horizon_has_no_numerical_warnings(
    method, opp, n_rounds, noise
):
    env = make_env(n_rounds, noise)
    with np.errstate(all="raise", under="ignore"), warnings.catch_warnings():
        warnings.simplefilter("error")
        b = soft_backup(env, OPPS[opp], 1e-3, method)
    for x in (b.policy, b.q, b.v):
        assert np.all(np.isfinite(x))
    np.testing.assert_allclose(b.policy.sum(axis=-1), 1.0, atol=1e-12)
