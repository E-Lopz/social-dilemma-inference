"""Tests for the backup on the history tree (``tree_backup``).

Ground truth never calls the module under test:

- cross-check: with a history-independent opponent (a memory-1 table), the tree backup
  must equal the tested ``soft_backup`` state by state, kappa = 1 against ``exact`` and
  kappa = 0 against ``variational``;
- brute force: in a history-dependent world, enumerate every trajectory (intended moves,
  executed moves of both players) and recompute the quantities of Levine 2018
  (arXiv:1805.00909, Secs. 2.2-2.4 and 3):

      p(tau) = prod_t (1/2) K(a~_t | a_t) P(b~_t | h_t),   R(tau) = sum_t r(a~_t, b~_t)
      kappa = 1: V_0 = alpha log sum_tau p(tau) exp(R / alpha)
      kappa = 0: V_0 = J(pi) = E_q[R - alpha sum_t log(2 pi_t(a_t | h_t))]
"""

import itertools
import math

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, FORGIVER, GRIM, RANDOM, TFT, WSLS, gtft
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.inference.bayes_adaptive import TreeBackup, tree_backup
from sdi.inference.history_tree import HistoryTree
from sdi.inference.soft_bellman import soft_backup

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
GAMES = {
    "pd": prisoners_dilemma(R=-1.0, S=-3.0, T=0.0, P=-2.0),
    "donation": prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0),
}


def random_coop(tree: HistoryTree, rng: np.random.Generator) -> list[np.ndarray]:
    return [rng.uniform(0.05, 0.95, size=tree.size(t)) for t in range(tree.n_rounds)]


def kernel(noise: float) -> np.ndarray:
    return np.array([[1 - noise, noise], [noise, 1 - noise]])


# --- cross-check with soft_backup ---------------------------------------------------------


def table_coop(tree: HistoryTree, table: np.ndarray, noise: float) -> list[np.ndarray]:
    """coop[t][i] = (1-eps) p + eps (1-p), p = table[s', C], s' in the OTHER's own view."""
    out = []
    for t in range(tree.n_rounds):
        if t == 0:
            s_other = np.zeros(1, dtype=int)
        else:
            s_other = 1 + tree.swap_joint(tree.last_joint(t))
        p = table[s_other, 0]
        out.append((1 - noise) * p + noise * (1 - p))
    return out


@pytest.mark.parametrize("game_name", list(GAMES))
@pytest.mark.parametrize("opp", list(OPPS))
@pytest.mark.parametrize("noise", [0.0, 0.1])
@pytest.mark.parametrize("alpha", [0.1, 1.0])
@pytest.mark.parametrize("n_rounds", [1, 3, 4])
@pytest.mark.parametrize(("kappa", "method"), [(0.0, "variational"), (1.0, "exact")])
def test_matches_soft_backup(game_name, opp, noise, alpha, n_rounds, kappa, method):
    game = GAMES[game_name]
    env = IteratedMatrixGame(game, n_rounds=n_rounds, noise=noise)
    sb = soft_backup(env, OPPS[opp], alpha, method)
    tree = HistoryTree(n_rounds)
    tb = tree_backup(
        tree, game.payoffs[0], table_coop(tree, OPPS[opp], noise), noise, alpha, kappa
    )
    for t in range(n_rounds + 1):
        # OUR view, no swap: s = 0 at the root, else 1 + last joint.
        s = np.zeros(1, dtype=int) if t == 0 else 1 + tree.last_joint(t)
        np.testing.assert_allclose(tb.v[t], sb.v[t, s], atol=1e-10, rtol=0)
        if t < n_rounds:
            np.testing.assert_allclose(
                tb.policy[t], sb.policy[t, s], atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(tb.q[t], sb.q[t, s], atol=1e-10, rtol=0)


# --- brute force in a history-dependent world --------------------------------------------


def enum_trajectories(coop, noise, payoffs, n_rounds):
    """Yield (list of (h index per round), R, per-round (a, a~, b~), world prob w/o action prior).

    Plain loops over every intended move a, executed moves a~, b~ in every round.
    """
    K = kernel(noise)
    for seq in itertools.product(range(8), repeat=n_rounds):
        h, R, wp = 0, 0.0, 1.0
        hs, acts = [], []
        for t, code in enumerate(seq):
            a, ae, be = code >> 2, (code >> 1) & 1, code & 1
            pb = coop[t][h] if be == 0 else 1 - coop[t][h]
            wp *= K[a, ae] * pb
            R += payoffs[ae, be]
            hs.append(h)
            acts.append(a)
            h = 4 * h + 2 * ae + be
        if wp > 0:
            yield hs, acts, R, wp


def evidence(coop, noise, payoffs, n_rounds, alpha):
    """alpha log sum_tau p(tau) exp(R/alpha), p(tau) = (1/2)^T * world prob."""
    total = sum(
        0.5**n_rounds * wp * math.exp(R / alpha)
        for _, _, R, wp in enum_trajectories(coop, noise, payoffs, n_rounds)
    )
    return alpha * math.log(total)


def j_enum(policy, coop, noise, payoffs, n_rounds, alpha):
    """J(pi) = sum_tau q_pi(tau) [R - alpha sum_t log(2 pi_t(a_t|h_t))]."""
    total = 0.0
    for hs, acts, R, wp in enum_trajectories(coop, noise, payoffs, n_rounds):
        probs = [policy[t][h, a] for t, (h, a) in enumerate(zip(hs, acts, strict=True))]
        if min(probs) <= 0:
            continue
        pen = sum(math.log(2 * p) for p in probs)
        total += wp * math.prod(probs) * (R - alpha * pen)
    return total


def entropic_reference(coop, noise, payoffs, n_rounds, alpha, kappa):
    """Slow recursion: Q = (alpha/kappa) log sum w exp(kappa X/alpha), V = alpha log mean_a."""
    K = kernel(noise)

    def value(t, h):
        if t == n_rounds:
            return 0.0
        qs = []
        for a in range(2):
            acc = 0.0
            for ae, be in itertools.product(range(2), range(2)):
                pb = coop[t][h] if be == 0 else 1 - coop[t][h]
                w = K[a, ae] * pb
                x = payoffs[ae, be] + value(t + 1, 4 * h + 2 * ae + be)
                acc += w * math.exp(kappa * x / alpha)
            qs.append(alpha / kappa * math.log(acc))
        return alpha * math.log(sum(0.5 * math.exp(q / alpha) for q in qs))

    return value(0, 0)


@pytest.mark.parametrize("n_rounds", [1, 2, 3])
@pytest.mark.parametrize("noise", [0.0, 0.2])
@pytest.mark.parametrize("alpha", [0.3, 1.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_brute_force_history_dependent_world(n_rounds, noise, alpha, seed):
    rng = np.random.default_rng(seed)
    tree = HistoryTree(n_rounds)
    coop = random_coop(tree, rng)
    payoffs = GAMES["donation"].payoffs[0]

    k1 = tree_backup(tree, payoffs, coop, noise, alpha, 1.0)
    assert k1.v[0][0] == pytest.approx(
        evidence(coop, noise, payoffs, n_rounds, alpha), abs=1e-9
    )

    k0 = tree_backup(tree, payoffs, coop, noise, alpha, 0.0)
    j = j_enum(k0.policy, coop, noise, payoffs, n_rounds, alpha)
    assert k0.v[0][0] == pytest.approx(j, abs=1e-9)

    k2 = tree_backup(tree, payoffs, coop, noise, alpha, 2.0)
    ref = entropic_reference(coop, noise, payoffs, n_rounds, alpha, 2.0)
    assert k2.v[0][0] == pytest.approx(ref, abs=1e-9)


def test_policy_is_the_posterior_of_the_first_action_for_kappa_one():
    """pi_0(a) = p(a_0 = a | O): proportional to sum over tau starting with a of p(tau) e^{R/alpha}."""
    rng = np.random.default_rng(3)
    tree, alpha, noise = HistoryTree(2), 0.5, 0.1
    coop = random_coop(tree, rng)
    payoffs = GAMES["donation"].payoffs[0]
    mass = np.zeros(2)
    for _, acts, R, wp in enum_trajectories(coop, noise, payoffs, 2):
        mass[acts[0]] += wp * math.exp(R / alpha)
    tb = tree_backup(tree, payoffs, coop, noise, alpha, 1.0)
    np.testing.assert_allclose(tb.policy[0][0], mass / mass.sum(), atol=1e-12)


# --- optimality, monotonicity, deterministic world, shift --------------------------------


def test_kappa0_policy_is_optimal():
    rng = np.random.default_rng(5)
    n_rounds, noise, alpha = 2, 0.1, 0.4
    tree = HistoryTree(n_rounds)
    coop = random_coop(tree, rng)
    payoffs = GAMES["donation"].payoffs[0]
    best = tree_backup(tree, payoffs, coop, noise, alpha, 0.0)
    j_star = j_enum(best.policy, coop, noise, payoffs, n_rounds, alpha)
    assert j_star == pytest.approx(best.v[0][0], abs=1e-10)
    for _ in range(200):
        pol = []
        for t in range(n_rounds):
            p = rng.dirichlet(np.ones(2), size=tree.size(t))
            pol.append(p)
        assert j_star >= j_enum(pol, coop, noise, payoffs, n_rounds, alpha) - 1e-12
    n_hist = 1 + 4
    for bits in itertools.product(range(2), repeat=n_hist):
        pol = [np.eye(2)[[bits[0]]], np.eye(2)[list(bits[1:])]]
        assert j_star >= j_enum(pol, coop, noise, payoffs, n_rounds, alpha) - 1e-12


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("alpha", [0.3, 1.0])
def test_monotone_in_kappa(seed, alpha):
    rng = np.random.default_rng(seed)
    tree = HistoryTree(3)
    coop = random_coop(tree, rng)
    payoffs = GAMES["pd"].payoffs[0]
    kappas = [0.0, 1e-6, 0.01, 0.1, 0.5, 1.0, 3.0]
    vals = [tree_backup(tree, payoffs, coop, 0.1, alpha, k).v[0][0] for k in kappas]
    for lo, hi in itertools.pairwise(vals):
        assert hi >= lo - 1e-12
    tiny = tree_backup(tree, payoffs, coop, 0.1, alpha, 1e-9)
    zero = tree_backup(tree, payoffs, coop, 0.1, alpha, 0.0)
    for t in range(3):
        np.testing.assert_allclose(tiny.q[t], zero.q[t], atol=1e-6)
        np.testing.assert_allclose(tiny.policy[t], zero.policy[t], atol=1e-6)
    assert tiny.v[0][0] == pytest.approx(zero.v[0][0], abs=1e-6)


@pytest.mark.parametrize("kappa", [0.0, 0.3, 1.0, 4.0])
def test_deterministic_world_ignores_kappa(kappa):
    rng = np.random.default_rng(7)
    tree = HistoryTree(3)
    coop = [rng.integers(0, 2, size=tree.size(t)).astype(float) for t in range(3)]
    payoffs = GAMES["donation"].payoffs[0]
    base = tree_backup(tree, payoffs, coop, 0.0, 0.5, 0.0)
    other = tree_backup(tree, payoffs, coop, 0.0, 0.5, kappa)
    for t in range(3):
        np.testing.assert_allclose(other.q[t], base.q[t], atol=1e-12)
        np.testing.assert_allclose(other.policy[t], base.policy[t], atol=1e-12)
    for t in range(4):
        np.testing.assert_allclose(other.v[t], base.v[t], atol=1e-12)


@pytest.mark.parametrize("kappa", [0.0, 0.5, 1.0])
def test_shift_invariance(kappa):
    rng = np.random.default_rng(11)
    n_rounds, c = 3, 2.5
    tree = HistoryTree(n_rounds)
    coop = random_coop(tree, rng)
    payoffs = GAMES["pd"].payoffs[0]
    a = tree_backup(tree, payoffs, coop, 0.1, 0.7, kappa)
    b = tree_backup(tree, payoffs + c, coop, 0.1, 0.7, kappa)
    for t in range(n_rounds + 1):
        np.testing.assert_allclose(b.v[t], a.v[t] + c * (n_rounds - t), atol=1e-10)
    for t in range(n_rounds):
        np.testing.assert_allclose(b.policy[t], a.policy[t], atol=1e-10)


# --- structure and stability -------------------------------------------------------------


def test_shapes_and_normalisation():
    tree = HistoryTree(3)
    coop = random_coop(tree, np.random.default_rng(0))
    tb = tree_backup(tree, GAMES["pd"].payoffs[0], coop, 0.1, 0.5, 1.0)
    assert isinstance(tb, TreeBackup)
    assert len(tb.policy) == len(tb.q) == 3
    assert len(tb.v) == 4
    for t in range(3):
        assert tb.policy[t].shape == tb.q[t].shape == (4**t, 2)
        np.testing.assert_allclose(tb.policy[t].sum(axis=1), 1.0, atol=1e-12)
    assert tb.v[3].shape == (64,)
    np.testing.assert_array_equal(tb.v[3], 0.0)


@pytest.mark.parametrize("kappa", [0.0, 1.0, 50.0])
def test_small_alpha_is_finite(kappa):
    tree = HistoryTree(4)
    coop = random_coop(tree, np.random.default_rng(0))
    tb = tree_backup(tree, GAMES["donation"].payoffs[0], coop, 0.05, 1e-4, kappa)
    for arr in (*tb.q, *tb.v, *tb.policy):
        assert np.all(np.isfinite(arr))


def test_full_noise_is_symmetric_kernel():
    """noise = 1 flips every move: equivalent to relabelling intended moves."""
    tree = HistoryTree(2)
    coop = random_coop(tree, np.random.default_rng(2))
    payoffs = GAMES["pd"].payoffs[0]
    a = tree_backup(tree, payoffs, coop, 1.0, 0.5, 1.0)
    b = tree_backup(tree, payoffs, coop, 0.0, 0.5, 1.0)
    for t in range(2):
        np.testing.assert_allclose(a.q[t], b.q[t][:, ::-1], atol=1e-12)
    np.testing.assert_allclose(a.v[0], b.v[0], atol=1e-12)


# --- errors ------------------------------------------------------------------------------


@pytest.fixture
def ok():
    tree = HistoryTree(2)
    coop = [np.full(tree.size(t), 0.5) for t in range(2)]
    return tree, GAMES["pd"].payoffs[0], coop


@pytest.mark.parametrize("alpha", [0.0, -1.0, np.nan, np.inf])
def test_bad_alpha(ok, alpha):
    tree, pay, coop = ok
    with pytest.raises(ValueError, match="alpha"):
        tree_backup(tree, pay, coop, 0.1, alpha, 1.0)


@pytest.mark.parametrize("kappa", [-0.1, np.nan, np.inf])
def test_bad_kappa(ok, kappa):
    tree, pay, coop = ok
    with pytest.raises(ValueError, match="kappa"):
        tree_backup(tree, pay, coop, 0.1, 0.5, kappa)


@pytest.mark.parametrize("noise", [-0.1, 1.1, np.nan])
def test_bad_noise(ok, noise):
    tree, pay, coop = ok
    with pytest.raises(ValueError, match="noise"):
        tree_backup(tree, pay, coop, noise, 0.5, 1.0)


def test_bad_payoffs(ok):
    tree, _, coop = ok
    with pytest.raises(ValueError, match="own_payoffs"):
        tree_backup(tree, np.zeros((3, 3)), coop, 0.1, 0.5, 1.0)
    with pytest.raises(ValueError, match="finite"):
        tree_backup(tree, np.array([[0.0, np.nan], [1.0, 2.0]]), coop, 0.1, 0.5, 1.0)


def test_bad_coop(ok):
    tree, pay, coop = ok
    with pytest.raises(ValueError, match="entries"):
        tree_backup(tree, pay, coop[:1], 0.1, 0.5, 1.0)
    with pytest.raises(ValueError, match="shape"):
        tree_backup(tree, pay, [coop[0], np.full(3, 0.5)], 0.1, 0.5, 1.0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        tree_backup(tree, pay, [coop[0], np.full(4, 1.2)], 0.1, 0.5, 1.0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        tree_backup(tree, pay, [coop[0], np.full(4, np.nan)], 0.1, 0.5, 1.0)
