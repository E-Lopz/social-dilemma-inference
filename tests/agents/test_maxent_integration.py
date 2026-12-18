"""Integration tests of the max-ent reputation agent against independent ground truth.

1. kappa = 1: V_0 is alpha log E[exp(R / alpha)], enumerated over every move sequence with
   features written out directly here.
2. kappa = 0: V_0 is the prior-average of the soft return against each type (``tree_eval``).
3. A delta prior on a memory-1 corner gives the tested ``soft_backup`` against that strategy.
4. Played returns agree with exact ones (``evaluate_match``) within 4 standard errors, in
   both seats.
"""

import itertools

import numpy as np
import pytest

from sdi.agents import ALLD, TFT, FixedAgent, extortion
from sdi.agents.maxent_reputation import (
    MaxEntReputationAgent,
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
    save_prior,
)
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.tree_eval import evaluate_match, memory_one_to_tree, soft_return
from sdi.inference.maxent_opponent import (
    FeatureConfig,
    make_grid,
    memory_one_tables,
    type_tree_policy,
)
from sdi.inference.soft_bellman import soft_backup
from sdi.training.rollout import play

C, D = 0, 1
R_, S_, T_, P_ = 2.0, -1.0, 3.0, 0.0  # donation game
PAYOFFS = np.array([[R_, S_], [T_, P_]])  # own payoff [own, other]
RHO, ASPIRATION = 0.8, 0.5


def make_game(n_rounds, noise):
    return IteratedMatrixGame(prisoners_dilemma(R_, S_, T_, P_), n_rounds, noise)


def direct_phi(own, other, b):
    """phi(h, b) for one history (own = our moves, other = the opponent's), as in the spec."""
    t = len(own)
    phi = np.zeros(5)
    phi[0] = float(b == C) * (t == 0)
    phi[1] = float(b == C) * (t > 0)
    if t > 0:
        phi[2] = float(b == own[-1])
        other_payoff = PAYOFFS[other[-1], own[-1]]  # the opponent's, symmetric game
        win = other_payoff > ASPIRATION
        phi[3] = float(b == other[-1]) if win else float(b != other[-1])
        weights = RHO ** np.arange(t - 1, -1, -1)
        mu = (1 + weights @ (np.array(own) == C)) / (2 + weights.sum())
        phi[4] = float(b == C) * (2 * mu - 1)
    return phi


def p_coop(lam, own, other):
    z = lam @ (direct_phi(own, other, C) - direct_phi(own, other, D))
    return 1.0 / (1.0 + np.exp(-z))


def enumerate_runs(lam, n_rounds, noise, alpha, kappa_one=True, policy=None):
    """sum over every move sequence of prob * f, with f = exp(R / alpha) or R.

    Our intended move is uniform, or ``policy(own, other)`` = P(C) if given. Returns
    (E[exp(R/alpha)], E[R], 0.0).
    """
    K = np.array([[1 - noise, noise], [noise, 1 - noise]])
    total_exp = total_r = 0.0
    for seq in itertools.product(itertools.product([C, D], repeat=4), repeat=n_rounds):
        own, other = [], []
        prob, reward = 1.0, 0.0
        for a, b, ae, be in seq:
            pa_c = 0.5 if policy is None else policy(own, other)
            pb_c = p_coop(lam, own, other)
            pa = pa_c if a == C else 1 - pa_c
            pb = pb_c if b == C else 1 - pb_c
            prob *= pa * pb * K[a, ae] * K[b, be]
            if prob == 0.0:
                break
            reward += PAYOFFS[ae, be]
            own.append(ae)
            other.append(be)
        else:
            total_exp += prob * np.exp(reward / alpha)
            total_r += prob * reward
    return total_exp, total_r, 0.0


SMALL_GRID = {
    "opening": [-3.0, 3.0],
    "nice": [0.0, 3.0],
    "reciprocal": [0.0, 3.0],
    "wsls": [0.0, 3.0],
    "reputation": [0.0, 2.0],
}


def prior_file(tmp_path, n_types, seed=0, name="prior.npz", lambdas=None):
    w = np.random.default_rng(seed).dirichlet(np.ones(n_types))
    path = tmp_path / name
    save_prior(path, w, lambdas)
    return w, str(path)


def planner_for(game, tmp_path, grid, alpha, kappa, seed=0):
    lambdas = make_grid(grid)
    w, path = prior_file(tmp_path, len(lambdas), seed, lambdas=lambdas)
    cfg = MaxEntReputationConfig(
        alpha, kappa, grid, rho=RHO, aspiration=ASPIRATION, prior=path
    )
    return MaxEntReputationPlanner(game, cfg), w, lambdas


# --- 1. kappa = 1: exact evidence ----------------------------------------------------------


@pytest.mark.parametrize("n_rounds", [2, 3])
def test_kappa_one_value_is_the_log_evidence(tmp_path, n_rounds):
    noise, alpha = 0.1, 0.7
    grid = {**SMALL_GRID, "nice": [0.0, 3.0], "wsls": [0.0], "reputation": [0.0, 2.0]}
    p, w, lambdas = planner_for(make_game(n_rounds, noise), tmp_path, grid, alpha, 1.0)
    evidence = sum(
        w[j] * enumerate_runs(lambdas[j], n_rounds, noise, alpha)[0]
        for j in range(len(lambdas))
    )
    assert p.backup.v[0][0] == pytest.approx(alpha * np.log(evidence), abs=1e-9)


# --- 2. kappa = 0: prior-averaged soft return ---------------------------------------------


@pytest.mark.parametrize("n_rounds", [2, 3, 4])
def test_kappa_zero_value_is_the_average_soft_return(tmp_path, n_rounds):
    noise, alpha = 0.1, 0.4
    game = make_game(n_rounds, noise)
    p, w, lambdas = planner_for(game, tmp_path, SMALL_GRID, alpha, 0.0)
    expected = 0.0
    for j, lam in enumerate(lambdas):
        opp = type_tree_policy(p.tree, p.phi, lam)
        expected += w[j] * soft_return(p.tree, game, p.backup.policy, opp, alpha)
    assert p.backup.v[0][0] == pytest.approx(expected, abs=1e-9)


def test_kappa_zero_value_by_enumeration_for_a_small_game(tmp_path):
    """The same as above, with the match enumerated here instead of ``tree_eval``."""
    noise, alpha, n_rounds = 0.1, 0.4, 2
    grid = {**SMALL_GRID, "wsls": [0.0], "reputation": [0.0]}
    game = make_game(n_rounds, noise)
    p, w, lambdas = planner_for(game, tmp_path, grid, alpha, 0.0)
    pol = p.backup.policy

    def coop(own, other):
        idx = (
            int(p.tree.index_of(2 * np.array(own, dtype=int) + np.array(other)))
            if own
            else 0
        )
        return pol[len(own)][idx, 0]

    expected = 0.0
    for j, lam in enumerate(lambdas):
        _, ret, _ = enumerate_runs(lam, n_rounds, noise, alpha, policy=coop)
        # KL(pi || uniform) term, enumerated: E sum_t sum_a pi log 2 pi.
        kl = 0.0
        K = np.array([[1 - noise, noise], [noise, 1 - noise]])
        for seq in itertools.product(
            itertools.product([C, D], repeat=4), repeat=n_rounds
        ):
            own, other, prob = [], [], 1.0
            for a, b, ae, be in seq:
                pa_c = coop(own, other)
                pb_c = p_coop(lam, own, other)
                prob *= (pa_c if a == C else 1 - pa_c) * (pb_c if b == C else 1 - pb_c)
                prob *= K[a, ae] * K[b, be]
                own.append(ae)
                other.append(be)
            if prob == 0:
                continue
            own, other, level_kl = [], [], 0.0
            for _a, _b, ae, be in seq:
                q = coop(own, other)
                level_kl += sum(x * np.log(2 * x) for x in (q, 1 - q) if x > 0)
                own.append(ae)
                other.append(be)
            kl += prob * level_kl
        expected += w[j] * (ret - alpha * kl)
    assert p.backup.v[0][0] == pytest.approx(expected, abs=1e-9)


# --- 3. delta prior on a memory-1 corner ---------------------------------------------------

CORNERS = {
    "TFT": dict(opening=3.0, nice=0.0, reciprocal=3.0, wsls=0.0, reputation=0.0),
    "WSLS": dict(opening=3.0, nice=0.0, reciprocal=0.0, wsls=3.0, reputation=0.0),
}
CORNER_GRID = {
    "opening": [-3.0, 3.0],
    "nice": [-3.0, 0.0, 3.0],
    "reciprocal": [0.0, 3.0],
    "wsls": [0.0, 3.0],
    "reputation": [0.0, 1.0],
}


@pytest.mark.parametrize("corner", list(CORNERS))
@pytest.mark.parametrize("kappa,method", [(0.0, "variational"), (1.0, "exact")])
def test_delta_prior_on_a_corner_is_soft_backup(tmp_path, corner, kappa, method):
    noise, alpha, n_rounds = 0.1, 0.5, 4
    game = make_game(n_rounds, noise)
    lambdas = make_grid(CORNER_GRID)
    target = np.array([CORNERS[corner][f] for f in CORNER_GRID])
    idx = int(np.flatnonzero((lambdas == target).all(axis=1))[0])
    w = np.zeros(len(lambdas))
    w[idx] = 1.0
    path = tmp_path / "delta.npz"
    save_prior(path, w, lambdas)
    cfg = MaxEntReputationConfig(
        alpha, kappa, CORNER_GRID, rho=RHO, aspiration=ASPIRATION, prior=str(path)
    )
    p = MaxEntReputationPlanner(game, cfg)
    table = memory_one_tables(
        lambdas, game.stage.payoffs, FeatureConfig(RHO, ASPIRATION)
    )[idx]
    tree = p.tree

    for t in range(n_rounds):
        last = tree.last_joint(t)
        s_other = np.where(last < 0, 0, 1 + tree.swap_joint(np.maximum(last, 0)))
        expected = (1 - noise) * table[s_other, 0] + noise * table[s_other, 1]
        assert p.belief.coop[t] == pytest.approx(expected, abs=1e-10)

    sb = soft_backup(game, table, alpha, method)
    for t in range(n_rounds + 1):
        last = tree.last_joint(t)
        s = np.where(last < 0, 0, 1 + np.maximum(last, 0))  # our view, no swap
        assert p.backup.v[t] == pytest.approx(sb.v[t, s], abs=1e-10)
        if t < n_rounds:
            assert p.backup.policy[t] == pytest.approx(sb.policy[t, s], abs=1e-10)


# --- 4. played returns against exact ones -----------------------------------------------------

OPPONENTS = {
    "TFT": TFT,
    "ALLD": ALLD,
    "Extort2": extortion(R=R_, S=S_, T=T_, P=P_, chi=2.0),
}


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("opp", list(OPPONENTS))
def test_played_returns_match_exact_returns(tmp_path, seat, opp):
    noise, n_rounds, batch = 0.1, 4, 20000
    game = make_game(n_rounds, noise)
    p, _, _ = planner_for(game, tmp_path, SMALL_GRID, 0.5, 0.5)
    table = OPPONENTS[opp]
    ours = p.backup.policy
    theirs = memory_one_to_tree(p.tree, table)
    if seat == 0:
        stats = evaluate_match(p.tree, game, ours, theirs)
        agents = [MaxEntReputationAgent(p), FixedAgent(table)]
        exact = stats.returns
    else:
        stats = evaluate_match(p.tree, game, theirs, ours)
        agents = [FixedAgent(table), MaxEntReputationAgent(p)]
        exact = stats.returns[::-1]  # (ours, theirs)
    rollout = play(game, agents, batch, np.random.default_rng(7 + seat))
    totals = rollout.rewards.sum(axis=1)  # (B, 2)
    mine, other = totals[:, seat], totals[:, 1 - seat]
    for sample, truth in ((mine, exact[0]), (other, exact[1])):
        se = sample.std(ddof=1) / np.sqrt(batch)
        assert abs(sample.mean() - truth) < 4 * se + 1e-12
