"""Tests for the experiment logic of the max-ent reputation agent (``maxent_experiments``).

Every function that computes a number is checked against a hand case or an independent
computation; the three ``run_*`` functions are run end to end on a tiny game.
"""

import copy
import json

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, TFT, WSLS, extortion, memory_one
from sdi.agents.maxent_reputation import (
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
)
from sdi.evaluation import maxent_experiments as mx
from sdi.evaluation.tree_eval import evaluate_match, memory_one_to_tree
from sdi.inference.history_tree import HistoryTree
from sdi.inference.maxent_opponent import (
    FeatureConfig,
    feature_table,
    game_log_likelihoods,
    make_grid,
    type_tree_policy,
)

PAYOFFS = {"R": 2, "S": -1, "T": 3, "P": 0}
GRID = {
    "opening": [-3, 3],
    "nice": [-3, 3],
    "reciprocal": [0, 3],
    "wsls": [0],
    "reputation": [0, 2],
}
FIELD_SPEC = {
    "AllC": {"kind": "memory_one", "p": [1, 1, 1, 1, 1]},
    "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
    "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
    "Extort2": {"kind": "extortion", "chi": 2},
}


def small_cfg(noise=0.05):
    return {
        "game": {"payoffs": dict(PAYOFFS), "n_rounds": 3},
        "noise": noise,
        "alpha": 0.1,
        "rho": 1.0,
        "aspiration": 0.0,
        "grid": copy.deepcopy(GRID),
        "em": {"n_iterations": 200, "tol": 1e-9},
        "probe": [0.5] * 5,
        "planted": {
            "n_games": 60,
            "n_heldout": 30,
            "mixture": {"TFT": 0.5, "AllD": 0.5},
            "pseudocount": 0.0,
        },
        "field_data": {"n_per_pair": 10, "n_probe": 10, "pseudocount": None},
        "field": copy.deepcopy(FIELD_SPEC),
    }


def setup(noise=0.05, n_rounds=3):
    game = mx.make_game({"payoffs": PAYOFFS, "n_rounds": n_rounds}, noise)
    tree = HistoryTree(n_rounds)
    phi = feature_table(tree, np.asarray(game.stage.payoffs, float), FeatureConfig())
    return game, tree, phi


# --- the field --------------------------------------------------------------------------------


def test_build_field():
    field = mx.build_field(FIELD_SPEC, PAYOFFS)
    assert list(field) == ["AllC", "AllD", "TFT", "Extort2"]
    np.testing.assert_array_equal(field["TFT"], TFT)
    np.testing.assert_allclose(field["Extort2"], extortion(2, -1, 3, 0, 2))
    with pytest.raises(ValueError):
        mx.build_field({"X": {"kind": "nope"}}, PAYOFFS)


def test_field_weights():
    assert mx.field_weights(["a", "b"]) == {"a": 0.5, "b": 0.5}
    assert mx.field_weights(["a", "b"], {"a": 1, "b": 3}) == {"a": 0.25, "b": 0.75}
    with pytest.raises(ValueError):
        mx.field_weights(["a"], {"a": 0})


# --- data ---------------------------------------------------------------------------------------


def test_planted_data_shapes_and_probe_view():
    game, tree, _ = setup(noise=0.0)
    field = mx.build_field(FIELD_SPEC, PAYOFFS)
    rng = np.random.default_rng(0)
    data = mx.planted_data(
        tree, game, field, {"AllC": 0.5, "AllD": 0.5}, memory_one(*[0.5] * 5), 200, rng
    )
    assert data.joints.shape == (200, 3) and data.labels.shape == (200,)
    other = data.joints & 1  # the other's executed move in the probe's view
    assert np.all(other[data.labels == "AllC"] == 0)  # cooperates
    assert np.all(other[data.labels == "AllD"] == 1)  # defects
    n_c = (data.labels == "AllC").sum()
    assert 70 < n_c < 130  # multinomial with p = 1/2
    with pytest.raises(ValueError):
        mx.planted_data(tree, game, field, {"AllC": 0.7}, ALLC, 5, rng)


def test_data_are_deterministic_in_the_seed():
    game, tree, _ = setup()
    field = mx.build_field(FIELD_SPEC, PAYOFFS)
    probe = memory_one(*[0.5] * 5)
    a = mx.field_data(tree, game, field, 5, 5, probe, np.random.default_rng(3))
    b = mx.field_data(tree, game, field, 5, 5, probe, np.random.default_rng(3))
    c = mx.field_data(tree, game, field, 5, 5, probe, np.random.default_rng(4))
    np.testing.assert_array_equal(a.joints, b.joints)
    np.testing.assert_array_equal(a.labels, b.labels)
    assert not np.array_equal(a.joints, c.joints)


def test_field_data_views_and_counts():
    game, tree, _ = setup(noise=0.0)
    field = {"AllC": ALLC, "AllD": ALLD}
    n, n_probe = 4, 3
    data = mx.field_data(tree, game, field, n, n_probe, ALLC, np.random.default_rng(0))
    assert data.joints.shape == (2 * 2 * 2 * n + 2 * n_probe, 3)
    # pair (AllC, AllD), the second ordered pair: its a-view is CD (code 1) every round,
    # labelled AllD; its b-view is the swap, DC (code 2), labelled AllC
    block = slice(2 * n, 3 * n)
    assert np.all(data.joints[block] == 1) and np.all(data.labels[block] == "AllD")
    block2 = slice(3 * n, 4 * n)
    assert np.all(data.joints[block2] == 2) and np.all(data.labels[block2] == "AllC")
    # every block of both views is a swap_joint of the one before it
    for k in range(0, 8 * n, 2 * n):
        np.testing.assert_array_equal(
            data.joints[k + n : k + 2 * n],
            HistoryTree.swap_joint(data.joints[k : k + n]),
        )
    # probe games: probe is ALLC here, so its own move is always C: code 0 or 1
    assert np.all(data.joints[8 * n :] >> 1 == 0)


def test_swap_view_under_noise_matches_other_players_own_view():
    # the recorded b-view must be what b would record: own = b, other = a
    game, tree, _ = setup(noise=0.2)
    field = {"TFT": TFT, "AllD": ALLD}
    data = mx.field_data(tree, game, field, 3000, 0, ALLC, np.random.default_rng(1))
    # blocks: (TFT,TFT) x2, (TFT,AllD) a-view, b-view, ...
    n = 3000
    a_view = data.joints[2 * n : 3 * n]  # TFT in seat 0 against AllD
    b_view = data.joints[3 * n : 4 * n]
    np.testing.assert_array_equal(b_view, HistoryTree.swap_joint(a_view))
    # AllD's own first move (round 0, own = bit 1 of b-view code) is D with prob 1 - eps
    assert abs((b_view[:, 0] >> 1).mean() - 0.8) < 0.03


# --- fitting and scoring ------------------------------------------------------------------------


def test_type_distances_match_type_tree_policy():
    game, tree, phi = setup(n_rounds=3)
    lambdas = make_grid(GRID)
    for table in (TFT, WSLS, memory_one(0.2, 0.9, 0.1, 0.5, 0.3)):
        dist = mx.type_distances(tree, phi, lambdas, table)
        strategy = memory_one_to_tree(tree, table)
        for j, lam in enumerate(lambdas):
            policy = type_tree_policy(tree, phi, lam)
            direct = max(
                np.abs(policy[t][:, 0] - strategy[t][:, 0]).max() for t in range(3)
            )
            assert dist[j] == pytest.approx(direct, abs=1e-12)


def test_type_distances_corners():
    game, tree, phi = setup(n_rounds=3)
    lambdas = np.array([[3, 3, 0, 0, 0], [-3, -3, 0, 0, 0], [3, 0, 3, 0, 0.0]])
    dist = mx.type_distances(tree, phi, lambdas, ALLC)
    assert dist[0] == pytest.approx(1 - 1 / (1 + np.exp(-3)))  # sigma(3) vs 1
    assert dist[1] > 0.9
    assert dist[2] > 0.9  # TFT-like is far from ALLC


def test_mass_near_hand_case():
    w = np.array([0.1, 0.2, 0.3, 0.4])
    d = np.array([0.10, 0.20, 0.15, 0.50])
    assert mx.mass_near(w, d) == pytest.approx(0.1 + 0.3)  # 0.15 is inclusive
    assert mx.mass_near(w, d, 0.05) == 0.0
    assert mx.mass_near(w, d, 1.0) == pytest.approx(1.0)


def test_mixture_log_likelihood():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(7, 5))
    w = rng.dirichlet(np.ones(5))
    direct = sum(
        np.log(sum(w[j] * np.exp(L[g, j]) for j in range(5))) for g in range(7)
    )
    assert mx.mixture_log_likelihood(L, w) == pytest.approx(direct)
    # a type with weight 0 and L = -inf elsewhere is fine
    L2 = np.array([[0.0, -np.inf]])
    assert mx.mixture_log_likelihood(L2, np.array([0.5, 0.5])) == pytest.approx(
        np.log(0.5)
    )
    assert np.isfinite(mx.mixture_log_likelihood(L2, np.array([1.0, 0.0])))


def test_em_recovers_planted_proportions():
    game, tree, phi = setup(noise=0.05, n_rounds=4)
    grid = {
        "opening": [-3, 3],
        "nice": [-3, 3],
        "reciprocal": [0],
        "wsls": [0],
        "reputation": [0],
    }
    lambdas = make_grid(grid)
    field = {"AllC": ALLC, "AllD": ALLD}
    rng = np.random.default_rng(0)
    data = mx.planted_data(
        tree, game, field, {"AllC": 0.7, "AllD": 0.3}, memory_one(*[0.5] * 5), 3000, rng
    )
    phi = feature_table(tree, np.asarray(game.stage.payoffs, float), FeatureConfig())
    ll = game_log_likelihoods(tree, phi, lambdas, data.joints, 0.05)
    fit = mx.fit_prior(ll, 0.0, 500)
    near_c = mx.mass_near(fit.weights, mx.type_distances(tree, phi, lambdas, ALLC))
    near_d = mx.mass_near(fit.weights, mx.type_distances(tree, phi, lambdas, ALLD))
    assert near_c == pytest.approx(0.7, abs=0.04)
    assert near_d == pytest.approx(0.3, abs=0.04)
    held = mx.planted_data(
        tree,
        game,
        field,
        {"AllC": 0.7, "AllD": 0.3},
        memory_one(*[0.5] * 5),
        500,
        np.random.default_rng(1),
    )
    ll_h = game_log_likelihoods(tree, phi, lambdas, held.joints, 0.05)
    uniform = np.full(len(lambdas), 1 / len(lambdas))
    assert mx.mixture_log_likelihood(ll_h, fit.weights) > mx.mixture_log_likelihood(
        ll_h, uniform
    )


# --- calibration and kappa* ------------------------------------------------------------------


def test_calibration_gap_hand_case():
    js = {"a": 1.0, "b": 3.0, "c": 100.0}
    # V0 = 5, mix a:1/4, b:3/4 -> 0.25 + 2.25 = 2.5, gap 2.5; c has weight 0 and is ignored
    assert mx.calibration_gap(
        5.0, js, {"a": 0.25, "b": 0.75, "c": 0.0}
    ) == pytest.approx(2.5)
    # weights are renormalised over the names given
    assert mx.calibration_gap(2.0, js, {"a": 1.0, "b": 1.0}) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        mx.calibration_gap(1.0, js, {"a": 0.0})


def test_select_kappa():
    def row(k, v, noise=0.05, prior="em", opp=mx.FIELD_AVERAGE):
        return {
            "kappa": k,
            "return_ours": v,
            "noise": noise,
            "prior": prior,
            "opponent": opp,
        }

    rows = [row(0.0, 1.0), row(0.1, 3.0), row(1.0, 2.0)]
    rows += [
        row(0.0, 9.0, noise=0.0),
        row(0.0, 99.0, opp="TFT"),
        row(1.0, 50.0, prior="uniform"),
    ]
    star, avg = mx.select_kappa(rows, 0.05, "em")
    assert star == 0.1 and avg == {0.0: 1.0, 0.1: 3.0, 1.0: 2.0}
    assert mx.select_kappa(rows, 0.0, "em")[0] == 0.0
    assert mx.select_kappa(rows, 0.05, "uniform")[0] == 1.0
    # ties go to the smaller kappa
    assert mx.select_kappa([row(1.0, 2.0), row(0.1, 2.0)], 0.05, "em")[0] == 0.1
    with pytest.raises(ValueError):
        mx.select_kappa(rows, 0.3, "em")


# --- evaluation ------------------------------------------------------------------------------


def planner_for(kappa, noise=0.05, prior=None, belief=None):
    game, _, _ = setup(noise=noise)
    config = MaxEntReputationConfig(alpha=0.1, kappa=kappa, grid=GRID, prior=prior)
    return MaxEntReputationPlanner(game, config, belief=belief)


def test_evaluate_planner_matches_evaluate_match_and_round0():
    planner = planner_for(0.3)
    field = mx.build_field(FIELD_SPEC, PAYOFFS)
    res = mx.evaluate_planner(planner, field, self_play=True)
    assert set(res) == set(field) | {mx.SELF_PLAY}
    pol = planner.backup.policy
    stats = evaluate_match(
        planner.tree, planner.game, pol, memory_one_to_tree(planner.tree, TFT)
    )
    assert res["TFT"]["return_ours"] == pytest.approx(stats.returns[0])
    assert res["TFT"]["return_opp"] == pytest.approx(stats.returns[1])
    eps = 0.05
    expected = (1 - eps) * pol[0][0, 0] + eps * pol[0][0, 1]
    assert res["TFT"]["p_coop"][0] == pytest.approx(expected)
    assert len(res["TFT"]["p_coop"]) == 3
    # self-play is symmetric: both players get the same expected return
    sp = res[mx.SELF_PLAY]["stats"]
    assert sp.returns[0] == pytest.approx(sp.returns[1])


def test_reused_belief_gives_the_same_planner():
    base = planner_for(0.0)
    again = planner_for(0.7, belief=base.belief)
    fresh = planner_for(0.7)
    for t in range(3):
        np.testing.assert_allclose(
            again.backup.policy[t], fresh.backup.policy[t], atol=1e-12
        )


def test_kappa_zero_value_is_expected_soft_return_over_the_prior():
    # kappa = 0: V_0 = sum_lam p(lam) J(pi vs lam), with the grid's own types as opponents
    from sdi.evaluation.tree_eval import soft_return

    planner = planner_for(0.0)
    tree, game = planner.tree, planner.game
    total = 0.0
    for lam, lp in zip(planner.lambdas, planner.log_prior, strict=True):
        opp = type_tree_policy(tree, planner.phi, lam)
        total += np.exp(lp) * soft_return(tree, game, planner.backup.policy, opp, 0.1)
    assert planner.backup.v[0][0] == pytest.approx(total, abs=1e-9)


def run_em_small(tmp_path, seed=0):
    out = tmp_path / f"em{seed}"
    return mx.run_em(small_cfg(), seed, out), out


def test_run_em_end_to_end_and_deterministic(tmp_path):
    result, out = run_em_small(tmp_path)
    again, _ = run_em_small(tmp_path)
    assert result == again
    assert result["n_types"] == 16
    for name in (
        "prior_em.npz",
        "prior_ablation.npz",
        "prior_loo_TFT.npz",
        "results.json",
    ):
        assert (out / name).exists()
    pl = result["planted"]
    assert pl["heldout_ll_per_game_learned"] >= pl["heldout_ll_per_game_uniform"]
    assert set(result["field"]["mass_near"]) == set(FIELD_SPEC)
    assert "EM" in mx.summarize_em(result)
    json.loads((out / "results.json").read_text())
    # the saved prior loads onto the grid
    from sdi.agents.maxent_reputation import load_prior

    lp = load_prior(out / "prior_em.npz", make_grid(GRID))
    assert np.exp(lp).sum() == pytest.approx(1.0)
    abl = load_prior(out / "prior_ablation.npz", make_grid({**GRID, "reputation": [0]}))
    assert np.exp(abl).sum() == pytest.approx(1.0)


def exp_cfg(tmp_path, out):
    cfg = small_cfg()
    cfg.update(
        noise=[0.0, 0.05],
        kappa=1.0,
        priors={
            "em": str(out / "prior_em.npz"),
            "loo": str(out / "prior_loo_{opponent}.npz"),
        },
        priors_used=["uniform", "em", "loo"],
        n_belief_games=2,
        field_weights=None,
    )
    return cfg


def test_run_vs_fixed_end_to_end(tmp_path):
    _, out = run_em_small(tmp_path)
    cfg = exp_cfg(tmp_path, out)
    res = mx.run_vs_fixed(cfg, 0, tmp_path / "vf")
    again = mx.run_vs_fixed(cfg, 0, tmp_path / "vf2")
    assert res["rows"] == again["rows"]
    assert len(res["rows"]) == 2 * 3 * 4
    row = next(
        r
        for r in res["rows"]
        if r["prior"] == "uniform" and r["noise"] == 0.0 and r["opponent"] == "AllD"
    )
    # our return against ALLD without noise: we cooperate a bit early at best, never gain
    assert row["return_ours"] <= 0.0 + 1e-9
    # gap by hand for uniform: V0 minus the mean of the soft returns over the field
    rows_u = [r for r in res["rows"] if r["prior"] == "uniform" and r["noise"] == 0.0]
    mean_j = np.mean([r["soft_return"] for r in rows_u])
    assert rows_u[0]["gap"] == pytest.approx(rows_u[0]["v0"] - mean_j)
    # leave-one-out: gap_seen leaves the opponent out
    r = next(
        r
        for r in res["rows"]
        if r["prior"] == "loo" and r["opponent"] == "TFT" and r["noise"] == 0.05
    )
    assert r["gap"] != r["gap_seen"]
    traj = res["trajectories"]["0.05"]["em"]["TFT"]
    assert len(traj) == 2 and np.array(traj[0]["posterior_mean"]).shape == (4, 5)
    assert (tmp_path / "vf" / "results.csv").exists()
    assert "calibration" in mx.summarize_vs_fixed(res)


def test_run_trust_end_to_end(tmp_path):
    _, out = run_em_small(tmp_path)
    cfg = exp_cfg(tmp_path, out)
    cfg.update(
        kappas=[0, 0.1, 1],
        priors_used=["em", "uniform"],
        tune={"noise": 0.05, "prior": "em"},
    )
    res = mx.run_trust(cfg, 0, tmp_path / "tr")
    assert res["label"] == "tuned" and res["kappa_star"] in (0, 0.1, 1)
    star, avg = mx.select_kappa(res["rows"], 0.05, "em")
    assert star == res["kappa_star"] and max(avg.values()) == avg[star]
    n_opp = 4 + 1 + 1  # field, self-play, field average
    assert len(res["rows"]) == 2 * 2 * 3 * n_opp
    # the field average is the mean of the per-opponent returns (uniform mix)
    sel = [
        r
        for r in res["rows"]
        if r["prior"] == "em" and r["noise"] == 0.05 and r["kappa"] == 0.1
    ]
    per = [r["return_ours"] for r in sel if r["opponent"] in FIELD_SPEC]
    avg_row = next(r for r in sel if r["opponent"] == mx.FIELD_AVERAGE)
    assert avg_row["return_ours"] == pytest.approx(np.mean(per))
    assert "kappa*" in mx.summarize_trust(res)


# --- nearest-strategy readout (added after validation of experiment 1) -----------------


def test_mass_nearest_hand_case():
    from sdi.evaluation.maxent_experiments import mass_nearest

    weights = np.array([0.1, 0.2, 0.3, 0.4])
    dist = {
        "A": np.array([0.05, 0.25, 0.20, 0.90]),
        "B": np.array([0.10, 0.20, 0.20, 0.50]),
    }
    # type 0 -> A; type 1 -> B (0.20 < 0.25); type 2 tie -> A (listed first);
    # type 3: nearest is B at 0.5 > 0.3, so it goes to no strategy.
    got = mass_nearest(weights, dist)
    assert got == pytest.approx({"A": 0.1 + 0.3, "B": 0.2})
    assert mass_nearest(weights, dist, tolerance=0.6) == pytest.approx(
        {"A": 0.4, "B": 0.6}
    )


def test_prior_mean_is_weighted_average_by_feature():
    from sdi.evaluation.maxent_experiments import prior_mean
    from sdi.inference.maxent_opponent import FEATURES

    lambdas = np.array([[1.0, 2, 3, 4, 5], [-1.0, 0, 1, 0, 1]])
    got = prior_mean(np.array([0.25, 0.75]), lambdas)
    expected = 0.25 * lambdas[0] + 0.75 * lambdas[1]
    assert list(got) == list(FEATURES)
    assert np.allclose(list(got.values()), expected)
