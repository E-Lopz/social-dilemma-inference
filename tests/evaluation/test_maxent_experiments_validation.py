"""Adversarial checks of ``sdi.evaluation.maxent_experiments`` (experiments 1-3).

Written by the validator. Ground truth is computed independently of the code under test
where possible: brute-force data regeneration, direct posteriors, corner types.
"""

import copy

import numpy as np
import pytest

from sdi.agents.fixed import ALLD, GRIM, TFT, WSLS, memory_one
from sdi.agents.maxent_reputation import (
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
    load_prior,
    save_prior,
)
from sdi.evaluation import maxent_experiments as mx
from sdi.evaluation.tree_eval import evaluate_match, memory_one_to_tree, soft_return
from sdi.inference.em_prior import em_prior
from sdi.inference.history_tree import HistoryTree
from sdi.inference.maxent_opponent import (
    FeatureConfig,
    feature_table,
    game_log_likelihoods,
    make_grid,
    memory_one_tables,
)

PAYOFFS = {"R": 2, "S": -1, "T": 3, "P": 0}
RANDOM = memory_one(*[0.5] * 5)
# a grid where TFT, WSLS, ALLD, GRIM and Random are corners, and reputation is present
GRID = {
    "opening": [-3, 0, 3],
    "nice": [-3, 0, 3],
    "reciprocal": [0, 3],
    "wsls": [0, 3],
    "reputation": [0, 2],
}


def setup(noise, n_rounds):
    game = mx.make_game({"payoffs": PAYOFFS, "n_rounds": n_rounds}, noise)
    tree = HistoryTree(n_rounds)
    payoffs = np.asarray(game.stage.payoffs, float)
    return game, tree, feature_table(tree, payoffs, FeatureConfig()), payoffs


# --- experiment 1: whose moves the recorded games explain -----------------------------------


@pytest.mark.parametrize("table", [TFT, WSLS, GRIM])
def test_probe_view_explains_the_field_strategy_not_the_probe(table):
    # Games of a Random probe (seat 0, recorded) against one deterministic strategy: EM
    # (c = 0) must put almost all mass near that strategy, none near Random. If the
    # recorded view were the strategy's, the "other" would be the Random probe instead.
    game, tree, phi, _ = setup(0.05, 4)
    lambdas = make_grid(GRID)
    data = mx.planted_data(
        tree, game, {"X": table}, {"X": 1.0}, RANDOM, 1500, np.random.default_rng(0)
    )
    ll = game_log_likelihoods(tree, phi, lambdas, data.joints, 0.05)
    w = mx.fit_prior(ll, 0.0, 3000).weights
    near_x = mx.mass_near(w, mx.type_distances(tree, phi, lambdas, table))
    near_random = mx.mass_near(w, mx.type_distances(tree, phi, lambdas, RANDOM))
    assert near_x > 0.9
    assert near_random < 0.05
    # control: the same games seen from the strategy's side make the Random probe the
    # "other": then (almost) no mass is near the strategy. (Mass near Random is not
    # checked: with a deterministic observer, many types match Random on the histories
    # that occur and differ only off-path, so the full-tree readout splits.)
    ll_sw = game_log_likelihoods(
        tree, phi, lambdas, HistoryTree.swap_joint(data.joints), 0.05
    )
    w_sw = mx.fit_prior(ll_sw, 0.0, 3000).weights
    assert mx.mass_near(w_sw, mx.type_distances(tree, phi, lambdas, table)) < 0.05


def test_field_data_both_views_explain_the_labelled_player():
    # In field data, every game labelled X must be explained by X: fitting EM on the games
    # labelled TFT alone concentrates near TFT, on those labelled WSLS near WSLS.
    game, tree, phi, _ = setup(0.05, 4)
    lambdas = make_grid(GRID)
    field = {"TFT": TFT, "WSLS": WSLS, "AllD": ALLD}
    data = mx.field_data(tree, game, field, 300, 300, RANDOM, np.random.default_rng(2))
    ll = game_log_likelihoods(tree, phi, lambdas, data.joints, 0.05)
    for name, table in field.items():
        w = mx.fit_prior(ll[data.labels == name], 0.0, 3000).weights
        assert mx.mass_near(w, mx.type_distances(tree, phi, lambdas, table)) > 0.9


def test_field_data_label_counts():
    # games labelled X: (a, X) a-views + (X, b) b-views (m n each) + n_probe probe games
    game, tree, _, _ = setup(0.0, 3)
    field = {"TFT": TFT, "WSLS": WSLS, "AllD": ALLD}
    n, n_probe = 7, 5
    data = mx.field_data(
        tree, game, field, n, n_probe, RANDOM, np.random.default_rng(0)
    )
    for name in field:
        assert (data.labels == name).sum() == 2 * len(field) * n + n_probe


def em_cfg(n_rounds=3):
    return {
        "game": {"payoffs": dict(PAYOFFS), "n_rounds": n_rounds},
        "noise": 0.05,
        "rho": 1.0,
        "aspiration": 0.0,
        "grid": copy.deepcopy(GRID),
        "em": {"n_iterations": 300, "tol": 1e-9},
        "probe": [0.5] * 5,
        "planted": {
            "n_games": 80,
            "n_heldout": 40,
            "mixture": {"TFT": 0.5, "AllD": 0.3, "WSLS": 0.2},
            "pseudocount": 0.0,
        },
        "field_data": {"n_per_pair": 15, "n_probe": 10, "pseudocount": None},
        "field": {
            "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
            "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
            "WSLS": {"kind": "memory_one", "p": [1, 1, 0, 0, 1]},
        },
    }


def test_run_em_priors_equal_an_independent_refit(tmp_path):
    # Regenerate the field data from the same seed stream and refit by hand: the saved
    # full, leave-one-out and ablation priors must match, and the planted pseudocount is 0.
    cfg = em_cfg()
    out = tmp_path / "em"
    result = mx.run_em(cfg, 11, out)
    game, tree, phi, _ = setup(0.05, 3)
    lambdas = make_grid(GRID)
    field = mx.build_field(cfg["field"], PAYOFFS)
    rng_field = np.random.default_rng(np.random.SeedSequence(11).spawn(3)[2])
    data = mx.field_data(tree, game, field, 15, 10, RANDOM, rng_field)
    ll = game_log_likelihoods(tree, phi, lambdas, data.joints, 0.05)
    c = 1.0 / len(lambdas)
    full = em_prior(ll, 300, 1e-9, pseudocount=c).weights
    np.testing.assert_allclose(
        np.exp(load_prior(out / "prior_em.npz", lambdas)), full, atol=1e-12
    )
    for name in field:
        keep = data.labels != name
        assert keep.sum() == len(data.labels) - (2 * 3 * 15 + 10)
        w = em_prior(ll[keep], 300, 1e-9, pseudocount=c).weights
        np.testing.assert_allclose(
            np.exp(load_prior(out / f"prior_loo_{name}.npz", lambdas)), w, atol=1e-12
        )
    abl_grid = make_grid({**GRID, "reputation": [0]})
    ll_abl = game_log_likelihoods(tree, phi, abl_grid, data.joints, 0.05)
    w_abl = em_prior(ll_abl, 300, 1e-9, pseudocount=1.0 / len(abl_grid)).weights
    np.testing.assert_allclose(
        np.exp(load_prior(out / "prior_ablation.npz", abl_grid)), w_abl, atol=1e-12
    )
    assert result["field"]["pseudocount"] == pytest.approx(c)
    assert result["field"]["n_games"] == 2 * 9 * 15 + 3 * 10


def test_run_em_planted_train_and_heldout_are_different_draws(tmp_path):
    cfg = em_cfg()
    game, tree, _, _ = setup(0.05, 3)
    field = mx.build_field(cfg["field"], PAYOFFS)
    s = np.random.SeedSequence(0).spawn(3)
    mix = cfg["planted"]["mixture"]
    train = mx.planted_data(
        tree, game, field, mix, RANDOM, 80, np.random.default_rng(s[0])
    )
    held = mx.planted_data(
        tree, game, field, mix, RANDOM, 80, np.random.default_rng(s[1])
    )
    assert not np.array_equal(train.joints, held.joints)


def test_planted_mixture_counts_follow_the_proportions():
    game, tree, _, _ = setup(0.0, 2)
    field = {"TFT": TFT, "AllD": ALLD, "WSLS": WSLS}
    mix = {"TFT": 0.5, "AllD": 0.3, "WSLS": 0.2}
    data = mx.planted_data(
        tree, game, field, mix, RANDOM, 20000, np.random.default_rng(5)
    )
    for name, p in mix.items():
        frac = (data.labels == name).mean()
        assert abs(frac - p) < 4 * np.sqrt(p * (1 - p) / 20000)


def test_run_em_records_em_diagnostics(tmp_path):
    # every fit records its steps and last objective rise, and whether it hit the cap
    cfg = em_cfg()
    cfg["em"]["n_iterations"] = 3  # force the cap
    result = mx.run_em(cfg, 0, tmp_path / "em")
    infos = [
        result["planted"]["em"],
        result["field"]["em"],
        result["field"]["em_ablation"],
    ]
    infos += [v["em"] for v in result["field"]["leave_one_out"].values()]
    for info in infos:
        assert info["steps"] == 3 and info["hit_cap"] is True
        assert info["last_rise"] >= 0.0
    assert "cap" in mx.summarize_em(result)


# --- mass near: views ---------------------------------------------------------------------


def test_reputation_zero_types_are_at_distance_zero_from_their_own_memory_one_table():
    # A type with reputation weight 0 is memory-1; its table in its own view
    # (memory_one_tables, built with swap_joint) must be at L-inf distance 0 from its full
    # tree policy over every history. Mixing up the views would break this for any type
    # with reciprocal != 0 or asymmetric wsls (e.g. TFT, GRIM).
    game, tree, phi, payoffs = setup(0.0, 4)
    lambdas = make_grid(GRID)
    tables = memory_one_tables(lambdas, payoffs, FeatureConfig())
    for j in np.flatnonzero(lambdas[:, 4] == 0):
        d = mx.type_distances(tree, phi, lambdas[[j]], tables[j])
        assert d[0] == pytest.approx(0.0, abs=1e-12)


def test_tft_corner_is_near_tft_and_far_from_its_mirror():
    # The TFT corner copies OUR last move. In the wrong view it would copy its own last
    # move, i.e. play memory_one(1, 1, 1, 0, 0).
    game, tree, phi, _ = setup(0.0, 4)
    lam = np.array([[3.0, 0.0, 3.0, 0.0, 0.0]])
    assert mx.type_distances(tree, phi, lam, TFT)[0] < 0.05
    assert mx.type_distances(tree, phi, lam, memory_one(1, 1, 1, 0, 0))[0] > 0.9


# --- experiments 2 and 3: calibration, trajectories, kappa* ---------------------------------


def test_calibration_gap_is_zero_for_a_delta_prior_on_the_true_opponent(tmp_path):
    # kappa = 0, prior = a delta on the TFT corner (reputation 0, memory-1). The opponent
    # is that very type as a memory-1 table, so V_0 = J(pi vs opp) and the gap is 0.
    game, tree, phi, payoffs = setup(0.05, 3)
    lambdas = make_grid(GRID)
    j = int(np.flatnonzero((lambdas == [3, 0, 3, 0, 0]).all(axis=1))[0])
    w = np.zeros(len(lambdas))
    w[j] = 1.0
    save_prior(tmp_path / "delta.npz", w, lambdas)
    planner = MaxEntReputationPlanner(
        game,
        MaxEntReputationConfig(
            alpha=0.1, kappa=0.0, grid=GRID, prior=str(tmp_path / "delta.npz")
        ),
    )
    table = memory_one_tables(lambdas[[j]], payoffs, FeatureConfig())[0]
    res = mx.evaluate_planner(planner, {"tftc": table, "AllD": ALLD})
    v0 = float(planner.backup.v[0][0])
    assert mx.calibration_gap(
        v0,
        {n: r["soft_return"] for n, r in res.items()},
        {
            "tftc": 1.0,
            "AllD": 0.0,
        },
    ) == pytest.approx(0.0, abs=1e-9)
    # and against a mix with AllD the gap is V_0 minus the weighted soft returns
    js = {n: r["soft_return"] for n, r in res.items()}
    gap = mx.calibration_gap(v0, js, {"tftc": 0.25, "AllD": 0.75})
    assert gap == pytest.approx(v0 - 0.25 * js["tftc"] - 0.75 * js["AllD"])
    assert gap > 0  # the agent expected TFT and met mostly AllD


def test_evaluate_planner_p_coop_and_soft_return_are_ours():
    # our move is joint >> 1 (seat 0): P(C) per round equals the reach-weighted executed C
    # of our policy, computed here directly; soft return is seat 0's.
    game, tree, phi, _ = setup(0.1, 3)
    planner = MaxEntReputationPlanner(
        game, MaxEntReputationConfig(alpha=0.1, kappa=0.3, grid=GRID)
    )
    res = mx.evaluate_planner(planner, {"GRIM": GRIM})["GRIM"]
    pol = planner.backup.policy
    opp = memory_one_to_tree(tree, GRIM)
    stats = evaluate_match(tree, game, pol, opp)
    eps = 0.1
    for t in range(3):
        exec_c = (1 - eps) * pol[t][:, 0] + eps * pol[t][:, 1]
        assert res["p_coop"][t] == pytest.approx(float(stats.reach[t] @ exec_c))
    assert res["soft_return"] == pytest.approx(soft_return(tree, game, pol, opp, 0.1))
    assert res["return_ours"] == pytest.approx(stats.returns[0])


def test_belief_trajectories_equal_direct_posteriors():
    game, tree, phi, _ = setup(0.05, 3)
    planner = MaxEntReputationPlanner(
        game, MaxEntReputationConfig(alpha=0.1, kappa=0.0, grid=GRID)
    )
    stats = evaluate_match(
        tree, game, planner.backup.policy, memory_one_to_tree(tree, WSLS)
    )
    traj = mx.belief_trajectories(planner, stats, 4, np.random.default_rng(0))
    lambdas = planner.lambdas
    for g in traj:
        joints = np.array(g["joints"])
        means = np.array(g["posterior_mean"])
        np.testing.assert_allclose(means[0], lambdas.mean(axis=0), atol=1e-12)
        for t in range(1, 4):
            L = game_log_likelihoods(tree, phi, lambdas, joints[None, :t], 0.05)[0]
            post = np.exp(L - L.max())
            post /= post.sum()
            np.testing.assert_allclose(means[t], post @ lambdas, atol=1e-10)


def test_self_play_row_is_the_planner_against_itself():
    game, tree, phi, _ = setup(0.05, 3)
    planner = MaxEntReputationPlanner(
        game, MaxEntReputationConfig(alpha=0.1, kappa=0.1, grid=GRID)
    )
    res = mx.evaluate_planner(planner, {}, self_play=True)
    pol = planner.backup.policy
    stats = evaluate_match(tree, game, pol, pol)
    assert res[mx.SELF_PLAY]["return_ours"] == pytest.approx(stats.returns[0])
    assert res[mx.SELF_PLAY]["return_opp"] == pytest.approx(stats.returns[0])


def test_select_kappa_ties_and_filters():
    def row(k, v, noise=0.05, prior="em", opp=mx.FIELD_AVERAGE):
        return {
            "kappa": k,
            "return_ours": v,
            "noise": noise,
            "prior": prior,
            "opponent": opp,
        }

    # a three-way tie, listed largest first: the smallest kappa wins
    rows = [row(1, 2.0), row(0.3, 2.0), row(0.003, 2.0), row(0, 1.0)]
    assert mx.select_kappa(rows, 0.05, "em")[0] == 0.003
    # per-opponent rows never count, even when larger
    rows.append(row(0.1, 99.0, opp="TFT"))
    assert mx.select_kappa(rows, 0.05, "em")[0] == 0.003


def test_run_trust_reused_belief_matches_fresh_planners(tmp_path):
    # rows at every kappa must equal those of a planner built from scratch at that kappa
    cfg = em_cfg()
    out = tmp_path / "em"
    mx.run_em(cfg, 0, out)
    cfg.update(
        noise=[0.05],
        alpha=0.1,
        priors={"em": str(out / "prior_em.npz")},
        priors_used=["em"],
        kappas=[0, 0.1, 1],
        tune={"noise": 0.05, "prior": "em"},
        field_weights=None,
    )
    res = mx.run_trust(cfg, 0, tmp_path / "tr")
    game = mx.make_game(cfg["game"], 0.05)
    field = mx.build_field(cfg["field"], PAYOFFS)
    for kappa in cfg["kappas"]:
        fresh = MaxEntReputationPlanner(
            game,
            MaxEntReputationConfig(
                alpha=0.1,
                kappa=float(kappa),
                grid=GRID,
                prior=str(out / "prior_em.npz"),
            ),
        )
        ev = mx.evaluate_planner(fresh, field, self_play=True)
        for r in res["rows"]:
            if r["kappa"] == kappa and r["opponent"] in ev:
                assert r["return_ours"] == pytest.approx(
                    ev[r["opponent"]]["return_ours"], abs=1e-12
                )
                assert r["v0"] == pytest.approx(fresh.backup.v[0][0], abs=1e-12)
