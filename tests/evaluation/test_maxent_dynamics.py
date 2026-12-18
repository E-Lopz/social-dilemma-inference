"""Tests for experiments 4 and 5 (``sdi.evaluation.maxent_dynamics``), small and fast.

Ground truth is a direct call to ``tree_eval`` on policies built here, never the module's
own table builders.
"""

import math

import numpy as np
import pytest

from sdi.agents import TFT, WSLS, FixedAgent
from sdi.evaluation import maxent_dynamics as md
from sdi.evaluation.tree_eval import (
    evaluate_match,
    memory_one_to_tree,
    recovery,
    recovery_slip,
)
from sdi.inference.history_tree import HistoryTree
from sdi.training.experiment import make_env

ENV = {
    "game": "prisoners_dilemma",
    "payoffs": {"R": 2, "S": -1, "T": 3, "P": 0},
    "n_rounds": 4,
}
GRID = {
    "opening": [-3.0, 3.0],
    "nice": [0.0, 3.0],
    "reciprocal": [0.0, 3.0],
    "wsls": [0.0, 3.0],
    "reputation": [0.0, 2.0],
}
AGENT = {"alpha": 0.1, "grid": GRID, "prior": None}


def sp_config(noise=(0.05,), kappa_tuned=None):
    return {
        "env": ENV,
        "noise": list(noise),
        "ks": [1, 2],
        "fixed": ["TFT", "WSLS"],
        "kappa_tuned": kappa_tuned,
        "agent": AGENT,
        "ablation_prior": None,
    }


def by_pair(rows):
    return {(r["pair"], r["kappa_label"]): r for r in rows}


def test_self_play_matches_direct_tree_eval():
    rows = md.self_play_table(sp_config())
    game = make_env(**ENV, noise=0.05)
    tree = HistoryTree(4)
    tft = memory_one_to_tree(tree, TFT)
    stats = evaluate_match(tree, game, tft, tft)
    row = by_pair(rows)[("TFT-TFT", "-")]
    for k in (1, 2):
        per_t, pooled = recovery_slip(tree, game, tft, tft, k)
        assert row[f"recovery_slip_k{k}_pooled"] == pytest.approx(pooled, nan_ok=True)
        for t in range(4):
            assert row[f"recovery_slip_k{k}_t{t}"] == pytest.approx(
                per_t[t], nan_ok=True
            )
        assert row[f"recovery_k{k}"] == pytest.approx(recovery(stats, k), nan_ok=True)
    for t in range(4):
        assert row[f"p_cc_t{t}"] == pytest.approx(stats.joint_probs[t, 0])
    assert row["return0"] == pytest.approx(stats.returns[0])
    assert row["return1"] == pytest.approx(stats.returns[1])


def test_ours_rows_use_the_planners_policy():
    rows = md.self_play_table(sp_config())
    game = make_env(**ENV, noise=0.05)
    tree = HistoryTree(4)
    planner = md.make_planner(game, AGENT, 0.0)
    pol = planner.backup.policy
    stats = evaluate_match(tree, game, pol, pol)
    row = by_pair(rows)[("ours-ours", "0")]
    assert row["return0"] == pytest.approx(stats.returns[0])
    assert row["recovery_k1"] == pytest.approx(recovery(stats, 1), nan_ok=True)
    # ablation: a grid whose reputation weights are only 0
    abl = md.make_planner(game, AGENT, 0.0, ablation=True)
    assert abl.lambdas.shape[0] == planner.lambdas.shape[0] // 2
    assert np.all(abl.lambdas[:, 4] == 0)
    mixed = evaluate_match(tree, game, pol, abl.backup.policy)
    assert by_pair(rows)[("ours-ablation", "0")]["return1"] == pytest.approx(
        mixed.returns[1]
    )


def test_tuned_rows_only_when_kappa_given():
    assert {r["kappa_label"] for r in md.self_play_table(sp_config())} == {"-", "0"}
    rows = md.self_play_table(sp_config(kappa_tuned=0.3))
    assert {r["kappa_label"] for r in rows} == {"-", "0", "tuned"}
    tuned = [r for r in rows if r["kappa_label"] == "tuned"]
    assert len(tuned) == 3 and all(r["kappa"] == 0.3 for r in tuned)
    assert all(math.isnan(r["kappa"]) for r in rows if r["kappa_label"] == "-")


def test_wsls_recovers_more_than_tft():
    # WSLS repairs a slip in two rounds (CC -> DD -> CC), so compare at k = 2, where the
    # game needs T = 6 rounds to have enough room (plan Sec. 5).
    config = sp_config(noise=(0.05,))
    config["env"] = {**ENV, "n_rounds": 6}
    rows = by_pair(md.self_play_table(config))
    wsls, tft = rows[("WSLS-WSLS", "-")], rows[("TFT-TFT", "-")]
    assert wsls["recovery_k2"] > tft["recovery_k2"]
    assert wsls["recovery_slip_k2_pooled"] > tft["recovery_slip_k2_pooled"]


def test_unknown_fixed_strategy():
    config = sp_config()
    config["fixed"] = ["NOPE"]
    with pytest.raises(ValueError, match="unknown fixed"):
        md.self_play_table(config)


# --- learners ------------------------------------------------------------------------------

LEARNER_ENV = {**ENV, "noise": 0.0}


def learner_config(weights=None):
    config = {
        "env": LEARNER_ENV,
        "network": {"init_std": 0.0},
        "train": {
            "gamma": 0.9,
            "gae_lambda": 0.0,
            "actor_lr": 0.05,
            "critic_lr": 0.2,
            "entropy_coef": 0.0,
            "target_ema": 0.0,
            "critic_loss": "mse",
            "critic_updates": 2,
            "batch_size": 64,
            "iterations": 6,
            "critic_warmup": 2,
            "log_every": 3,
        },
    }
    if weights:
        config["weights"] = weights
    return config


@pytest.fixture(scope="module")
def planners():
    game = make_env(**LEARNER_ENV)
    return {"ours": md.make_planner(game, AGENT, 0.0)}


def test_learner_run_shapes_and_determinism(planners):
    cfg = learner_config()
    a = md.train_learner_against(cfg, "naive", "TFT", planners, seed=3)
    b = md.train_learner_against(cfg, "naive", "TFT", planners, seed=3)
    # log_every 3 over 6 iterations: iterations 0, 3 and the final entry (6)
    assert a.iteration.tolist() == [0, 3, 6]
    assert a.p_coop.shape == (3, 5)
    assert a.payoffs.shape == (3, 2)
    assert a.critic_bias.shape == (3, 2, 4)
    assert a.final_table.shape == (5, 2)
    assert np.all(np.isnan(a.critic_bias[:, 1]))  # naive: no partner critic
    np.testing.assert_allclose(a.p_coop[0], 0.5)  # init_std 0: uniform at the start
    for name in ("p_coop", "payoffs", "final_table", "returns"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    c = md.train_learner_against(cfg, "naive", "TFT", planners, seed=4)
    assert not np.array_equal(a.payoffs, c.payoffs)


def test_adalign_has_partner_critic_bias(planners):
    cfg = learner_config({"beta": 1.0, "weighting": "eq59"})
    run = md.train_learner_against(cfg, "adalign", "ours", planners, seed=0)
    assert np.all(np.isfinite(run.critic_bias))


def test_final_returns_equal_direct_evaluate_match(planners):
    cfg = learner_config()
    game = make_env(**LEARNER_ENV)
    tree = HistoryTree(4)
    for partner, policy in (
        ("ours", planners["ours"].backup.policy),
        ("WSLS", memory_one_to_tree(tree, WSLS)),
    ):
        run = md.train_learner_against(cfg, "naive", partner, planners, seed=1)
        stats = evaluate_match(
            tree, game, memory_one_to_tree(tree, run.final_table), policy
        )
        np.testing.assert_allclose(run.returns, stats.returns)
        np.testing.assert_allclose(run.final_table.sum(axis=1), 1.0)


def test_learner_table_and_rows():
    config = {
        "env": LEARNER_ENV,
        "learners": {
            "Naive": {
                "kind": "naive",
                "config": "configs/naive_tabular_donation_game_6rounds.yaml",
            }
        },
        "partners": ["ours", "ablation", "TFT"],
        "seeds": [0, 1],
        "agent": AGENT,
        "ablation_prior": None,
        "overrides": {
            "iterations": 4,
            "critic_warmup": 1,
            "batch_size": 32,
            "log_every": 2,
        },
    }
    config["env"] = {**ENV, "n_rounds": 6, "noise": 0.0}
    runs = md.learner_table(config, seed=10)
    assert len(runs) == 6
    assert sorted({r["seed"] for r in runs}) == [10, 11]
    curves, finals = md.learner_rows(runs)
    assert len(finals) == 6 and len(curves) == 6 * 3  # iterations 0, 2 and final 4
    assert {"p_coop_obs0", "p_coop_obs4", "payoff_learner"} <= set(curves[0])
    # the final returns of a TFT run equal a direct evaluate_match
    r = next(r for r in runs if r["partner"] == "TFT")
    game = make_env(**config["env"])
    tree = HistoryTree(6)
    stats = evaluate_match(
        tree,
        game,
        memory_one_to_tree(tree, r["run"].final_table),
        memory_one_to_tree(tree, TFT),
    )
    np.testing.assert_allclose(r["run"].returns, stats.returns)


def test_learner_env_mismatch_is_an_error():
    config = {
        "env": {**ENV, "n_rounds": 5, "noise": 0.0},
        "learners": {
            "Naive": {
                "kind": "naive",
                "config": "configs/naive_tabular_donation_game_6rounds.yaml",
            }
        },
        "partners": ["TFT"],
        "seeds": [0],
        "agent": AGENT,
    }
    with pytest.raises(ValueError, match="env differs"):
        md.learner_table(config)


def test_make_weights_and_policy_table():
    with pytest.raises(ValueError, match="unknown learner"):
        md.make_weights("nope", None)
    assert md.make_weights("naive", None) is not None
    # a fixed agent plays the partner's table: sanity that FIXED matches sdi.agents
    assert FixedAgent(md.FIXED["TFT"]).table.shape == (5, 2)


def test_save_helpers(tmp_path):
    rows = [{"a": 1, "b": float("nan")}, {"a": 2, "b": 0.5}]
    md.save_rows(rows, tmp_path / "x.csv")
    assert (tmp_path / "x.csv").read_text().splitlines()[0] == "a,b"
    md.save_json({"v": np.array([1.0, np.nan]), "n": np.int64(3)}, tmp_path / "x.json")
    assert '"v": [\n    1.0,\n    null' in (tmp_path / "x.json").read_text()
