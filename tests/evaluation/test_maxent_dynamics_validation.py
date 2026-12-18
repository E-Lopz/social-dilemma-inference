"""Adversarial checks of experiments 4 and 5 (``sdi.evaluation.maxent_dynamics``).

Ground truth here never goes through ``tree_eval``'s recursions: recovery, P(CC) and
returns are recomputed by brute-force enumeration of every (intended, executed) path,
final learner returns by Monte Carlo through the real env, and the learner's table by a
plain numpy softmax of its parameters.
"""

import inspect
from functools import partial

import numpy as np
import pytest
import yaml

from sdi.agents import TFT, WSLS, FixedAgent
from sdi.agents.adalign import adalign_weights
from sdi.agents.maxent_reputation import (
    MaxEntReputationAgent,
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
    save_prior,
)
from sdi.evaluation import maxent_dynamics as md
from sdi.evaluation import maxent_experiments
from sdi.evaluation.tree_eval import evaluate_match, memory_one_to_tree
from sdi.inference.maxent_opponent import make_grid
from sdi.training.experiment import make_env
from sdi.training.rollout import play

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
PAY = np.array([[2.0, -1.0], [3.0, 0.0]])  # own payoff [own, other], donation game
C, D = 0, 1


# --- an independent brute-force enumerator ---------------------------------------------------


def _index(joints):
    """Base-4 index of a list of joint codes, first round most significant."""
    i = 0
    for j in joints:
        i = 4 * i + j
    return i


def brute(policy0, policy1, eps, n_rounds, ks=(1, 2)):
    """Every path of (a, b, executed a, executed b) per round, enumerated.

    Player 1 looks up its own view: each joint 2x + y becomes 2y + x.
    """
    jp = np.zeros((n_rounds, 4))
    ret = np.zeros(2)
    # slip[k][t] = [num, den]; rec[k][t] = [num, den]
    slip = {k: np.zeros((n_rounds, 2)) for k in ks}
    rec = {k: np.zeros((n_rounds, 2)) for k in ks}
    K = np.array([[1 - eps, eps], [eps, 1 - eps]])

    def leaf(p, joints, slips):
        for k in ks:
            for t in range(1, n_rounds - k):
                if joints[t - 1] == 0:
                    cc_later = joints[t + k] == 0
                    if joints[t] in (1, 2):
                        rec[k][t] += [p * cc_later, p]
                    if slips[t]:
                        slip[k][t] += [p * cc_later, p]

    def go(p, joints, slips):
        t = len(joints)
        if t == n_rounds:
            leaf(p, joints, slips)
            return
        if p == 0.0:
            return
        own = policy0[t][_index(joints)]
        swapped = [2 * (j % 2) + j // 2 for j in joints]
        oth = policy1[t][_index(swapped)]
        for a in (C, D):
            for b in (C, D):
                for ea in (C, D):
                    for eb in (C, D):
                        q = p * own[a] * oth[b] * K[a, ea] * K[b, eb]
                        if q == 0.0:
                            continue
                        j = 2 * ea + eb
                        jp[t, j] += q
                        ret[0] += q * PAY[ea, eb]
                        ret[1] += q * PAY[eb, ea]
                        # a slip: intended C executed D by exactly one; the other executed C
                        s = (a == C and ea == D and eb == C) or (
                            b == C and eb == D and ea == C
                        )
                        go(q, [*joints, j], [*slips, s])

    go(1.0, [], [])
    out = {"jp": jp, "ret": ret, "slip": slip, "rec": rec}
    return out


def expected_row(b, n_rounds, ks=(1, 2)):
    row = {}
    for k in ks:
        num = b["slip"][k][:, 0]
        den = b["slip"][k][:, 1]
        for t in range(n_rounds):
            ok = 1 <= t and t + k <= n_rounds - 1 and den[t] > 0
            row[f"recovery_slip_k{k}_t{t}"] = num[t] / den[t] if ok else np.nan
        pooled = [t for t in range(1, n_rounds) if t + k <= n_rounds - 2]
        d = den[pooled].sum()
        row[f"recovery_slip_k{k}_pooled"] = num[pooled].sum() / d if d > 0 else np.nan
        rd = b["rec"][k][:, 1].sum()
        row[f"recovery_k{k}"] = b["rec"][k][:, 0].sum() / rd if rd > 0 else np.nan
    for t in range(n_rounds):
        row[f"p_cc_t{t}"] = b["jp"][t, 0]
    row["return0"], row["return1"] = b["ret"]
    return row


def assert_row(actual, expected):
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, abs=1e-10, nan_ok=True), key


def random_tree(rng, n_rounds):
    pol = []
    for t in range(n_rounds):
        p = rng.uniform(0.05, 0.95, size=4**t)
        pol.append(np.stack([p, 1 - p], axis=1))
    return pol


# --- experiment 4 ----------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [0.0, 0.1])
def test_pair_metrics_equal_brute_force_random_policies(eps):
    rng = np.random.default_rng(7)
    game = make_env(**ENV, noise=eps)
    from sdi.inference.history_tree import HistoryTree

    tree = HistoryTree(4)
    p0, p1 = random_tree(rng, 4), random_tree(rng, 4)
    row = md.pair_metrics(tree, game, p0, p1)
    assert_row(row, expected_row(brute(p0, p1, eps, 4), 4))


@pytest.fixture(scope="module")
def sp_rows():
    config = {
        "env": ENV,
        "noise": [0.02, 0.1],
        "ks": [1, 2],
        "fixed": ["TFT", "WSLS"],
        "kappa_tuned": 0.5,
        "agent": AGENT,
        "ablation_prior": None,
    }
    return md.self_play_table(config)


def _row(rows, pair, noise, label):
    (r,) = [
        r
        for r in rows
        if r["pair"] == pair and r["noise"] == noise and r["kappa_label"] == label
    ]
    return r


def _planner(noise, kappa, grid=GRID, prior=None, assumed=None):
    game = make_env(**ENV, noise=noise)
    config = MaxEntReputationConfig(
        alpha=0.1, kappa=kappa, grid=grid, noise=assumed, prior=prior
    )
    return MaxEntReputationPlanner(game, config)


ABL_GRID = {**GRID, "reputation": [0.0]}


@pytest.mark.parametrize("noise", [0.02, 0.1])
@pytest.mark.parametrize("label,kappa", [("0", 0.0), ("tuned", 0.5)])
def test_self_play_rows_equal_brute_force(sp_rows, noise, label, kappa):
    # the planner each row uses must assume the evaluated noise (explicitly here)
    ours = _planner(noise, kappa, assumed=noise).backup.policy
    abl = _planner(noise, kappa, grid=ABL_GRID, assumed=noise).backup.policy
    for pair, p0, p1 in (
        ("ours-ours", ours, ours),
        ("ablation-ablation", abl, abl),
        ("ours-ablation", ours, abl),
    ):
        expected = expected_row(brute(p0, p1, noise, 4), 4)
        assert_row(_row(sp_rows, pair, noise, label), expected)


@pytest.mark.parametrize("noise", [0.02, 0.1])
def test_fixed_rows_equal_brute_force(sp_rows, noise):
    from sdi.inference.history_tree import HistoryTree

    tree = HistoryTree(4)
    for name, table in (("TFT", TFT), ("WSLS", WSLS)):
        pol = memory_one_to_tree(tree, table)
        expected = expected_row(brute(pol, pol, noise, 4), 4)
        assert_row(_row(sp_rows, f"{name}-{name}", noise, "-"), expected)


def test_planner_assumed_noise_matters(sp_rows):
    # if a row used a planner built for another noise, it would be detectably different
    wrong = _planner(0.1, 0.0, assumed=0.02).backup.policy
    game = make_env(**ENV, noise=0.1)
    from sdi.inference.history_tree import HistoryTree

    stats = evaluate_match(HistoryTree(4), game, wrong, wrong)
    row = _row(sp_rows, "ours-ours", 0.1, "0")
    assert abs(row["return0"] - stats.returns[0]) > 1e-6


def test_planner_noise_is_the_games(monkeypatch):
    seen = []
    real = md.MaxEntReputationPlanner

    def spy(game, config, *args, **kwargs):
        p = real(game, config, *args, **kwargs)
        seen.append((game.noise, p.noise))
        return p

    monkeypatch.setattr(md, "MaxEntReputationPlanner", spy)
    md.self_play_table(
        {
            "env": ENV,
            "noise": [0.02, 0.05, 0.1],
            "fixed": [],
            "kappa_tuned": None,
            "agent": AGENT,
            "ablation_prior": None,
        }
    )
    assert len(seen) == 6  # ours and ablation, per noise
    assert all(g == p for g, p in seen)
    assert sorted({g for g, _ in seen}) == [0.02, 0.05, 0.1]


def test_ours_ablation_swap_symmetry(sp_rows):
    # the same match with the seats swapped: the same recovery and P(CC), returns swapped
    from sdi.inference.history_tree import HistoryTree

    noise = 0.1
    tree = HistoryTree(4)
    game = make_env(**ENV, noise=noise)
    ours = _planner(noise, 0.0).backup.policy
    abl = _planner(noise, 0.0, grid=ABL_GRID).backup.policy
    swapped = md.pair_metrics(tree, game, abl, ours)
    row = _row(sp_rows, "ours-ablation", noise, "0")
    for key, value in swapped.items():
        if key == "return0":
            assert row["return1"] == pytest.approx(value)
        elif key == "return1":
            assert row["return0"] == pytest.approx(value)
        else:
            assert row[key] == pytest.approx(value, nan_ok=True), key


def test_ablation_uses_its_own_prior(tmp_path):
    lam_full = make_grid(GRID)
    lam_abl = make_grid(ABL_GRID)
    rng = np.random.default_rng(0)
    w_full = rng.dirichlet(np.ones(len(lam_full)))
    w_abl = rng.dirichlet(np.ones(len(lam_abl)))
    save_prior(tmp_path / "full.npz", w_full, lam_full)
    save_prior(tmp_path / "abl.npz", w_abl, lam_abl)
    agent = {**AGENT, "prior": str(tmp_path / "full.npz")}
    game = make_env(**ENV, noise=0.05)
    ours = md.make_planner(game, agent, 0.0)
    abl = md.make_planner(
        game, agent, 0.0, ablation=True, ablation_prior=str(tmp_path / "abl.npz")
    )
    np.testing.assert_allclose(np.exp(ours.log_prior), w_full)
    np.testing.assert_allclose(np.exp(abl.log_prior), w_abl)
    assert np.all(abl.lambdas[:, -1] == 0)
    # and the agent's grid in the config is not modified by building the ablation
    assert agent["grid"]["reputation"] == [0.0, 2.0]


# --- experiment 5 ----------------------------------------------------------------------------

LEARNER_ENV = {**ENV, "noise": 0.0}


def learner_config(weights=None, iterations=6):
    config = {
        "env": LEARNER_ENV,
        "network": {"init_std": 0.0},
        "train": {
            "gamma": 0.9,
            "gae_lambda": 0.0,
            "actor_lr": 0.3,
            "critic_lr": 0.2,
            "entropy_coef": 0.0,
            "target_ema": 0.0,
            "critic_loss": "mse",
            "critic_updates": 2,
            "batch_size": 64,
            "iterations": iterations,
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


def test_policy_table_is_softmax_in_obs_order():
    from sdi.agents.actor_critic import TrainConfig
    from sdi.agents.networks import NETWORKS
    from sdi.training.experiment import make_players

    env = make_env(**LEARNER_ENV)
    cfg = TrainConfig(**learner_config()["train"])
    (player,) = make_players(
        env, NETWORKS["tabular"], {"init_std": 1.0}, cfg, 5, "cpu", 1
    )
    logits = player.policy.table.detach().numpy().astype(float)
    direct = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(md.policy_table(player), direct, rtol=1e-6)
    # obs order START, CC, CD, DC, DD in the learner's own view: a table that cooperates
    # only at START and after (own C, other D) = obs 2 always cooperates against ALLD
    # (in seat 0 and in seat 1), and policy_table reports P(C | obs 2) = 1.
    import torch

    from sdi.agents import ALLD
    from sdi.agents.policy_agent import PolicyAgent

    with torch.no_grad():
        player.policy.table.copy_(
            torch.tensor([[30.0, -30.0], [-30, 30], [30, -30], [-30, 30], [-30, 30]])
        )
    table = md.policy_table(player)
    np.testing.assert_allclose(table[:, 0], [1, 0, 1, 0, 0], atol=1e-12)
    for seat in (0, 1):
        agents = [PolicyAgent(player.policy, player.encode), FixedAgent(ALLD)]
        if seat == 1:
            agents = agents[::-1]
        roll = play(env, agents, 50, np.random.default_rng(seat))
        assert np.all(roll.actions[:, :, seat] == C)


def test_learner_seats_and_final_returns_by_monte_carlo(planners, monkeypatch):
    """Final exact returns: learner in seat 0, partner in seat 1, as in training."""
    captured = {}
    real = md.train_against

    def spy(env, learner, partner, config, rng, weights, partner_critic):
        captured.update(
            learner=learner,
            partner=partner,
            weights=weights,
            partner_critic=partner_critic,
            config=config,
        )
        return real(env, learner, partner, config, rng, weights, partner_critic)

    monkeypatch.setattr(md, "train_against", spy)
    cfg = learner_config({"beta": 0.7, "weighting": "eq59"}, iterations=15)
    run = md.train_learner_against(cfg, "adalign", "ours", planners, seed=2)
    # partner critic: a separate ActorCritic with the learner's settings
    pc = captured["partner_critic"]
    assert pc is not None and pc is not captured["learner"]
    assert pc.config == captured["learner"].config == captured["config"]
    w = captured["weights"]
    assert isinstance(w, partial) and w.func is adalign_weights
    assert w.keywords == {"beta": 0.7, "weighting": "eq59"}
    assert isinstance(captured["partner"], MaxEntReputationAgent)
    # the last logged P(C) is the final table, and the final table is the learner's
    np.testing.assert_allclose(run.p_coop[-1], run.final_table[:, 0])
    np.testing.assert_allclose(md.policy_table(captured["learner"]), run.final_table)

    # Monte Carlo through the real env: learner's final table in seat 0, ours in seat 1
    env = make_env(**LEARNER_ENV)
    rng = np.random.default_rng(123)
    n = 40000
    roll = play(
        env,
        [FixedAgent(run.final_table), MaxEntReputationAgent(planners["ours"])],
        n,
        rng,
    )
    totals = roll.rewards.sum(axis=1)  # (n, 2)
    se = totals.std(axis=0) / np.sqrt(n)
    assert np.all(np.abs(totals.mean(axis=0) - run.returns) < 4 * se + 1e-9)


def test_fresh_learner_per_run(planners, monkeypatch):
    learners = []
    real = md.train_against

    def spy(env, learner, partner, config, rng, weights, partner_critic):
        learners.append((learner, partner))
        return real(env, learner, partner, config, rng, weights, partner_critic)

    monkeypatch.setattr(md, "train_against", spy)
    cfg = learner_config()
    a = md.train_learner_against(cfg, "naive", "ours", planners, seed=0)
    b = md.train_learner_against(cfg, "naive", "ours", planners, seed=0)
    assert learners[0][0] is not learners[1][0]
    assert learners[0][1] is not learners[1][1]
    np.testing.assert_array_equal(a.final_table, b.final_table)


def test_naive_learner_against_tft_returns_by_brute_force(planners):
    cfg = learner_config(iterations=10)
    run = md.train_learner_against(cfg, "naive", "TFT", planners, seed=4)
    from sdi.inference.history_tree import HistoryTree

    tree = HistoryTree(4)
    b = brute(
        memory_one_to_tree(tree, run.final_table), memory_one_to_tree(tree, TFT), 0.0, 4
    )
    np.testing.assert_allclose(run.returns, b["ret"], atol=1e-10)


# --- configs ---------------------------------------------------------------------------------

REPO = md.REPO


def _em_output_names():
    """The prior files ``run_em`` writes, read from its source."""
    src = inspect.getsource(maxent_experiments.run_em)
    return {name for name in ("prior_em.npz", "prior_ablation.npz") if name in src}


@pytest.mark.parametrize(
    "path,keys",
    [
        ("configs/maxent_self_play.yaml", [("agent", "prior"), ("ablation_prior",)]),
        ("configs/maxent_vs_learners.yaml", [("agent", "prior"), ("ablation_prior",)]),
    ],
)
def test_prior_paths_match_what_em_writes(path, keys):
    config = yaml.safe_load((REPO / path).read_text(encoding="utf-8"))
    names = _em_output_names()
    assert names == {"prior_em.npz", "prior_ablation.npz"}
    em_dir = "outputs/maxent_reputation/em/maxent_em/seed{seed}/"
    expected = {
        "prior": em_dir + "prior_em.npz",
        "ablation_prior": em_dir + "prior_ablation.npz",
    }
    for key in keys:
        value = config
        for k in key:
            value = value[k]
        assert value == expected[key[-1]], (path, key)


def test_tournament_6rounds_prior_paths_and_field():
    t6 = yaml.safe_load(
        (REPO / "configs/tournament_ipd_6rounds.yaml").read_text(encoding="utf-8")
    )
    t49 = yaml.safe_load(
        (REPO / "configs/tournament_ipd.yaml").read_text(encoding="utf-8")
    )
    assert t6["env"] == {**t49["env"], "n_rounds": 6}
    assert t6["noise"] == t49["noise"] and t6["n_games"] == t49["n_games"]
    for name in ("AllC", "AllD", "GTFT", "WSLS", "TFT", "Forgiver", "Extort2", "Grim"):
        assert t6["players"][name] == t49["players"][name]
    assert t6["players"]["Random"] == t49["players"]["Random"]
    assert t6["players"]["ToM"] == t49["players"]["ToM"]
    for name in ("AdAlign-tab", "Naive-tab"):
        run = t6["players"][name]["run"]
        assert run.endswith("_donation_game_6rounds/seed{seed}")
    em = "outputs/maxent_reputation/em/maxent_em/seed{seed}"
    assert t6["players"]["Ours-EM-insample"]["prior"] == f"{em}/prior_em.npz"
    assert "prior" not in t6["players"]["Ours-uniform"]
    loo = t6["players"]["Ours-LOO"]
    assert loo["prior"] == f"{em}/prior_em.npz"
    assert loo["loo_prior"] == f"{em}/prior_loo_{{opponent}}.npz"
    # the leave-one-out opponents are exactly the memory-1 field of the EM data
    assert set(loo["loo_opponents"]) == set(
        yaml.safe_load((REPO / "configs/maxent_em.yaml").read_text(encoding="utf-8"))[
            "field"
        ]
    )
