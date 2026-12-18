"""Tests for the max-ent reputation agent, its prior files and its tournament builder.

The agent only tracks histories and samples from the planner's policy, so these tests check
the bookkeeping (both seats, noise), the sampling, the errors, the prior file and
``posterior_mean`` against a direct Bayes computation. The planning itself is checked
against independent ground truth in ``test_maxent_integration.py``.
"""

import numpy as np
import pytest

from sdi.agents import TFT, FixedAgent
from sdi.agents.maxent_reputation import (
    MaxEntReputationAgent,
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
    load_prior,
    save_prior,
)
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.players import PLAYER_KINDS, make_players
from sdi.evaluation.tournament import fixed_player, tournament
from sdi.inference.maxent_opponent import FEATURES, make_grid
from sdi.training.rollout import play

GRID = {
    "opening": [-3.0, 3.0],
    "nice": [0.0, 3.0],
    "reciprocal": [0.0, 3.0],
    "wsls": [0.0],
    "reputation": [0.0, 2.0],
}
NOISE = 0.1
N_ROUNDS = 3


def game(noise=NOISE, n_rounds=N_ROUNDS):
    return IteratedMatrixGame(
        prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0), n_rounds, noise
    )


def config(**kw):
    base = dict(alpha=0.5, kappa=0.7, grid=GRID, rho=0.8)
    return MaxEntReputationConfig(**{**base, **kw})


@pytest.fixture(scope="module")
def planner():
    return MaxEntReputationPlanner(game(), config())


# --- history tracking --------------------------------------------------------------------


@pytest.mark.parametrize("seat", [0, 1])
def test_history_index_follows_the_executed_joints_in_both_seats(planner, seat):
    agent = MaxEntReputationAgent(planner)
    agents = [FixedAgent(TFT), FixedAgent(TFT)]
    agents[seat] = agent
    rollout = play(planner.game, agents, 200, np.random.default_rng(0))
    # obs[:, t] is the previous round's executed joint, from this seat's side.
    joints = rollout.obs[:, 1:, seat] - 1  # rounds 0 .. T-2
    assert joints.min() >= 0
    assert np.array_equal(agent._index, planner.tree.index_of(joints))
    # With noise, executed joints differ from intended ones, so this is not trivial.
    assert np.any(rollout.actions[:, :-1, seat] != joints >> 1)


def test_first_round_policy_is_the_root_policy(planner):
    agent = MaxEntReputationAgent(planner)
    agent.reset(40000)
    a = agent.act(np.zeros(40000, dtype=int), np.random.default_rng(1))
    p_d = planner.backup.policy[0][0, 1]
    se = np.sqrt(p_d * (1 - p_d) / 40000)
    assert abs(a.mean() - p_d) < 4 * se


@pytest.mark.parametrize("joint", range(4))
def test_second_round_sampling_matches_the_policy(planner, joint):
    agent = MaxEntReputationAgent(planner)
    n = 40000
    agent.reset(n)
    rng = np.random.default_rng(2)
    agent.act(np.zeros(n, dtype=int), rng)
    a = agent.act(np.full(n, 1 + joint), rng)
    p_d = planner.backup.policy[1][joint, 1]  # child 4 * 0 + joint
    se = np.sqrt(p_d * (1 - p_d) / n)
    assert abs(a.mean() - p_d) < 4 * se


def test_sampling_is_seeded_and_uses_one_uniform_per_episode(planner):
    def run(seed):
        agent = MaxEntReputationAgent(planner)
        agent.reset(50)
        return agent.act(np.zeros(50, dtype=int), np.random.default_rng(seed))

    assert np.array_equal(run(3), run(3))
    # The same single stream of uniforms as FixedAgent.act, by inverse CDF.
    u = np.random.default_rng(3).random(50)
    expected = (u >= planner.backup.policy[0][0, 0]).astype(int)
    assert np.array_equal(run(3), expected)


def test_reset_starts_new_episodes(planner):
    agent = MaxEntReputationAgent(planner)
    rng = np.random.default_rng(0)
    for _ in range(2):
        agent.reset(5)
        for t in range(N_ROUNDS):
            agent.act(np.zeros(5, dtype=int) if t == 0 else np.full(5, 1), rng)


# --- errors ------------------------------------------------------------------------------


def test_act_errors(planner):
    rng = np.random.default_rng(0)
    agent = MaxEntReputationAgent(planner)
    with pytest.raises(ValueError, match="reset"):
        agent.act(np.zeros(2, dtype=int), rng)
    with pytest.raises(ValueError, match="batch_size"):
        agent.reset(0)
    agent.reset(2)
    with pytest.raises(ValueError, match="START"):
        agent.act(np.array([0, 1]), rng)
    with pytest.raises(ValueError, match="batch size"):
        agent.act(np.zeros(3, dtype=int), rng)
    with pytest.raises(ValueError, match="integer"):
        agent.act(np.zeros(2), rng)
    agent.act(np.zeros(2, dtype=int), rng)
    with pytest.raises(ValueError, match="1..4"):
        agent.act(np.array([0, 1]), rng)
    with pytest.raises(ValueError, match="1..4"):
        agent.act(np.array([5, 1]), rng)
    with pytest.raises(ValueError, match="batch size"):
        agent.act(np.ones(1, dtype=int), rng)
    for _ in range(N_ROUNDS - 1):
        agent.act(np.ones(2, dtype=int), rng)
    with pytest.raises(ValueError, match="rounds"):
        agent.act(np.ones(2, dtype=int), rng)


def test_a_failed_act_does_not_advance_the_episode(planner):
    rng = np.random.default_rng(0)
    agent = MaxEntReputationAgent(planner)
    agent.reset(2)
    agent.act(np.zeros(2, dtype=int), rng)
    with pytest.raises(ValueError):
        agent.act(np.array([9, 1]), rng)
    agent.act(np.ones(2, dtype=int), rng)  # still round 1
    assert agent._round == 2


def test_planner_refuses_big_beliefs():
    big = {f: [float(v) for v in range(-3, 4)] for f in FEATURES}  # 7^5 = 16,807 types
    with pytest.raises(ValueError, match="exceeds"):
        MaxEntReputationPlanner(game(n_rounds=8), config(grid=big))


def test_planner_rejects_asymmetric_games_and_bad_settings():
    from sdi.envs import MatrixGame

    payoffs = np.array([[[2.0, -1.0], [3.0, 0.0]], [[2.0, 3.0], [-1.5, 0.0]]])
    asym = IteratedMatrixGame(MatrixGame(payoffs, ("C", "D")), 2, 0.0)
    with pytest.raises(ValueError, match="symmetric"):
        MaxEntReputationPlanner(asym, config())
    with pytest.raises(ValueError, match="alpha"):
        MaxEntReputationPlanner(game(), config(alpha=0.0))
    with pytest.raises(ValueError, match="kappa"):
        MaxEntReputationPlanner(game(), config(kappa=-1.0))
    with pytest.raises(ValueError):
        MaxEntReputationPlanner(game(), config(rho=0.0))
    with pytest.raises(ValueError):
        MaxEntReputationPlanner(game(), config(grid={"nice": [0.0]}))


def test_assumed_noise_defaults_to_the_games_and_can_differ():
    assert MaxEntReputationPlanner(game(0.1), config()).noise == 0.1
    other = MaxEntReputationPlanner(game(0.1), config(noise=0.0))
    assert other.noise == 0.0
    assert other.game.noise == 0.1


def test_a_precomputed_belief_is_used(planner):
    again = MaxEntReputationPlanner(game(), config(), belief=planner.belief)
    assert again.belief is planner.belief
    for a, b in zip(again.backup.policy, planner.backup.policy, strict=True):
        assert np.array_equal(a, b)


# --- prior files -------------------------------------------------------------------------


def test_prior_round_trip(tmp_path):
    lambdas = make_grid(GRID)
    w = np.random.default_rng(0).dirichlet(np.ones(len(lambdas)))
    w[3] = 0.0
    w /= w.sum()
    path = tmp_path / "prior.npz"
    save_prior(path, w, lambdas)
    log_prior = load_prior(path, lambdas)
    assert log_prior[3] == -np.inf
    assert np.exp(log_prior) == pytest.approx(w)


def test_prior_mismatch_errors(tmp_path):
    lambdas = make_grid(GRID)
    w = np.full(len(lambdas), 1 / len(lambdas))
    path = tmp_path / "prior.npz"
    save_prior(path, w, lambdas)
    with pytest.raises(ValueError, match="grid"):
        load_prior(path, lambdas + 1.0)
    with pytest.raises(ValueError, match="grid"):
        load_prior(path, lambdas[:-1])
    other = make_grid({**GRID, "wsls": [0.0, 1.0]})
    with pytest.raises(ValueError, match="grid"):
        load_prior(path, other)

    np.savez(
        tmp_path / "f.npz", weights=w, lambdas=lambdas, features=np.array(["a"] * 5)
    )
    with pytest.raises(ValueError, match="features"):
        load_prior(tmp_path / "f.npz", lambdas)
    for bad in (w * 2, -w, w[:-1]):
        save_prior(path, bad, lambdas)
        with pytest.raises(ValueError):
            load_prior(path, lambdas)


def test_planner_uses_the_prior_file(tmp_path):
    lambdas = make_grid(GRID)
    w = np.random.default_rng(1).dirichlet(np.ones(len(lambdas)))
    path = tmp_path / "prior.npz"
    save_prior(path, w, lambdas)
    p = MaxEntReputationPlanner(game(), config(prior=str(path)))
    assert np.exp(p.log_prior) == pytest.approx(w)
    assert np.exp(p.belief.log_post[0][0]) == pytest.approx(w)


# --- posterior_mean ----------------------------------------------------------------------


def test_posterior_mean_matches_direct_bayes(tmp_path):
    lambdas = make_grid(GRID)
    w = np.random.default_rng(2).dirichlet(np.ones(len(lambdas)))
    path = tmp_path / "prior.npz"
    save_prior(path, w, lambdas)
    p = MaxEntReputationPlanner(game(), config(prior=str(path)))

    def direct(joints):
        post = w.copy()
        for t, j in enumerate(joints):
            i = int(p.tree.index_of(np.array(joints[:t], dtype=int))) if t else 0
            z = (p.phi[t][i, 0] - p.phi[t][i, 1]) @ lambdas.T  # (J,)
            c = 1 / (1 + np.exp(-z))
            obs_c = (1 - NOISE) * c + NOISE * (1 - c)
            post = post * (obs_c if (j & 1) == 0 else 1 - obs_c)
            post = post / post.sum()
        return post @ lambdas

    for joints in ([], [3], [1, 2], [0, 0, 1], [2, 3, 0]):
        got = p.posterior_mean(np.array(joints, dtype=int))
        assert got == pytest.approx(direct(joints))
    with pytest.raises(ValueError):
        p.posterior_mean(np.zeros((2, 2), dtype=int))
    with pytest.raises(ValueError):
        p.posterior_mean(np.zeros(N_ROUNDS + 1, dtype=int))


# --- the tournament builder --------------------------------------------------------------

SETTINGS = {"kind": "maxent_reputation", "alpha": 0.5, "kappa": 0.5, "grid": GRID}


def test_builder_is_registered_and_plays():
    assert "maxent_reputation" in PLAYER_KINDS
    env = game()
    players = make_players(
        env,
        {"TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]}, "Ours": SETTINGS},
    )
    ours = players[1]
    assert ours.table is None
    assert "kappa 0.5" in ours.note and "uniform" in ours.note
    result = tournament(env, players, seed=0, n_games=200)
    assert np.all(np.isfinite(result.payoffs))
    assert not result.exact[1].any()
    # Each seat gets its own agent, built from one shared planner.
    a, b = ours.make(), ours.make()
    assert a is not b and a.planner is b.planner


def test_builder_with_a_prior_and_errors(tmp_path):
    lambdas = make_grid(GRID)
    path = tmp_path / "prior.npz"
    save_prior(path, np.full(len(lambdas), 1 / len(lambdas)), lambdas)
    env = game()
    ours = PLAYER_KINDS["maxent_reputation"](
        "Ours", env, {}, alpha=0.5, kappa=0.0, grid=GRID, prior=str(path)
    )
    assert "kappa 0.0" in ours.note and str(path) in ours.note
    with pytest.raises(ValueError, match="does not exist"):
        PLAYER_KINDS["maxent_reputation"](
            "Ours", env, {}, alpha=0.5, kappa=0.0, grid=GRID, prior="no/such.npz"
        )
    with pytest.raises(ValueError, match="two-action"):
        PLAYER_KINDS["maxent_reputation"](
            "Ours", object(), {}, **{"alpha": 0.5, "kappa": 0.0, "grid": GRID}
        )


def test_builder_player_meets_a_fixed_player_like_a_direct_agent():
    env = game()
    ours = PLAYER_KINDS["maxent_reputation"](
        "Ours", env, {}, **{k: v for k, v in SETTINGS.items() if k != "kind"}
    )
    result = tournament(env, [ours, fixed_player("TFT", TFT)], seed=1, n_games=100)
    assert result.payoffs.shape == (2, 2)
