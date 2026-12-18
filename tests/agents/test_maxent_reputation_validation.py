"""Adversarial checks of the max-ent reputation agent, written by an independent validator.

Ground truths here avoid the agent's own bookkeeping: executed joint moves are decoded
from the payoffs (the four donation-game outcomes pay distinct pairs), not from ``obs``;
the uniforms the agent drew are replayed from a copy of the generator's state.
"""

import numpy as np
import pytest

from sdi.agents import RANDOM, TFT, FixedAgent, extortion
from sdi.agents.maxent_reputation import (
    MaxEntReputationAgent,
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
    load_prior,
    save_prior,
)
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation import players as players_module
from sdi.evaluation.players import PLAYER_KINDS
from sdi.evaluation.tree_eval import (
    evaluate_match,
    memory_one_to_tree,
    sample_histories,
)
from sdi.inference.maxent_opponent import (
    FeatureConfig,
    make_grid,
    memory_one_tables,
)
from sdi.training.rollout import play

R_, S_, T_, P_ = 2.0, -1.0, 3.0, 0.0
GRID = {
    "opening": [-3.0, 3.0],
    "nice": [-3.0, 0.0, 3.0],
    "reciprocal": [0.0, 3.0],
    "wsls": [0.0, 3.0],
    "reputation": [0.0, 2.0],
}
# Own-view joint code 2 * own + other from (own payoff, other payoff), donation game.
OUTCOME = {(R_, R_): 0, (S_, T_): 1, (T_, S_): 2, (P_, P_): 3}


def make_game(n_rounds, noise):
    return IteratedMatrixGame(prisoners_dilemma(R_, S_, T_, P_), n_rounds, noise)


def make_planner(game, **kw):
    base = dict(alpha=0.5, kappa=0.5, grid=GRID, rho=0.8, aspiration=0.5)
    return MaxEntReputationPlanner(game, MaxEntReputationConfig(**{**base, **kw}))


def joints_from_rewards(rewards, seat):
    """Executed joints in ``seat``'s own view, decoded from the payoffs only."""
    own, other = rewards[:, :, seat], rewards[:, :, 1 - seat]
    out = np.empty(own.shape, dtype=np.int64)
    for (a, b), j in OUTCOME.items():
        out[(own == a) & (other == b)] = j
    assert set(OUTCOME) >= set(zip(own.ravel(), other.ravel(), strict=True))
    return out


class Recorder:
    """Wraps an agent and replays the uniforms it drew in each ``act``."""

    def __init__(self, agent):
        self.agent, self.uniforms, self.actions = agent, [], []

    def reset(self, batch_size):
        self.agent.reset(batch_size)

    def act(self, obs, rng):
        state = rng.bit_generator.state
        actions = self.agent.act(obs, rng)
        clone = np.random.Generator(type(rng.bit_generator)())
        clone.bit_generator.state = state
        self.uniforms.append(clone.random(len(obs)))
        self.actions.append(actions)
        return actions


# --- every move is the inverse CDF of policy[t] at the true history ----------------------


@pytest.mark.parametrize("seat", [0, 1])
def test_every_action_is_the_policy_at_the_true_history(seat):
    game = make_game(4, 0.15)
    planner = make_planner(game)
    rec = Recorder(MaxEntReputationAgent(planner))
    opp = FixedAgent(extortion(R=R_, S=S_, T=T_, P=P_, chi=2.0))
    agents = [rec, opp] if seat == 0 else [opp, rec]
    rollout = play(game, agents, 3000, np.random.default_rng(11))
    joints = joints_from_rewards(rollout.rewards, seat)
    for t in range(game.n_rounds):
        idx = planner.tree.index_of(joints[:, :t])
        p_c = planner.backup.policy[t][idx, 0]
        expected = (rec.uniforms[t] >= p_c).astype(int)
        assert np.array_equal(rec.actions[t], expected), f"round {t}"
    # The test is not trivial: in seat 1 the swap matters on many histories.
    assert np.any((joints == 1) | (joints == 2))


def test_playing_does_not_change_the_shared_planner():
    game = make_game(3, 0.1)
    planner = make_planner(game)
    before = [p.copy() for p in planner.backup.policy]
    a, b = MaxEntReputationAgent(planner), MaxEntReputationAgent(planner)
    play(game, [a, b], 500, np.random.default_rng(0))
    for x, y in zip(before, planner.backup.policy, strict=True):
        assert np.array_equal(x, y)


# --- self-play: sampled versus exact ------------------------------------------------------


def test_self_play_returns_match_evaluate_match():
    game = make_game(4, 0.05)
    planner = make_planner(game, alpha=0.3, kappa=0.3)
    pol = planner.backup.policy
    stats = evaluate_match(planner.tree, game, pol, pol)
    n = 40000
    agents = [MaxEntReputationAgent(planner), MaxEntReputationAgent(planner)]
    totals = play(game, agents, n, np.random.default_rng(5)).rewards.sum(axis=1)
    for seat in (0, 1):
        se = totals[:, seat].std(ddof=1) / np.sqrt(n)
        assert abs(totals[:, seat].mean() - stats.returns[seat]) < 4 * se
    # Per round, the joint-move frequencies too (seat 0's view).
    joints = joints_from_rewards(
        play(game, agents, n, np.random.default_rng(6)).rewards, 0
    )
    for t in range(game.n_rounds):
        freq = np.bincount(joints[:, t], minlength=4) / n
        se = np.sqrt(stats.joint_probs[t] * (1 - stats.joint_probs[t]) / n)
        assert np.all(np.abs(freq - stats.joint_probs[t]) < 4 * se + 1e-12)


# --- tournament through the config path ---------------------------------------------------


def test_tournament_run_from_a_config():
    small = {k: v for k, v in GRID.items()}
    small["wsls"] = [0.0]
    config = {
        "env": {
            "game": "prisoners_dilemma",
            "payoffs": {"R": 2, "S": -1, "T": 3, "P": 0},
            "n_rounds": 3,
        },
        "noise": [0.0, 0.1],
        "n_games": 400,
        "players": {
            "AllC": {"kind": "memory_one", "p": [1, 1, 1, 1, 1]},
            "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
            "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
            "Ours": {
                "kind": "maxent_reputation",
                "alpha": 0.1,
                "kappa": 0.0,
                "grid": small,
            },
        },
    }
    results = players_module.run(config, seed=0)
    assert set(results) == {0.0, 0.1}
    for noise, res in results.items():
        assert res.names == ("AllC", "AllD", "TFT", "Ours")
        assert np.all(np.isfinite(res.payoffs))
        assert np.all((res.payoffs >= S_ - 1e-12) & (res.payoffs <= T_ + 1e-12))
        assert res.exact[:3, :3].all() and not res.exact[3].any()
        assert "kappa 0.0" in res.notes["Ours"]
        ours, alld, allc = 3, 1, 0
        if noise == 0.0:
            # Without errors AllD's moves are all D, so we get S or P each round...
            assert res.payoffs[ours, alld] <= P_ + 1e-12
            assert res.payoffs[alld, ours] >= P_ - 1e-12
            # ...and AllC's all C, so we get R or T.
            assert res.payoffs[ours, allc] >= R_ - 1e-12
            assert res.sem[ours, ours] >= 0


# --- the posterior learns ------------------------------------------------------------------


def test_posterior_moves_towards_the_tft_corner():
    """A random probe meets TFT (eps = 0.05): the posterior mean nears (3, ., 3, 0, .)."""
    noise, n_rounds = 0.05, 6
    game = make_game(n_rounds, noise)
    grid = {
        "opening": [-3.0, 0.0, 3.0],
        "nice": [-3.0, 0.0, 3.0],
        "reciprocal": [0.0, 1.5, 3.0],
        "wsls": [0.0, 1.5, 3.0],
        "reputation": [0.0, 1.5],
    }
    planner = make_planner(
        game, grid=grid, alpha=0.1, kappa=0.0, rho=1.0, aspiration=0.0
    )
    tree = planner.tree
    stats = evaluate_match(
        tree, game, memory_one_to_tree(tree, RANDOM), memory_one_to_tree(tree, TFT)
    )
    games = sample_histories(stats, 30, np.random.default_rng(3))
    corner = np.array([3.0, 3.0, 0.0])  # opening, reciprocal, wsls of TFT
    cols = [0, 2, 3]
    prior = planner.posterior_mean(np.zeros(0, dtype=int))
    d_prior = np.linalg.norm(prior[cols] - corner)
    finals = np.array([planner.posterior_mean(g) for g in games])
    d_final = np.linalg.norm(finals[:, cols] - corner, axis=1)
    # Six rounds are little data (one opening move), so on average, not in every game.
    assert np.mean(d_final) < 0.7 * d_prior
    assert np.mean(finals[:, 2]) > prior[2] + 0.5  # reciprocity up
    # And the TFT corner gains mass in most games.
    target = np.array([3.0, 0.0, 3.0, 0.0, 0.0])
    k = int(np.flatnonzero((planner.lambdas == target).all(axis=1))[0])
    post_k = [
        np.exp(planner.belief.log_post[n_rounds][tree.index_of(g)][k]) for g in games
    ]
    assert np.mean(np.array(post_k) > np.exp(planner.log_prior[k])) > 0.8


# --- prior files on a non-default grid ----------------------------------------------------


def test_prior_round_trip_on_an_uneven_grid(tmp_path):
    grid = {
        "opening": [-1.25, 2.5],
        "nice": [0.75],
        "reciprocal": [-0.5, 0.0, 1.75],
        "wsls": [2.0],
        "reputation": [0.0, 0.3],
    }
    lambdas = make_grid(grid)
    w = np.random.default_rng(4).dirichlet(np.ones(len(lambdas)))
    w[[0, 5]] = 0.0
    w /= w.sum()
    path = tmp_path / "uneven.npz"
    save_prior(path, w, lambdas)
    log_prior = load_prior(path, lambdas)
    assert np.isneginf(log_prior[[0, 5]]).all()
    assert np.allclose(np.exp(log_prior), w, rtol=0, atol=1e-15)
    planner = make_planner(make_game(3, 0.1), grid=grid, prior=str(path))
    for level in planner.belief.log_post:  # zero prior stays zero everywhere
        assert np.isneginf(level[:, [0, 5]]).all()
    # A reordered grid is another grid.
    with pytest.raises(ValueError, match="grid"):
        load_prior(path, lambdas[::-1])


# --- assumed noise different from the game's ------------------------------------------------


def test_assumed_noise_is_used_by_belief_and_plan_while_the_game_keeps_its_own(
    tmp_path,
):
    """Delta prior on TFT, game noise 0, assumed noise 0.2: the predictive uses 0.2."""
    n_rounds, assumed = 3, 0.2
    game = make_game(n_rounds, 0.0)
    lambdas = make_grid(GRID)
    target = np.array([3.0, 0.0, 3.0, 0.0, 0.0])
    k = int(np.flatnonzero((lambdas == target).all(axis=1))[0])
    w = np.zeros(len(lambdas))
    w[k] = 1.0
    table = memory_one_tables(lambdas, game.stage.payoffs, FeatureConfig(0.8, 0.5))[k]
    path = tmp_path / "delta.npz"
    save_prior(path, w, lambdas)
    planner = make_planner(game, noise=assumed, prior=str(path))
    assert planner.noise == assumed and planner.game.noise == 0.0
    tree = planner.tree
    for t in range(n_rounds):
        last = tree.last_joint(t)
        s_other = np.where(last < 0, 0, 1 + tree.swap_joint(np.maximum(last, 0)))
        want = (1 - assumed) * table[s_other, 0] + assumed * table[s_other, 1]
        assert np.allclose(planner.belief.coop[t], want, atol=1e-12)
    # The last round's plan: Q(a) = sum_{a~, b~} K(a~|a) P(b~) r(a~, b~) at kappa = 0.
    p0 = make_planner(game, noise=assumed, prior=None, kappa=0.0)
    K = np.array([[1 - assumed, assumed], [assumed, 1 - assumed]])
    r = game.stage.payoffs[0]
    c = p0.belief.coop[n_rounds - 1]
    pb = np.stack([c, 1 - c], axis=1)
    q = np.einsum("ae,eb,hb->ha", K, r, pb)
    assert np.allclose(p0.backup.q[n_rounds - 1], q, atol=1e-12)


# --- the builder passes noise and prior through ---------------------------------------------


def test_builder_honours_noise_and_prior(tmp_path, monkeypatch):
    env = make_game(3, 0.1)
    lambdas = make_grid(GRID)
    w = np.random.default_rng(8).dirichlet(np.ones(len(lambdas)))
    (tmp_path / "priors").mkdir()
    save_prior(tmp_path / "priors" / "p.npz", w, lambdas)
    monkeypatch.setattr(players_module, "REPO", tmp_path)  # prior relative to REPO
    settings = dict(alpha=0.5, kappa=0.5, grid=GRID, rho=0.8, aspiration=0.5)
    player = PLAYER_KINDS["maxent_reputation"](
        "Ours", env, {}, noise=0.03, prior="priors/p.npz", **settings
    )
    planner = player.make().planner
    assert planner.noise == 0.03
    assert np.allclose(np.exp(planner.log_prior), w)
    direct = make_planner(env, noise=0.03, prior=str(tmp_path / "priors" / "p.npz"))
    for a, b in zip(planner.backup.policy, direct.backup.policy, strict=True):
        assert np.array_equal(a, b)
    # Without noise it assumes the game's.
    default = PLAYER_KINDS["maxent_reputation"]("Ours", env, {}, **settings)
    assert default.make().planner.noise == 0.1
