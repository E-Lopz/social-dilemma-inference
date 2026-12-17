"""Tests for the agent that learns the opponent's table on a grid.

The filter itself is checked against the full list of tables in
``tests/inference/test_forward_filter.py``. Here: the backup against one table per game
is VM's ``soft_backup``, the agent's beliefs in play are that filter, and the two rules
do what their docstrings say.
"""

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, GRIM, RANDOM, TFT, WSLS, FixedAgent, gtft
from sdi.agents.table_filter import (
    TableFilterAgent,
    backup_against,
    pseudo_count_prior,
)
from sdi.envs import START, IteratedMatrixGame, MatrixGame, prisoners_dilemma
from sdi.inference.forward_filter import factored_filter_step, row_likelihood
from sdi.inference.soft_bellman import soft_backup

PD = prisoners_dilemma(R=-1.0, S=-3.0, T=0.0, P=-2.0)
OPPONENTS = [ALLC, ALLD, TFT, GRIM, WSLS, RANDOM, gtft(0.3)]


def play(env, agents, batch, seed):
    """Play one batch; returns the observations (T + 1, B, 2), the intended actions
    (T, B, 2) and the total rewards (B, 2)."""
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=seed + 1, batch_size=batch)
    for agent in agents:
        agent.reset(batch)
    seen, acted, total, done = [obs], [], np.zeros((batch, 2)), False
    while not done:
        actions = np.stack(
            [agents[0].act(obs[:, 0], rng), agents[1].act(obs[:, 1], rng)], axis=1
        )
        obs, rewards, done, _ = env.step(actions)
        seen.append(obs)
        acted.append(actions)
        total += rewards
    return np.array(seen), np.array(acted), total


@pytest.mark.parametrize("noise", [0.0, 0.1])
@pytest.mark.parametrize("alpha", [0.1, 1.0])
def test_backup_against_is_the_variational_soft_backup(noise, alpha):
    env = IteratedMatrixGame(PD, n_rounds=7, noise=noise)
    tables = np.array(OPPONENTS)
    for t in range(env.n_rounds):
        ours = backup_against(env, tables, alpha, t)
        for k, table in enumerate(OPPONENTS):
            theirs = soft_backup(env, table, alpha, "variational").q[t]
            assert ours[k] == pytest.approx(theirs, abs=1e-10)


def test_policy_against_a_known_table_is_the_backup_policy():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.1)
    agent = TableFilterAgent(env, alpha=0.5, rule="mean", n_grid=5)
    backup = soft_backup(env, WSLS, 0.5, "variational")
    states = np.arange(env.n_states)
    tables = np.tile(WSLS, (env.n_states, 1, 1))
    for t in range(env.n_rounds):
        assert agent.policy(tables, t, states) == pytest.approx(backup.policy[t])


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("rule", ["mean", "sample"])
def test_beliefs_in_play_are_the_filter_on_what_it_saw(seat, rule):
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.1)
    agent = TableFilterAgent(env, alpha=0.7, rule=rule, n_grid=6)
    other = FixedAgent(gtft(0.3))
    agents = [agent, other] if seat == 0 else [other, agent]
    seen, acted, _ = play(env, agents, batch=20, seed=0)
    states, actions = seen[:, :, seat], acted[:, :, seat]  # its own side

    p = np.linspace(0, 1, 6)
    likelihood = row_likelihood(env, np.stack([p, 1 - p], axis=1))
    log_belief = np.full((20, 5, 6), -np.log(6))
    # The last observation comes after the last act, so the agent has not used it.
    for t in range(env.n_rounds - 1):
        step = likelihood[:, states[t], actions[t], states[t + 1]].T
        log_belief = factored_filter_step(log_belief, step, env.observe(states[t], 1))
    assert agent.beliefs == pytest.approx(np.exp(log_belief), abs=1e-12)


@pytest.mark.parametrize("seat", [0, 1])
def test_it_learns_the_rows_the_opponent_plays_from(seat):
    """Against generous tit for tat with a soft policy every row gets played, and the
    expected table approaches the opponent's own."""
    env = IteratedMatrixGame(PD, n_rounds=400, noise=0.05)
    agent = TableFilterAgent(env, alpha=3.0, rule="mean", n_grid=21)
    other = FixedAgent(gtft(0.3))
    play(env, [agent, other] if seat == 0 else [other, agent], batch=50, seed=1)
    learned = agent.expected_table.mean(axis=0)
    assert learned[1:] == pytest.approx(gtft(0.3)[1:], abs=0.1)
    # START is seen once per game, so that row stays close to the prior.
    assert learned[START, 0] > 0.5


def test_sample_rule_draws_tables_from_the_belief():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    agent = TableFilterAgent(env, alpha=1.0, rule="sample", n_grid=3)
    belief = np.array([0.2, 0.5, 0.3])
    log_belief = np.log(np.tile(belief, (40000, 5, 1)))
    tables = agent.planned_against(log_belief, np.random.default_rng(0))
    assert tables.shape == (40000, 5, 2)
    assert tables.sum(axis=-1) == pytest.approx(np.ones((40000, 5)))
    for g, p in enumerate(agent.grid):
        share = (tables[..., 0] == p).mean(axis=0)  # per observation
        assert share == pytest.approx(belief[g], abs=0.01)
    # Rows are drawn independently of each other.
    both = ((tables[:, 1, 0] == 1.0) & (tables[:, 2, 0] == 1.0)).mean()
    assert both == pytest.approx(0.3 * 0.3, abs=0.01)


def test_mean_rule_plans_against_the_expected_table_and_draws_nothing():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    agent = TableFilterAgent(env, alpha=1.0, rule="mean", n_grid=3)
    log_belief = np.log(np.tile([0.2, 0.5, 0.3], (4, 5, 1)))
    rng = np.random.default_rng(0)
    before = rng.bit_generator.state
    tables = agent.planned_against(log_belief, rng)
    assert rng.bit_generator.state == before
    assert tables[..., 0] == pytest.approx(0.5 * 0.5 + 0.3 * 1.0)


@pytest.mark.parametrize("rule", ["mean", "sample"])
def test_same_seed_same_game(rule):
    env = IteratedMatrixGame(PD, n_rounds=10, noise=0.1)
    runs = [
        play(
            env,
            [TableFilterAgent(env, alpha=0.5, rule=rule, n_grid=5), FixedAgent(TFT)],
            batch=30,
            seed=3,
        )
        for _ in range(2)
    ]
    assert np.array_equal(runs[0][1], runs[1][1])


def test_pseudo_count_prior_is_a_uniform_start_plus_imagined_observations():
    """Start uniform, watch the opponent cooperate twice after CC and defect twice
    after CD (no noise): the belief is the prior with strength 2 for those rows."""
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.0)
    grid = np.linspace(0, 1, 11)
    likelihood = row_likelihood(env, np.stack([grid, 1 - grid], axis=1))
    log_belief = np.full((1, 5, 11), -np.log(11))
    # We always cooperate. States are from our side: after CC (1) it cooperates, so CC
    # again; after DC (3), which it sees as CD (2), it defects, so CD (2).
    for state, nxt, seen in [(1, 1, 1), (1, 1, 1), (3, 2, 2), (3, 2, 2)]:
        step = likelihood[:, state, 0, nxt][None]
        log_belief = factored_filter_step(log_belief, step, np.array([seen]))
    prior = pseudo_count_prior(grid, [0.5, 1, 0, 0.5, 0.5], 2)
    assert np.exp(log_belief[0, 1]) == pytest.approx(prior[1])
    assert np.exp(log_belief[0, 2]) == pytest.approx(prior[2])


def test_pseudo_count_prior_shapes_and_limits():
    grid = np.linspace(0, 1, 11)
    tft = [1, 1, 0, 1, 0]
    assert pseudo_count_prior(grid, tft, 0) == pytest.approx(np.full((5, 11), 1 / 11))
    prior = pseudo_count_prior(grid, tft, 2)
    assert prior.sum(axis=1) == pytest.approx(np.ones(5))
    mean = prior @ grid
    assert np.all(mean[[0, 1, 3]] > 0.7) and np.all(mean[[2, 4]] < 0.3)
    assert mean[1] == pytest.approx(1 - mean[2])
    # A stronger prior is closer to the table it leans towards.
    assert (pseudo_count_prior(grid, tft, 10) @ grid)[1] > mean[1]
    with pytest.raises(ValueError, match="strength"):
        pseudo_count_prior(grid, tft, -1)
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        pseudo_count_prior(grid, [2, 1, 0, 1, 0], 1)


def test_a_prior_per_observation_is_where_the_agent_starts():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    prior = pseudo_count_prior(np.linspace(0, 1, 5), [1, 1, 0, 1, 0], 3)
    agent = TableFilterAgent(env, alpha=1.0, rule="mean", n_grid=5, prior=prior)
    agent.reset(4)
    assert agent.beliefs == pytest.approx(np.tile(prior, (4, 1, 1)))
    assert agent.expected_table[0, :, 0] == pytest.approx(prior @ agent.grid)
    with pytest.raises(ValueError, match="needs 5 rows"):
        TableFilterAgent(env, alpha=1.0, rule="mean", n_grid=5, prior=prior[:3])


def test_misuse_is_rejected():
    env = IteratedMatrixGame(PD, n_rounds=2, noise=0.1)
    with pytest.raises(ValueError, match="rule must be one of"):
        TableFilterAgent(env, alpha=1.0, rule="exact", n_grid=5)
    with pytest.raises(ValueError, match="alpha must be"):
        TableFilterAgent(env, alpha=0.0, rule="mean", n_grid=5)
    with pytest.raises(ValueError, match="n_grid must be"):
        TableFilterAgent(env, alpha=1.0, rule="mean", n_grid=1)
    payoffs = PD.payoffs.copy()
    payoffs[1, 0, 0] = 5.0
    lopsided = MatrixGame(payoffs=payoffs, action_names=PD.action_names)
    with pytest.raises(ValueError, match="symmetric"):
        TableFilterAgent(
            IteratedMatrixGame(lopsided, n_rounds=2), alpha=1.0, rule="mean", n_grid=5
        )
    three = MatrixGame(payoffs=np.zeros((2, 3, 3)), action_names=("a", "b", "c"))
    with pytest.raises(ValueError, match="two actions"):
        TableFilterAgent(
            IteratedMatrixGame(three, n_rounds=2), alpha=1.0, rule="mean", n_grid=5
        )

    agent = TableFilterAgent(env, alpha=1.0, rule="mean", n_grid=5)
    rng = np.random.default_rng(0)
    with pytest.raises(RuntimeError, match="call reset first"):
        agent.act(np.array([START]), rng)
    agent.reset(1)
    with pytest.raises(ValueError, match="must be START"):
        agent.act(np.array([1]), rng)
    agent.act(np.array([START]), rng)
    agent.act(np.array([1]), rng)
    with pytest.raises(RuntimeError, match="episodes are over"):
        agent.act(np.array([1]), rng)
