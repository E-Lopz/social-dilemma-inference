"""Tests for the agent with a belief over fixed types and learners.

Two kinds of ground truth:

- the earlier agent: with fixed types only and depth 0, ``MixtureFilterAgent`` must be
  ``TypeFilterAgent`` with the ``average`` rule, move for move;
- brute force: ``best_q`` walks every history of a short game for a list of fixed
  opponents and returns the Q of the best policy for the soft return. It never calls
  the agent, the learners or the backups. A learner enters it as the finite list of
  opponents it stands for (Gauss-Chebyshev nodes, see ``test_opponent_models.py``).
"""

import itertools

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, GRIM, TFT, WSLS, FixedAgent, gtft
from sdi.agents.mixture_filter import MixtureFilterAgent
from sdi.agents.type_filter import TypeFilterAgent
from sdi.envs import START, IteratedMatrixGame, MatrixGame, prisoners_dilemma
from sdi.inference.opponent_models import CountingLearner

PD = prisoners_dilemma(R=-1.0, S=-3.0, T=0.0, P=-2.0)
TYPES = {"ALLC": ALLC, "ALLD": ALLD, "TFT": TFT, "GTFT03": gtft(0.3)}
PRIOR = np.array([0.2, 0.3, 0.4, 0.1])


def executed(env, table):
    """A table of intended moves as executed moves, written out for two actions."""
    c = table[:, 0] * (1 - env.noise) + table[:, 1] * env.noise
    return np.stack([c, 1 - c], axis=1)


def node_tables(env, memory, n):
    """Every opponent a learner stands for, as executed-move tables ``e[k, o, x]``:
    one Gauss-Chebyshev node per context, all combinations (equal weights)."""
    contexts = CountingLearner(env, memory).contexts
    nodes = 0.5 * (1.0 + np.cos((2 * np.arange(1, n + 1) - 1) * np.pi / (2 * n)))
    tables = []
    for values in itertools.product(nodes, repeat=int(contexts.max()) + 1):
        q = np.array(values)[contexts]
        tables.append(np.stack([q, 1.0 - q], axis=1))
    return np.array(tables)


def best_q(env, tables, prior, alpha):
    """``{states seen so far: Q[a]}`` of the best policy for the soft return against
    one of the opponents ``tables[k, o, x]`` (executed moves), drawn from ``prior``."""
    seen_by_other = env.observe(np.arange(env.n_states), 1)
    out = {}

    def value(path, weight):
        t, s = len(path) - 1, path[-1]
        if t == env.n_rounds:
            return 0.0
        q = np.zeros(2)
        for a, ours, theirs in itertools.product(range(2), repeat=3):
            slip = 1 - env.noise if ours == a else env.noise
            after = weight * tables[:, seen_by_other[s], theirs]
            p = slip * after.sum() / weight.sum()
            if p == 0:
                continue
            nxt = 1 + 2 * ours + theirs
            q[a] += p * (PD.payoffs[0, ours, theirs] + value((*path, nxt), after))
        out[path] = q
        return alpha * np.log(np.mean(np.exp(q / alpha)))

    value((START,), np.asarray(prior, dtype=float))
    return out


def q_along(agent, path):
    """The agent's Q after seeing the states of ``path``, one game."""
    agent.reset(1)
    rng = np.random.default_rng(0)
    for s in path:
        agent.act(np.array([s]), rng)
    return agent.q[0]


def play(env, agents, batch, seed):
    """Play one batch; returns the total rewards (B, 2)."""
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=seed + 1, batch_size=batch)
    for agent in agents:
        agent.reset(batch)
    total, done = np.zeros((batch, 2)), False
    while not done:
        actions = np.stack(
            [agents[0].act(obs[:, 0], rng), agents[1].act(obs[:, 1], rng)], axis=1
        )
        obs, rewards, done, _ = env.step(actions)
        total += rewards
    return total


# --- against the earlier agent ----------------------------------------------------------


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("noise", [0.05, 0.2])
def test_fixed_types_at_depth_0_is_the_average_rule_move_for_move(seat, noise):
    env = IteratedMatrixGame(PD, n_rounds=12, noise=noise)
    new = MixtureFilterAgent(env, TYPES, alpha=0.7, depth=0, prior=PRIOR)
    old = TypeFilterAgent(env, TYPES, alpha=0.7, rule="average", prior=PRIOR)
    totals = []
    for agent in (new, old):
        agents = [agent, FixedAgent(WSLS)] if seat == 0 else [FixedAgent(WSLS), agent]
        totals.append(play(env, agents, batch=50, seed=3))
    # Same seeds and the same policy give the same games, so the same beliefs.
    assert totals[0] == pytest.approx(totals[1])
    assert new.beliefs == pytest.approx(old.beliefs, abs=1e-12)
    assert new.names == old.type_names


# --- against brute force ----------------------------------------------------------------


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_a_full_tree_over_fixed_types_is_the_best_policy(noise):
    types = {"ALLC": ALLC, "ALLD": ALLD, "TFT": TFT, "GRIM": GRIM, "WSLS": WSLS}
    env = IteratedMatrixGame(PD, n_rounds=3, noise=noise)
    assumed = IteratedMatrixGame(PD, n_rounds=3, noise=max(noise, 1e-9))
    agent = MixtureFilterAgent(assumed, types, alpha=0.5, depth=3)
    tables = np.array([executed(env, t) for t in types.values()])
    truth = best_q(env, tables, np.full(5, 0.2), 0.5)
    assert len(truth) > 10
    for path, expected in truth.items():
        assert q_along(agent, path) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_a_tree_of_depth_d_is_exact_when_d_plus_1_rounds_are_left(depth):
    """The leaves are exact in the last round, so depth d covers the last d + 1; before
    that the leaves assume the opponent is revealed, which can only overvalue."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    agent = MixtureFilterAgent(env, TYPES, alpha=0.5, depth=depth, prior=PRIOR)
    tables = np.array([executed(env, t) for t in TYPES.values()])
    truth = best_q(env, tables, PRIOR, 0.5)
    for path, expected in truth.items():
        got = q_along(agent, path)
        assert np.all(got >= expected - 1e-12)
        if env.n_rounds - (len(path) - 1) <= depth + 1:
            assert got == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("memory", ["none", "reactive"])
def test_a_full_tree_with_a_learner_is_the_best_policy(memory):
    """A learner next to two fixed types, against the list it stands for."""
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    types = {"ALLD": ALLD, "TFT": TFT}
    prior = np.array([0.3, 0.3, 0.4])
    agent = MixtureFilterAgent(
        env, types, learners=[memory], alpha=0.5, depth=3, prior=prior
    )
    nodes = node_tables(env, memory, n=3)
    tables = np.concatenate([[executed(env, t) for t in types.values()], nodes])
    weights = np.concatenate([[0.3, 0.3], np.full(len(nodes), 0.4 / len(nodes))])
    truth = best_q(env, tables, weights, 0.5)
    for path, expected in truth.items():
        assert q_along(agent, path) == pytest.approx(expected, abs=1e-12)


# --- playing ----------------------------------------------------------------------------


@pytest.mark.parametrize("seat", [0, 1])
def test_an_opponent_off_the_list_goes_to_the_learner(seat):
    """Against AllD with only cooperative types listed, the learners take the weight,
    the one without memory most, and the agent expects defection after anything."""
    env = IteratedMatrixGame(PD, n_rounds=10, noise=0.05)
    agent = MixtureFilterAgent(
        env, {"ALLC": ALLC, "TFT": TFT}, learners=["none", "one"], alpha=0.5
    )
    other = FixedAgent(ALLD)
    play(env, [agent, other] if seat == 0 else [other, agent], batch=200, seed=1)
    beliefs = agent.beliefs.mean(axis=0)
    simple, full = (agent.names.index(f"learner:{m}") for m in ("none", "one"))
    assert beliefs[simple] + beliefs[full] > 0.95
    assert beliefs[simple] > 2 * beliefs[full]
    assert np.all(agent.expected_table[:, :, 1].mean(axis=0) > 0.75)


def test_a_listed_opponent_keeps_the_weight():
    env = IteratedMatrixGame(PD, n_rounds=30, noise=0.05)
    agent = MixtureFilterAgent(
        env, TYPES, learners=["none", "reactive", "one"], alpha=0.5
    )
    play(env, [agent, FixedAgent(TFT)], batch=200, seed=2)
    assert agent.beliefs[:, agent.names.index("TFT")].mean() > 0.6


def test_learners_alone_play_a_whole_game_at_depth_2():
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.1)
    agent = MixtureFilterAgent(env, {}, learners=["none", "one"], alpha=0.5, depth=2)
    total = play(env, [agent, FixedAgent(TFT)], batch=20, seed=4)
    assert np.isfinite(total).all()
    assert agent.beliefs.sum(axis=1) == pytest.approx(1.0)


def test_misuse_is_rejected():
    env = IteratedMatrixGame(PD, n_rounds=2, noise=0.1)
    with pytest.raises(ValueError, match="at least one type or one learner"):
        MixtureFilterAgent(env, {}, alpha=1.0)
    with pytest.raises(ValueError, match="alpha must be finite and positive"):
        MixtureFilterAgent(env, TYPES, alpha=0.0)
    with pytest.raises(ValueError, match="depth must be at least 0"):
        MixtureFilterAgent(env, TYPES, alpha=1.0, depth=-1)
    with pytest.raises(ValueError, match="memory must be one of"):
        MixtureFilterAgent(env, TYPES, learners=["two"], alpha=1.0)
    with pytest.raises(ValueError, match="listed once"):
        MixtureFilterAgent(env, TYPES, learners=["one", "one"], alpha=1.0)
    payoffs = PD.payoffs.copy()
    payoffs[1, 0, 0] = 5.0
    lopsided = MatrixGame(payoffs=payoffs, action_names=PD.action_names)
    with pytest.raises(ValueError, match="symmetric"):
        MixtureFilterAgent(IteratedMatrixGame(lopsided, n_rounds=2), TYPES, alpha=1.0)

    agent = MixtureFilterAgent(env, TYPES, alpha=1.0)
    rng = np.random.default_rng(0)
    with pytest.raises(RuntimeError, match="call reset first"):
        agent.act(np.array([START]), rng)
    agent.reset(1)
    with pytest.raises(ValueError, match="must be START"):
        agent.act(np.array([1]), rng)
    agent.act(np.array([START]), rng)
    with pytest.raises(ValueError, match="only the first observation"):
        agent.act(np.array([START]), rng)
    agent.act(np.array([1]), rng)
    with pytest.raises(RuntimeError, match="episodes are over"):
        agent.act(np.array([1]), rng)

    # Without noise a fixed type can be contradicted outright.
    sure = MixtureFilterAgent(
        IteratedMatrixGame(PD, n_rounds=3), {"ALLC": ALLC}, alpha=1.0
    )
    sure.reset(1)
    sure.act(np.array([START]), rng)
    with pytest.raises(ValueError, match="impossible under every"):
        sure.act(np.array([2]), rng)  # CD: the opponent defected
