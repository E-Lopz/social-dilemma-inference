"""Tests for the exact planner on histories.

It is checked against the tested backup for one known opponent, against a slow
computation of the objective it should maximise, against every deterministic policy of a
two-round game, and against the ToM agent, which it must become without planning.
"""

import itertools

import numpy as np
import pytest

from sdi.agents.bayesian_tom import BayesianReciprocator, ReciprocatorBeliefs
from sdi.agents.fixed import ALLC, ALLD, TFT, WSLS
from sdi.agents.tom_type import ReciprocatorType
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.histories import tom_policy
from sdi.inference.history_planner import history_tree, last_states, plan
from sdi.inference.opponent_types import (
    GrimType,
    OpponentType,
    PolicyType,
    StrangerType,
    TableType,
)
from sdi.inference.soft_bellman import soft_backup

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)  # donation game: benefit 3, cost 1
STRATEGIES = {"AllC": ALLC, "AllD": ALLD, "TFT": TFT, "WSLS": WSLS}
PRIOR = np.array([0.5, 0.125, 0.125, 0.125, 0.125])  # the ToM agent's own
SELFISH, CARING = np.zeros(5), np.eye(5)[0]


def tom_beliefs(noise):
    return ReciprocatorBeliefs(
        STRATEGIES, benefit=3.0, cost=1.0, noise=noise, prior=0.5
    )


def setup(n_rounds, noise=0.05):
    env = IteratedMatrixGame(PD, n_rounds=n_rounds, noise=noise)
    types: list[OpponentType] = [ReciprocatorType(env, tom_beliefs(noise))]
    types += [TableType(env, table) for table in STRATEGIES.values()]
    return env, types


def slow_objective(env, types, prior, care, alpha, policy, if_returned=False):
    """``sum_k prior(k) E[sum_t r_k - alpha KL(pi(. | h) || uniform)]``, one path and
    one type at a time, with no belief anywhere."""
    n, u, total = env.n_actions, env.stage.payoffs, 0.0
    slip = env.noise
    for k, kind in enumerate(types):
        for path in itertools.product(range(n * n), repeat=env.n_rounds):
            p, gained, h = prior[k], 0.0, 0
            memory, state = kind.start(1), np.array([START])
            for t, move in enumerate(path):
                x0, x1 = divmod(move, n)
                pi = policy[t][h]
                kl = sum(q * np.log(q * n) for q in pi if q > 0)
                counts = x1 == 0 or not if_returned
                gained += u[0, x0, x1] + care[k] * counts * u[1, x0, x1] - alpha * kl
                p *= pi[x0] * (1 - slip) + (1 - pi[x0]) * slip
                p *= kind.predict(memory, state)[0, x1]
                nxt = np.array([1 + move])
                memory, state = kind.update(memory, state, nxt), nxt
                h = h * n * n + move
            total += p * gained
    return total


@pytest.mark.parametrize("table", [ALLC, TFT, WSLS])
def test_one_known_opponent_gives_the_soft_backup(table):
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    tree = history_tree(env, [TableType(env, table)], np.ones(1))
    policy, v = plan(env, tree, alpha=0.5, care=np.zeros(1))
    expected = soft_backup(env, table, 0.5, "variational")
    for t in range(4):
        assert policy[t] == pytest.approx(
            expected.policy[t, last_states(2, t)], abs=1e-12
        )
    assert v[0] == pytest.approx(expected.v[0, START], abs=1e-12)


@pytest.mark.parametrize("care", [SELFISH, CARING], ids=["selfish", "caring"])
def test_value_is_the_objective_and_no_nearby_policy_beats_it(care):
    env, types = setup(n_rounds=3)
    policy, v = plan(env, history_tree(env, types, PRIOR), alpha=0.5, care=care)
    args = (env, types, PRIOR, care, 0.5)
    assert slow_objective(*args, policy) == pytest.approx(v[0], abs=1e-10)
    rng = np.random.default_rng(0)
    for _ in range(5):
        other = [0.9 * p + 0.1 * rng.dirichlet([1, 1], size=len(p)) for p in policy]
        assert slow_objective(*args, other) < v[0]


@pytest.mark.parametrize("care", [SELFISH, CARING], ids=["selfish", "caring"])
def test_cold_planner_is_the_best_of_all_deterministic_policies(care):
    env, types = setup(n_rounds=2)
    _, v = plan(env, history_tree(env, types, PRIOR), alpha=1e-4, care=care)
    values = []
    for moves in itertools.product((0, 1), repeat=5):
        pi = np.eye(2)[list(moves)]
        values.append(slow_objective(env, types, PRIOR, care, 0.0, [pi[:1], pi[1:]]))
    assert v[0] == pytest.approx(max(values), abs=1e-3)


def test_caring_without_planning_is_the_tom_agent():
    """The reciprocator is the one-round special case, after every history."""
    env, types = setup(n_rounds=5, noise=0.025)
    tree = history_tree(env, types, PRIOR)
    policy, _ = plan(env, tree, alpha=1e-4, care=CARING, depth=1)
    expected = tom_policy(env, BayesianReciprocator(tom_beliefs(0.025)))
    for ours, theirs in zip(policy, expected, strict=True):
        assert ours == pytest.approx(theirs, abs=1e-6)


def test_depth():
    env, types = setup(n_rounds=4)
    tree = history_tree(env, types, PRIOR)
    whole, _ = plan(env, tree, alpha=0.5, care=SELFISH)
    same, _ = plan(env, tree, alpha=0.5, care=SELFISH, depth=4)
    short, _ = plan(env, tree, alpha=0.5, care=SELFISH, depth=2)
    for a, b in zip(whole, same, strict=True):
        assert a == pytest.approx(b, abs=1e-14)
    # Looking 2 rounds ahead from the first round is planning a 2-round game.
    env2, types2 = setup(n_rounds=2)
    two, _ = plan(env2, history_tree(env2, types2, PRIOR), alpha=0.5, care=SELFISH)
    assert short[0] == pytest.approx(two[0], abs=1e-12)
    # With 2 rounds left both plans see the end.
    assert short[2] == pytest.approx(whole[2], abs=1e-14)


def test_planner_uses_the_memory_of_a_type():
    """Against Grim for sure: cooperate until the last round, then defect; once it is
    set off, defect."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.01)
    tree = history_tree(env, [GrimType(env)], np.ones(1))
    policy, _ = plan(env, tree, alpha=0.01, care=np.zeros(1))
    always_cc = [policy[t][0, 0] for t in range(4)]
    assert np.round(always_cc, 3).tolist() == [1, 1, 1, 0]
    after_our_d_then_cc = policy[2][2 * 4 + 0, 0]
    assert after_our_d_then_cc == pytest.approx(0.0, abs=1e-3)


def test_rejects_bad_settings():
    env, types = setup(n_rounds=2)
    tree = history_tree(env, types, PRIOR)
    with pytest.raises(ValueError, match="alpha must be"):
        plan(env, tree, alpha=0.0, care=SELFISH)
    with pytest.raises(ValueError, match="depth must be"):
        plan(env, tree, alpha=1.0, care=SELFISH, depth=0)
    with pytest.raises(ValueError, match="one weight per type"):
        plan(env, tree, alpha=1.0, care=np.zeros(2))


def test_policy_type_is_the_agent_whose_policy_it_plays():
    """The ToM agent given as a policy and as ``ReciprocatorType`` are the same type,
    so beliefs over histories agree."""
    env, types = setup(n_rounds=4, noise=0.05)
    agent = BayesianReciprocator(tom_beliefs(0.05))
    copied = [PolicyType(env, tom_policy(env, agent)), *types[1:]]
    for a, b in zip(
        history_tree(env, copied, PRIOR), history_tree(env, types, PRIOR), strict=True
    ):
        assert a.said == pytest.approx(b.said, abs=1e-12)
        assert a.belief == pytest.approx(b.belief, abs=1e-12)


def test_policy_type_needs_one_round_per_batch():
    env, _ = setup(n_rounds=2)
    kind = PolicyType(env, [np.full((4**t, 2), 0.5) for t in range(2)])
    with pytest.raises(ValueError, match="same round"):
        kind.predict(np.array([[0, 0], [1, 2]]), np.array([START, 1]))


def test_if_returned_counts_the_partner_only_when_it_cooperates():
    env, types = setup(n_rounds=3)
    types.append(StrangerType(env))
    prior, care = np.append(0.9 * PRIOR, 0.1), np.append(CARING, 0.0)
    tree = history_tree(env, types, prior)
    policy, v = plan(env, tree, alpha=0.5, care=care, if_returned=True)
    value = slow_objective(env, types, prior, care, 0.5, policy, if_returned=True)
    assert value == pytest.approx(v[0], abs=1e-10)
    _, other = plan(env, tree, alpha=0.5, care=care)
    assert abs(v[0] - other[0]) > 0.1


def test_if_returned_stops_giving_to_a_partner_that_never_gives():
    """A friend that always defects: the paper's goal gives to it, this one does not."""
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.05)
    tree = history_tree(env, [TableType(env, ALLD)], np.ones(1))
    gives, _ = plan(env, tree, alpha=0.01, care=np.ones(1))
    keeps, _ = plan(env, tree, alpha=0.01, care=np.ones(1), if_returned=True)
    assert gives[0][0, 0] == pytest.approx(1.0, abs=1e-3)
    assert keeps[0][0, 0] == pytest.approx(0.0, abs=1e-3)


def test_stranger_is_a_coin_with_unknown_bias():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.05)
    kind = StrangerType(env)
    memory, state = kind.start(1), np.array([START])
    assert kind.predict(memory, state) == pytest.approx(0.5)
    for nxt in (
        2,
        4,
        1,
    ):  # (our move, theirs): CD, DD, CC, so it defects twice of three
        memory, state = kind.update(memory, state, np.array([nxt])), np.array([nxt])
    assert kind.predict(memory, state)[0] == pytest.approx([1.5 / 4, 2.5 / 4])
