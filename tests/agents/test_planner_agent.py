"""Tests for the planner that plays games of any length.

On short games it must do what the exact plan over all histories does, for every history,
at both levels. The agent must then play that policy from either seat.
"""

import numpy as np
import pytest

from sdi.agents.bayesian_tom import ReciprocatorBeliefs
from sdi.agents.fixed import ALLC, ALLD, TFT, WSLS, FixedAgent
from sdi.agents.planner_agent import PlannerAgent
from sdi.agents.tom_type import ReciprocatorType
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.histories import play_exact, table_policy
from sdi.inference.history_planner import (
    Planner,
    PlannerType,
    history_tree,
    last_states,
    plan,
)
from sdi.inference.opponent_types import GrimType, OpponentType, PolicyType, TableType
from sdi.training.rollout import play

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
STRATEGIES = {"AllC": ALLC, "AllD": ALLD, "TFT": TFT, "WSLS": WSLS}
ROUNDS, DEPTH, ALPHA = 4, 2, 0.5
ENV = IteratedMatrixGame(PD, n_rounds=ROUNDS, noise=0.05)


def list_of_types(*friends):
    """ToM, the friends, Grim and the tables, with a prior and the caring goal."""
    beliefs = ReciprocatorBeliefs(
        STRATEGIES, benefit=3.0, cost=1.0, noise=0.05, prior=0.5
    )
    types: list[OpponentType] = [ReciprocatorType(ENV, beliefs), *friends]
    n = len(types)
    types += [GrimType(ENV), *(TableType(ENV, t) for t in STRATEGIES.values())]
    prior = np.array([0.5 / n] * n + [0.1] * 5)
    care = np.array([1.0] * n + [0.0] * 5)
    return types, prior, care


def make_planner(*friends):
    types, prior, care = list_of_types(*friends)
    return Planner(ENV, types, prior=prior, care=care, alpha=ALPHA, depth=DEPTH)


def exact_policy(*friends):
    types, prior, care = list_of_types(*friends)
    tree = history_tree(ENV, types, prior)
    return plan(ENV, tree, alpha=ALPHA, care=care, depth=DEPTH)[0], tree


def check_every_history(planner, policy, tree):
    memory, state = planner.start(1), np.array([START])
    for t in range(ROUNDS):
        assert planner.belief(memory) == pytest.approx(tree[t].belief, abs=1e-12)
        assert planner.policy(memory, state) == pytest.approx(policy[t], abs=1e-10)
        parent = np.repeat(np.arange(len(state)), 4)
        nxt = last_states(2, t + 1)
        memory = planner.update(memory[parent], state[parent], nxt)
        state = nxt


def test_level_1_is_the_exact_plan_with_that_depth():
    check_every_history(make_planner(), *exact_policy())


def test_level_2_is_the_exact_plan_with_a_copy_of_level_1():
    level_1, _ = exact_policy()
    planner = make_planner(PlannerType(ENV, make_planner()))
    check_every_history(planner, *exact_policy(PolicyType(ENV, level_1)))


@pytest.mark.parametrize("seat", [0, 1])
def test_agent_plays_the_plan_in_either_seat(seat):
    policy, _ = exact_policy()
    exact = play_exact(ENV, policy, table_policy(ENV, WSLS))[0].sum(axis=0)
    agents = [PlannerAgent(make_planner()), FixedAgent(WSLS)]
    if seat == 1:
        agents.reverse()
        exact = exact[::-1]
    rewards = play(ENV, agents, 40_000, np.random.default_rng(0)).rewards.sum(axis=1)
    error = rewards.std(axis=0) / np.sqrt(len(rewards))
    assert np.all(np.abs(rewards.mean(axis=0) - exact) < 4 * error)


def test_agent_needs_a_reset():
    agent = PlannerAgent(make_planner())
    rng = np.random.default_rng(0)
    with pytest.raises(RuntimeError, match="call reset first"):
        agent.act(np.array([START]), rng)
    agent.reset(1)
    with pytest.raises(RuntimeError, match="must be START"):
        agent.act(np.array([1]), rng)
