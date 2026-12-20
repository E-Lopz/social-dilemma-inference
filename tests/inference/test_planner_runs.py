"""An opponent that arrives mid-game with a clean memory (``Planner(runs=...)``)."""

from itertools import product

import numpy as np
import pytest

from sdi.agents import ALLD, TFT
from sdi.agents.bayesian_tom import SymmetricGameBeliefs
from sdi.agents.tom_type import ReciprocatorType
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.history_planner import Planner, grow_tree
from sdi.inference.opponent_types import GrimType, TableType

PD = prisoners_dilemma(R=2, S=-1, T=3, P=0)
HAZARD = 0.15
PRIOR = np.array([0.4, 0.2, 0.3, 0.1])
CC, CD, DC, DD = 1, 2, 3, 4  # our move first


def some_types(env):
    """A reciprocator and Grim (both remember), and two tables."""
    beliefs = SymmetricGameBeliefs(
        {"TFT": TFT, "AllD": ALLD}, game=env.stage, noise=env.noise, prior=0.5
    )
    return [
        ReciprocatorType(env, beliefs),
        GrimType(env),
        TableType(env, TFT),
        TableType(env, ALLD),
    ]


def by_listing_every_change(env, types, states):
    """The belief over the type before round ``len(states) - 1`` and its prediction
    of that round's move, from the definition: sum over every sequence of changes and
    every type of every opponent that came.

    ``states[t]`` is the state before round t. An opponent that arrives before round r
    has a new memory and sees START in round r.
    """
    now = len(states) - 1
    theirs = [(s - 1) % env.n_actions for s in states[1:]]
    belief = np.zeros(len(types))
    predicted = np.zeros(env.n_actions)
    for changes in product([False, True], repeat=now):  # before rounds 1 .. now
        starts = [0] + [r + 1 for r, c in enumerate(changes) if c]
        weight = np.prod([HAZARD if c else 1 - HAZARD for c in changes])
        for kinds in product(range(len(types)), repeat=len(starts)):
            p = weight * np.prod(PRIOR[list(kinds)])
            for k, first, end in zip(
                kinds, starts, [*starts[1:], now + 1], strict=True
            ):
                memory = types[k].start(1)
                for t in range(first, end):
                    seen = np.array([START if t == first else states[t]])
                    said = types[k].predict(memory, seen)[0]
                    if t == now:
                        break
                    p = p * said[theirs[t]]
                    memory = types[k].update(memory, seen, np.array([states[t + 1]]))
            belief[kinds[-1]] += p
            predicted += p * said
    return belief / belief.sum(), predicted / belief.sum()


def follow(planner, states):
    memory = planner.start(1)
    for before, after in zip(states, states[1:], strict=False):
        memory = planner.update(memory, np.array([before]), np.array([after]))
    return memory


@pytest.mark.parametrize(
    "states",
    [
        [START, CD, DD, DC, CC],  # defects, then starts cooperating
        [START, CC, DC, DD, CD],
        [START, DD, DC, DC, CC],
    ],
)
def test_enough_runs_is_the_exact_filter(states):
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.05)
    types = some_types(env)
    planner = Planner(
        env, types, prior=PRIOR, care=np.zeros(4), alpha=0.1, depth=2,
        hazard=HAZARD, runs=len(states),
    )  # fmt: skip
    for t in range(1, len(states)):
        want, predicted = by_listing_every_change(env, types, states[: t + 1])
        memory = follow(planner, states[: t + 1])
        assert planner.belief(memory)[0] == pytest.approx(want, abs=1e-10)
        got = planner.predictive(memory)[0, states[t]]
        assert got == pytest.approx(predicted, abs=1e-10)


def test_one_run_keeps_the_old_memories_and_differs():
    """After DD, DD an old reciprocator distrusts us; one that just arrived does not."""
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.05)
    types = some_types(env)
    kwargs = dict(prior=PRIOR, care=np.zeros(4), alpha=0.1, depth=2, hazard=HAZARD)
    states = [START, DD, DD, DC]
    old = Planner(env, types, **kwargs)
    new = Planner(env, types, runs=4, **kwargs)
    want, _ = by_listing_every_change(env, types, states)
    assert new.belief(follow(new, states))[0] == pytest.approx(want)
    assert old.belief(follow(old, states))[0, 0] < want[0]  # the reciprocator


def test_few_runs_drop_the_least_likely_and_stay_close():
    env = IteratedMatrixGame(PD, n_rounds=12, noise=0.05)
    types = some_types(env)
    kwargs = dict(prior=PRIOR, care=np.zeros(4), alpha=0.1, depth=2, hazard=0.02)
    states = [START, CD, DD, DD, DD, DD, DC, CC, CC, CD]
    exact = Planner(env, types, runs=len(states), **kwargs)
    few = Planner(env, types, runs=3, **kwargs)
    a, b = follow(exact, states), follow(few, states)
    assert few.belief(b).sum() == pytest.approx(1.0)
    assert few.belief(b)[0] == pytest.approx(exact.belief(a)[0], abs=0.02)
    assert few.arrived(b).shape == (1, 3)


def test_the_tree_follows_the_filter_with_runs():
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.05)
    types = some_types(env)
    planner = Planner(
        env, types, prior=PRIOR, care=np.zeros(4), alpha=0.1, depth=3,
        hazard=HAZARD, hazard_in_plan=True, runs=4,
    )  # fmt: skip
    start = planner.start(1)
    _, log_belief, memories, born = planner._split(start)
    tree = grow_tree(
        env, types, log_belief, memories, np.array([START]), 3,
        hazard=HAZARD, log_prior=planner._log_prior, born=born,
    )  # fmt: skip
    states = [START, DD, DC]  # history number (DD - 1) * 4 + (DC - 1)
    memory = follow(planner, states)
    slots = np.exp(planner._split(memory)[1])[0]
    assert tree[2].belief[(DD - 1) * 4 + (DC - 1)] == pytest.approx(slots)


def test_runs_need_a_hazard():
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.05)
    with pytest.raises(ValueError, match="runs"):
        Planner(
            env, some_types(env), prior=PRIOR, care=np.zeros(4), alpha=0.1, depth=2,
            runs=3,
        )  # fmt: skip
