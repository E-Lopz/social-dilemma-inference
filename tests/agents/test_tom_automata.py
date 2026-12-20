"""Tests for the reciprocator whose model has machines in place of named strategies."""

import itertools

import numpy as np
import pytest

from sdi.agents.bayesian_tom import SymmetricGameBeliefs
from sdi.agents.fixed import ALLC, ALLD, TFT
from sdi.agents.tom_automata import MachineGameBeliefs, MachineReciprocatorType
from sdi.agents.tom_type import ReciprocatorType
from sdi.envs import (
    COOPERATE,
    DEFECT,
    START,
    IteratedMatrixGame,
    prisoners_dilemma,
    stag_hunt,
)
from sdi.inference.automaton_types import machines

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
SH = stag_hunt(R=4.0, S=0.0, T=3.0, P=2.0)
C, D = COOPERATE, DEFECT
# AllC, AllD and tit for tat as machines. Each is also a memory-1 table that reads only
# the other's move, so the two models must agree on them. (Win-stay-lose-shift is left
# out: its table reads its own executed move, its machine its own intended one.)
OUTS = [np.array([C]), np.array([D]), np.array([C, D])]
NEXTS = [np.array([[0, 0]]), np.array([[0, 0]]), np.array([[0, 1], [0, 1]])]
TABLES = {"AllC": ALLC, "AllD": ALLD, "TFT": TFT}


@pytest.mark.parametrize("game", [PD, SH])
def test_with_machines_that_are_tables_it_is_the_named_reciprocator(game):
    """Same predictions after every history of 4 rounds."""
    env = IteratedMatrixGame(game, n_rounds=5, noise=0.05)
    named = ReciprocatorType(
        env, SymmetricGameBeliefs(TABLES, game=game, noise=0.05, prior=0.4)
    )
    ours = MachineReciprocatorType(
        env, MachineGameBeliefs(OUTS, NEXTS, game=game, noise=0.05, prior=0.4)
    )
    paths = np.array(list(itertools.product(range(1, 5), repeat=4)))
    states = np.column_stack([np.full(len(paths), START), paths])
    a, b = named.start(len(paths)), ours.start(len(paths))
    for t in range(states.shape[1]):
        assert ours.predict(b, states[:, t]) == pytest.approx(
            named.predict(a, states[:, t]), abs=1e-12
        )
        if t + 1 < states.shape[1]:
            a = named.update(a, states[:, t], states[:, t + 1])
            b = ours.update(b, states[:, t], states[:, t + 1])


def test_trying_a_move_does_not_change_the_memory():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.05)
    outs, nexts = machines(2)
    kind = MachineReciprocatorType(
        env, MachineGameBeliefs(outs, nexts, game=PD, noise=0.05, prior=0.5)
    )
    memory = kind.update(kind.start(2), np.array([START, START]), np.array([1, 4]))
    before = memory.copy()
    kind.update(memory, np.array([1, 4]), np.array([3, 2]))
    kind.predict(memory, np.array([1, 4]))
    assert np.array_equal(memory, before)


def test_weights_share_out_what_the_reciprocator_leaves():
    beliefs = MachineGameBeliefs(
        OUTS, NEXTS, game=PD, noise=0.05, prior=0.4, weights=np.array([2.0, 1.0, 1.0])
    )
    beliefs.reset(1)
    assert beliefs.beliefs[0, 0] == pytest.approx([0.4, 0.3, 0.15, 0.15])
