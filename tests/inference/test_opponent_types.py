"""Tests for opponent types with a memory (tables and Grim).

The reciprocator type is tested in ``tests/agents/test_tom_type.py``.
"""

import itertools

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, TFT, WSLS, gtft
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.forward_filter import filter_step, forward_filter, log_prior
from sdi.inference.opponent_types import GrimType, TableType

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
CC, CD, DC, DD = 1, 2, 3, 4  # (our move, theirs)


def test_filtering_table_types_is_the_type_filter():
    """With no memory anywhere, the filter over the types gives the beliefs of
    ``forward_filter``, on every game of 3 rounds and whatever we intended."""
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    tables = np.array([ALLC, ALLD, TFT, WSLS, gtft(0.3)])
    types = [TableType(env, table) for table in tables]
    for path in itertools.product((CC, CD, DC, DD), repeat=3):
        states = np.array([START, *path])
        log_b = log_prior(None, len(types))
        memories = [k.start(1) for k in types]
        for s, nxt in itertools.pairwise(states):
            s, nxt = np.array([s]), np.array([nxt])
            theirs = (nxt[0] - 1) % 2
            said = [
                k.predict(m, s)[0, theirs] for k, m in zip(types, memories, strict=True)
            ]
            memories = [
                k.update(m, s, nxt) for k, m in zip(types, memories, strict=True)
            ]
            log_b = filter_step(log_b, np.array(said))
        for actions in ([0, 0, 0], [1, 0, 1]):
            expected = forward_filter(env, tables, states, np.array(actions))[-1]
            assert np.exp(log_b) == pytest.approx(expected, abs=1e-12)


def test_grim_never_forgives_and_ignores_its_own_slips():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.1)
    grim = GrimType(env)
    # Game 0: we defect in round 1 and cooperate after. Game 1: only Grim slips.
    games = np.array([[START, DC, CC, CC], [START, CD, CC, CC]])
    memory = grim.start(2)
    assert grim.predict(memory, games[:, 0]) == pytest.approx(
        np.array([[0.9, 0.1], [0.9, 0.1]])
    )
    for t in range(3):
        memory = grim.update(memory, games[:, t], games[:, t + 1])
        # From round 2 on the state is the same in both games; the memory is not.
        assert grim.predict(memory, games[:, t + 1]) == pytest.approx(
            np.array([[0.1, 0.9], [0.9, 0.1]])
        )
