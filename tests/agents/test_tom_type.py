"""Tests for the reciprocator as an opponent type.

The check is the agent itself: ``BayesianReciprocator``, already tested against the
paper's reference code, sits in seat 1 and watches the same games. It sees them from its
own side and keeps its beliefs inside, so agreeing tests the seats and the memory.
"""

import itertools

import numpy as np
import pytest

from sdi.agents.bayesian_tom import (
    BayesianReciprocator,
    ReciprocatorBeliefs,
    SymmetricGameBeliefs,
    execution_likelihood,
)
from sdi.agents.fixed import ALLC, ALLD, TFT, WSLS
from sdi.agents.tom_type import ReciprocatorType
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma, stag_hunt

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
SH = stag_hunt(R=4.0, S=0.0, T=3.0, P=2.0)
STRATEGIES = {"AllC": ALLC, "AllD": ALLD, "TFT": TFT, "WSLS": WSLS}
CC, CD, DC, DD = 1, 2, 3, 4  # (our move, theirs)


def donation_beliefs():
    """The paper's model in ``PD``: benefit 3, cost 1."""
    return ReciprocatorBeliefs(
        STRATEGIES, benefit=3.0, cost=1.0, noise=0.025, prior=0.5
    )


def symmetric_beliefs(game):
    return SymmetricGameBeliefs(STRATEGIES, game=game, noise=0.025, prior=0.5)


@pytest.mark.parametrize("noise", [0.0, 0.1])
@pytest.mark.parametrize(
    ("game", "make"),
    [
        (PD, donation_beliefs),
        (PD, lambda: symmetric_beliefs(PD)),
        (SH, lambda: symmetric_beliefs(SH)),
    ],
    ids=["pd-paper", "pd-symmetric", "stag-hunt"],
)
def test_predicts_the_tom_agent_after_every_history(game, make, noise):
    """Every history of 5 rounds, as one batch of 4^5 games."""
    env = IteratedMatrixGame(game, n_rounds=6, noise=noise)
    paths = np.array(list(itertools.product((CC, CD, DC, DD), repeat=5)))
    games = np.column_stack([np.full(len(paths), START), paths])

    agent = BayesianReciprocator(make())
    agent.reset(len(games))
    kind = ReciprocatorType(env, make())
    memory = kind.start(len(games))
    for t in range(games.shape[1]):
        agent.observe(env.observe(games[:, t], 1))
        expected = execution_likelihood(agent.policy(), noise)
        assert kind.predict(memory, games[:, t]) == pytest.approx(expected, abs=1e-12)
        if t + 1 < games.shape[1]:
            memory = kind.update(memory, games[:, t], games[:, t + 1])


def test_trying_a_move_does_not_change_the_memory():
    """A planner branches from one memory; the branches must not affect each other."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    kind = ReciprocatorType(env, donation_beliefs())
    start, s0 = kind.start(1), np.array([START])
    after_cc = kind.update(start, s0, np.array([CC]))
    kept = after_cc.copy()
    kind.update(start, s0, np.array([DC]))
    kind.update(after_cc, np.array([CC]), np.array([DD]))
    kind.predict(after_cc, np.array([CC]))
    assert np.array_equal(start, np.zeros_like(start))
    assert np.array_equal(after_cc, kept)


def test_a_repeated_defection_is_judged_differently_from_a_first_one():
    """What a memory adds to a table: the same last round, another reputation."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.0)
    kind = ReciprocatorType(env, donation_beliefs())
    # Both games end in (D, C). In game 0 we had defected before, in game 1 we had not.
    games = np.array([[START, DC, DC], [START, CC, DC]])
    memory = kind.start(2)
    for t in range(2):
        memory = kind.update(memory, games[:, t], games[:, t + 1])
    gives = kind.predict(memory, games[:, -1])[:, 0]
    assert list(gives) == [0.0, 1.0]


def test_resume_checks_shapes():
    beliefs = donation_beliefs()
    with pytest.raises(ValueError, match="last must have shape"):
        beliefs.resume(np.zeros(3, dtype=int), np.zeros((3, 2, 5)))
    with pytest.raises(ValueError, match="evidence must have shape"):
        beliefs.resume(np.zeros((3, 2), dtype=int), np.zeros((3, 2, 4)))
