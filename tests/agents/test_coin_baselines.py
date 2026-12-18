"""Tests for the Coin Game's fixed opponents: the rules checked on boards worked out
by hand, and the players checked against each other with the game's exact returns."""

import numpy as np
import pytest

from sdi.agents.coin_baselines import (
    CoinGrim,
    always_cooperate,
    always_defect,
    opportunist,
    tit_for_tat,
    uniform_random,
)
from sdi.envs import CoinGame

LEFT, RIGHT, UP, DOWN = range(4)
MINE, THEIRS = 0, 1

# Cells of the 3 x 3 board:   0 1 2
#                             3 4 5
#                             6 7 8


@pytest.fixture(scope="module")
def game():
    return CoinGame(3, 3, n_rounds=30, penalty=3.0, noise=0.05)


@pytest.mark.parametrize("build", [always_defect, always_cooperate, uniform_random])
def test_tables_are_policies(game, build):
    table = build(game)
    assert table.shape == (game.n_states, 4)
    assert (table >= 0).all()
    np.testing.assert_allclose(table.sum(axis=1), 1.0)


def test_always_defect_walks_to_any_coin(game):
    table = always_defect(game)
    for owner in (MINE, THEIRS):
        # I am on 0, the coin next to me on 1: step right.
        np.testing.assert_array_equal(
            table[game.pack(0, 8, 1, owner, 0, 0)], [0, 1, 0, 0]
        )
        # The coin on 4, two steps away: right and down both get closer.
        np.testing.assert_array_equal(
            table[game.pack(0, 8, 4, owner, 0, 0)], [0, 0.5, 0, 0.5]
        )
        # The board wraps: the coin on 2 is one step to the left.
        np.testing.assert_array_equal(
            table[game.pack(0, 8, 2, owner, 0, 0)], [1, 0, 0, 0]
        )


def test_always_cooperate_takes_its_own_coin_and_leaves_the_other(game):
    table = always_cooperate(game)
    np.testing.assert_array_equal(table[game.pack(0, 8, 1, MINE, 0, 0)], [0, 1, 0, 0])
    # The other's coin on 1. After right I am on it (distance 0), after left on 2
    # (distance 1), after up on 6 or down on 3 (distance 2): the farthest two.
    np.testing.assert_array_equal(
        table[game.pack(0, 8, 1, THEIRS, 0, 0)], [0, 0, 0.5, 0.5]
    )


def test_own_coin_is_played_the_same(game):
    owner = game.unpack(np.arange(game.n_states))[3]
    mine = owner == MINE
    np.testing.assert_array_equal(
        always_cooperate(game)[mine], always_defect(game)[mine]
    )
    assert (always_cooperate(game)[~mine] != always_defect(game)[~mine]).any()


def test_they_ignore_everything_but_their_position_and_the_coin(game):
    me, _, coin, owner, _, _ = game.unpack(np.arange(game.n_states))
    for table in (always_defect(game), always_cooperate(game)):
        reference = table[game.pack(me, 0, coin, owner, 0, 0)]
        np.testing.assert_array_equal(table, reference)


def test_never_steps_on_the_other_coin_on_purpose(game):
    """Always Cooperate gives zero probability to any move onto the other's coin."""
    me, _, coin, owner, _, _ = game.unpack(np.arange(game.n_states))
    table = always_cooperate(game)
    row, col = np.divmod(me, 3)
    steps = np.array([[0, -1], [0, 1], [-1, 0], [1, 0]])
    for a in range(4):
        lands = ((row + steps[a, 0]) % 3) * 3 + (col + steps[a, 1]) % 3
        assert (table[(owner == THEIRS) & (lands == coin), a] == 0).all()


def test_the_dilemma_shows_in_exact_returns(game):
    """Two cooperators beat two defectors, and a defector beats a cooperator."""
    cooperate, defect = always_cooperate(game), always_defect(game)
    both_c = game.expected_returns(cooperate, cooperate)
    both_d = game.expected_returns(defect, defect)
    mixed = game.expected_returns(cooperate, defect)
    np.testing.assert_allclose(both_c[0], both_c[1])
    np.testing.assert_allclose(both_d[0], both_d[1])
    assert both_c[0] > both_d[0]  # cooperation pays for both
    assert mixed[1] > both_c[1]  # defecting on a cooperator pays more
    assert mixed[0] < both_d[0]  # and being the cooperator pays least


def test_our_opponents_are_made_of_the_two_walks():
    game = CoinGame(3, 3, n_rounds=10, penalty=2)
    cooperate, defect = always_cooperate(game), always_defect(game)
    _, _, _, owner, robbed_by, _ = game.unpack(np.arange(game.n_states))
    robbed = robbed_by == 2
    tft = tit_for_tat(game)
    assert np.array_equal(tft[robbed], defect[robbed])
    assert np.array_equal(tft[~robbed], cooperate[~robbed])
    gtft = tit_for_tat(game, generosity=1 / 3)
    assert np.allclose(gtft[robbed], cooperate[robbed] / 3 + 2 * defect[robbed] / 3)
    sneaky = opportunist(game)
    differs = np.any(sneaky != cooperate, axis=1)
    assert differs.any() and np.all(owner[differs] == 1)  # only for the other's coins
    assert np.array_equal(sneaky[differs], defect[differs])


def test_grim_never_forgives():
    game = CoinGame(3, 3, n_rounds=10, penalty=2)
    grim = CoinGrim(game)
    grim.reset(1)
    pos0, pos1, coin, owner, _, taker1 = (0, 4, 8, 0, 0, 0)
    robbed = game.pack(pos0, pos1, coin, owner, 2, taker1)
    calm = game.pack(pos0, pos1, coin, 1, 0, taker1)  # the other's coin, not robbed
    rng = np.random.default_rng(0)
    first = [grim.act(np.array([calm]), rng)[0] for _ in range(20)]
    grim.act(np.array([robbed]), rng)
    after = [grim.act(np.array([calm]), rng)[0] for _ in range(20)]
    cooperate, defect = always_cooperate(game)[calm], always_defect(game)[calm]
    assert all(cooperate[a] > 0 for a in first)
    assert all(defect[a] > 0 for a in after)
