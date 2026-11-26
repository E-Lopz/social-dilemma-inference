"""Tests for matrix games."""

import numpy as np
import pytest

from sdi.envs import MatrixGame, prisoners_dilemma, stag_hunt

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
R, S, T, P = 3.0, -2.0, 5.0, 0.5
# Arbitrary valid Stag Hunt payoffs (R > T > P > S), also not from any paper.
SH_R, SH_S, SH_T, SH_P = 4.0, -1.0, 2.5, 1.0


def test_prisoners_dilemma_layout():
    game = prisoners_dilemma(R=R, S=S, T=T, P=P)
    # payoffs[player, a0, a1], with action 0 = C and 1 = D
    np.testing.assert_array_equal(game.payoffs[0], [[R, S], [T, P]])
    np.testing.assert_array_equal(game.payoffs[1], [[R, T], [S, P]])
    assert game.action_names == ("C", "D")
    assert game.n_actions == 2


@pytest.mark.parametrize(
    "payoffs",
    [
        dict(R=3, S=0, T=3, P=1),  # T = R: no temptation to defect
        dict(R=1, S=0, T=5, P=1),  # R = P: cooperating together gains nothing
        dict(R=3, S=1, T=4, P=1),  # P = S: cooperating risks nothing
        dict(R=3, S=0, T=7, P=1),  # 2R < T + S: taking turns beats cooperating
    ],
    ids=["no-temptation", "no-gain", "no-risk", "alternating-pays"],
)
def test_prisoners_dilemma_rejects_invalid_payoffs(payoffs):
    with pytest.raises(ValueError):
        prisoners_dilemma(**payoffs)


def test_stag_hunt_layout():
    game = stag_hunt(R=SH_R, S=SH_S, T=SH_T, P=SH_P)
    # payoffs[player, a0, a1], with action 0 = Stag and 1 = Hare
    np.testing.assert_array_equal(game.payoffs[0], [[SH_R, SH_S], [SH_T, SH_P]])
    np.testing.assert_array_equal(game.payoffs[1], [[SH_R, SH_T], [SH_S, SH_P]])
    assert game.action_names == ("Stag", "Hare")
    assert game.n_actions == 2


@pytest.mark.parametrize(
    "payoffs",
    [
        dict(R=2.5, S=-1, T=2.5, P=1),  # R = T: stag gains nothing over hare
        dict(R=2, S=-1, T=4, P=1),  # R < T: temptation, a PD-like game
        dict(R=4, S=-1, T=0.5, P=1),  # T < P: hare pays less against stag than hare
        dict(R=4, S=-1, T=2.5, P=-1),  # P = S: stag alone is no riskier
        dict(R=4, S=0, T=2.5, P=-1),  # P < S: stag is the safe choice, not hare
    ],
    ids=["no-reason-for-stag", "temptation", "t-below-p", "no-risk", "stag-is-safe"],
)
def test_stag_hunt_rejects_invalid_payoffs(payoffs):
    with pytest.raises(ValueError):
        stag_hunt(**payoffs)


def test_stag_hunt_allows_equal_t_and_p():
    # Hare pays the same whatever the other player does.
    game = stag_hunt(R=4, S=-1, T=1, P=1)
    np.testing.assert_array_equal(game.payoffs[0, 1], [1, 1])


def test_stag_hunt_has_two_pure_equilibria():
    payoffs = stag_hunt(R=SH_R, S=SH_S, T=SH_T, P=SH_P).payoffs
    for a in (0, 1):  # (Stag, Stag) and (Hare, Hare): neither player gains by switching
        assert payoffs[0, a, a] >= payoffs[0, 1 - a, a]
        assert payoffs[1, a, a] >= payoffs[1, a, 1 - a]
    # Mismatched actions are not equilibria: the player who hunts stag alone switches.
    assert payoffs[0, 0, 1] < payoffs[0, 1, 1]


def test_payoffs_are_a_read_only_copy():
    payoffs = np.zeros((2, 2, 2))
    game = MatrixGame(payoffs=payoffs, action_names=("A", "B"))
    payoffs[0, 0, 0] = 1.0
    assert game.payoffs[0, 0, 0] == 0.0
    with pytest.raises(ValueError):
        game.payoffs[0, 0, 0] = 1.0


def test_matrix_game_checks_the_payoff_shape():
    with pytest.raises(ValueError):
        MatrixGame(payoffs=np.zeros((2, 2, 3)), action_names=("A", "B"))
