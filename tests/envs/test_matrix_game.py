"""Tests for matrix games."""

import numpy as np
import pytest

from sdi.envs import MatrixGame, prisoners_dilemma

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
R, S, T, P = 3.0, -2.0, 5.0, 0.5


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
