"""Fixed opponents for the Coin Game: the hand-coded players of the LOQA league.

Always Cooperate, Always Defect and Random are the opponents that LOQA (Aghajohari et
al., 2024) and Advantage Alignment (Duque et al., 2024, "We follow the evaluation
protocol of LOQA") evaluate against in the Coin Game. The rules are those of
github.com/MiladInk/loqa @ ``32f50c9``, ``league/agent.py`` (``get_defect_action``,
``get_cooperative_action``), written here as policy tables ``pi[obs, action]`` on a
player's own view of the state, so ``FixedAgent`` plays them and
``CoinGame.expected_returns`` scores them exactly.

All three look only at the coin and at their own position. LOQA sorts the four moves
by the player's distance to the coin after the move, with ties shuffled, and takes the
first or the last; as a table that is an even choice among the tied moves.
"""

import numpy as np

from sdi.envs import CoinGame
from sdi.envs.coin_game import MOVES

MINE = 0  # coin owner, from a player's own side
OTHER = 2  # a last taker, from a player's own side: the other player


def _distance_after_move(game: CoinGame) -> np.ndarray:
    """``d[obs, a]``: steps from me to the coin after move ``a``, on the torus.

    The distance between two cells is the fewest moves between them: per axis, the
    shorter way round, |Δ| or size - |Δ|.
    """
    me, _, coin, _, _, _ = game.unpack(np.arange(game.n_states))
    row, col = np.divmod(me, game.width)
    row = (row[:, None] + MOVES[:, 0]) % game.height
    col = (col[:, None] + MOVES[:, 1]) % game.width
    coin_row, coin_col = np.divmod(coin[:, None], game.width)
    d_row, d_col = np.abs(row - coin_row), np.abs(col - coin_col)
    return np.minimum(d_row, game.height - d_row) + np.minimum(
        d_col, game.width - d_col
    )


def _evenly(moves: np.ndarray) -> np.ndarray:
    """A boolean table of allowed moves as a policy: an even choice among them."""
    return moves / moves.sum(axis=1, keepdims=True)


def always_defect(game: CoinGame) -> np.ndarray:
    """Walk towards the coin, whatever its colour: a move that gets me closest to it."""
    distance = _distance_after_move(game)
    return _evenly(distance == distance.min(axis=1, keepdims=True))


def always_cooperate(game: CoinGame) -> np.ndarray:
    """Walk towards my own coin and away from the other's: for the other's coin, a
    move that leaves me farthest from it (there is no "stay" move)."""
    distance = _distance_after_move(game)
    owner = game.unpack(np.arange(game.n_states))[3]
    closest = distance == distance.min(axis=1, keepdims=True)
    farthest = distance == distance.max(axis=1, keepdims=True)
    return _evenly(np.where((owner == MINE)[:, None], closest, farthest))


def uniform_random(game: CoinGame) -> np.ndarray:
    """Any move, with equal probability."""
    return np.full((game.n_states, game.n_actions), 1.0 / game.n_actions)


# Our opponents, not the LOQA league's: reciprocity and opportunism written as tables on
# the same two walks, to test agents on players they were not told about.


def _robbed(game: CoinGame) -> np.ndarray:
    """``robbed[obs]``: the other player took my last coin (state memory, as in LOQA)."""
    return game.unpack(np.arange(game.n_states))[4] == OTHER


def tit_for_tat(game: CoinGame, generosity: float = 0.0) -> np.ndarray:
    """Always Cooperate, but Always Defect while the other player took my last coin,
    except with probability ``generosity`` per step. The coin version of TFT (GTFT if
    ``generosity`` > 0): it punishes until the other leaves a coin of mine to me."""
    robbed = _robbed(game)[:, None]
    defect = (1.0 - generosity) * robbed
    return (1.0 - defect) * always_cooperate(game) + defect * always_defect(game)


def opportunist(game: CoinGame) -> np.ndarray:
    """Always Cooperate, except that it takes the other's coin when one step does it."""
    distance = _distance_after_move(game)
    owner = game.unpack(np.arange(game.n_states))[3]
    grab = (owner != MINE) & (distance.min(axis=1) == 0)
    return np.where(grab[:, None], always_defect(game), always_cooperate(game))


class CoinGrim:
    """Always Cooperate until the other player first takes one of its coins, then Always
    Defect for the rest of the game. Unlike ``tit_for_tat`` it never forgives, so it is
    not a table on the state."""

    def __init__(self, game: CoinGame) -> None:
        self._robbed = _robbed(game)
        self._tables = np.stack([always_cooperate(game), always_defect(game)])
        self._angry: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        self._angry = np.zeros(batch_size, dtype=bool)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._angry is None:
            raise RuntimeError("call reset first")
        self._angry |= self._robbed[obs]
        policy = self._tables[self._angry.astype(int), obs]
        draws = rng.random((len(policy), 1))
        return (draws > policy.cumsum(axis=1)[:, :-1]).sum(axis=1)
