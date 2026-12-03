"""Games: matrix games and their iterated versions, Coin Game, Melting Pot adapter."""

from sdi.envs.base import Env, FiniteEnv
from sdi.envs.coin_game import CoinGame
from sdi.envs.iterated import START, IteratedMatrixGame
from sdi.envs.matrix_game import (
    COOPERATE,
    DEFECT,
    MatrixGame,
    prisoners_dilemma,
    stag_hunt,
)

__all__ = [
    "COOPERATE",
    "DEFECT",
    "START",
    "CoinGame",
    "Env",
    "FiniteEnv",
    "IteratedMatrixGame",
    "MatrixGame",
    "prisoners_dilemma",
    "stag_hunt",
]
