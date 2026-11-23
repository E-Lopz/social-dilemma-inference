"""Two-player matrix games: games in normal form, played once."""

from dataclasses import dataclass

import numpy as np

COOPERATE = 0
DEFECT = 1


@dataclass(frozen=True, eq=False)
class MatrixGame:
    """A two-player game in normal form.

    ``payoffs[i, a0, a1]`` is player ``i``'s payoff when player 0 plays action ``a0``
    and player 1 plays action ``a1``. The game keeps a read-only copy of the array.
    """

    payoffs: np.ndarray
    action_names: tuple[str, ...]

    def __post_init__(self) -> None:
        n = len(self.action_names)
        payoffs = np.array(self.payoffs, dtype=float)
        if n < 2 or payoffs.shape != (2, n, n):
            raise ValueError(
                f"need at least 2 actions and payoffs of shape (2, n, n); got "
                f"{n} action names and payoffs of shape {payoffs.shape}"
            )
        payoffs.flags.writeable = False
        object.__setattr__(self, "payoffs", payoffs)

    @property
    def n_actions(self) -> int:
        return len(self.action_names)


def _symmetric_2x2(
    R: float, S: float, T: float, P: float, action_names: tuple[str, str]
) -> MatrixGame:
    """A symmetric 2x2 game. Player 0's payoffs, rows = own action, columns = other's::

          [ R  S ]
          [ T  P ]

    Player 1's payoffs are the transpose. Action 0 is the cooperative action.
    """
    own = np.array([[R, S], [T, P]], dtype=float)
    return MatrixGame(payoffs=np.stack([own, own.T]), action_names=action_names)


def prisoners_dilemma(R: float, S: float, T: float, P: float) -> MatrixGame:
    """Prisoner's Dilemma: reward R, sucker's payoff S, temptation T, punishment P.

    Player 0's payoffs, rows = its own action, columns = the other player's::

              C  D
          C [ R  S ]
          D [ T  P ]

    Player 1's payoffs are the transpose: the game is symmetric.

    Requires T > R > P > S, so defecting pays more whatever the other player does,
    yet both cooperating beats both defecting; and 2R > T + S, so in the repeated
    game cooperating beats taking turns exploiting each other (Axelrod and
    Hamilton, 1981).
    """
    if not T > R > P > S:
        raise ValueError(f"need T > R > P > S, got T={T}, R={R}, P={P}, S={S}")
    if not 2 * R > T + S:
        raise ValueError(f"need 2R > T + S, got 2R = {2 * R}, T + S = {T + S}")
    return _symmetric_2x2(R, S, T, P, action_names=("C", "D"))


def stag_hunt(R: float, S: float, T: float, P: float) -> MatrixGame:
    """Stag Hunt: R if both hunt stag, S for hunting stag alone, T for hunting hare
    while the other hunts stag, P if both hunt hare

    Player 0's payoffs, rows = its own action, columns = the other player's::

            Stag Hare
       Stag [ R  S ]
       Hare [ T  P ]

    Player 1's payoffs are the transpose: the game is symmetric.

    Requires R > T >= P > S. Unlike the Prisoner's Dilemma, there is no temptation:
    if the other hunts stag, you should do the same ( R > T). Hare is safe and stag is risky ( P > S),
    so both (Stag, Stag) and (Hare, Hare) are Nash equilibria, and the
    dilemma is trust, not greed. (Skyrms, 2004)
    """
    if not R > T >= P > S:
        raise ValueError(f"need R > T >= P > S, got R={R}, T={T}, P={P}, S={S}")
    return _symmetric_2x2(R, S, T, P, action_names=("Stag", "Hare"))
