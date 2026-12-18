"""The Bayesian Reciprocator on the Coin Game. Our extension of the paper.

Kleiman-Weiner et al. (2025) define the reciprocator for games where a decision is to
give or to keep. On the board, we take "give" and "keep" from the two standard fixed
players of this game, the LOQA league's (``sdi/agents/coin_baselines.py``): Always
Cooperate walks to its own coins and away from the partner's, Always Defect walks to
every coin.

That turns the Coin Game into a game with two choices. Its payoffs are what the two
players earn per step when they play one against the other (``behaviour_payoffs``):

    A[own, other] = E[return of `own` against `other`] / n_rounds,  C = 0, D = 1

and the agent decides on that table exactly as our Stag Hunt agent does on its matrix
(``SymmetricGameBeliefs``, assumptions 1, 2, 4 and 5): with w_k the belief of player
k that its partner o is a reciprocator,

    u_k(e_k, e_o)   = A[e_k, e_o] + w_k A[e_o, e_k]
    P(o plays C)    = w_k q_o + B^o(always cooperate)
    EU_k(a | q_o)   = Σ_{e_o} P(e_o) u_k(a, e_o)

and the two reciprocators' (q_0, q_1) are an equilibrium, the pure one with the
largest joint utility if there is one. The table is a Prisoner's Dilemma close to a
donation game, so in practice this is a threshold on w_k: about 1 / penalty, between
(T - R) / (R - S) for a partner that cooperates and (P - S) / (T - P) for one that
defects (``docs/bayesian_tom.md`` has the numbers).

Why a table and not a count per coin: leaving the partner's coin looks like a cost of
1 for a benefit of ``penalty``, but the partner also collects the coin later, and the
board stays blocked for me until it does. The table has all of that in it.

Assumptions (ours, see ``docs/decisions.md``):

1. The agent plays Always Cooperate with the probability q of the rule above and
   Always Defect otherwise; q is 0 or 1 except in a mixed equilibrium.
2. The table treats a behaviour as chosen once for an episode, while the agent may
   switch at any step. Action errors are in the table (it is computed with the game's
   ``noise``), so there is no further error on the choice of behaviour.
3. The types it reasons about are a reciprocator, which follows that same rule, Always
   Cooperate and Always Defect. They stand for the paper's reciprocator, altruistic and
   selfish types (its Fig. 1).
4. Beliefs are common knowledge and updated as in the paper (``ReciprocatorBeliefs``):
   one belief per player, from the moves both players saw, with the action error the
   agent assumes (the game's unless told otherwise). Moves are read from how the
   positions changed.

The agent does not plan: it only ever does one of two things, so it cannot, say, hurry
to protect a coin. A version that planned its moves was tried and dropped;
``docs/bayesian_tom.md`` says what it showed.
"""

import numpy as np

from sdi.agents.bayesian_tom import (
    RECIPROCATOR,
    execution_likelihood,
    reciprocator_equilibrium,
    reciprocator_expected_utilities,
)
from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import CoinGame
from sdi.envs.coin_game import MOVES

TYPE_NAMES = ("reciprocator", "always_cooperate", "always_defect")

# behaviour_payoffs of the games already asked for: it takes seconds on a 3 x 3 board
# and minutes on a 5 x 5 one, and every agent of a game needs the same table.
_PAYOFFS: dict[tuple, np.ndarray] = {}


def reciprocator_q(
    payoffs: np.ndarray, log_prior: np.ndarray, log_lik: np.ndarray
) -> np.ndarray:
    """``q[game, player]``: the probability that a reciprocator in each seat plays
    Always Cooperate, by the rule of the module docstring.

    Args:
        payoffs: ``A[own, other]``, as ``behaviour_payoffs``.
        log_prior: ``log P(type)``, in the order of ``TYPE_NAMES``.
        log_lik: ``[game, player, type]``, the evidence about each player.
    """
    log_post = log_prior + log_lik
    post = np.exp(log_post - log_post.max(axis=-1, keepdims=True))
    beliefs = post / post.sum(axis=-1, keepdims=True)
    # For player k, about its partner o = 1 - k: the belief that o is a reciprocator,
    # and what o plays if it is one of the two fixed types.
    weight = beliefs[:, ::-1, RECIPROCATOR]
    fixed = beliefs[:, ::-1, 1:]
    # No error on the choice of behaviour: move errors are in the table.
    eu = reciprocator_expected_utilities(payoffs, weight, fixed, noise=0.0)
    return reciprocator_equilibrium(eu)


def read_moves(game: CoinGame, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """``moves[game, player]``: the executed moves that took the players from the
    states ``before`` to ``after`` (one player's view of both). Needs a board of at
    least 3 x 3, where the four moves lead to four different cells."""
    row, col = np.divmod(np.arange(game.n_cells), game.width)
    next_cell = ((row[:, None] + MOVES[:, 0]) % game.height) * game.width + (
        (col[:, None] + MOVES[:, 1]) % game.width
    )
    cells_before = np.stack(game.unpack(before)[:2], axis=1)
    cells_after = np.stack(game.unpack(after)[:2], axis=1)
    match = next_cell[cells_before] == cells_after[..., None]
    if not match.any(axis=-1).all():
        raise ValueError("observations are not one step apart; call reset first")
    return match.argmax(axis=-1)


def behaviour_payoffs(game: CoinGame) -> np.ndarray:
    """``A[own, other]``: the exact per-step payoff of playing Always Cooperate (0) or
    Always Defect (1) for a whole episode against a partner that plays one of them.

    As a Prisoner's Dilemma, ``[[R, S], [T, P]]``. Exact (``CoinGame.expected_returns``),
    so only for boards small enough for the game's tables; on a larger game, estimate
    the table from played episodes and pass it to the agent as ``payoffs``.
    """
    key = (type(game), game.height, game.width, game.n_rounds, game.penalty, game.noise)
    if key not in _PAYOFFS:
        cooperate, defect = always_cooperate(game), always_defect(game)
        r = game.expected_returns(cooperate, cooperate)[0]
        t, s = game.expected_returns(defect, cooperate)
        p = game.expected_returns(defect, defect)[0]
        _PAYOFFS[key] = np.array([[r, s], [t, p]]) / game.n_rounds
    return _PAYOFFS[key].copy()


class CoinGameReciprocator:
    """The Bayesian Reciprocator as a player of the Coin Game (see the module docstring
    for the model and its assumptions).

    Each step it works out both players' executed moves from how the positions
    changed, updates the beliefs about both players, and plays Always Cooperate or
    Always Defect, whichever the rule picks on the table of those two behaviours.

    It works in either seat without being told which: it sees the state from its own
    side, so in its beliefs player 0 is itself and player 1 its partner.

    Args:
        game: the game it plays. Its board must be at least 3 x 3, so that the four
            moves lead to four different cells and a move can be read from the
            positions.
        prior: prior probability that a player is a reciprocator, in (0, 1); the rest
            is split evenly between the two fixed types, as in the paper.
        noise: the action-error rate the agent assumes, in (0, 1). Defaults to the
            game's. It must be positive even when the game has no errors: with a rate
            of zero, one move a type would not make gives that type probability zero
            for good, and a move no type would make leaves no belief at all. Pass it
            to play a game without errors, or to assume a rate other than the true one.
        payoffs: ``A[own, other]``, the per-step payoffs of the two behaviours against
            each other, shape ``(2, 2)``. Defaults to the exact ``behaviour_payoffs`` of
            the game. Pass it for a game too large for exact tables.

    Attributes:
        type_names: ``("reciprocator", "always_cooperate", "always_defect")``, the
            order of the last axis of ``beliefs``.
    """

    type_names = TYPE_NAMES

    def __init__(
        self,
        game: CoinGame,
        *,
        prior: float,
        noise: float | None = None,
        payoffs: np.ndarray | None = None,
    ) -> None:
        if game.height < 3 or game.width < 3:
            raise ValueError("the board must be at least 3 x 3 to read moves from it")
        if noise is None:
            noise = game.noise
        if not 0.0 < noise < 1.0:
            raise ValueError(
                f"the noise the agent assumes must be in (0, 1), got {noise}: with "
                "no errors an unexpected move would have probability zero. In a game "
                "without errors, pass a positive noise"
            )
        if not 0.0 < prior < 1.0:
            raise ValueError(f"prior must be in (0, 1), got {prior}")
        if payoffs is None:
            payoffs = behaviour_payoffs(game)
        payoffs = np.asarray(payoffs, dtype=float)
        if payoffs.shape != (2, 2):
            raise ValueError(f"payoffs must have shape (2, 2), got {payoffs.shape}")
        self.game = game
        self.noise = noise
        self.payoffs = payoffs
        self._cooperate = always_cooperate(game)
        self._defect = always_defect(game)
        self._log_prior = np.log(np.array([prior, (1 - prior) / 2, (1 - prior) / 2]))

        self._log_lik: np.ndarray | None = None  # [game, player, type]
        self._last_obs: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` games: beliefs back to the prior."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self._log_lik = np.zeros((batch_size, 2, len(TYPE_NAMES)))
        self._last_obs = None

    @property
    def beliefs(self) -> np.ndarray:
        """``B[game, player, type]``; player 0 is the agent, player 1 its partner."""
        if self._log_lik is None:
            raise RuntimeError("call reset first")
        log_post = self._log_prior + self._log_lik
        post = np.exp(log_post - log_post.max(axis=-1, keepdims=True))
        return post / post.sum(axis=-1, keepdims=True)

    def equilibrium(self) -> np.ndarray:
        """``q[game, player]``: the probability that a reciprocator in each seat plays
        Always Cooperate, by the rule of the module docstring. Player 0 is the agent."""
        if self._log_lik is None:
            raise RuntimeError("call reset first")
        return reciprocator_q(self.payoffs, self._log_prior, self._log_lik)

    def _type_policies(self, player: int, obs: np.ndarray) -> np.ndarray:
        """What each type in seat ``player`` intends in the agent's view ``obs``, as
        ``pi[game, type, a]``."""
        view = obs if player == 0 else self.game.observe(obs, 1)
        cooperate, defect = self._cooperate[view], self._defect[view]
        q = self.equilibrium()[:, player, None]
        return np.stack([q * cooperate + (1 - q) * defect, cooperate, defect], axis=1)

    def _executed_moves(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """``moves[game, player]``: the moves that changed the positions."""
        return read_moves(self.game, before, after)

    def observe(self, obs: np.ndarray) -> None:
        """Update the beliefs with the step that led to ``obs``, the agent's column of
        the env's observations. Both players are judged with the beliefs from before
        the step. Call it once per step, before ``policy``; ``act`` does both."""
        if self._log_lik is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        before = self._last_obs
        self._last_obs = obs.copy()
        if before is None:
            return
        moves = self._executed_moves(before, obs)
        games = np.arange(len(obs))
        increments = []
        for player in (0, 1):
            likelihood = execution_likelihood(
                self._type_policies(player, before), self.noise
            )
            increments.append(np.log(likelihood[games, :, moves[:, player]]))
        self._log_lik += np.stack(increments, axis=1)

    def policy(self) -> np.ndarray:
        """``pi[game, a]``: what the agent intends to play now."""
        if self._last_obs is None:
            raise RuntimeError("nothing observed yet; call act or observe")
        return self._type_policies(0, self._last_obs)[:, RECIPROCATOR]

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Observe the last step and choose this step's moves, shape ``(batch,)``,
        sampled from the agent's policy with ``rng``."""
        self.observe(obs)
        cumulative = np.cumsum(self.policy(), axis=-1)
        u = rng.random((len(cumulative), 1))
        return np.minimum((u >= cumulative).sum(axis=-1), cumulative.shape[1] - 1)
