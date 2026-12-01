"""The Bayesian Reciprocator on the Coin Game. Our extension of the paper.

Kleiman-Weiner et al. (2025) define the reciprocator for games where a decision is to
give or to keep. The Coin Game has that decision in disguise: leaving the partner's
coin costs me the coin's 1 and saves the partner ``penalty``, a donation game with
cost 1 and benefit ``penalty``. The paper's rule for that game (Eq. 2) is to give when

    -1 + penalty B^{partner}(reciprocator) > 0

What "give" and "keep" mean on the board is taken from the two standard fixed players
of this game, the LOQA league's (``sdi/agents/coin_baselines.py``): Always Cooperate
walks to its own coins and away from the partner's, Always Defect walks to every coin.

Assumptions (ours, see ``docs/decisions.md``):

1. The agent plays Always Cooperate when the rule above says give, Always Defect when
   it says keep, and an even mix of the two exactly at the threshold, as in the paper.
2. The types it reasons about are a reciprocator, which follows that same rule, Always
   Cooperate and Always Defect. They stand for the paper's reciprocator, altruistic and
   selfish types (its Fig. 1).
3. Beliefs are common knowledge and updated as in the paper (``ReciprocatorBeliefs``):
   one belief per player, from the moves both players saw, with the action error the
   agent assumes (the game's unless told otherwise). Moves are read from how the
   positions changed.

The agent does not plan: it only ever does one of two things, so it cannot, say, hurry
to protect a coin. A version that planned its moves was tried and dropped;
``docs/bayesian_tom.md`` says what it showed.
"""

import numpy as np

from sdi.agents.bayesian_tom import RECIPROCATOR, execution_likelihood
from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import CoinGame
from sdi.envs.coin_game import MOVES

TYPE_NAMES = ("reciprocator", "always_cooperate", "always_defect")


class CoinGameReciprocator:
    """The Bayesian Reciprocator as a player of the Coin Game (see the module docstring
    for the model and its assumptions).

    Each step it works out both players' executed moves from how the positions
    changed, updates the beliefs about both players, and plays Always Cooperate or
    Always Defect according to its belief that the partner is a reciprocator.

    It works in either seat without being told which: it sees the state from its own
    side, so in its beliefs player 0 is itself and player 1 its partner.

    Args:
        game: the game it plays. Its board must be at least 3 x 3, so that the four
            moves lead to four different cells and a move can be read from the
            positions. The agent uses the game's rules and ``penalty``.
        prior: prior probability that a player is a reciprocator, in (0, 1); the rest
            is split evenly between the two fixed types, as in the paper.
        noise: the action-error rate the agent assumes, in (0, 1). Defaults to the
            game's. It must be positive even when the game has no errors: with a rate
            of zero, one move a type would not make gives that type probability zero
            for good, and a move no type would make leaves no belief at all. Pass it
            to play a game without errors, or to assume a rate other than the true one.

    Attributes:
        type_names: ``("reciprocator", "always_cooperate", "always_defect")``, the
            order of the last axis of ``beliefs``.
    """

    type_names = TYPE_NAMES

    def __init__(
        self, game: CoinGame, *, prior: float, noise: float | None = None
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
        self.game = game
        self.noise = noise
        self._cooperate = always_cooperate(game)
        self._defect = always_defect(game)
        self._log_prior = np.log(np.array([prior, (1 - prior) / 2, (1 - prior) / 2]))

        # next_cell[cell, a]: where move a leads.
        row, col = np.divmod(np.arange(game.n_cells), game.width)
        self._next_cell = ((row[:, None] + MOVES[:, 0]) % game.height) * game.width + (
            (col[:, None] + MOVES[:, 1]) % game.width
        )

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

    def reciprocator_policy(self, obs: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """``pi[game, a]`` of a reciprocator that sees ``obs[game]`` and believes with
        probability ``weight[game]`` that the other is a reciprocator: Always
        Cooperate if -1 + penalty * weight > 0, Always Defect if it is negative, an
        even mix if it is zero."""
        gain = -1.0 + self.game.penalty * np.asarray(weight)
        cooperate = np.where(gain > 0, 1.0, np.where(gain == 0, 0.5, 0.0))[:, None]
        return cooperate * self._cooperate[obs] + (1 - cooperate) * self._defect[obs]

    def _type_policies(self, player: int, obs: np.ndarray) -> np.ndarray:
        """What each type in seat ``player`` intends in the agent's view ``obs``, as
        ``pi[game, type, a]``."""
        view = obs if player == 0 else self.game.observe(obs, 1)
        weight = self.beliefs[:, 1 - player, RECIPROCATOR]
        return np.stack(
            [
                self.reciprocator_policy(view, weight),
                self._cooperate[view],
                self._defect[view],
            ],
            axis=1,
        )

    def _executed_moves(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """``moves[game, player]``: the moves that changed the positions."""
        cells_before = np.stack(self.game.unpack(before)[:2], axis=1)
        cells_after = np.stack(self.game.unpack(after)[:2], axis=1)
        match = self._next_cell[cells_before] == cells_after[..., None]
        if not match.any(axis=-1).all():
            raise ValueError("observations are not one step apart; call reset first")
        return match.argmax(axis=-1)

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
