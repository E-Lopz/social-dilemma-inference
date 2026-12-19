"""The Coin Game's graphical model as a simulator: draw a partner from a pool, play the
board against it.

``type_world.TypeWorld`` samples a planner's own types on a matrix game. On the board
the hidden variable is the same, the partner's type k, but a type is now an agent that
reads the board:

    k_0 ~ prior,   k_{t+1} = k_t with prob. 1 - h, else a fresh draw from the prior
    b_t ~ pi_k(b | o_1 .. o_t)               the partner's intended move
    x_t ~ K(x | b_t)                          its executed move (the env's action error)

Every member of the pool follows every game from its first step, whether or not it is
the one playing, as ``Switcher`` does. So after a change the new type already has its
memory of the game, and the exact filter is the HMM forward pass

    b'(k) = (1 - h) Bayes(b)(k) + h prior(k),   Bayes(b)(k) ∝ b(k) sum_b pi_k(b | .) K(x | b)

with x the partner's executed move, read from how its position changed. Our own move
and the new coin's cell have the same probability under every k and cancel. This is the
filter a learned belief is checked against (``belief``).

A member only has to give its distribution over moves (``PoolMember``). The reward is
our own payoff: on the board no type-dependent goal is used.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from sdi.agents.bayesian_tom_coin import CoinGameReciprocator
from sdi.agents.coin_baselines import CoinGrim
from sdi.envs import CoinGame
from sdi.envs.tables import noise_kernel
from sdi.inference.forward_filter import filter_step


def egocentric(env: CoinGame, obs: np.ndarray) -> np.ndarray:
    """The board as seen from our own cell, as a network's input.

    Three one-hot grids, each shifted on the torus so that we are at cell 0: the other
    player, a coin we own, a coin the other owns. Shape (games, 3 * cells), float32.

    ``CoinGame.encode`` gives absolute positions, and then "this move reaches the coin"
    is a different pattern for each of our nine cells. From our own cell it is one
    pattern, the same everywhere. Melting Pot's observations are egocentric too. The
    last takers are left out, as in ``encode``: the network's memory has to keep them.
    """
    me, other, coin, owner, _, _ = env.unpack(np.asarray(obs))

    def shifted(cell: np.ndarray) -> np.ndarray:
        row = (cell // env.width - me // env.width) % env.height
        col = (cell % env.width - me % env.width) % env.width
        return row * env.width + col

    one_hot = np.eye(env.n_cells, dtype=np.float32)
    coin_grid = one_hot[shifted(coin)]
    parts = [
        one_hot[shifted(other)],
        coin_grid * (owner == 0)[:, None],
        coin_grid * (owner == 1)[:, None],
    ]
    return np.concatenate(parts, axis=1)


class PoolMember(Protocol):
    """A partner the pool can draw. It sees every step of every game."""

    def reset(self, batch_size: int) -> None: ...

    def probs(self, obs: np.ndarray) -> np.ndarray:
        """``pi[game, b]``, its intended move now, after seeing ``obs`` (its own view).
        Called once per step."""
        ...


class TableMember:
    """A fixed policy table ``pi[obs, b]`` (Always Cooperate, tit for tat, ...)."""

    def __init__(self, table: np.ndarray) -> None:
        self.table = np.asarray(table, dtype=float)

    def reset(self, batch_size: int) -> None:
        pass

    def probs(self, obs: np.ndarray) -> np.ndarray:
        return self.table[obs]


class GrimMember:
    """``CoinGrim``: cooperates until it is first robbed, then defects for good."""

    def __init__(self, game: CoinGame) -> None:
        self._grim = CoinGrim(game)

    def reset(self, batch_size: int) -> None:
        self._grim.reset(batch_size)

    def probs(self, obs: np.ndarray) -> np.ndarray:
        grim = self._grim
        if grim._angry is None:
            raise RuntimeError("call reset first")
        grim._angry |= grim._robbed[obs]
        return grim._tables[grim._angry.astype(int), obs]


class ReciprocatorMember:
    """The Bayesian Reciprocator on the board (``CoinGameReciprocator``)."""

    def __init__(self, agent: CoinGameReciprocator) -> None:
        self._agent = agent

    def reset(self, batch_size: int) -> None:
        self._agent.reset(batch_size)

    def probs(self, obs: np.ndarray) -> np.ndarray:
        self._agent.observe(obs)
        return self._agent.policy()


class BoardWorld:
    """Coin Games against partners drawn from a pool.

    Args:
        env: the game. We are player 0.
        members: the pool.
        prior: ``prior[k]``, how often each member is drawn.
        hazard: chance per step that the partner becomes a new draw from the prior.

    Attributes:
        state: our observation of every game.
        kind: ``k_t``, the index of the member playing each game now.
        rewards: both players' payoffs of the last step, ``[game, player]``.
        theirs: the partner's executed move of the last step.
        foreseen: the exact prediction of that move before it was made,
            p(x | h) = sum_k b(k) sum_a pi_k(a) K(x | a), shape (game, x).
    """

    def __init__(
        self,
        env: CoinGame,
        members: Sequence[PoolMember],
        prior: np.ndarray,
        hazard: float = 0.0,
    ) -> None:
        prior = np.asarray(prior, dtype=float)
        if prior.shape != (len(members),) or np.any(prior <= 0):
            raise ValueError("the prior needs one positive weight per member")
        if not 0 <= hazard < 1:
            raise ValueError(f"hazard must be in [0, 1), got {hazard}")
        self.env = env
        self.members = list(members)
        self.n_types = len(members)
        self.prior = prior / prior.sum()
        self.hazard = hazard
        self.n_inputs = 3 * env.n_cells
        self._kernel = noise_kernel(env.n_actions, env.noise)
        self._rng: np.random.Generator | None = None

    def reset(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw a partner per game and return our first observation."""
        self._rng = rng
        obs = self.env.reset(seed=rng, batch_size=batch_size)
        for member in self.members:
            member.reset(batch_size)
        self.state, self._theirs = obs[:, 0], obs[:, 1]
        self.kind = rng.choice(self.n_types, size=batch_size, p=self.prior)
        self._log_belief = np.tile(np.log(self.prior), (batch_size, 1))
        return self.state

    def encode(self, state: np.ndarray) -> np.ndarray:
        """Observations as a network's inputs: the board from our own cell."""
        return egocentric(self.env, state)

    def belief(self) -> np.ndarray:
        """The exact ``b_t[game, k]`` given the board so far (module docstring)."""
        return np.exp(self._log_belief)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Play one step with our intended ``actions``.

        Returns:
            Our next observation, and our payoff twice: it is both the reward the
            learner maximises and the score (``TypeWorld.step`` has two).
        """
        rng = self._rng
        if rng is None:
            raise RuntimeError("call reset first")
        n = len(self.state)
        games = np.arange(n)
        intends = np.stack([m.probs(self._theirs) for m in self.members], axis=1)
        p = intends[games, self.kind]
        theirs = (rng.random((n, 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
        obs, rewards, _, info = self.env.step(np.stack([actions, theirs], axis=1))
        moves = intends @ self._kernel  # [game, k, x]
        self.foreseen = np.einsum("gk,gkx->gx", np.exp(self._log_belief), moves)
        self.theirs = info["executed"][:, 1]
        executed = moves[games, :, self.theirs]
        log_belief = filter_step(self._log_belief, executed)
        if self.hazard > 0:
            mixed = (1 - self.hazard) * np.exp(log_belief) + self.hazard * self.prior
            log_belief = np.log(mixed)
            change = rng.random(n) < self.hazard
            fresh = rng.choice(self.n_types, size=n, p=self.prior)
            self.kind = np.where(change, fresh, self.kind)
        self._log_belief = log_belief
        self.state, self._theirs = obs[:, 0], obs[:, 1]
        self.rewards = rewards
        return self.state, rewards[:, 0], rewards[:, 0]
