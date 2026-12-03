"""The Coin Game (Lerer and Peysakhovich, 2018; Foerster et al., 2018).

Two players move on a grid that wraps around (a torus). There is one coin, owned by
one of the players. Whoever steps on it gets +1; if the other player took it, its
owner loses ``penalty``. Taking every coin is greedy; leaving the other's coins is the
cooperative choice, and it pays off for both when ``penalty > 1``.

The rules follow the LOQA implementation (github.com/MiladInk/loqa, ``coin_game.py``),
whose code is available; see ``docs/decisions.md``. Moves are simultaneous, there are four (no "stay"), and players
may share a cell. If both step on the coin, both get +1 and the owner also loses
``penalty``. After a pickup a new coin appears on a uniformly random cell without a
player, owned by the other player than the last coin.

The state also remembers, for each player's colour, who took the last coin of that
colour, as LOQA's ``prev_coin_takers`` does. This plays the role of the IPD's memory-1
state (last round's joint action), with one coin as one round of the dilemma, so that a
policy on the state can retaliate: "the other took my last coin" is kept until my next
coin is taken, even if coins of the other colour are taken in between.

The game has two views, like ``IteratedMatrixGame``:

- exact tables, ``tables`` (``SparseTables``), for exact inference and brute-force
  checks;
- a batched simulator, ``reset`` and ``step``, for sampled rollouts.
"""

from functools import cached_property

import numpy as np

from sdi.envs.base import FiniteEnv
from sdi.envs.tables import SparseTables, expected_returns, noise_kernel

ACTION_NAMES = ("left", "right", "up", "down")
MOVES = np.array([[0, -1], [0, 1], [-1, 0], [1, 0]])  # (row, column) step per action
N_ACTIONS = len(ACTION_NAMES)

# Last taker of a colour: NOBODY before its first pickup, then 1 + the player who took
# it. If both players step on a coin, the one recorded is the player who does not own
# it, as in LOQA. From a player's own side, 1 means "me" and 2 "the other".
NOBODY = 0
N_TAKERS = 3


class CoinGame(FiniteEnv):
    """The Coin Game on a ``height`` x ``width`` torus, for a fixed number of steps.

    State: positions of player 0 and player 1, the coin's cell and owner, and the last
    taker of each colour, numbered ``pack(pos0, pos1, coin, owner, taker0, taker1)``
    (``taker_i``: who took the last coin owned by player ``i``); cells are numbered
    ``row * width + col``. ``unpack`` gives the parts back.

    Each player observes the state from its own side: player 1's view swaps the two
    positions, the owners, the two colours' takers and who they are. One policy table
    ``pi[obs, action]`` then works in either seat.

    Execution noise: with probability ``noise``, each player's executed move is a
    uniformly random other move, as in ``IteratedMatrixGame``. Both players observe,
    and are paid for, the executed moves.

    Args:
        height, width: grid size; each at least 2, so the four moves all leave the
            cell (on a 1-wide torus, two of them would be "stay") and a new coin always
            has a free cell.
        n_rounds: steps per episode.
        penalty: what a coin's owner loses when the other player takes it. Must be
            greater than 1, the gain of the taker, or taking the other's coin would not
            lower the total payoff and there would be no dilemma. No default: each
            experiment's config gives it, with its source.
        noise: probability that a player's executed move differs from its intended one.

    Attributes:
        n_states: ``cells**3 * 2 * N_TAKERS**2``.
        tables: exact model in the shared sparse form; successor ``k`` of a row is
            the coin landing on cell ``k``. Built on first use: the simulator does not
            need it, and it takes hundreds of MB above 3 x 3.
        state: global state of each episode in the batch, set by ``reset``.
        rounds_played: steps played so far in the current episodes.
    """

    def __init__(
        self, height: int, width: int, n_rounds: int, penalty: float, noise: float = 0.0
    ) -> None:
        if height < 2 or width < 2:
            raise ValueError(f"need at least 2 x 2 cells, got {height} x {width}")
        if n_rounds < 1:
            raise ValueError(f"n_rounds must be at least 1, got {n_rounds}")
        if not penalty > 1:
            raise ValueError(f"penalty must be greater than 1, got {penalty}")
        if not 0.0 <= noise <= 1.0:
            raise ValueError(f"noise must be in [0, 1], got {noise}")
        self.height, self.width = height, width
        self.n_rounds = n_rounds
        self.penalty = float(penalty)
        self.noise = noise
        self.n_cells = height * width
        C = self.n_cells
        self._dims = (C, C, C, 2, N_TAKERS, N_TAKERS)
        self.n_states = int(np.prod(self._dims))
        self._swap = self._swap_table()

        self._rng: np.random.Generator | None = None
        self.state: np.ndarray | None = None
        self.rounds_played = 0

    @property
    def n_actions(self) -> int:
        return N_ACTIONS

    @cached_property
    def tables(self) -> SparseTables:
        """Exact model, built on first use; see ``_sparse_tables``."""
        return self._sparse_tables()

    # --- states -----------------------------------------------------------------------

    def pack(self, pos0, pos1, coin, owner, taker0, taker1) -> np.ndarray:
        """State index of the given parts (arrays broadcast).

        Like digits of a number with bases ``self._dims``:
        ``((((pos0 * C + pos1) * C + coin) * 2 + owner) * 3 + taker0) * 3 + taker1``.
        """
        parts = np.broadcast_arrays(pos0, pos1, coin, owner, taker0, taker1)
        return np.ravel_multi_index(parts, self._dims)

    def unpack(self, state) -> tuple[np.ndarray, ...]:
        """``(pos0, pos1, coin, owner, taker0, taker1)`` of the given state(s)."""
        return np.unravel_index(state, self._dims)

    def _swap_table(self) -> np.ndarray:
        """``swap[s]``: state ``s`` as player 1 sees it, with the players' roles swapped."""
        pos0, pos1, coin, owner, taker0, taker1 = self.unpack(np.arange(self.n_states))
        other_side = np.array([NOBODY, 2, 1])  # NOBODY stays; player 0 <-> player 1
        return self.pack(
            pos1, pos0, coin, 1 - owner, other_side[taker1], other_side[taker0]
        )

    def observe(self, state: np.ndarray | int, player: int) -> np.ndarray:
        """The global state(s) as ``player`` sees them: player 1 swaps the roles."""
        if player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player}")
        state = np.asarray(state)
        return state if player == 0 else self._swap[state]

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (4, self.height, self.width)

    def encode(self, obs: np.ndarray) -> np.ndarray:
        """One-hot grid of observations, for neural network policies.

        Channels, from the observer's side: its own position, the other player's, a
        coin it owns, a coin the other owns. These are the LOQA channels, which also
        swap for player 1. The last takers are left out, as in LOQA's observation:
        networks with a recurrent state keep their own memory.

        Returns:
            Shape ``(*obs.shape, 4, height, width)``, float32, the default dtype of
            network weights.
        """
        obs = np.asarray(obs)
        pos0, pos1, coin, owner, _, _ = self.unpack(obs)
        one_hot = np.eye(self.n_cells, dtype=np.float32)
        coin_grid = one_hot[coin]
        channels = [
            one_hot[pos0],
            one_hot[pos1],
            coin_grid * (owner == 0)[..., None],
            coin_grid * (owner == 1)[..., None],
        ]
        return np.stack(channels, axis=-2).reshape(
            *obs.shape, 4, self.height, self.width
        )

    # --- rules ------------------------------------------------------------------------

    def _move(self, cell: np.ndarray, action: np.ndarray) -> np.ndarray:
        row, col = np.divmod(cell, self.width)
        row = (row + MOVES[action, 0]) % self.height
        col = (col + MOVES[action, 1]) % self.width
        return row * self.width + col

    def _outcome(self, state: np.ndarray, e0: np.ndarray, e1: np.ndarray):
        """Everything one step fixes before the new coin is placed (arrays broadcast).

        Returns:
            new positions ``(pos0, pos1)``; ``takers[..., i]``, whether player ``i``
            took the coin; the rewards ``[..., i]``; and the coin owner and the last
            takers ``(taker0, taker1)`` after the step, before the coin is placed.
        """
        pos0, pos1, coin, owner, taker0, taker1 = self.unpack(state)
        pos0, pos1 = self._move(pos0, e0), self._move(pos1, e1)
        takers = np.stack(np.broadcast_arrays(pos0 == coin, pos1 == coin), axis=-1)
        taken = takers.any(axis=-1)
        is_owner = np.stack([owner == 0, owner == 1], axis=-1)
        # +1 to each taker; the owner loses `penalty` if the other player took it.
        robbed = (takers & ~is_owner).any(axis=-1)
        rewards = takers - self.penalty * (is_owner & robbed[..., None])
        # Record who took this colour: the other player if it took it, else the owner.
        taker = 1 + np.where(robbed, 1 - owner, owner)
        taker0 = np.where(taken & (owner == 0), taker, taker0)
        taker1 = np.where(taken & (owner == 1), taker, taker1)
        owner = np.where(taken, 1 - owner, owner)
        return (pos0, pos1), takers, rewards, owner, (taker0, taker1)

    def _free_cells(self, pos0: np.ndarray, pos1: np.ndarray) -> np.ndarray:
        """``free[..., c]``: cell ``c`` has no player, so a new coin may land there."""
        cells = np.arange(self.n_cells)
        return (cells != pos0[..., None]) & (cells != pos1[..., None])

    # --- exact tables -----------------------------------------------------------------

    def _sparse_tables(self) -> SparseTables:
        """The game in the shared sparse form (``sdi/envs/tables.py``).

        Successor ``k`` is "the coin is on cell ``k`` after the step". If the coin was
        taken, a new one lands uniformly on a free cell,

            next_probs[s, e0, e1, k] = free(k) / #free,

        otherwise it stays where it was, with probability 1. The initial state has
        a uniformly random owner and positions, the coin on a free cell, and no
        coin taken yet.
        """
        S, A = self.n_states, N_ACTIONS
        state = np.arange(S)[:, None, None]
        e0, e1 = np.arange(A)[None, :, None], np.arange(A)[None, None, :]
        (pos0, pos1), takers, rewards, owner, (taker0, taker1) = self._outcome(
            state, e0, e1
        )
        coin = self.unpack(state)[2]
        cells = np.arange(self.n_cells)
        next_states = self.pack(
            *(x[..., None] for x in (pos0, pos1)),
            cells,
            *(x[..., None] for x in (owner, taker0, taker1)),
        )
        free = self._free_cells(pos0, pos1)
        respawn = free / free.sum(axis=-1, keepdims=True)
        stay = (cells == coin[..., None]).astype(float)
        next_probs = np.where(takers.any(axis=-1)[..., None], respawn, stay)

        pos0, pos1, coin, owner, taker0, taker1 = self.unpack(np.arange(S))
        free = self._free_cells(pos0, pos1)
        coin_free = np.take_along_axis(free, coin[:, None], axis=-1)[:, 0]
        no_takers = (taker0 == NOBODY) & (taker1 == NOBODY)
        initial = no_takers * coin_free / free.sum(axis=-1) / (2 * self.n_cells**2)
        return SparseTables(
            initial=initial,
            action_noise=noise_kernel(A, self.noise),
            next_states=next_states,
            next_probs=next_probs,
            rewards=rewards,
        )

    def expected_returns(
        self, pi0: np.ndarray, pi1: np.ndarray, gamma: float = 1.0
    ) -> np.ndarray:
        """Exact expected discounted return of each player; see ``tables.expected_returns``.

        ``pi_i[o, a]`` (or ``pi_i[t, o, a]``) is player ``i``'s policy on its own view
        ``o`` of the state, shape ``(n_states, 4)``.
        """
        states = np.arange(self.n_states)
        return expected_returns(
            self.tables, pi0, pi1, states, self._swap, self.n_rounds, gamma
        )

    # --- batched simulator ------------------------------------------------------------

    def _sample_free_cell(
        self, rng: np.random.Generator, pos0: np.ndarray, pos1: np.ndarray
    ) -> np.ndarray:
        """A uniformly random free cell for each episode."""
        free = self._free_cells(pos0, pos1)
        pick = rng.integers(0, free.sum(axis=-1))  # which free cell, counting from 0
        return np.argmax(np.cumsum(free, axis=-1) > pick[:, None], axis=-1)

    def reset(
        self, *, seed: int | np.random.Generator | None, batch_size: int = 1
    ) -> np.ndarray:
        """Start ``batch_size`` episodes from random states (see ``_sparse_tables``).

        Args:
            seed: seed or generator for all the game's randomness: start states, new
                coins and execution noise. Required on the first reset; pass ``None``
                afterwards to keep drawing from the same generator.
            batch_size: number of episodes played in parallel.

        Returns:
            ``obs``, int array of shape ``(batch_size, 2)``: ``obs[b, i]`` is what
            player ``i`` observes in episode ``b``.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        elif self._rng is None:
            raise ValueError("the first reset needs a seed")
        rng = self._rng
        owner = rng.integers(0, 2, size=batch_size)
        pos0, pos1 = rng.integers(0, self.n_cells, size=(2, batch_size))
        coin = self._sample_free_cell(rng, pos0, pos1)
        self.state = self.pack(pos0, pos1, coin, owner, NOBODY, NOBODY)
        self.rounds_played = 0
        return self._observations(self.state)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, np.ndarray]]:
        """Play one step in every episode.

        Args:
            actions: intended moves, int array of shape ``(batch_size, 2)``.

        Returns:
            obs: ``(batch_size, 2)`` ints, each player's view of the new state.
            rewards: ``(batch_size, 2)`` floats.
            done: True once all ``n_rounds`` steps are played; then call ``reset``.
            info: ``executed``, the moves after noise, ``(batch_size, 2)``;
                ``takers``, whether each player took the coin, ``(batch_size, 2)``;
                ``coin_owner``, whose coin was on the board, ``(batch_size,)``.
        """
        state, rng = self.state, self._rng
        if state is None or rng is None:
            raise RuntimeError("call reset before step")
        if self.rounds_played == self.n_rounds:
            raise RuntimeError("the episodes are over; call reset")
        actions = np.asarray(actions)
        if actions.shape != (len(state), 2):
            raise ValueError(
                f"actions must have shape {(len(state), 2)}, got {actions.shape}"
            )
        if (
            not np.issubdtype(actions.dtype, np.integer)
            or actions.min() < 0
            or actions.max() >= N_ACTIONS
        ):
            raise ValueError(f"actions must be integers in [0, {N_ACTIONS})")

        # Execution noise: with probability `noise`, a uniformly random other move.
        slip = rng.random(actions.shape) < self.noise
        other = (actions + rng.integers(1, N_ACTIONS, size=actions.shape)) % N_ACTIONS
        executed = np.where(slip, other, actions)

        coin, coin_owner = self.unpack(state)[2:4]
        (pos0, pos1), takers, rewards, owner, (taker0, taker1) = self._outcome(
            state, executed[:, 0], executed[:, 1]
        )
        new_coin = self._sample_free_cell(rng, pos0, pos1)
        coin = np.where(takers.any(axis=-1), new_coin, coin)
        self.state = self.pack(pos0, pos1, coin, owner, taker0, taker1)
        self.rounds_played += 1
        done = self.rounds_played == self.n_rounds
        info = {"executed": executed, "takers": takers, "coin_owner": coin_owner}
        return self._observations(self.state), rewards, done, info

    def _observations(self, state: np.ndarray) -> np.ndarray:
        return np.stack([state, self._swap[state]], axis=1)
