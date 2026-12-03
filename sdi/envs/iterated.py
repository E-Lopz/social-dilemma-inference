"""Repeated two-player matrix games, with last round's joint action as the state.

The state is what was played last round: ``START`` before the first round, then the
executed joint action ``(a0, a1)``, numbered ``1 + a0 * n + a1`` for a game with ``n``
actions. For the Prisoner's Dilemma that gives five states: START, CC, CD, DC, DD.

The game has two views:

- exact tables, ``transitions`` and ``rewards``, for exact inference and brute-force
  checks;
- a batched simulator, ``reset`` and ``step``, for sampled rollouts.
"""

import numpy as np

from sdi.envs.base import FiniteEnv
from sdi.envs.matrix_game import MatrixGame

START = 0


class IteratedMatrixGame(FiniteEnv):
    """A two-player matrix game repeated for a fixed number of rounds.

    Execution noise: with probability ``noise``, each player's executed action is a
    uniformly random action other than the intended one (with two actions, the
    action flips), independently for each player. Both players observe, and are paid
    for, the executed actions. This is the action-error model of Kleiman-Weiner et
    al. (2025).

    Each player observes the state from its own side, as (own action, other's
    action), so player 1's observation swaps CD and DC. One policy table
    ``pi[obs, action]`` then works in either seat.

    Args:
        stage: the game played every round.
        n_rounds: rounds per episode.
        noise: probability that a player's executed action differs from its
            intended one.

    Attributes:
        n_states: ``1 + n**2``, START plus one state per joint action.
        transitions: ``P[s, a0, a1, s']``, probability of next state ``s'`` when the
            players intend ``(a0, a1)`` in state ``s``. Shape
            ``(n_states, n, n, n_states)``.
        rewards: ``r[s, a0, a1, s', i]``, player ``i``'s payoff on that transition:
            the stage payoff of the executed joint action that ``s'`` records. Shape
            ``(n_states, n, n, n_states, 2)``.
        state: global state of each episode in the batch, set by ``reset``.
        rounds_played: rounds played so far in the current episodes.
    """

    def __init__(self, stage: MatrixGame, n_rounds: int, noise: float = 0.0) -> None:
        if n_rounds < 1:
            raise ValueError(f"n_rounds must be at least 1, got {n_rounds}")
        if not 0.0 <= noise <= 1.0:
            raise ValueError(f"noise must be in [0, 1], got {noise}")
        self.stage = stage
        self.n_rounds = n_rounds
        self.noise = noise

        n = stage.n_actions
        self.n_states = 1 + n * n
        a0, a1 = np.divmod(np.arange(n * n), n)  # joint action of states 1 .. n*n
        self._swap = np.concatenate([[START], 1 + a1 * n + a0])
        self.transitions = self._transition_table()
        self.rewards = self._reward_table()

        self._rng: np.random.Generator | None = None
        self.state: np.ndarray | None = None
        self.rounds_played = 0

    @property
    def n_actions(self) -> int:
        """Actions per player, the stage game's; every env has ``n_actions``."""
        return self.stage.n_actions

    # --- exact tables ---------------------------------------------------------------

    def _transition_table(self) -> np.ndarray:
        """``P[s, a0, a1, s']``, where ``s'`` records the executed joint action (e0, e1):

            P(s' | s, a0, a1) = K(e0 | a0) K(e1 | a1),
            K(e | a) = 1 - noise if e == a, else noise / (n - 1).

        It does not depend on ``s``: the same stage game is played every round. START
        is never re-entered, so its column is 0.
        """
        n = self.stage.n_actions
        off = self.noise / (n - 1)
        K = np.full((n, n), off) + (1.0 - self.noise - off) * np.eye(n)
        executed = np.einsum("ae,bf->abef", K, K).reshape(n, n, n * n)
        P = np.zeros((self.n_states, n, n, self.n_states))
        P[..., 1:] = executed  # broadcasts over s
        P.flags.writeable = False
        return P

    def _reward_table(self) -> np.ndarray:
        """``r[s, a0, a1, s', i] = u_i(s')``, the stage payoff of the joint action ``s'`` records.

        Only ``s'`` matters: payoffs follow the executed actions, not the intended ones.
        START is never reached, so its entry is 0.
        """
        n = self.stage.n_actions
        u = np.zeros((self.n_states, 2))
        u[1:] = self.stage.payoffs.reshape(2, n * n).T
        r = np.broadcast_to(u, (self.n_states, n, n, self.n_states, 2)).copy()
        r.flags.writeable = False
        return r

    def observe(self, state: np.ndarray | int, player: int) -> np.ndarray:
        """The global state(s) as ``player`` sees them: player 1 swaps CD and DC."""
        if player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player}")
        state = np.asarray(state)
        return state if player == 0 else self._swap[state]

    def expected_returns(
        self, pi0: np.ndarray, pi1: np.ndarray, gamma: float = 1.0
    ) -> np.ndarray:
        """Exact expected discounted return of each player under two memory-1 policies.

        ``pi_i[o, a]`` is the probability that player ``i`` plays ``a`` when it
        observes ``o`` (its own view, see ``observe``). A policy may also change with
        the round, ``pi_i[t, o, a]``, like the policy of a finite-horizon backup.
        Under the policies the state is a Markov chain, with round-``t`` transition
        matrix and expected rewards

            M_t[s, s']   = Σ_{a0,a1} π0_t(a0 | o0(s)) π1_t(a1 | o1(s)) P[s, a0, a1, s']
            rbar_t[s, i] = Σ_{a0,a1,s'} π0_t(a0 | o0(s)) π1_t(a1 | o1(s)) P[s, a0, a1, s'] r[s, a0, a1, s', i]

        and the returns follow by propagating the state distribution d_t:

            d_0 = δ_START,   d_{t+1} = d_t M_t,   V_i = Σ_{t=0}^{n_rounds-1} γ^t d_t · rbar_t[:, i].

        This is the finite-horizon version of the memory-1 Markov chain used to analyse
        the IPD (Press and Dyson, 2012; Foerster et al., 2018).

        Returns:
            Shape ``(2,)``: the expected return of player 0 and of player 1.
        """
        pi0 = self._check_policy(pi0)
        pi1 = self._check_policy(pi1)
        states = np.arange(self.n_states)
        o0, o1 = self.observe(states, 0), self.observe(states, 1)
        d = np.zeros(self.n_states)
        d[START] = 1.0
        returns = np.zeros(2)
        for t in range(self.n_rounds):
            # The policies can change with the round, so the chain does too.
            joint = pi0[t, o0][:, :, None] * pi1[t, o1][:, None, :]
            M = np.einsum("sab,sabt->st", joint, self.transitions)
            rbar = np.einsum(
                "sab,sabt,sabti->si", joint, self.transitions, self.rewards
            )
            returns += gamma**t * (d @ rbar)
            d = d @ M
        return returns

    def _check_policy(self, pi: np.ndarray) -> np.ndarray:
        """Check a policy and return it per round, shape ``(n_rounds, n_states, n)``.

        A stationary policy ``pi[o, a]`` is repeated for every round.
        """
        pi = np.asarray(pi, dtype=float)
        given = pi.shape
        if pi.ndim == 2:
            pi = np.broadcast_to(pi, (self.n_rounds, *pi.shape))
        shape = (self.n_rounds, self.n_states, self.stage.n_actions)
        if pi.shape != shape:
            raise ValueError(
                f"policy must have shape {shape[1:]} or {shape}, got {given}"
            )
        if np.any(pi < 0) or not np.allclose(pi.sum(axis=-1), 1.0):
            raise ValueError("each row of a policy must be a probability distribution")
        return pi

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (self.n_states,)

    def encode(self, obs: np.ndarray) -> np.ndarray:
        """One-hot observations, shape ``(*obs.shape, n_states)``."""
        return np.eye(self.n_states, dtype=np.float32)[obs]

    # --- batched simulator ----------------------------------------------------------

    def reset(
        self, *, seed: int | np.random.Generator | None, batch_size: int = 1
    ) -> np.ndarray:
        """Start ``batch_size`` episodes.

        Args:
            seed: seed or generator for the execution noise, the game's only
                randomness. Required on the first reset; pass ``None`` afterwards
                to keep drawing from the same generator, so each batch gets fresh
                noise.
            batch_size: number of episodes played in parallel.

        Returns:
            ``obs``, int array of shape ``(batch_size, 2)``: ``obs[b, i]`` is what
            player ``i`` observes in episode ``b`` (``START`` here).
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        elif self._rng is None:
            raise ValueError("the first reset needs a seed")
        self.state = np.full(batch_size, START)
        self.rounds_played = 0
        return self._observations(self.state)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, np.ndarray]]:
        """Play one round in every episode.

        Args:
            actions: intended actions, int array of shape ``(batch_size, 2)``.

        Returns:
            obs: ``(batch_size, 2)`` ints, each player's view of the new state.
            rewards: ``(batch_size, 2)`` floats, each player's payoff for the executed
                actions.
            done: True once all ``n_rounds`` rounds are played; then call ``reset``.
            info: ``{"executed": actions after noise, shape (batch_size, 2)}``.
        """
        state, rng = self.state, self._rng
        if state is None or rng is None:
            raise RuntimeError("call reset before step")
        if self.rounds_played == self.n_rounds:
            raise RuntimeError("the episodes are over; call reset")
        n = self.stage.n_actions
        actions = np.asarray(actions)
        if actions.shape != (len(state), 2):
            raise ValueError(
                f"actions must have shape {(len(state), 2)}, got {actions.shape}"
            )
        if (
            not np.issubdtype(actions.dtype, np.integer)
            or actions.min() < 0
            or actions.max() >= n
        ):
            raise ValueError(f"actions must be integers in [0, {n})")

        # Execution noise: with probability `noise`, a uniformly random other action.
        slip = rng.random(actions.shape) < self.noise
        other = (actions + rng.integers(1, n, size=actions.shape)) % n
        executed = np.where(slip, other, actions)

        e0, e1 = executed[:, 0], executed[:, 1]
        rewards = self.stage.payoffs[:, e0, e1].T
        self.state = 1 + e0 * n + e1
        self.rounds_played += 1
        done = self.rounds_played == self.n_rounds
        return self._observations(self.state), rewards, done, {"executed": executed}

    def _observations(self, state: np.ndarray) -> np.ndarray:
        return np.stack([state, self._swap[state]], axis=1)
