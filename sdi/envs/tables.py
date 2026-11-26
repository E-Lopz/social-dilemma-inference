"""Exact tables of a two-player game in sparse, factored form.

The Coin Game uses this form because its dense tables would not fit in memory. The
IPD keeps its own dense tables; whether every game should also expose this form is an
open question for the inference workstream (see ``docs/decisions.md``).

The dynamics are split in two:

1. execution noise: player ``i`` intends ``a_i`` and executes ``e_i`` with probability
   ``K(e_i | a_i)``, independently for each player;
2. the game itself: from state ``s`` under the executed joint action ``(e0, e1)``, the
   next state is ``next_states[s, e0, e1, k]`` with probability
   ``next_probs[s, e0, e1, k]``, and the players are paid ``rewards[s, e0, e1, i]``.

So the transition over intended actions is

    P(s' | s, a0, a1) = Σ_{e0,e1} K(e0 | a0) K(e1 | a1) Σ_k next_probs[s, e0, e1, k] [next_states[s, e0, e1, k] = s']

Why sparse: from one state and executed joint action, a game reaches only a few next
states (the Coin Game: one, or up to one per coin respawn), so a dense
``P[s, a0, a1, s']`` would be almost all zeros, and too big for the Coin Game.
Why factored: folding the noise in would multiply the successors of each row by the
number of executed joint actions. Keeping ``K`` apart also keeps visible which
randomness is the noise and which is the game, which the exact and variational soft
Bellman backups treat differently (Levine 2018, Sec. 2.4 and 3).

Rewards follow the executed actions and are fixed before the random part of the next
state is drawn, so they are not indexed by ``k``.
"""

from dataclasses import dataclass

import numpy as np


def noise_kernel(n_actions: int, noise: float) -> np.ndarray:
    """``K[a, e]``: with probability ``noise``, a uniformly random action other than ``a``.

        K(e | a) = 1 - noise if e == a, else noise / (n_actions - 1)

    This is the action-error model of Kleiman-Weiner et al. (2025).
    """
    if n_actions < 2:
        raise ValueError(f"need at least 2 actions, got {n_actions}")
    if not 0.0 <= noise <= 1.0:
        raise ValueError(f"noise must be in [0, 1], got {noise}")
    off = noise / (n_actions - 1)
    return np.full((n_actions, n_actions), off) + (1.0 - noise - off) * np.eye(
        n_actions
    )


@dataclass(frozen=True, eq=False)
class SparseTables:
    """Exact model of a two-player game, in the factored form of the module docstring.

    Rows with fewer successors than ``n_successors`` are padded with entries of
    probability 0 whose next state is still a valid index, so indexing with
    ``next_states`` is always safe. Successors may repeat
    a next state; their probabilities add up. The arrays are read-only copies.

    Attributes:
        initial: ``(n_states,)``, distribution of the first state.
        action_noise: ``K[a, e]``, ``(n_actions, n_actions)``, probability of executing
            ``e`` when ``a`` is intended.
        next_states: ``(n_states, n_actions, n_actions, n_successors)`` ints.
        next_probs: same shape, floats; sums to 1 over the last axis.
        rewards: ``(n_states, n_actions, n_actions, 2)``, player ``i``'s payoff.
    """

    initial: np.ndarray
    action_noise: np.ndarray
    next_states: np.ndarray
    next_probs: np.ndarray
    rewards: np.ndarray

    def __post_init__(self) -> None:
        arrays = {
            "initial": np.array(self.initial, dtype=float),
            "action_noise": np.array(self.action_noise, dtype=float),
            "next_states": np.array(self.next_states, dtype=np.int64),
            "next_probs": np.array(self.next_probs, dtype=float),
            "rewards": np.array(self.rewards, dtype=float),
        }
        S = arrays["initial"].shape[0]
        n = arrays["action_noise"].shape[0]
        K = arrays["next_states"].shape[-1] if arrays["next_states"].ndim == 4 else 0
        expected = {
            "initial": (S,),
            "action_noise": (n, n),
            "next_states": (S, n, n, K),
            "next_probs": (S, n, n, K),
            "rewards": (S, n, n, 2),
        }
        for name, shape in expected.items():
            if arrays[name].shape != shape:
                raise ValueError(
                    f"{name} must have shape {shape}, got {arrays[name].shape}"
                )
        for name, axis in [("initial", None), ("action_noise", -1), ("next_probs", -1)]:
            p = arrays[name]
            if np.any(p < 0) or not np.allclose(p.sum(axis=axis), 1.0):
                raise ValueError(f"{name} must hold probability distributions")
        ns = arrays["next_states"]
        if ns.min() < 0 or ns.max() >= S:
            raise ValueError(f"next_states must be in [0, {S})")
        for name, array in arrays.items():
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @property
    def n_states(self) -> int:
        return self.initial.shape[0]

    @property
    def n_actions(self) -> int:
        return self.action_noise.shape[0]

    def executed_joint(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Distribution of the executed joint action in each state.

            q[s, e0, e1] = Σ_{a0,a1} p0[s, a0] p1[s, a1] K(e0 | a0) K(e1 | a1)

        Args:
            p0, p1: ``(n_states, n_actions)``, each player's intended-action
                distribution in each global state.
        """
        K = self.action_noise
        return np.einsum("sa,sb,ae,bf->sef", p0, p1, K, K)

    def push_forward(self, d: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Next-state distribution from state distribution ``d`` and executed joint ``q``:

        d'[s'] = Σ_{s,e0,e1,k} d[s] q[s, e0, e1] next_probs[s, e0, e1, k] [next_states[s, e0, e1, k] = s']
        """
        weights = d[:, None, None, None] * q[..., None] * self.next_probs
        return np.bincount(
            self.next_states.ravel(), weights=weights.ravel(), minlength=self.n_states
        )


def check_policy(
    pi: np.ndarray, n_rounds: int, n_obs: int, n_actions: int
) -> np.ndarray:
    """Check a policy and return it per round, shape ``(n_rounds, n_obs, n_actions)``.

    A stationary policy ``pi[o, a]`` is repeated for every round; a policy that
    changes with the round is given as ``pi[t, o, a]``.
    """
    pi = np.asarray(pi, dtype=float)
    given = pi.shape
    if pi.ndim == 2:
        pi = np.broadcast_to(pi, (n_rounds, *pi.shape))
    shape = (n_rounds, n_obs, n_actions)
    if pi.shape != shape:
        raise ValueError(f"policy must have shape {shape[1:]} or {shape}, got {given}")
    if np.any(pi < 0) or not np.allclose(pi.sum(axis=-1), 1.0):
        raise ValueError("each row of a policy must be a probability distribution")
    return pi


def expected_returns(
    tables: SparseTables,
    pi0: np.ndarray,
    pi1: np.ndarray,
    obs0: np.ndarray,
    obs1: np.ndarray,
    n_rounds: int,
    gamma: float = 1.0,
) -> np.ndarray:
    """Exact expected discounted return of each player under two observation policies.

    ``pi_i[t, o, a]`` (or a stationary ``pi_i[o, a]``) is player ``i``'s policy on its
    own observation ``o = obs_i[s]`` of global state ``s``; observations are numbered
    like states, from its own side. Under the policies the state
    is a Markov chain; propagating its distribution gives the returns:

        d_0 = initial,   d_{t+1} = push_forward(d_t, q_t),
        V_i = Σ_{t=0}^{n_rounds-1} γ^t Σ_{s,e0,e1} d_t[s] q_t[s, e0, e1] rewards[s, e0, e1, i]

    with ``q_t`` from ``executed_joint``. This is the memory-1 Markov chain used to
    analyse the IPD (Press and Dyson, 2012), in finite horizon and sparse form.

    Returns:
        Shape ``(2,)``: the expected return of player 0 and of player 1.
    """
    S, n = tables.n_states, tables.n_actions
    pi0, pi1 = (check_policy(pi, n_rounds, S, n) for pi in (pi0, pi1))
    d = tables.initial.copy()
    returns = np.zeros(2)
    for t in range(n_rounds):
        q = tables.executed_joint(pi0[t, obs0], pi1[t, obs1])
        returns += gamma**t * np.einsum("s,sef,sefi->i", d, q, tables.rewards)
        d = tables.push_forward(d, q)
    return returns
