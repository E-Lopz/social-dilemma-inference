"""Fixed memory-1 strategies and the agent that plays a fixed policy table.

A memory-1 strategy reacts to last round's joint action only. In a two-action iterated
matrix game (IPD, Iterated Stag Hunt) the env has 5 observations, seen from the player's
own side: START, CC, CD, DC, DD, where CD means "I cooperated, the other defected".
``memory_one`` builds such a table in the notation of Press & Dyson (2012). ``FixedAgent``
itself accepts any table ``pi[obs, action]``.
"""

import numpy as np


def memory_one(start: float, cc: float, cd: float, dc: float, dd: float) -> np.ndarray:
    """Memory-1 policy table from the probability of cooperating after each observation.

    Arguments are p_start (first move), p_cc, p_cd, p_dc, p_dd (Press & Dyson 2012).
    Returns ``pi[obs, action]`` of shape (5, 2) with ``pi[:, 0] = p`` (cooperate) and
    ``pi[:, 1] = 1 - p`` (defect). It is read-only, which guards against accidental
    writes.

    Raises:
        ValueError: if a probability is outside [0, 1].
    """
    p = np.array([start, cc, cd, dc, dd], dtype=float)
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError(f"probabilities must be in [0, 1], got {p.tolist()}")
    pi = np.stack([p, 1.0 - p], axis=1)
    pi.flags.writeable = False
    return pi


ALLC = memory_one(1, 1, 1, 1, 1)  # always cooperate
ALLD = memory_one(0, 0, 0, 0, 0)  # always defect
# Tit for tat: cooperate first, then copy the other's last action.
TFT = memory_one(1, 1, 0, 1, 0)
# Win-stay lose-shift (Pavlov): repeat own last action after CC or DC, switch after
# CD or DD.
WSLS = memory_one(1, 1, 0, 0, 1)
# Grim trigger: cooperate until anyone defects, then defect. Without noise this is
# "defect forever", because the state holds its own last action: after its first D it
# observes DC or DD. Under execution noise it can forgive: if its D is flipped to C
# and the other cooperates, it observes CC.
GRIM = memory_one(1, 1, 0, 0, 0)
RANDOM = memory_one(0.5, 0.5, 0.5, 0.5, 0.5)  # cooperate with probability 1/2
# Forgiver: like TFT, but cooperates again after mutual defection, so it can leave a
# run of mutual defection that an execution error started. As Forgiver in
# github.com/maxkw/evolution (agents.py).
FORGIVER = memory_one(1, 1, 0, 1, 1)


def gtft(generosity: float) -> np.ndarray:
    """Generous tit for tat: forgive a defection with probability ``generosity`` = q.

    ``memory_one(1, 1, q, 1, q)``; ``gtft(0)`` is TFT and ``gtft(1)`` is ALLC.
    """
    return memory_one(1, 1, generosity, 1, generosity)


def extortion(R: float, S: float, T: float, P: float, chi: float) -> np.ndarray:
    """Zero-determinant extortion strategy for a Prisoner's Dilemma (Press & Dyson 2012).

    Guarantee: against any opponent, in the long run (average payoff per round over
    infinitely many rounds), s_X - P = chi * (s_Y - P). It gets chi times the opponent's
    surplus over mutual defection; chi = 1 gives both players the same surplus.

    Press & Dyson (2012), Eq. 12, with u = (T - P) / (P - S):

        p_cc = 1 - phi * (chi - 1) * (R - P) / (P - S)
        p_cd = 1 - phi * (1 + chi * u)
        p_dc = phi * (chi + u)
        p_dd = 0

    These are probabilities for phi in (0, phi_max]. p_cd >= 0 gives
    phi <= (P - S) / ((P - S) + chi * (T - P)) (Eq. 13). p_dc <= 1 gives
    phi <= (P - S) / (chi * (P - S) + (T - P)). p_cc stays in [0, 1] for chi >= 1
    because R < T. So phi_max is the smaller of the two bounds, and at the midpoint
    phi = phi_max / 2 the binding probability (p_cd, or p_dc when T - P < P - S) is
    exactly 1/2. The second bound is our addition, for PDs with T + S < 2P; it never
    binds when T - P >= P - S, as in every donation game, where phi_max is Eq. 13.
    As ``ZDAgent`` in github.com/maxkw/evolution (agents.py), phi is set to the
    midpoint of the range and the first move is D. That code only handles donation-game
    payoffs (R = b - c, S = -c, T = b, P = 0); this version takes any PD payoffs.

    Args:
        R, S, T, P: reward, sucker, temptation, punishment payoffs, T > R > P > S.
        chi: extortion factor, >= 1.

    Returns:
        ``memory_one(0, p_cc, p_cd, p_dc, 0)``.

    Raises:
        ValueError: if the payoffs are not T > R > P > S, or chi < 1.
    """
    if not T > R > P > S:
        raise ValueError(
            f"extortion needs T > R > P > S, got R={R}, S={S}, T={T}, P={P}"
        )
    if chi < 1:
        raise ValueError(
            f"chi must be >= 1, got {chi}; below 1 the formula gives probabilities "
            "outside [0, 1]"
        )
    phi_max = (P - S) / max((P - S) + chi * (T - P), chi * (P - S) + (T - P))
    phi = phi_max / 2
    p_cc = 1 - phi * (chi - 1) * (R - P) / (P - S)
    p_cd = 1 - phi * (1 + chi * (T - P) / (P - S))
    p_dc = phi * (chi + (T - P) / (P - S))
    return memory_one(0, p_cc, p_cd, p_dc, 0)


class FixedAgent:
    """An agent that plays a fixed policy table. First implementation of the shared agent interface.

    The interface, one agent per seat:

    - the env's observation for a seat is already from the agent's own side, so one
      table works in either seat;
    - ``reset(batch_size)`` starts ``batch_size`` new episodes. Stateful agents (e.g. a
      Bayesian theory-of-mind agent that updates a belief each round from the observed
      joint actions) clear their memory here; ``FixedAgent`` has none. For stateful
      agents the batch passed to ``act`` must match the ``batch_size`` given to ``reset``;
    - ``act(obs, rng)`` returns one action per episode. All randomness comes from the
      passed ``numpy.random.Generator`` (no hidden randomness).

    Args:
        table: policy ``pi[obs, action]``, shape (n_obs >= 1, n_actions >= 2),
            non-negative, rows summing to 1 (renormalised to sum exactly to 1).

    Attributes:
        table: read-only float copy of the policy (the flag guards against accidental
            writes, it is not a hard guarantee).
    """

    def __init__(self, table: np.ndarray):
        table = np.array(table, dtype=float)
        if table.ndim != 2 or table.shape[0] < 1 or table.shape[1] < 2:
            raise ValueError(
                f"table must have shape (n_obs >= 1, n_actions >= 2), got {table.shape}"
            )
        if np.any(table < 0) or not np.allclose(table.sum(axis=1), 1.0):
            raise ValueError("table rows must be non-negative and sum to 1")
        table = table / table.sum(axis=1, keepdims=True)
        table.flags.writeable = False
        self.table = table

    @property
    def n_actions(self) -> int:
        return self.table.shape[1]

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` new episodes. A fixed policy has no memory to clear."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample one action per episode by inverse CDF.

        With ``u ~ U[0, 1)`` per episode and ``cum = cumsum(pi[obs], axis=-1)``,

            action = #{k < n_actions - 1 : u >= cum[k]}.

        Only the first n_actions - 1 cumulative sums are compared, so the result is
        always in [0, n_actions - 1] whatever the round-off in the last one. Using
        ``>=`` makes deterministic rows exact: for [1, 0] the compared cum is [1] and
        u < 1, so action 0; for [0, 1] it is [0] and u >= 0, so action 1.

        Args:
            obs: integer array of shape (B,), values in [0, n_obs).
            rng: source of randomness.

        Returns:
            int array of shape (B,).
        """
        obs = np.asarray(obs)
        if obs.ndim != 1 or not np.issubdtype(obs.dtype, np.integer):
            raise ValueError(
                f"obs must be a 1-D integer array, got shape {obs.shape}, dtype {obs.dtype}"
            )
        if np.any((obs < 0) | (obs >= self.table.shape[0])):
            raise ValueError(f"obs values must be in [0, {self.table.shape[0]})")
        u = rng.random(obs.shape[0])
        cum = np.cumsum(self.table[obs], axis=-1)[:, :-1]
        return (u[:, None] >= cum).sum(axis=-1)
