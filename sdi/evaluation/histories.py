"""Exact payoffs of two players that may react to the whole history.

A player is ``policy[t][h, a]``, its intended moves after every history, seen from its
own side and numbered as in ``sdi/inference/history_planner.py``. All histories are
added up, so there is no sampling and no seed. For short games only.
"""

from collections.abc import Sequence

import numpy as np

from sdi.agents.bayesian_tom import BayesianReciprocator
from sdi.envs import COOPERATE, IteratedMatrixGame
from sdi.inference.history_planner import last_states
from sdi.inference.opponent_models import noise_kernel


def other_side(n_actions: int, t: int) -> np.ndarray:
    """``h' = other_side[h]``: the number the other player gives to history h."""
    swap = np.arange(n_actions**2).reshape(n_actions, n_actions).T.ravel()
    out = np.zeros(1, dtype=int)
    for _ in range(t):
        out = (out[:, None] * n_actions**2 + swap).ravel()
    return out


def table_policy(env: IteratedMatrixGame, table: np.ndarray) -> list[np.ndarray]:
    """A memory-1 table ``pi[obs, a]`` after every history."""
    return [
        np.asarray(table)[last_states(env.n_actions, t)] for t in range(env.n_rounds)
    ]


def tom_policy(
    env: IteratedMatrixGame, agent: BayesianReciprocator
) -> list[np.ndarray]:
    """The ToM agent after every history, by showing it each one from the start."""
    joint = env.n_actions**2
    out = []
    for t in range(env.n_rounds):
        h = np.arange(joint**t)
        agent.reset(len(h))
        for i in range(t):
            agent.observe(1 + h // joint ** (t - 1 - i) % joint)
        out.append(agent.policy())
    return out


def play_exact(
    env: IteratedMatrixGame, ours: Sequence[np.ndarray], theirs: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Expected ``(payoffs[t, player], cooperation[t, player])`` in each round.

    With P_t(h) the probability of history h and K the action error of ``env``:

        P_{t+1}(h x) = P_t(h) (pi0 K)(x0 | h) (pi1 K)(x1 | h).

    Cooperation is the probability of intending to cooperate.
    """
    kernel = noise_kernel(env)
    reach = np.ones(1)
    payoffs, cooperation = np.zeros((2, env.n_rounds, 2))
    for t in range(env.n_rounds):
        p0, p1 = ours[t], theirs[t][other_side(env.n_actions, t)]
        both = np.einsum("h,hx,hy->hxy", reach, p0 @ kernel, p1 @ kernel)
        payoffs[t] = np.einsum("hxy,ixy->i", both, env.stage.payoffs)
        cooperation[t] = reach @ p0[:, COOPERATE], reach @ p1[:, COOPERATE]
        reach = both.ravel()
    return payoffs, cooperation
