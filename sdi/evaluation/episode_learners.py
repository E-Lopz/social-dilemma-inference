"""Opponents that learn between episodes from the episodes they played.

The model's learner (``sdi/inference/learning_game.py``) takes phi <- phi + eta A2 with its
*exact* advantage against our exact policy, in every state, visited or not. No real opponent
can. These learn from a batch of N played episodes, with g_t = sum_{j >= t} gamma^(j-t) r2_j:

- ``Counting`` is the report's Appendix A (Eq. 60), on the model's own states:

      phi(x, b) += eta / N sum_n 1[x visited] (1[b_t = b] / pi2(b | x) - 1) g_t.

  Its mean step is eta P(x) A2(x, b): the model's, but rarely visited states hardly move.
- ``Reinforce`` is the textbook policy gradient on a memory-1 policy, which is the same in
  every round, so what it learns in one state carries over to others:

      theta(o, b) += eta / N sum_n sum_t 1[o_t = o] gamma^t (1[b_t = b] - pi2(b | o)) g_t.

  Its mean step is eta dV2/dtheta = eta sum_{x seen as o} w(x) pi2(b | x) A2(x, b).

Both learn from executed moves, so they are for games without action errors. ``learn`` runs
many independent copies of one learner at once.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from sdi.inference.learning_game import LearningGame, softmax

Kind = Literal["counting", "reinforce"]


@dataclass(frozen=True, eq=False)
class Learning:
    """``ours`` and ``theirs[copy, k]``: the mean payoff per round in batch k.
    ``discounted`` is our mean discounted total of an episode, which is what the shapers
    maximise. ``phi`` are the final parameters."""

    ours: np.ndarray
    theirs: np.ndarray
    discounted: np.ndarray
    phi: np.ndarray


def learn(
    game: LearningGame,
    pi: np.ndarray,
    kind: Kind,
    *,
    episodes: int,
    updates: int,
    copies: int,
    rng: np.random.Generator,
) -> Learning:
    """``copies`` learners against our fixed ``pi``: play ``episodes``, update, repeat.

    They play one batch more than they have updates, so the last update counts too.
    """
    if not np.allclose(game.kernel, np.eye(game.n_actions)):
        raise ValueError("the sampled learners are for games without action errors")
    T, A = len(game.rounds), game.n_actions
    # Which row of its parameters the learner reads in each state.
    row = np.arange(game.n_states) if kind == "counting" else game.last
    first = game.phi0 - np.log(np.exp(game.phi0).sum(axis=1, keepdims=True))
    start = np.zeros((row.max() + 1, A))
    start[row] = first
    if not np.allclose(start[row], first):
        raise ValueError("this opponent's first policy is not memory-1")
    phi = np.repeat(start[None], copies, axis=0)
    copy = np.arange(copies)[:, None]
    ours, theirs, discounted = np.zeros((3, copies, updates + 1))
    discount = game.gamma ** np.arange(T)
    for k in range(updates + 1):
        policy = softmax(phi)
        x = np.zeros((copies, episodes), dtype=int)
        rows, moves = np.zeros((2, T, copies, episodes), dtype=int)
        rewards = np.zeros((T, copies, episodes, 2))
        for t in range(T):
            rows[t] = row[x]
            a = _draw(pi[x], rng)
            moves[t] = _draw(policy[copy, rows[t]], rng)
            rewards[t] = game.rewards[x, a, moves[t]]
            x = game.next_state[x, a, moves[t]]
        ours[:, k], theirs[:, k] = rewards.mean(axis=(0, 2)).T
        discounted[:, k] = discount @ rewards[..., 0].mean(axis=2)
        if k == updates:
            break
        step, g = np.zeros_like(phi), np.zeros((copies, episodes))
        for t in reversed(range(T)):
            g = rewards[t, ..., 1] + game.gamma * g
            chance = policy[copy, rows[t]]
            played = np.arange(A) == moves[t][..., None]
            if kind == "counting":
                # Only the played move is divided, and its chance cannot be 0.
                score = np.where(played, 1 / np.where(played, chance, 1.0), 0.0) - 1
            else:
                score = game.gamma**t * (played - chance)
            np.add.at(step, (copy, rows[t]), score * g[..., None])
        phi = phi + game.eta / episodes * step
    if not np.isfinite(phi).all():
        raise FloatingPointError("the learner's parameters are no longer finite")
    return Learning(ours, theirs, discounted, phi)


def _draw(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    draw = (rng.random((*p.shape[:-1], 1)) > np.cumsum(p, axis=-1)).sum(axis=-1)
    return np.minimum(draw, p.shape[-1] - 1)
