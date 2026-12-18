"""Every history of a short two-action iterated game, numbered level by level.

A history of length ``t`` is the list of executed joint moves of rounds ``0 .. t-1``,
seen from one player's side ("ours"). Round ``k``'s joint move is the code

    j_k = 2 * own_k + other_k,   own_k, other_k in {0 = C, 1 = D},

so ``j = 0, 1, 2, 3`` is CC, CD, DC, DD (own move first). This is the env's own state
numbering minus one (``sdi.envs.iterated``: state ``1 + own * n + other``), so an agent
gets ``j`` from its observation as ``obs - 1``.

A history is numbered within its level ``t`` by reading its codes as a base-4 number,
first round most significant:

    index(j_0, ..., j_{t-1}) = sum_k j_k * 4^(t-1-k),

so the child of history ``i`` after joint move ``j`` is ``4 * i + j`` at level ``t + 1``,
and its parent is ``i // 4``. Level ``t`` has ``4^t`` histories; levels ``0 .. T`` have
``(4^(T+1) - 1) / 3`` in all (5,461 for T = 6).

Quantities on the tree are kept as one array per level, ``x[t]`` with leading axis
``4^t``. Nothing here depends on the payoffs or the noise.
"""

from functools import cached_property

import numpy as np

N_JOINT = 4  # joint moves per round in a two-action game
MAX_ROUNDS = 8  # 4^8 = 65,536 histories at the last level


class HistoryTree:
    """The histories of a ``n_rounds``-round two-action game, levels ``0 .. n_rounds``.

    Args:
        n_rounds: rounds per episode, 1 to ``MAX_ROUNDS``.

    Attributes:
        n_rounds: as above.
    """

    def __init__(self, n_rounds: int) -> None:
        if not 1 <= n_rounds <= MAX_ROUNDS:
            raise ValueError(f"n_rounds must be in [1, {MAX_ROUNDS}], got {n_rounds}")
        self.n_rounds = n_rounds

    @staticmethod
    def size(t: int) -> int:
        """Number of histories of length ``t``: ``4^t``."""
        return N_JOINT**t

    @property
    def n_nodes(self) -> int:
        """Histories of every length ``0 .. n_rounds``."""
        return sum(self.size(t) for t in range(self.n_rounds + 1))

    @cached_property
    def joints(self) -> list[np.ndarray]:
        """``joints[t][i, k]`` is round ``k``'s joint code in history ``i`` of level ``t``.

        Shape ``(4^t, t)``; level 0 has shape ``(1, 0)``.
        """
        levels = [np.zeros((1, 0), dtype=np.int64)]
        for t in range(1, self.n_rounds + 1):
            prev = levels[-1]
            # Children of history i are 4i + j: repeat each parent 4 times, append j.
            parents = np.repeat(prev, N_JOINT, axis=0)
            last = np.tile(np.arange(N_JOINT), self.size(t - 1))[:, None]
            levels.append(np.concatenate([parents, last], axis=1))
        for level in levels:
            level.flags.writeable = False
        return levels

    def own_moves(self, t: int) -> np.ndarray:
        """``own[i, k]``: our executed move in round ``k`` of history ``i``, shape ``(4^t, t)``."""
        return self.joints[t] >> 1

    def other_moves(self, t: int) -> np.ndarray:
        """``other[i, k]``: the other player's executed move, shape ``(4^t, t)``."""
        return self.joints[t] & 1

    def last_joint(self, t: int) -> np.ndarray:
        """Last round's joint code for every history of level ``t``, shape ``(4^t,)``.

        Level 0 has no last round: its single entry is ``-1``.
        """
        if t == 0:
            return np.array([-1])
        return self.joints[t][:, -1]

    @staticmethod
    def child(index: np.ndarray | int, joint: np.ndarray | int) -> np.ndarray:
        """Index at level ``t + 1`` of history ``index`` (level ``t``) followed by ``joint``."""
        return N_JOINT * np.asarray(index) + np.asarray(joint)

    @staticmethod
    def parent(index: np.ndarray | int) -> np.ndarray:
        """Index at level ``t - 1`` of the history without its last round."""
        return np.asarray(index) // N_JOINT

    @staticmethod
    def swap_joint(joint: np.ndarray | int) -> np.ndarray:
        """The same joint move seen from the other side: CD <-> DC, CC and DD stay."""
        joint = np.asarray(joint)
        return 2 * (joint & 1) + (joint >> 1)

    def swap(self, t: int) -> np.ndarray:
        """``swap[i]``: index of history ``i`` of level ``t`` as the other player sees it.

        It is its own inverse: ``swap[swap] == arange(4^t)``.
        """
        if t == 0:
            return np.zeros(1, dtype=np.int64)
        swapped = self.swap_joint(self.joints[t])
        powers = N_JOINT ** np.arange(t - 1, -1, -1)
        return swapped @ powers

    def index_of(self, joints: np.ndarray) -> np.ndarray:
        """Index of each history given as joint codes, ``joints[..., k]`` for round ``k``.

        Works on a batch: ``joints`` has shape ``(..., t)``, the result ``(...)``.
        """
        joints = np.asarray(joints, dtype=np.int64)
        t = joints.shape[-1]
        if t > self.n_rounds:
            raise ValueError(f"histories have at most {self.n_rounds} rounds, got {t}")
        if joints.size and (joints.min() < 0 or joints.max() >= N_JOINT):
            raise ValueError("joint codes must be in [0, 4)")
        powers = N_JOINT ** np.arange(t - 1, -1, -1)
        return joints @ powers
