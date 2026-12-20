"""The Bayesian Reciprocator with no named strategies in its model.

``SymmetricGameBeliefs`` (``bayesian_tom.py``) reasons about "a reciprocator like me" and
a list of named memory-1 strategies. Here the list is generated: every automaton of up to
a few nodes (``sdi.inference.automaton_types``). Nothing else in the model changes: the
same prior on the reciprocator, the same update (Kleiman-Weiner et al. 2025, Eq. 3) and
the same rule for what a reciprocator does.

A machine in seat k has a node that moves on the other player's executed move,

    intended move  b = out[n],      n' = nxt[n, executed move of the other player],

so the beliefs now also remember a node per player and machine. The nodes depend only on
moves both players saw, as the evidence does.

``MachineReciprocatorType`` is that model as an opponent type, as ``ReciprocatorType``
(``tom_type.py``) is for the named one.
"""

from collections.abc import Sequence

import numpy as np

from sdi.agents.bayesian_tom import SymmetricGameBeliefs
from sdi.envs import IteratedMatrixGame, MatrixGame
from sdi.inference.opponent_models import executed_moves, noise_kernel


class MachineGameBeliefs(SymmetricGameBeliefs):
    """``SymmetricGameBeliefs`` whose strategies are automata.

    Args:
        outs, nexts: the machines, as ``automaton_types.machines`` returns them.
        game, noise, prior: as ``SymmetricGameBeliefs``.
        weights: how the machines share ``1 - prior``; equal shares if left out, as the
            named strategies have.
    """

    def __init__(
        self,
        outs: Sequence[np.ndarray],
        nexts: Sequence[np.ndarray],
        *,
        game: MatrixGame,
        noise: float,
        prior: float,
        weights: np.ndarray | None = None,
    ) -> None:
        payoffs = np.asarray(game.payoffs, dtype=float)
        if payoffs.shape != (2, 2, 2) or not np.array_equal(payoffs[1], payoffs[0].T):
            raise ValueError("need a symmetric two-action game")
        if not 0.0 < noise < 0.5:
            raise ValueError(f"noise must be in (0, 0.5), got {noise}")
        if not 0.0 < prior < 1.0:
            raise ValueError(f"prior must be in (0, 1), got {prior}")
        if not outs:
            raise ValueError("need at least one machine besides the reciprocator")
        self._own = payoffs[0]
        self.noise = noise
        m, size = len(outs), max(len(o) for o in outs)
        self._out = np.zeros((m, size), dtype=int)
        self._nxt = np.zeros((m, size, 2), dtype=int)
        for i, (out, nxt) in enumerate(zip(outs, nexts, strict=True)):
            self._out[i, : len(out)] = out
            self._nxt[i, : len(out)] = nxt
        share = np.full(m, 1 / m) if weights is None else np.asarray(weights, float)
        share = share / share.sum()
        self.type_names = ("reciprocator", *(f"machine{i}" for i in range(m)))
        self._log_prior = np.log(np.concatenate([[prior], (1 - prior) * share]))
        self._machine = np.arange(m)
        self._last: np.ndarray | None = None
        self._log_lik: np.ndarray | None = None
        self._nodes: np.ndarray | None = None  # [game, player, machine]

    def reset(self, batch_size: int = 1) -> None:
        super().reset(batch_size)
        self._nodes = np.zeros((batch_size, 2, len(self._machine)), dtype=int)

    @property
    def nodes(self) -> np.ndarray:
        """``n[game, player, machine]``: the node each machine would be in (a copy)."""
        if self._nodes is None:
            raise RuntimeError("call reset first")
        return self._nodes.copy()

    def resume_machines(
        self, last: np.ndarray, evidence: np.ndarray, nodes: np.ndarray
    ) -> None:
        """``resume``, with the machines' nodes at that point."""
        self.resume(last, evidence)
        self._nodes = np.array(nodes, dtype=int)

    def _strategy_intentions(self, player: int) -> np.ndarray:
        """``pi[game, machine, action]``: what each machine in seat ``player`` intends."""
        if self._nodes is None:
            raise RuntimeError("call reset first")
        intends = self._out[self._machine, self._nodes[:, player]]  # [game, machine]
        return np.eye(2)[intends]

    def update(self, executed: np.ndarray) -> None:
        """Condition on one round, then move every machine on the other's move."""
        nodes = self._nodes
        if nodes is None:
            raise RuntimeError("call reset first")
        super().update(executed)  # judged with the nodes from before the round
        executed = np.asarray(executed)
        self._nodes = np.stack(
            [
                self._nxt[self._machine, nodes[:, k], executed[:, 1 - k, None]]
                for k in (0, 1)
            ],
            axis=1,
        )

    def update_one(self, player: int, executed: np.ndarray) -> None:
        raise NotImplementedError("machines are for simultaneous rounds only")


class MachineReciprocatorType:
    """``MachineGameBeliefs`` in the opponent's seat, as an ``OpponentType``.

    Its memory is ``[game, player, 1 + 2 M]`` for M machines: the evidence for each of
    the 1 + M types, then the node of each machine (``ReciprocatorType`` with the nodes
    added). Player 0 is us.

    Args:
        env: the iterated game. Its noise is the opponent's action error.
        beliefs: the model the opponent uses. Only used for its rules.
    """

    def __init__(self, env: IteratedMatrixGame, beliefs: MachineGameBeliefs) -> None:
        if env.n_actions != 2:
            raise ValueError("the reciprocator needs a game with two actions")
        self._beliefs = beliefs
        self._kernel = noise_kernel(env)
        self._moves = np.stack(executed_moves(env), axis=1)  # [state, player]
        self._types = len(beliefs.type_names)

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, 2, 2 * self._types - 1))

    def _load(self, memory: np.ndarray, state: np.ndarray) -> None:
        self._beliefs.resume_machines(
            self._moves[state], memory[..., : self._types], memory[..., self._types :]
        )

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        self._load(memory, state)
        return self._beliefs.reciprocator_policy(1) @ self._kernel

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        self._load(memory, state)
        self._beliefs.update(self._moves[next_state])
        return np.concatenate([self._beliefs.evidence, self._beliefs.nodes], axis=-1)
