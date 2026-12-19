"""The filter and the planner as one recurrent network, for games too large to enumerate.

``history_planner.Planner`` is exact: Bayes' rule over a list of types, then a soft
Bellman backup over a tree of histories. Both are sums that do not scale. Here each is
replaced by a function fitted to samples of the same graphical model
(``sdi.inference.type_world``), the step from dynamic programming to fitted value
iteration, taken once for each message of the model:

    forward    b_t(k) = p(k_t = k | s_0 .. s_t)        ->  belief head, a classifier
    backward   Q(h_t, a), soft Bellman                  ->  Q head, a regression

A GRU reads the observations one round at a time, as the env encodes them
(``Env.encode``, flattened): one-hot states in the matrix games, the board in the Coin
Game. Its hidden state stands for everything the
exact planner carries: the belief and every type's memory. The two heads read it.

``sdi/training/learned_planner.py`` has the two losses and why their minimisers are the
exact posterior and the exact soft value.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from sdi.envs import Env

MEMORIES = ("gru", "none")


class BeliefQNetwork(nn.Module):
    """Observations in, a belief over the opponent's type and soft Q-values out.

    Args:
        n_inputs: length of an encoded observation.
        n_actions, n_types: sizes of the game and of the list of types.
        n_rounds: rounds per game. The round is an input, because the game is finite:
            the last rounds are worth less than the first.
        hidden: width of the GRU and of the heads.
        memory: ``"gru"``, or ``"none"`` for a network that sees the current state and
            round only. In the matrix games that is a memory-1 policy: the ablation
            that shows what remembering buys.
        n_moves: how many moves the opponent has, for a third output that predicts its
            next one (``next_move``). 0 leaves it out.
    """

    def __init__(
        self,
        n_inputs: int,
        n_actions: int,
        n_types: int,
        n_rounds: int,
        *,
        hidden: int = 64,
        memory: str = "gru",
        n_moves: int = 0,
    ) -> None:
        super().__init__()
        if memory not in MEMORIES:
            raise ValueError(f"memory must be one of {MEMORIES}, got {memory!r}")
        self.sizes = dict(
            n_inputs=n_inputs,
            n_actions=n_actions,
            n_types=n_types,
            n_rounds=n_rounds,
            hidden=hidden,
            memory=memory,
            n_moves=n_moves,
        )
        self.n_rounds, self.memory = n_rounds, memory
        self.embed = nn.Sequential(nn.Linear(n_inputs + 1, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True) if memory == "gru" else None
        self.belief = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_types)
        )
        self.q = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
        )
        self.move = None
        if n_moves > 0:
            self.move = nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_moves)
            )

    def read(
        self, inputs: Tensor, first_round: int = 0, memory: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """What the network remembers after each observation, ``z[b, l]``, which every
        output reads, and the new memory. Arguments as ``forward``."""
        rounds = first_round + torch.arange(inputs.shape[1], device=inputs.device)
        when = (rounds / self.n_rounds).expand(len(inputs), -1)[..., None]
        z = self.embed(torch.cat([inputs, when], dim=-1))
        if self.gru is not None:
            z, memory = self.gru(z, memory)
        return z, memory

    def next_move(self, z: Tensor) -> Tensor:
        """``log p(x | h)[b, l, x]``: the opponent's next executed move, from ``read``."""
        if self.move is None:
            raise ValueError("this network has no next-move output (n_moves = 0)")
        return self.move(z).log_softmax(dim=-1)

    def forward(
        self, inputs: Tensor, first_round: int = 0, memory: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Read L consecutive observations of B games.

        Args:
            inputs: encoded observations, floats, shape (B, L, n_inputs).
            first_round: the round of ``inputs[:, 0]``.
            memory: the GRU's state after the rounds before; None at the start.

        Returns:
            ``log b[b, l, k]`` (normalised), ``Q[b, l, a]`` and the new memory.
        """
        z, memory = self.read(inputs, first_round, memory)
        return self.belief(z).log_softmax(dim=-1), self.q(z), memory


def soft_policy(q: Tensor, alpha: float) -> Tensor:
    """``pi(a | h) ∝ exp(Q(h, a) / alpha)``, the planner's policy."""
    return (q / alpha).softmax(dim=-1)


def save(network: BeliefQNetwork, path: Path, **settings) -> None:
    """Save a network with what is needed to play it (``alpha``, ...)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"sizes": network.sizes, "weights": network.state_dict(), **settings}, path
    )


def load(path: Path) -> tuple[BeliefQNetwork, dict]:
    """The network saved at ``path``, and its other settings."""
    saved = torch.load(path, weights_only=True)
    sizes = saved.pop("sizes")
    network = BeliefQNetwork(
        sizes.pop("n_inputs") if "n_inputs" in sizes else sizes.pop("n_states"),
        sizes.pop("n_actions"),
        sizes.pop("n_types"),
        sizes.pop("n_rounds"),
        **sizes,
    )
    network.load_state_dict(saved.pop("weights"))
    return network.eval(), saved


def flat_encoder(env: Env) -> Callable[[np.ndarray], np.ndarray]:
    """Observations of ``env`` as the network's inputs: ``env.encode``, flattened to
    one row per game."""
    return lambda obs: env.encode(np.asarray(obs)).reshape(len(obs), -1)


class LearnedPlannerAgent:
    """Plays a ``BeliefQNetwork`` (shared agent interface: ``reset``, ``act``).

    An observation is the state from the agent's own side, so it works in either seat.

    Args:
        network: the trained network.
        alpha: temperature of its policy, the one it was trained with.
        encode: observations to the network's inputs (``flat_encoder``).
    """

    def __init__(
        self,
        network: BeliefQNetwork,
        alpha: float,
        encode: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        self.network = network
        self.alpha = alpha
        self.encode = encode
        self._memory: Tensor | None = None
        self._round = 0
        self.log_belief: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        self._memory = None
        self._round = 0

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        inputs = torch.as_tensor(self.encode(obs), dtype=torch.float32)
        with torch.no_grad():
            log_belief, q, self._memory = self.network(
                inputs[:, None], self._round, self._memory
            )
        self._round += 1
        self.log_belief = log_belief[:, 0].numpy()
        policy = soft_policy(q[:, 0].double(), self.alpha).numpy()
        draws = rng.random((len(policy), 1))
        return (draws > policy.cumsum(axis=1)[:, :-1]).sum(axis=1)
