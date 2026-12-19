"""The learned solver of the one model: belief and plan as one recurrent network.

``machine_planner.MachinePlanner`` keeps a belief over every opponent and looks ahead on a
tree. Both need the list of opponents and a small set of acts. Here a GRU reads what we
see, one observation at a time, and its state z_t stands for both the belief and the
memories. Three heads read it:

    q(z)[a]      soft value of each of our actions              (the plan)
    act(z)[a]    log-chance of each of our actions              (the policy, what it plays)
    next(z)[x]   log-chance of the opponent's next action       (the belief, as far as it
                                                                 shows in what it does)

It is told nothing hidden: no opponent's number, no name, no round count. How it learns is
in ``sdi/training/one_network.py``.
"""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import CoinGame


def _head(hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, out)
    )


class OneNetwork(nn.Module):
    """``n_inputs`` numbers in per step, ``n_actions`` values and predictions out.

    What a whole game is worth is much larger than what one action changes, so the values
    have two parts, each in its own unit (a dueling head, Wang et al. 2016):

        q(z)[a] = game_unit * level(z) + step_unit * edge(z)[a].

    Args:
        step_unit: the payoff range of the game.
        game_unit: for the level. Levels range over ``step_unit / (1 - gamma)``, but one
            training step then shakes them by more than actions differ, so we use
            ``step_unit / sqrt(1 - gamma)``.
    """

    def __init__(
        self,
        n_inputs: int,
        n_actions: int,
        hidden: int = 128,
        *,
        step_unit: float = 1.0,
        game_unit: float = 1.0,
    ) -> None:
        super().__init__()
        self.sizes = dict(
            n_inputs=n_inputs,
            n_actions=n_actions,
            hidden=hidden,
            step_unit=step_unit,
            game_unit=game_unit,
        )
        self.step_unit, self.game_unit = step_unit, game_unit
        self.embed = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.level, self.edge = _head(hidden, 1), _head(hidden, n_actions)
        self.next, self.act = _head(hidden, n_actions), _head(hidden, n_actions)

    def read(self, inputs: Tensor, memory: Tensor | None = None):
        """What the heads read after each of ``inputs[game, step]``: the memory next to
        what is seen now, so the memory need not hold the board. And the new memory."""
        now = self.embed(inputs)
        z, memory = self.gru(now, memory)
        return torch.cat([z, now], -1), memory

    def read_one(self, inputs: Tensor, memory: Tensor) -> Tensor:
        """``read`` for one more step of many games ``[n, ...]``: the same numbers, some
        20 times faster on a GPU."""
        now, g = self.embed(inputs), self.gru
        z = torch.gru_cell(
            now, memory, g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0
        )
        return torch.cat([z, now], -1)

    def values(self, read: Tensor) -> Tensor:
        """``q[..., a]`` from what ``read`` gives."""
        return self.game_unit * self.level(read) + self.step_unit * self.edge(read)

    def forward(
        self, inputs: Tensor, memory: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Read ``inputs[game, step]`` after ``memory``: ``log pi[game, step, a]``,
        ``log p[game, step, x]`` and the new memory."""
        read, memory = self.read(inputs, memory)
        policy, answer = self.act(read), self.next(read)
        return policy.log_softmax(-1), answer.log_softmax(-1), memory


def save(network: OneNetwork, path: Path, **settings) -> None:
    """Save a network with what is needed to play it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {k: v.cpu() for k, v in network.state_dict().items()}
    torch.save({"sizes": network.sizes, "weights": weights, **settings}, path)


def load(path: Path) -> tuple[OneNetwork, dict]:
    """The network saved at ``path``, and its other settings."""
    saved = torch.load(path, weights_only=True)
    network = OneNetwork(**saved.pop("sizes"))
    network.load_state_dict(saved.pop("weights"))
    return network.eval(), saved


class OneNetworkAgent:
    """Plays a ``OneNetwork`` in either seat.

    Args:
        views: ``views[obs]``, the network's input for every observation of the env.
    """

    def __init__(self, network: OneNetwork, views: Tensor) -> None:
        self.network, self.views = network, views

    def reset(self, batch_size: int) -> None:
        self.memory = None
        self.policy = self.log_next = None  # of the last step, for the comparisons

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        inputs = self.views[torch.as_tensor(obs)]
        with torch.no_grad():
            log_pi, log_next, self.memory = self.network(inputs[:, None], self.memory)
        self.log_next = log_next[:, 0].numpy()
        self.policy = log_pi[:, 0].double().softmax(-1).numpy()
        draws = rng.random((len(obs), 1))
        return (draws > self.policy.cumsum(axis=1)[:, :-1]).sum(axis=1)


class CoinOneNetworkAgent:
    """Plays a ``OneNetwork`` that was trained coin by coin (``CoinWorld``) on the board.
    It decides once per coin, like the exact agent, and walks the same walks."""

    def __init__(self, network: OneNetwork, game: CoinGame) -> None:
        self.network, self.game = network, game
        self.walks = np.stack([always_cooperate(game), always_defect(game)])
        self.views = torch.eye(network.sizes["n_inputs"])

    def reset(self, batch_size: int) -> None:
        self.memory = torch.zeros(batch_size, self.network.sizes["hidden"])
        self.plan = np.ones(batch_size, dtype=int)
        self.last = None

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        me, other, coin, owner, _, _ = self.game.unpack(np.asarray(obs))
        if self.last is None:
            new, seen = np.ones(len(obs), dtype=bool), 1 - owner
        else:
            was, whose = self.last
            we, they = me == was, other == was
            new, seen = we | they, np.where(whose == 1, 2 + we, 4 + they)
        self.last = coin, owner
        if new.any():
            with torch.no_grad():
                read = self.network.read_one(
                    self.views[torch.as_tensor(seen[new])], self.memory[new]
                )
                leaves = self.network.act(read).softmax(-1)[:, 0].numpy()
            self.memory[new] = read[:, : self.memory.shape[1]]
            takes = rng.random(len(leaves)) >= leaves
            self.plan[new] = np.where(owner[new] == 1, takes, 1)  # ours: go and get it
        moves = self.walks[self.plan, obs]
        draws = rng.random((len(obs), 1))
        return (draws > moves.cumsum(axis=1)[:, :-1]).sum(axis=1)
