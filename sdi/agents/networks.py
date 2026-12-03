"""Policy and critic networks for the learning agents.

Every policy has the same interface, so the learning code does not need to know which
kind it has:

    logits, state = policy(inputs, state)

- ``inputs``: L consecutive observations from each of B episodes, in the form that the
  network needs, shape ``(B, L, ...)``. ``Networks.encode`` makes them.
- ``logits``: shape ``(B, L, A)``, one row of action logits per observation.
- ``state``: the policy's memory. Pass ``None`` at the start of an episode, then the
  state that the previous call returned.

Players act one observation at a time (``L = 1``), and training passes whole episodes
(``L = T``). Both give the same logits.

A critic maps whole episodes to values: ``critic(inputs)`` has shape ``(B, T)``.

``tabular_networks`` and ``gru_networks`` build everything that one player needs, and
``NETWORKS`` gives them by name.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from sdi.envs import Env, FiniteEnv


class Networks(NamedTuple):
    """One player's networks, and how it turns observations into their inputs.

    Attributes:
        policy, critic: the networks. They share no parameters.
        encode: turns the env's observations into the networks' inputs, as numpy
            arrays with the same leading axes.
    """

    policy: nn.Module
    critic: nn.Module
    encode: Callable[[np.ndarray], np.ndarray]


# --- tabular ----------------------------------------------------------------------------


class TabularPolicy(nn.Module):
    """A table of logits with one row per observation, and no memory.

    Its inputs are observation numbers. In the matrix games this is a memory-1 policy,
    because the observation is last round's joint action.

    Args:
        n_obs: number of observations.
        n_actions: number of actions.
        init_std: standard deviation of the initial logits. 0 gives a uniform policy.
    """

    def __init__(self, n_obs: int, n_actions: int, init_std: float) -> None:
        super().__init__()
        self.table = nn.Parameter(init_std * torch.randn(n_obs, n_actions))

    def forward(self, inputs: Tensor, state: None = None) -> tuple[Tensor, None]:
        return self.table[inputs], None


class TabularCritic(nn.Module):
    """A table of values ``table[t, o]``, starting at 0.

    Its inputs are observation numbers. The round is an index because the games have a
    known last round, so the value of an observation depends on how many rounds are
    left.
    """

    def __init__(self, n_rounds: int, n_obs: int) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.zeros(n_rounds, n_obs))

    def forward(self, inputs: Tensor) -> Tensor:
        rounds = torch.arange(inputs.shape[1], device=inputs.device)
        return self.table[rounds, inputs]


def tabular_networks(env: FiniteEnv, init_std: float) -> Networks:
    """A tabular policy and critic, which use the env's observation numbers."""
    return Networks(
        policy=TabularPolicy(env.n_states, env.n_actions, init_std),
        critic=TabularCritic(env.n_rounds, env.n_states),
        encode=_same,
    )


def _same(obs: np.ndarray) -> np.ndarray:
    return obs


# --- recurrent --------------------------------------------------------------------------


class GRUNetwork(nn.Module):
    """A linear layer with ReLU, then a GRU, then a linear output layer.

        x_t = ReLU(W i_t + b),    h_t = GRU(x_t, h_{t-1}),    h_{-1} = 0,
        output_t = V h_t + c,

    where ``i_t`` is the flattened input of round t. The output depends on the whole
    history, through ``h_t``.

    This is POLA's network (Zhao et al., 2022) with one layer before the GRU: class
    ``RNN`` in ``jax_files/POLA_dice_jax.py`` of github.com/Silent-Zebra/POLA. Duque et
    al. (2024, arXiv:2406.14662v3, App. B.1) use a similar one, with the sizes in their
    Table 1.

    Args:
        input_shape: shape of one input.
        n_outputs: the number of actions for a policy, or 1 for a critic.
        hidden_size: width of the first layer and of the GRU.
    """

    def __init__(
        self, input_shape: tuple[int, ...], n_outputs: int, hidden_size: int
    ) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Flatten(start_dim=2),
            nn.Linear(math.prod(input_shape), hidden_size),
            nn.ReLU(),
        )
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, n_outputs)

    def forward(
        self, inputs: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        x, state = self.gru(self.input_layer(inputs), state)
        return self.head(x), state


class GRUCritic(nn.Module):
    """A ``GRUNetwork`` with one output, the value, which also sees the round number.

    In round t, its input is the flattened observation with t appended, as in LOQA's
    critic (``qvalue_step`` in ``ipd.py`` of github.com/MiladInk/loqa @ ``32f50c9``).
    Duque et al. (2024, arXiv:2406.14662v3) use LOQA's settings for the IPD and the Coin
    Game (Tables 1 and 2), but don't describe their critic's inputs. The values of a
    game with a fixed number of rounds depend on how many are left, so the round number
    makes them easier to learn. The policy doesn't see it.
    """

    def __init__(self, input_shape: tuple[int, ...], hidden_size: int) -> None:
        super().__init__()
        self.network = GRUNetwork((math.prod(input_shape) + 1,), 1, hidden_size)

    def forward(self, inputs: Tensor) -> Tensor:
        observations = inputs.flatten(start_dim=2)
        batch_size, n_rounds, _ = observations.shape
        rounds = torch.arange(
            n_rounds, dtype=observations.dtype, device=observations.device
        )
        rounds = rounds.expand(batch_size, n_rounds)[..., None]
        values, _ = self.network(torch.cat([observations, rounds], dim=-1))
        return values.squeeze(-1)


def gru_networks(env: Env, hidden_size: int) -> Networks:
    """A GRU policy and critic, which use the env's encoded observations."""
    return Networks(
        policy=GRUNetwork(env.input_shape, env.n_actions, hidden_size),
        critic=GRUCritic(env.input_shape, hidden_size),
        encode=env.encode,
    )


# Every kind of networks, by the name that scripts and saved runs use for it: the
# <network> of <algorithm>_<network> (see sdi/training/README.md).
NETWORKS: dict[str, Callable[..., Networks]] = {
    "tabular": tabular_networks,
    "rnn": gru_networks,
}
