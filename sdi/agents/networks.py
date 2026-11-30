"""Policy and critic networks for the learning agents.

Every policy has the same interface, so the learning code does not need to know which
kind it has:

    logits, state = policy(obs, state)

- ``obs``: L consecutive observations from each of B episodes, int64, shape ``(B, L)``.
- ``logits``: shape ``(B, L, A)``, one row of action logits per observation.
- ``state``: the policy's memory. Pass ``None`` at the start of an episode, then the
  state that the previous call returned.

Players act one observation at a time (``L = 1``), and training passes whole episodes
(``L = T``). Both give the same logits.

A critic maps whole episodes to values: ``critic(obs)`` has the same shape as ``obs``,
``(B, T)``. ``tabular_networks`` and ``gru_networks`` build both for one player.

The trained tables are read with ``F.embedding``, not ``table[obs]``. With several CPU
threads, the gradient of ``table[obs]`` adds numbers up in an order that changes from
run to run, so the same seed could give slightly different results.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sdi.envs import CoinGame, IteratedMatrixGame

Env = IteratedMatrixGame | CoinGame


# --- tabular ----------------------------------------------------------------------------


class TabularPolicy(nn.Module):
    """A table of logits with one row per observation, and no memory.

    In the matrix games this is a memory-1 policy, because the observation is last
    round's joint action.

    Args:
        n_obs: number of observations.
        n_actions: number of actions.
        init_std: standard deviation of the initial logits. 0 gives a uniform policy.
    """

    def __init__(self, n_obs: int, n_actions: int, init_std: float) -> None:
        super().__init__()
        self.table = nn.Parameter(init_std * torch.randn(n_obs, n_actions))

    def forward(self, obs: Tensor, state: None = None) -> tuple[Tensor, None]:
        return F.embedding(obs, self.table), None


class TabularCritic(nn.Module):
    """A table of values ``table[t, o]``, starting at 0.

    The round is an index because the games have a known last round, so the value of
    an observation depends on how many rounds are left.
    """

    def __init__(self, n_rounds: int, n_obs: int) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.zeros(n_rounds, n_obs))

    def forward(self, obs: Tensor) -> Tensor:
        n_obs = self.table.shape[1]
        rounds = torch.arange(obs.shape[1], device=obs.device)
        entries = self.table.reshape(-1, 1)  # entry (t, o) is at t * n_obs + o
        return F.embedding(rounds * n_obs + obs, entries).squeeze(-1)


def tabular_networks(env: Env, init_std: float) -> tuple[nn.Module, nn.Module]:
    """A tabular policy and critic for one player."""
    policy = TabularPolicy(env.n_states, env.n_actions, init_std)
    return policy, TabularCritic(env.n_rounds, env.n_states)


# --- recurrent --------------------------------------------------------------------------


class GRUNetwork(nn.Module):
    """A linear layer with ReLU, then a GRU, then a linear output layer.

        x_t = ReLU(W f(o_t) + b),    h_t = GRU(x_t, h_{t-1}),    h_{-1} = 0,
        output_t = V h_t + c,

    where ``f(o)`` is the feature vector of observation ``o``. The output depends on
    the whole history, through ``h_t``.

    This is POLA's network (Zhao et al., 2022) with one layer before the GRU: class
    ``RNN`` in ``jax_files/POLA_dice_jax.py`` of github.com/Silent-Zebra/POLA. Duque et
    al. (2024, arXiv:2406.14662v3, App. B.1) use a similar one, with the sizes in their
    Table 1.

    Args:
        features: ``f``, one row per observation, shape ``(n_obs, n_features)``. Not
            trained. See ``observation_features``.
        n_outputs: the number of actions for a policy, or 1 for a critic.
        hidden_size: width of the first layer and of the GRU.
    """

    features: Tensor

    def __init__(self, features: Tensor, n_outputs: int, hidden_size: int) -> None:
        super().__init__()
        # Not saved with the weights: it can always be rebuilt from the env.
        self.register_buffer("features", features, persistent=False)
        self.encoder = nn.Linear(features.shape[1], hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, n_outputs)

    def forward(
        self, obs: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        x = F.relu(self.encoder(self.features[obs]))
        x, state = self.gru(x, state)
        return self.head(x), state


class GRUCritic(nn.Module):
    """A ``GRUNetwork`` with one output. It shares no parameters with the policy."""

    def __init__(self, features: Tensor, hidden_size: int) -> None:
        super().__init__()
        self.network = GRUNetwork(features, 1, hidden_size)

    def forward(self, obs: Tensor) -> Tensor:
        values, _ = self.network(obs)
        return values.squeeze(-1)


def observation_features(env: Env) -> Tensor:
    """Network input for every observation, shape ``(env.n_states, n_features)``.

    The env's own ``encode``, flattened, if it has one (the Coin Game). Otherwise, one
    feature per observation (one-hot).
    """
    if isinstance(env, CoinGame):
        grids = env.encode(np.arange(env.n_states))
        return torch.from_numpy(grids).flatten(start_dim=1)
    return torch.eye(env.n_states)


def gru_networks(env: Env, hidden_size: int) -> tuple[nn.Module, nn.Module]:
    """A GRU policy and critic for one player."""
    features = observation_features(env)
    policy = GRUNetwork(features, env.n_actions, hidden_size)
    return policy, GRUCritic(features, hidden_size)
