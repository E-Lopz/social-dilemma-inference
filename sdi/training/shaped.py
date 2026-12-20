"""Training against a learning opponent from played episodes, with learned critics.

It reads the same ``LearningGame`` as the exact solver, but only at the states its episodes
visit: one iteration is

1. play episodes, with the opponent the estimator asks for (``sdi/agents/shaped.py``);
2. update the opponent's critic Q2, and from it the opponent's next policy,
   pi2' = softmax(rho phi + eta Q2);
3. update our critic Q1 against pi2', and for ``linear`` the critic W;
4. one Adam step on the policy, along the shaped signal.

Critics learn the value of *executed* moves by TD(0) with the expected next value,

    Q_i(x, e0, e1) <- r_i + gamma V_i(x'),    V_i(x') = sum pi pi2 K K Q_i (+ alpha H),

which needs no importance weights, whoever played the episode: both policies are known.

Policy and critics are tables (one row per state) or networks on the state's features.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from sdi.agents.shaped import (
    Estimator,
    PathValues,
    alignment,
    shaped_signal,
    switch_probabilities,
)
from sdi.inference.learning_game import LearningGame, softmax


@dataclass(frozen=True)
class ShapedConfig:
    """``hidden`` 0 is tables, else the width of the networks. ``critic_lr`` and
    ``critic_updates`` are only for networks: a table writes its target."""

    estimator: Estimator
    iterations: int
    batch_size: int
    lr: float
    hidden: int = 0
    critic_lr: float = 0.003
    critic_updates: int = 5


@dataclass(frozen=True, eq=False)
class Paths:
    """Episodes: ``x[b, t]`` for t = 0 .. T (the last is "over"), executed ``e[b, t, i]``."""

    x: np.ndarray
    e: np.ndarray


def play_paths(
    game: LearningGame, pi, old, new, switch: np.ndarray, batch: int, rng
) -> Paths:
    """Episodes against an opponent that plays ``new`` for j rounds and then ``old``.

    The policies are functions from an array of states to ``[b, a]``. The switch rounds
    are spread evenly over ``switch`` (stratified), not drawn one by one.
    """
    T, K = len(game.rounds), game.kernel
    u = (np.arange(batch) + rng.random()) / batch
    j = np.minimum(np.searchsorted(np.cumsum(switch), u, side="right"), T)
    x, e = np.zeros((batch, T + 1), dtype=int), np.zeros((batch, T, 2), dtype=int)
    for t in range(T):
        s = x[:, t]
        theirs = np.where((t < j)[:, None], new(s), old(s))
        for i, p in enumerate((pi(s) @ K, theirs @ K)):
            draw = (rng.random((batch, 1)) > np.cumsum(p, axis=1)).sum(axis=1)
            e[:, t, i] = np.minimum(draw, p.shape[1] - 1)
        x[:, t + 1] = game.next_state[s, e[:, t, 0], e[:, t, 1]]
    return Paths(x, e)


class _Table(nn.Module):
    def __init__(self, n_states: int, n_out: int) -> None:
        super().__init__()
        self.rows = nn.Parameter(torch.zeros(n_states, n_out, dtype=torch.float64))

    def forward(self, states: np.ndarray, features: np.ndarray) -> torch.Tensor:
        return self.rows[torch.as_tensor(states)]


class _Net(nn.Module):
    def __init__(self, n_features: int, hidden: int, n_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
            nn.Tanh(), nn.Linear(hidden, n_out),
        ).double()  # fmt: skip
        with torch.no_grad():  # start from the uniform policy and zero values
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, states: np.ndarray, features: np.ndarray) -> torch.Tensor:
        return self.net(torch.as_tensor(features[states]))


class ShapedLearner:
    """The sampled method. ``policy()`` is its table, for exact scoring."""

    def __init__(self, game: LearningGame, config: ShapedConfig, seed: int) -> None:
        self.game, self.config = game, config
        self.rng = np.random.default_rng(seed)
        self.switch = switch_probabilities(len(game.rounds), config.estimator)
        n = game.n_actions
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.actor = self._module(n)
            # Outputs: Q1, Q2 and W of each executed joint move.
            self.critics = [self._module(n * n) for _ in range(3)]
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), config.lr)
        self.critic_optimizers = [
            torch.optim.Adam(c.parameters(), config.critic_lr) for c in self.critics
        ]
        self._old_table = softmax(game.phi0)
        self._pi_table: np.ndarray | None = None

    def _module(self, n_out: int) -> nn.Module:
        if self.config.hidden == 0:
            return _Table(self.game.n_states, n_out)
        return _Net(self.game.features.shape[1], self.config.hidden, n_out)

    @torch.no_grad()
    def _pi(self, states: np.ndarray) -> np.ndarray:
        if self.config.hidden:
            return softmax(self.actor(states, self.game.features).numpy())
        if self._pi_table is None:  # fixed until the next Adam step
            self._pi_table = softmax(self.actor.rows.numpy())
        return self._pi_table[states]

    @torch.no_grad()
    def _q(self, i: int, states: np.ndarray) -> np.ndarray:
        """Critic i over intended moves, ``[x, a, b]``."""
        n, K = self.game.n_actions, self.game.kernel
        critic = self.critics[i]
        if self.config.hidden:
            q = critic(states, self.game.features).numpy().reshape(-1, n, n)
        else:
            q = critic.rows.numpy()[states].reshape(-1, n, n)
        return K @ q @ K.T

    def _old(self, states: np.ndarray) -> np.ndarray:
        return self._old_table[states]

    def _new(self, states: np.ndarray) -> np.ndarray:
        q2 = np.einsum("xa,xab->xb", self._pi(states), self._q(1, states))
        return softmax(self.game.rho * self.game.phi0[states] + self.game.eta * q2)

    def _values(self, states: np.ndarray) -> PathValues:
        q = np.stack([self._q(0, states), self._q(1, states)], axis=-1)
        pi, old, new = self._pi(states), self._old(states), self._new(states)
        return PathValues(pi, old, new, q, self._q(2, states))

    def _next_value(self, i: int, states: np.ndarray) -> np.ndarray:
        """V of critic i: 0 ours, 1 the opponent's, 2 the alignment still to come."""
        pi = self._pi(states)
        ours = i == 0 and self.config.estimator != "linear"
        theirs = self._new(states) if ours else self._old(states)
        value = (pi * (self._q(i, states) @ theirs[..., None])[..., 0]).sum(axis=1)
        if i == 0:
            value -= self.game.alpha * (pi * np.log(np.maximum(pi, 1e-300))).sum(axis=1)
        return value + alignment(self._values(states)) if i == 2 else value

    def _update_critic(self, i: int, paths: Paths) -> None:
        """TD(0) on every distinct (state, executed moves) of the episodes. Tables sweep
        the rounds backwards, so one pass carries a value all the way; networks take
        gradient steps, weighted by how often each was visited."""
        game, n, T = self.game, self.game.n_actions, len(self.game.rounds)
        cells = paths.x[:, :-1] * n * n + paths.e[..., 0] * n + paths.e[..., 1]

        def targets(cell: np.ndarray, over: bool | np.ndarray) -> np.ndarray:
            x, e0, e1 = cell // n**2, cell // n % n, cell % n
            r = game.rewards[x, e0, e1, i] if i < 2 else np.zeros(len(cell))
            y, value = game.next_state[x, e0, e1], np.zeros(len(cell))
            alive = y < game.n_states
            if alive.any():
                states, where = np.unique(y[alive], return_inverse=True)
                value[alive] = self._next_value(i, states)[where]
            return r + game.gamma * value

        if self.config.hidden == 0:
            rows = self.critics[i].rows.data
            for t in reversed(range(T)):
                cell = np.unique(cells[:, t])
                rows.view(-1)[torch.as_tensor(cell)] = torch.as_tensor(
                    targets(cell, t == T - 1)
                )
            return
        cell, count = np.unique(cells, return_counts=True)
        weight = torch.as_tensor(count / count.sum())
        for _ in range(self.config.critic_updates):
            goal = torch.as_tensor(targets(cell, False))
            states, where = np.unique(cell // n**2, return_inverse=True)
            out = self.critics[i](states, game.features)
            error = out[torch.as_tensor(where), torch.as_tensor(cell % n**2)] - goal
            self.critic_optimizers[i].zero_grad()
            (weight * error**2).sum().backward()
            self.critic_optimizers[i].step()

    def step(self) -> None:
        game, config = self.game, self.config
        new = self._new
        if config.hidden == 0:
            table = self._new(np.arange(game.n_states))
            new = table.__getitem__
        paths = play_paths(
            game, self._pi, self._old, new, self.switch, config.batch_size, self.rng
        )
        # Q2 first: the opponent's next policy, which Q1 is measured against, needs it.
        for i in (1, 0, 2) if config.estimator == "linear" else (1, 0):
            self._update_critic(i, paths)

        states, where = np.unique(paths.x[:, :-1], return_inverse=True)
        where = where.reshape(config.batch_size, -1)
        v = self._values(states)
        on_paths = PathValues(
            *(getattr(v, f)[where] for f in ("pi", "old", "new", "q", "w"))
        )
        signal = shaped_signal(
            on_paths, paths.e[..., 1], game.kernel, self.switch,
            alpha=game.alpha, eta=game.eta, estimator=config.estimator,
        )  # fmt: skip
        signal *= game.gamma ** np.arange(signal.shape[1])[:, None] / config.batch_size
        # Episodes that meet in a state add up there: the sampled N Q*.
        pooled = np.zeros_like(v.pi)
        np.add.at(pooled, where, signal)
        probs = self.actor(states, game.features).softmax(dim=-1)
        self.actor_optimizer.zero_grad()
        (-(probs * torch.as_tensor(pooled)).sum()).backward()
        self.actor_optimizer.step()
        self._pi_table = None

    def policy(self) -> np.ndarray:
        return self._pi(np.arange(self.game.n_states))


def train_shaped(
    game: LearningGame, config: ShapedConfig, seed: int, log_every: int = 100
) -> Iterator[tuple[int, ShapedLearner]]:
    """Train, yielding ``(iteration, learner)`` every ``log_every`` and at the end."""
    if len(game.weights) != 2 or game.weights[0] != 0.0:
        raise ValueError(
            "the sampled method covers one opponent update, weights (0, 1)"
        )
    learner = ShapedLearner(game, config, seed)
    for iteration in range(config.iterations):
        if iteration % log_every == 0:
            yield iteration, learner
        learner.step()
    yield config.iterations, learner
