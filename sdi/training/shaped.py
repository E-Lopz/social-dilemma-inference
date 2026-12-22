"""First-order training against a learning opponent, from played episodes.

It reads the same ``LearningGame`` as the exact solver, but only at the states its episodes
visit: one iteration is

1. play episodes against today's opponent;
2. update the critics: the opponent's Q2, our Q1, and W for the alignment still to come;
3. one Adam step on the policy, along the shaped signal (``sdi/agents/shaped.py``).

Critics learn the value of *executed* moves by TD(0) with the expected next value,

    Q_i(x, e0, e1) <- r_i + gamma V_i(x'),    V_i(x') = sum pi pi2 K K Q_i (+ alpha H),

which needs no importance weights, whoever played the episode: both policies are known, or
estimated.

**What we know of the opponent.** With ``opponent="estimated"`` the method sees only the moves
it played: pi2 is estimated from them (``OpponentModel``) and the estimate stands in for it
everywhere.

Still assumed known: the opponent's payoffs, its learning rule and eta, and that it plays every
episode of training with the same pi2. With ``opponent="given"`` pi2 itself is used:
less noise, for checks against the exact solver, but no real opponent shows it.

Policy and critics are tables (one row per state) or networks on the state's features.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import nn

from sdi.agents.shaped import PathValues, alignment, eq7_signal, shaped_signal
from sdi.inference.learning_game import LearningGame, softmax


@dataclass(frozen=True)
class ShapedConfig:
    """``hidden`` 0 is tables, else the width of the networks. ``critic_lr`` and
    ``critic_updates`` are only for networks: a table writes its target. ``opponent`` says
    whether pi2 is estimated from its moves or given (module docstring)."""

    iterations: int
    batch_size: int
    lr: float
    hidden: int = 0
    critic_lr: float = 0.003
    critic_updates: int = 5
    opponent: Literal["estimated", "given"] = "estimated"
    terms: Literal["all", "q2"] = "all"


@dataclass(frozen=True, eq=False)
class Paths:
    """Episodes: ``x[b, t]`` for t = 0 .. T (the last is "over"), executed ``e[b, t, i]``."""

    x: np.ndarray
    e: np.ndarray


def play_paths(game: LearningGame, pi, theirs, batch: int, rng) -> Paths:
    """Episodes of two policies, each a function from an array of states to ``[b, a]``."""
    T, K = len(game.rounds), game.kernel
    x, e = np.zeros((batch, T + 1), dtype=int), np.zeros((batch, T, 2), dtype=int)
    for t in range(T):
        s = x[:, t]
        for i, p in enumerate((pi(s) @ K, theirs(s) @ K)):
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


class OpponentModel:
    """The opponent's policy of today, estimated from the moves it played.

    It plays the same pi2 in all of training, so the counts n(x, e) of executed moves add up
    over iterations. A table takes their smoothed frequencies and undoes the action errors,

        pi2(. | x) = (n(x, .) + 1) / (n(x) + A) K^-1,

    which is uniform in states never seen. A network instead climbs the likelihood
    sum_{x, e} n(x, e) log (pi2 K)(e | x), and so carries over to states like the seen ones.
    """

    def __init__(self, game: LearningGame, module: nn.Module | None, lr: float) -> None:
        self.kernel, self.features, self.net = game.kernel, game.features, module
        self.counts = np.zeros((game.n_states, game.n_actions))
        if module is not None:
            self.optimizer = torch.optim.Adam(module.parameters(), lr)

    def observe(self, paths: Paths, updates: int) -> None:
        np.add.at(self.counts, (paths.x[:, :-1], paths.e[..., 1]), 1)
        if self.net is None:
            return
        states = np.flatnonzero(self.counts.sum(axis=1))
        weight = torch.as_tensor(self.counts[states] / self.counts.sum())
        for _ in range(updates):
            probs = self.net(states, self.features).softmax(dim=-1)
            executed = probs @ torch.as_tensor(self.kernel)
            self.optimizer.zero_grad()
            (-(weight * executed.log()).sum()).backward()
            self.optimizer.step()

    @torch.no_grad()
    def __call__(self, states: np.ndarray) -> np.ndarray:
        if self.net is not None:
            return softmax(self.net(states, self.features).numpy())
        seen = self.counts[states] + 1
        p = seen / seen.sum(axis=1, keepdims=True) @ np.linalg.inv(self.kernel)
        p = np.maximum(p, 1e-6)  # by chance a move can be rarer than its errors alone
        return p / p.sum(axis=1, keepdims=True)


class ShapedLearner:
    """The first-order method. ``policy()`` is its table, for exact scoring."""

    def __init__(self, game: LearningGame, config: ShapedConfig, seed: int) -> None:
        self.game, self.config = game, config
        self.rng = np.random.default_rng(seed)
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
        # The real opponent: with an estimated one, read only to play against it.
        self._real = softmax(game.phi0).__getitem__
        self.model = None
        if config.opponent == "estimated":
            with torch.random.fork_rng():
                torch.manual_seed(seed + 1)
                net = self._module(n) if config.hidden else None
            self.model = OpponentModel(game, net, config.critic_lr)
        self._old = self._real if self.model is None else self.model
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

    def _values(self, states: np.ndarray) -> PathValues:
        q = np.stack([self._q(0, states), self._q(1, states)], axis=-1)
        return PathValues(self._pi(states), self._old(states), q, self._q(2, states))

    def _next_value(self, i: int, states: np.ndarray) -> np.ndarray:
        """V of critic i: 0 ours, 1 the opponent's, 2 the alignment still to come."""
        pi = self._pi(states)
        value = (pi * (self._q(i, states) @ self._old(states)[..., None])[..., 0]).sum(
            axis=1
        )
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
        paths = play_paths(game, self._pi, self._real, config.batch_size, self.rng)
        if self.model is not None:
            self.model.observe(paths, config.critic_updates)
        for i in (1, 0, 2):  # W last: it is made of the other two
            self._update_critic(i, paths)

        states, where = np.unique(paths.x[:, :-1], return_inverse=True)
        where = where.reshape(config.batch_size, -1)
        v = self._values(states)
        on_paths = PathValues(v.pi[where], v.old[where], v.q[where], v.w[where])
        signal_fn = eq7_signal if config.terms == "q2" else shaped_signal
        signal = signal_fn(
            on_paths, paths.e[..., 1], game.kernel, alpha=game.alpha, eta=game.eta
        )
        signal *= game.gamma ** np.arange(signal.shape[1])[:, None] / config.batch_size
        # Episodes that meet in a state add up there.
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
    if len(game.weights) != 2 or game.weights[0] != 0.0 or game.rho != 1.0:
        raise ValueError(
            "first order covers one opponent update, weights (0, 1), with rho 1"
        )
    learner = ShapedLearner(game, config, seed)
    for iteration in range(config.iterations):
        if iteration % log_every == 0:
            yield iteration, learner
        learner.step()
    yield config.iterations, learner
