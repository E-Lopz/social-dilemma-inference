"""The one model as a simulator: games against opponents drawn from ``Machines``.

The exact solver sums over the opponents; the network meets them one at a time, drawn from
the same prior, with the same hazard and the same errors. So both solve the same problem.
Everything is in torch, so thousands of games run at once on a GPU.

- ``RoundWorld``: matrix games. One step is one round.
- ``BoardWorld``: the Coin Game. One step is one move. The opponent chooses its act
  (leave our coin or go for it) when our coin appears and walks with that behaviour's move
  table until someone has the coin. Its memory moves when a coin is taken.

Our own seat also has a drawn machine, which plays only when asked (``suggest``). Games
that it plays show the network relationships that its own policy would never reach.

Both give observations as the env numbers them, from our side, and ``views[obs]``, the
network's input for each.
"""

from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import CoinGame, Env, IteratedMatrixGame
from sdi.envs.coin_game import MOVES
from sdi.envs.tables import noise_kernel
from sdi.inference.board_world import egocentric
from sdi.inference.machines import Machines
from sdi.inference.round_game import RoundGame, kind_actions


def views(env: Env) -> np.ndarray:
    """``views[obs]``: what the network sees for each observation. Matrix games: one-hot.
    The Coin Game: the board from our own cell (``egocentric``) and, one-hot, who took the
    last coin of each colour. That is what the round was: without it the network first has
    to learn to read robberies from two boards in a row."""
    if isinstance(env, CoinGame):
        obs = np.arange(env.n_states)
        who, *takers = np.eye(3, dtype=np.float32), *env.unpack(obs)[4:]
        return np.concatenate([egocentric(env, obs), *(who[t] for t in takers)], 1)
    return np.eye(1 + env.n_actions**2, dtype=np.float32)


class World(Protocol):
    """Games against drawn opponents.

    Attributes:
        n_actions: how many actions each player has.
        gamma: chance per step that the game goes on.
        payoff_range: best minus worst payoff of one step.
        views: ``views[obs]``, the network's input.
        errors: ``errors[a, x]``, chance that action a comes out as x.
    """

    n_actions: int
    gamma: float
    payoff_range: float
    views: Tensor
    errors: Tensor

    def ahead(
        self, obs: Tensor, x0: Tensor, x1: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The rules of the game, if the executed actions are ``x0[n]`` (ours) and
        ``x1[n]``: every observation that can come next ``[n, c]``, its chance ``[n, c]``,
        and our payoff ``[n]``."""
        ...

    def reset(self, batch: int) -> Tensor: ...

    def suggest(self) -> tuple[Tensor, Tensor]:
        """What the machine in our seat does now, and its chances ``[game, action]``.
        Ask at most once per step."""
        ...

    def step(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Our intended actions in; the next observation, our payoff and the opponent's
        executed action out."""
        ...


class _Crowd:
    """Drawn machines, one per game: which one (k) and its memory (m)."""

    def __init__(
        self, machines: Machines, hazard: float, device: str, generator: torch.Generator
    ) -> None:
        def put(x: np.ndarray) -> Tensor:
            kind = torch.float32 if x.dtype.kind == "f" else torch.long
            return torch.as_tensor(x, dtype=kind, device=device)

        self.prior, self.start = put(machines.prior), put(machines.start)
        self.kind = put(machines.kind)
        self.after_us = put(machines.after_us)
        self.after_them = put(machines.after_them)
        self.hazard, self.generator = hazard, generator

    def uniform(self, *shape: int) -> Tensor:
        return torch.rand(shape, generator=self.generator, device=self.generator.device)

    def draw(self, batch: int) -> Tensor:
        return torch.multinomial(
            self.prior, batch, replacement=True, generator=self.generator
        )

    def reset(self, batch: int) -> None:
        self.k = self.draw(batch)
        self.m = self.start[self.k]

    def choose(self) -> Tensor:
        """The act each means now: 0 kind, 1 unkind."""
        chance = self.kind[self.k, self.m]
        return (self.uniform(len(chance)) >= chance).long()

    def hear_other(self, x0: Tensor, where: Tensor) -> None:
        self.m = torch.where(where, self.after_us[self.k, self.m, x0], self.m)

    def hear_itself(self, x0: Tensor, x1: Tensor, where: Tensor) -> None:
        """The round ends: its memory moves, and some opponents leave."""
        m = self.after_them[self.k, self.m, x0, x1]
        new = self.draw(len(m))
        leaves = self.uniform(len(m)) < self.hazard
        self.k = torch.where(where & leaves, new, self.k)
        m = torch.where(leaves, self.start[new], m)
        self.m = torch.where(where, m, self.m)


class RoundWorld:
    """A two-action matrix game against ``machines`` (module docstring)."""

    def __init__(
        self,
        env: IteratedMatrixGame,
        game: RoundGame,
        machines: Machines,
        hazard: float,
        *,
        device: str,
        seed: int,
    ) -> None:
        generator = torch.Generator(device).manual_seed(seed)
        self.them = _Crowd(machines, hazard, device, generator)
        self.us = _Crowd(machines, hazard, device, generator)
        self.n_actions, self.gamma = 2, game.gamma
        self.payoff_range = game.payoff_range
        self.views = torch.as_tensor(views(env), device=device)
        self.error = float(game.executed[0, 1])
        self.action = torch.as_tensor(kind_actions(env), device=device)  # [act]
        self.ours = torch.as_tensor(game.ours, dtype=torch.float32, device=device)
        self.errors = torch.as_tensor(
            noise_kernel(2, self.error), dtype=torch.float32, device=device
        )

    def ahead(
        self, obs: Tensor, x0: Tensor, x1: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        paid = self.ours[self.action[x0], self.action[x1]]
        return (1 + 2 * x0 + x1)[:, None], torch.ones_like(paid)[:, None], paid

    def reset(self, batch: int) -> Tensor:
        self.them.reset(batch)
        self.us.reset(batch)
        return torch.zeros_like(self.them.k)

    def suggest(self) -> tuple[Tensor, Tensor]:
        kind = self.us.kind[self.us.k, self.us.m]
        chance = torch.stack([kind, 1 - kind], -1)[:, self.action]
        return self.action[self.us.choose()], chance

    def step(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        ours = self.action[actions]  # with two actions the map is its own inverse
        them = self.them.choose()
        slips = self.them.uniform(len(ours), 2) < self.error
        x0, x1 = ours ^ slips[:, 0].long(), them ^ slips[:, 1].long()
        everywhere = torch.ones_like(slips[:, 0])
        self.them.hear_other(x0, everywhere)
        self.them.hear_itself(x0, x1, everywhere)
        self.us.hear_other(x1, everywhere)
        self.us.hear_itself(x1, x0, everywhere)
        a0, a1 = self.action[x0], self.action[x1]
        return 1 + 2 * a0 + a1, self.ours[x0, x1], a1


class BoardWorld:
    """The Coin Game against ``machines`` (module docstring)."""

    def __init__(
        self,
        env: CoinGame,
        machines: Machines,
        hazard: float,
        *,
        noise: float,
        device: str,
        seed: int,
    ) -> None:
        generator = torch.Generator(device).manual_seed(seed)
        self.them = _Crowd(machines, hazard, device, generator)
        self.us = _Crowd(machines, hazard, device, generator)
        self.env, self.noise, self.device = env, noise, device
        self.n_actions, self.gamma = env.n_actions, 1 - 1 / env.n_rounds
        self.payoff_range = 1 + env.penalty
        self.views = torch.as_tensor(views(env), device=device)
        tables = np.stack([always_cooperate(env), always_defect(env)])
        self.walks = torch.as_tensor(tables, dtype=torch.float32, device=device)
        row, col = np.divmod(np.arange(env.n_cells), env.width)
        lands = ((row[:, None] + MOVES[:, 0]) % env.height) * env.width + (
            (col[:, None] + MOVES[:, 1]) % env.width
        )
        self.lands = torch.as_tensor(lands, device=device)  # [cell, move]
        self.errors = torch.as_tensor(
            noise_kernel(env.n_actions, noise), dtype=torch.float32, device=device
        )

    def _pack(
        self, me: Tensor, other: Tensor, coin: Tensor, owner: Tensor, last: Tensor
    ) -> Tensor:
        """``CoinGame.pack``, with ``last = 3 taker0 + taker1``."""
        cells = self.env.n_cells
        return (((me * cells + other) * cells + coin) * 2 + owner) * 9 + last

    def _last(
        self, p0: Tensor, p1: Tensor, coin: Tensor, owner: Tensor, last: Tensor
    ) -> Tensor:
        """The last takers after both moved: 1 is us, 2 the other. A coin that its owner
        and the other reach together counts as robbed, as in ``CoinGame``."""
        ours = 3 * (1 + (p1 == coin).long()) + last % 3
        theirs = 3 * (last // 3) + 2 - (p0 == coin).long()
        now = torch.where(owner == 0, ours, theirs)
        return torch.where((p0 == coin) | (p1 == coin), now, last)

    def _taken(
        self, p0: Tensor, p1: Tensor, coin: Tensor, owner: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Whether someone took the coin when both moved there, and our payoff."""
        we, they = p0 == coin, p1 == coin
        robbed = (owner == 0) & they
        return we | they, we.float() - self.env.penalty * robbed.float()

    def ahead(
        self, obs: Tensor, x0: Tensor, x1: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """A coin that is taken comes back on any free cell, each with the same chance."""
        cells, x = self.env.n_cells, obs // 9
        owner, coin, last = x % 2, x // 2 % cells, obs % 9
        p1, p0 = x // (2 * cells) % cells, x // (2 * cells**2)
        p0, p1 = self.lands[p0, x0], self.lands[p1, x1]
        over, reward = self._taken(p0, p1, coin, owner)
        free = self._free(p0, p1).float()
        stays = torch.nn.functional.one_hot(coin, cells).float()
        chance = torch.where(over[:, None], free / free.sum(-1, keepdim=True), stays)
        last = self._last(p0, p1, coin, owner, last)
        owner = torch.where(over, 1 - owner, owner)
        anywhere = torch.arange(cells, device=self.device)
        then = self._pack(
            p0[:, None], p1[:, None], anywhere, owner[:, None], last[:, None]
        )
        return then, chance, reward

    def _observation(self) -> Tensor:
        return self._pack(self.p0, self.p1, self.coin, self.owner, self.last)

    def _free(self, p0: Tensor, p1: Tensor) -> Tensor:
        cells = torch.arange(self.env.n_cells, device=self.device)
        return (cells != p0[:, None]) & (cells != p1[:, None])

    def _new_coin(self) -> Tensor:
        free = self._free(self.p0, self.p1).float()
        return torch.multinomial(free, 1, generator=self.them.generator)[:, 0]

    def _slip(self, moves: Tensor) -> Tensor:
        """Moves after errors: with chance ``noise``, one of the other three."""
        n = self.n_actions
        other = (moves + 1 + (self.them.uniform(len(moves)) * (n - 1)).long()) % n
        return torch.where(self.them.uniform(len(moves)) < self.noise, other, moves)

    def reset(self, batch: int) -> Tensor:
        u = self.them.uniform(3, batch)
        cells = self.env.n_cells
        self.them.reset(batch)
        self.us.reset(batch)
        self.p0, self.p1 = (u[0] * cells).long(), (u[1] * cells).long()
        self.owner = (u[2] < 0.5).long()
        self.coin, self.last = self._new_coin(), torch.zeros_like(self.owner)
        self.act, self.our_act = self.them.choose(), self.us.choose()
        self.x0 = torch.zeros_like(self.act)  # what each side last did, as seen
        self.x1 = torch.zeros_like(self.act)
        return self._observation()

    def _walk(self, act: Tensor, seen: Tensor) -> tuple[Tensor, Tensor]:
        chance = self.walks[act, seen]
        moves = torch.multinomial(chance, 1, generator=self.them.generator)[:, 0]
        return moves, chance

    def suggest(self) -> tuple[Tensor, Tensor]:
        return self._walk(self.our_act, self._observation())

    def step(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        nobody = torch.zeros_like(self.last)  # the two behaviours do not look at it
        seen = self._pack(self.p1, self.p0, self.coin, 1 - self.owner, nobody)
        moves, theirs = self._slip(actions), self._slip(self._walk(self.act, seen)[0])
        self.p0, self.p1 = self.lands[self.p0, moves], self.lands[self.p1, theirs]
        self.last = self._last(self.p0, self.p1, self.coin, self.owner, self.last)
        over, reward = self._taken(self.p0, self.p1, self.coin, self.owner)
        we, they, ours = self.p0 == self.coin, self.p1 == self.coin, self.owner == 0

        # A coin that is gone shows one act: ours if it was theirs, theirs if it was ours.
        showed, they_showed = over & ~ours, over & ours
        self.x0 = torch.where(showed, we.long(), self.x0)
        self.them.hear_other(self.x0, showed)
        self.us.hear_itself(self.x1, self.x0, showed)
        self.x1 = torch.where(they_showed, they.long(), self.x1)
        self.them.hear_itself(self.x0, self.x1, they_showed)
        self.us.hear_other(self.x1, they_showed)
        self.owner = torch.where(over, 1 - self.owner, self.owner)
        self.coin = torch.where(over, self._new_coin(), self.coin)
        self.act = torch.where(over, self.them.choose(), self.act)
        self.our_act = torch.where(over, self.us.choose(), self.our_act)
        return self._observation(), reward, theirs


def make_world(
    env: Env,
    game: RoundGame,
    machines: Machines,
    *,
    hazard: float,
    noise: float,
    device: str,
    seed: int,
) -> World:
    """The simulator of the one model for ``env``."""
    if isinstance(env, CoinGame):
        return BoardWorld(env, machines, hazard, noise=noise, device=device, seed=seed)
    return RoundWorld(env, game, machines, hazard, device=device, seed=seed)
