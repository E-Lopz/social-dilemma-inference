"""A crowd of opponents: every game of a batch meets another one, drawn from ``Machines``.

To ask how an agent does against *people it was not built for*, one needs many of them.
A crowd plays a matrix game or the Coin Game, from either seat. On the board it chooses
leave-it or take-it when a coin of the other colour appears, and walks with the move
tables of Always Cooperate or Always Defect.
"""

import numpy as np

from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import START, CoinGame, IteratedMatrixGame
from sdi.inference.machines import Machines
from sdi.inference.round_game import kind_actions


class CrowdAgent:
    """Plays machine ``k[game]``, drawn at each reset."""

    def __init__(self, env: CoinGame | IteratedMatrixGame, machines: Machines) -> None:
        self.env, self.machines = env, machines
        self.k: np.ndarray | None = None
        if isinstance(env, CoinGame):
            self.tables = np.stack([always_cooperate(env), always_defect(env)])
        else:
            self.action = kind_actions(env)
            self.act_of = np.argsort(self.action)

    def reset(self, batch_size: int) -> None:
        self.games = batch_size
        self.k = None

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        obs, m = np.asarray(obs), self.machines
        first = self.k is None
        if first:
            self.k = rng.choice(len(m), size=self.games, p=m.prior)
            self.memory = m.start[self.k]
        if isinstance(self.env, CoinGame):
            return self._move(obs, rng, first)
        if obs[0] != START:
            own, other = self.act_of[(obs - 1) // 2], self.act_of[(obs - 1) % 2]
            heard = m.after_us[self.k, self.memory, other]
            self.memory = m.after_them[self.k, heard, other, own]
        kind = m.kind[self.k, self.memory]
        return self.action[(rng.random(self.games) >= kind).astype(int)]

    def _move(
        self, obs: np.ndarray, rng: np.random.Generator, first: bool
    ) -> np.ndarray:
        m = self.machines
        me, other, coin, owner, _, _ = self.env.unpack(obs)
        new = np.full(self.games, first)
        if first:
            self.plan = np.zeros(self.games, dtype=int)
            self.heard = np.zeros(self.games, dtype=int)  # the other's last act
        else:
            old_coin, old_owner = self.last
            we, they = me == old_coin, other == old_coin
            new = we | they
            told = new & (old_owner == 0)  # our coin: the other's act is seen
            self.heard[told] = they[told]
            self.memory[told] = m.after_us[
                self.k[told], self.memory[told], self.heard[told]
            ]
            done = new & (old_owner == 1)  # its coin: our act is seen
            self.memory[done] = m.after_them[
                self.k[done], self.memory[done], self.heard[done], we[done].astype(int)
            ]
        kind = m.kind[self.k, self.memory]
        self.plan[new] = (rng.random(self.games) >= kind)[new]
        self.last = coin, owner
        moves = self.tables[self.plan, obs]
        draws = rng.random((self.games, 1))
        return (draws > moves.cumsum(axis=1)[:, :-1]).sum(axis=1)
