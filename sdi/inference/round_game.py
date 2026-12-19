"""What a game looks like to the model: rounds in which each player is kind or not.

A social dilemma gives each player, again and again, the choice of helping the other at a
cost. One such choice by each player is a *round*. A game is then four things:

    executed[a, x]   chance that meaning act a comes out as act x (0 kind, 1 unkind)
    ours[x0, x1]     our payoff in the round
    theirs[x0, x1]   the other's
    gamma            chance that there is a next round

Which act is kind is read off the payoffs: the one that is better for the other player
whatever it does. Nobody labels a move "cooperate".

``gamma`` says that we do not know when the game ends: each round may be the last. We are
told how long games are on average (T rounds), not when this one stops,

    gamma = 1 - 1 / T.

**Matrix games** are rounds already. **The Coin Game**: the coins alternate between the two
colours, so a round is one coin of each colour. Being kind is leaving the other's coin to
its owner. On the board, going for a coin can fail, because its owner may get there first;
that chance is ``executed[unkind, kind]`` and comes from the rules of the board
(``coin_race``).
"""

from dataclasses import dataclass

import numpy as np

from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import CoinGame, Env, IteratedMatrixGame
from sdi.envs.coin_game import MOVES
from sdi.envs.tables import noise_kernel

KIND, UNKIND = 0, 1


@dataclass(frozen=True)
class RoundGame:
    """A game in rounds of kind and unkind acts (module docstring).

    Attributes:
        executed: (2, 2), rows sum to 1. The same for both players.
        ours, theirs: payoffs by seen acts, ``[x0, x1]``, we first.
        gamma: chance of another round.
        turns: whether the other decides after seeing our act (the Coin Game, one coin
            after the other) or at the same time (matrix games).
        steps: steps of the env per round.
    """

    executed: np.ndarray
    ours: np.ndarray
    theirs: np.ndarray
    gamma: float
    turns: bool = False
    steps: float = 1.0

    @property
    def payoff_range(self) -> float:
        return float(self.ours.max() - self.ours.min())


def kind_actions(env: IteratedMatrixGame) -> np.ndarray:
    """``[kind, unkind]``: the actions of a symmetric two-action game, by which one is
    better for the other player whatever the other does."""
    given = np.asarray(env.stage.payoffs[1], dtype=float)  # [our action, theirs]
    if given.shape != (2, 2):
        raise ValueError("the round model needs a game with two actions")
    if np.all(given[0] > given[1]):
        return np.array([0, 1])
    if np.all(given[1] > given[0]):
        return np.array([1, 0])
    raise ValueError("neither action is better for the other player in every case")


def coin_race(game: CoinGame, noise: float) -> np.ndarray:
    """``robbed[act, obs]``: chance that we end up taking the coin on the board, which is
    the other's, if we keep to one act while its owner walks to it.

    The two players move at once until one is on the coin. With s the positions and
    s' ~ P(. | s, act) after one step,

        robbed(s) = sum_s' P(s' | s, act) [1 if we are on the coin,
                                           0 if only the owner is, else robbed(s')],

    solved by iterating. If both step on it, the coin counts as robbed, as in the game.
    Entries where the coin is ours are 0.
    """
    cells = game.n_cells
    row, col = np.divmod(np.arange(cells), game.width)
    step = ((row[:, None] + MOVES[:, 0]) % game.height) * game.width + (
        (col[:, None] + MOVES[:, 1]) % game.width
    )
    me, them, coin = (x.ravel() for x in np.indices((cells,) * 3))
    kernel = noise_kernel(game.n_actions, noise)
    acts = [always_cooperate(game) @ kernel, always_defect(game) @ kernel]
    view = game.pack(me, them, coin, 1, 0, 0)
    owner_view = game.pack(them, me, coin, 0, 0, 0)
    walk = acts[0][owner_view]  # the owner walks to its own coin
    table = np.zeros((2, cells, cells, cells))
    for act in (KIND, UNKIND):
        joint = acts[act][view][:, :, None] * walk[:, None, :]  # [s, our move, its]
        a, b = step[me][:, :, None], step[them][:, None, :]
        on, beaten = a == coin[:, None, None], b == coin[:, None, None]
        value = np.zeros(cells**3)
        for _ in range(500):
            ahead = value[(a * cells + b) * cells + coin[:, None, None]]
            new = (joint * np.where(on, 1.0, np.where(beaten, 0.0, ahead))).sum((1, 2))
            done = np.abs(new - value).max() < 1e-10
            value = new
            if done:
                break
        table[act] = value.reshape((cells,) * 3)
    p0, p1, c, owner, _, _ = game.unpack(np.arange(game.n_states))
    return np.where(owner == 1, table[:, p0, p1, c], 0.0)


def coin_steps(game: CoinGame, noise: float, *, seed: int = 0) -> float:
    """Average steps per round (one coin of each colour) when both are kind, from 2,000
    played games."""
    pi = always_cooperate(game)
    copy = CoinGame(game.height, game.width, 50, game.penalty, noise)
    rng = np.random.default_rng(seed)
    obs = copy.reset(seed=rng, batch_size=2000)
    taken, done = 0, False
    while not done:
        p = pi[obs]
        moves = (rng.random((2000, 2, 1)) > p.cumsum(-1)[..., :-1]).sum(-1)
        obs, _, done, info = copy.step(moves)
        taken += info["takers"].any(axis=1).sum()
    return 2 * 2000 * 50 / taken


def round_game(env: Env, *, min_noise: float = 0.0) -> RoundGame:
    """``env`` as the model sees it. The error rate assumed is at least ``min_noise``."""
    if isinstance(env, CoinGame):
        noise = max(env.noise, min_noise)
        robbed = coin_race(env, noise)
        p0, p1, coin, owner, t0, t1 = env.unpack(np.arange(env.n_states))
        fresh = (owner == 1) & (coin != p0) & (coin != p1) & (t0 == 0) & (t1 == 0)
        takes = robbed[:, fresh].mean(axis=1)
        # Our coin gives +1 if it is left to us, -penalty if not; its coin +1 if we rob.
        ours = np.array([[1.0, -env.penalty], [2.0, 1.0 - env.penalty]])
        steps = coin_steps(env, noise)
        return RoundGame(
            executed=np.stack([1 - takes, takes], axis=1),
            ours=ours,
            theirs=ours.T,
            gamma=float((1 - 1 / env.n_rounds) ** steps),
            turns=True,
            steps=float(steps),
        )
    if isinstance(env, IteratedMatrixGame):
        order = kind_actions(env)
        noise = max(env.noise, min_noise)
        u0, u1 = (
            np.asarray(u, dtype=float)[order][:, order] for u in env.stage.payoffs
        )
        return RoundGame(noise_kernel(2, noise), u0, u1, 1 - 1 / env.n_rounds)
    raise ValueError("the round model knows matrix games and the Coin Game")
