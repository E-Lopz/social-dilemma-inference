"""The one model's exact agent, in matrix games and on the Coin Game board.

Both keep the belief of ``MachinePlanner`` and play its policy. They only differ in how
a round is read:

- **Matrix games**: a round is a round. An act is seen as it came out, so it was meant
  with the chance that the game's error rate gives.
- **Coin Game**: a round is the other's coin (we decide: leave it or go for it), then our
  coin (it decides). The act seen is who got the coin. How it *walked* tells more than
  that about what it meant: with z the steps while our coin lay on the board,

      P(walk | it meant act a) = prod_z P(move_z | state_z, a),

  from the move tables of the two behaviours. We choose our act once per coin, when it
  appears, as the model does: choosing again at every step would turn a small chance of
  being unkind into a large one. While our own coin is on the board we walk to it.
"""

import numpy as np
import torch

from sdi.agents.bayesian_tom import execution_likelihood
from sdi.agents.bayesian_tom_coin import read_moves
from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import START, CoinGame, IteratedMatrixGame
from sdi.envs.tables import noise_kernel
from sdi.inference.machine_planner import MachinePlanner
from sdi.inference.round_game import coin_race, kind_actions


class OneModelAgent:
    """Plays ``planner`` in a two-action matrix game."""

    def __init__(self, env: IteratedMatrixGame, planner: MachinePlanner) -> None:
        self.planner = planner
        self.action = kind_actions(env)  # action[act]
        self.act_of = np.argsort(self.action)  # act_of[action]
        self.belief = None

    def reset(self, batch_size: int) -> None:
        self.belief = self.planner.start(batch_size)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.belief is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        if obs[0] != START:
            ours, theirs = self.act_of[(obs - 1) // 2], self.act_of[(obs - 1) % 2]
            self.belief = self.planner.update(self.belief, ours, theirs)
        # of the last decision, for the comparisons: what each act is worth, [game, act]
        self.q = self.planner.action_values(self.belief)
        kind = (self.q / self.planner.alpha).softmax(-1)[:, 0].cpu().numpy()
        self.chance_kind = kind
        return self.action[(rng.random(len(obs)) >= kind).astype(int)]

    def predict(self) -> np.ndarray:
        """``P(the other's next executed action | all we saw)``, ``[game, action]``,
        after ``act``. It chooses when we do, so our act does not matter."""
        acts = self.planner.predict(self.belief)[:, 0].cpu().numpy()
        return acts[:, self.act_of]


class CoinOneModelAgent:
    """Plays ``planner``, whose rounds are pairs of coins, on the board.

    Args:
        noise: the error rate assumed when reading moves; positive.
    """

    def __init__(self, game: CoinGame, planner: MachinePlanner, *, noise: float):
        if not 0 < noise < 1:
            raise ValueError(f"noise must be in (0, 1), got {noise}")
        self.game, self.planner, self.noise = game, planner, noise
        self.tables = np.stack([always_cooperate(game), always_defect(game)])
        self.robbed = coin_race(game, noise)
        self.belief = None

    def reset(self, batch_size: int) -> None:
        self.belief = self.planner.start(batch_size)
        self.last = None
        self.ours = np.zeros(batch_size, dtype=int)  # our last act that was seen
        self.plan = np.full(batch_size, -1)  # the act chosen for the coin on the board
        self.walk = np.ones((batch_size, 2))  # P(its walk so far | it means act a)

    def _learn(self, before: np.ndarray, after: np.ndarray) -> None:
        """Take in one step: its move, and who got the coin, if someone did."""
        games = np.arange(len(before))
        moves = read_moves(self.game, before, after)
        view = self.game.observe(before, 1)
        likely = execution_likelihood(self.tables[:, view], self.noise)
        self.walk *= likely[:, games, moves[:, 1]].T
        _, _, coin, owner, _, _ = self.game.unpack(before)
        p0, p1 = self.game.unpack(after)[:2]
        over = (p0 == coin) | (p1 == coin)

        done = over & (owner == 1)  # its coin: our act is seen
        self.ours[done] = (p0 == coin)[done]
        if done.any():
            self.belief[done] = self.planner.after_our_act(
                self.belief[done], self.ours[done]
            )
        done = over & (owner == 0)  # our coin: its act is seen
        if done.any():
            kind = self.planner.kind
            walk = kind.new_tensor(self.walk[done])
            self.belief[done] = self.planner.after_their_act(
                self.belief[done],
                self.ours[done],
                (p1 == coin)[done].astype(int),
                walk[:, :1] * kind + walk[:, 1:] * (1 - kind),
            )
        self.walk[over] = 1.0

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.belief is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        if self.last is not None:
            self._learn(self.last, obs)
        self.last = obs.copy()
        theirs = self.game.unpack(obs)[3] == 1
        choose = theirs & (self.plan < 0)  # a new coin of theirs: decide once
        if choose.any():
            robs = self.robbed[:, obs[choose]].T
            executed = np.stack([1 - robs, robs], axis=-1)
            p = self.planner.policy(
                self.belief[choose], self.planner.kind.new_tensor(executed)
            )
            self.plan[choose] = rng.random(len(p)) >= p[:, 0]
        self.plan[~theirs] = -1
        moves = self.tables[np.where(theirs, self.plan, 1), obs]
        draws = rng.random((len(moves), 1))
        return (draws > moves.cumsum(axis=1)[:, :-1]).sum(axis=1)

    def predict(self) -> np.ndarray:
        """``P(the other's next executed move | all we saw)``, ``[game, move]``, after
        ``act``: each act's walk, weighted by the belief that it is on it."""
        kind = (self.belief @ self.planner.kind).cpu().numpy()
        weight = self.walk * np.stack([kind, 1 - kind], axis=1)
        weight = weight / weight.sum(axis=1, keepdims=True)
        walks = self.tables[:, self.game.observe(self.last, 1)]
        moves = np.einsum("ga,agm->gm", weight, walks)
        return moves @ noise_kernel(self.game.n_actions, self.noise)


class CoinByCoinAgent:
    """Plays ``planner`` in ``CoinWorld``, where a step is a whole coin: the network's
    training ground, so that both solvers can be asked the same questions.

    Attributes:
        deciding: whether the coin on the board is the other's, so that we choose.
        chance_kind, q: our chance of leaving it and the value of each act, then.
        action: the actions of the world that are the kind and the unkind act.
    """

    action = (0, 1)

    def __init__(self, planner: MachinePlanner) -> None:
        self.planner = planner

    def reset(self, batch_size: int) -> None:
        self.belief = self.planner.start(batch_size)
        self.ours = np.zeros(batch_size, dtype=int)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        went, came = (obs == 2) | (obs == 3), obs >= 4
        self.ours[went] = obs[went] - 2
        if went.any():
            self.belief[went] = self.planner.after_our_act(
                self.belief[went], self.ours[went]
            )
        if came.any():
            x1, kind = obs[came] - 4, self.planner.kind
            likely = self.planner.executed[:, torch.as_tensor(x1)]  # [act, game]
            self.belief[came] = self.planner.after_their_act(
                self.belief[came],
                self.ours[came],
                x1,
                likely[0][:, None] * kind + likely[1][:, None] * (1 - kind),
            )
        self.deciding = (obs == 0) | came
        self.q = self.planner.action_values(self.belief)
        chance = (self.q / self.planner.alpha).softmax(-1)
        self.chance_kind = chance[:, 0].cpu().numpy().astype(float)
        return (rng.random(len(obs)) >= self.chance_kind).astype(int)

    def predict(self) -> np.ndarray:
        """``P(x1 | all we saw)``, ``[game, x1]``: what the other does about our coin. It
        does nothing (0) about its own."""
        kind = self.belief @ self.planner.kind
        seen = torch.stack([kind, 1 - kind], -1) @ self.planner.executed
        seen = seen.cpu().numpy().astype(float)
        return np.where(self.deciding[:, None], [1.0, 0.0], seen)
