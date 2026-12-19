"""The history planner on the Coin Game, through two behaviours. Our extension.

The planner (``sdi/inference/history_planner.py``) plans on a tree of rounds of a
two-action game. On the board there are four moves and 13122 states, too many for that
tree. So, as our Coin Game ToM agent does (``bayesian_tom_coin.py``), the agent chooses
each step between two behaviours of the LOQA league, Always Cooperate (C) and Always
Defect (D), and plans on the iterated matrix game of those behaviours:

    payoffs  A[own, other] = per-step payoff of behaviour `own` against `other`
                             (``behaviour_payoffs``, exact),
    rounds   one per step,

with action errors at least ``min_noise``. Its types are the same as in the IPD: the
coin reciprocator (``CoinReciprocatorType``), Always Cooperate, Always Defect and the
stranger.

What it sees is a move, not a behaviour. For each player, the move's likelihood under
each behaviour is the evidence

    e[k, b] = P(move of k | k plays behaviour b, in this state),

with the behaviours' move tables and the assumed error rate. Both behaviours walk to
one's own coin, so e[k, C] = e[k, D] unless player k's partner owns the coin: a step
only tells something about the player who is facing the other's coin. The filter and
every type's memory are updated with this evidence (``Planner.update_soft``).

Acting: π(move) = Σ_b π_plan(b) table_b(move | state). The agent only plans when the
two behaviours differ for it, when the coin is the partner's.

What the model of the future gets wrong: in the tree every step is a round of the
matrix game where both behaviours are seen, while on the board about half the steps
show nothing about a player. Both behaviours and the error rate stay in the tree.
"""

import numpy as np

from sdi.agents.bayesian_tom import execution_likelihood
from sdi.agents.bayesian_tom_coin import read_moves
from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import START, CoinGame
from sdi.inference.history_planner import Planner


def read_behaviours(
    game: CoinGame, noise: float, observations: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """What a whole recorded game says about the behaviours, from seat 0's view.

    Args:
        observations: ``obs[g, t]``, seat 0's observation before each step.

    Returns:
        ``(states, evidence)``: the behaviour game's states, ``START`` first, shape
        (G, T), and ``evidence[g, t, player, b]`` for each step between two
        observations, shape (G, T - 1, 2, 2), as ``CoinPlannerAgent.evidence``.
    """
    tables = np.stack([always_cooperate(game), always_defect(game)])
    games = np.arange(len(observations))
    states = [np.full(len(observations), START)]
    evidence = []
    for t in range(observations.shape[1] - 1):
        before, after = observations[:, t], observations[:, t + 1]
        moves = read_moves(game, before, after)
        views = (before, game.observe(before, 1))
        e = np.stack(
            [
                execution_likelihood(tables[:, view], noise)[
                    :, games, moves[:, player]
                ].T
                for player, view in enumerate(views)
            ],
            axis=1,
        )
        likely = e.argmax(axis=2)
        states.append(1 + 2 * likely[:, 0] + likely[:, 1])
        evidence.append(e)
    return np.stack(states, axis=1), np.stack(evidence, axis=1)


def shown_state(evidence: np.ndarray, state: np.ndarray) -> np.ndarray:
    """The behaviour game's next state: what each player last *showed*.

    A step shows a player's behaviour b only if one is at least twice as likely as the
    other (the rule of ``StrangerType.update_soft``). Otherwise the player keeps the one
    it showed last, and counts as cooperating until it has shown any:

        z_{t+1}[k] = argmax_b e[k, b]  if max_b e[k, b] >= 2 min_b e[k, b],  else z_t[k].

    Walking to one's own coin shows nothing. Reading it as cooperation would wipe out a
    robbery one step later, so a type that answers our last move (tit for tat) would
    hardly ever answer.

    Args:
        evidence: ``e[game, player, b]``, as ``CoinPlannerAgent.evidence``.
        state: ``s_t`` of the behaviour game, ``START`` or ``1 + 2 z[0] + z[1]``.
    """
    last = np.maximum(np.asarray(state) - 1, 0)
    last = np.stack([last // 2, last % 2], axis=1)
    clear = evidence.max(axis=2) >= 2 * evidence.min(axis=2)
    shown = np.where(clear, evidence.argmax(axis=2), last)
    return 1 + 2 * shown[:, 0] + shown[:, 1]


class CoinPlannerAgent:
    """Plays a ``Planner`` of the behaviour game on the board (module docstring).

    Args:
        game: the Coin Game played. Board at least 3 x 3, to read moves.
        planner: a planner whose game's actions are the behaviours (0 = Always
            Cooperate, 1 = Always Defect), one round per step.
        noise: the error rate the agent assumes when it reads moves; positive.
        keep_shown: the state holds what each player last showed (``shown_state``).
            False reads a step that shows nothing as cooperation, which is the same for
            types that don't look at the state, but not for tit for tat.
    """

    def __init__(
        self,
        game: CoinGame,
        planner: Planner,
        *,
        noise: float,
        keep_shown: bool = False,
    ) -> None:
        if not 0.0 < noise < 1.0:
            raise ValueError(f"noise must be in (0, 1), got {noise}")
        if planner.env.n_rounds != game.n_rounds:
            raise ValueError("the planner's game must have one round per step")
        self.game = game
        self.planner = planner
        self.noise = noise
        self.keep_shown = keep_shown
        # tables[b, obs, move]: what each behaviour intends, from a player's own side.
        self.tables = np.stack([always_cooperate(game), always_defect(game)])
        self._memory: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self._state: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        self._memory = self.planner.start(batch_size)
        self._last = None
        self._state = np.full(batch_size, START)

    def evidence(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """``e[game, player, b]``: likelihood of each player's move under each
        behaviour, from the agent's view of the two states."""
        moves = read_moves(self.game, before, after)
        games = np.arange(len(before))
        views = (before, self.game.observe(before, 1))
        return np.stack(
            [
                execution_likelihood(self.tables[:, view], self.noise)[
                    :, games, moves[:, player]
                ].T
                for player, view in enumerate(views)
            ],
            axis=1,
        )

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Learn from the last step, plan, and draw this step's moves."""
        if self._memory is None or self._state is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        if self._last is not None:
            evidence = self.evidence(self._last, obs)
            if self.keep_shown:
                nxt = shown_state(evidence, self._state)
            else:
                likely = evidence.argmax(axis=2)  # ties read as C
                nxt = 1 + 2 * likely[:, 0] + likely[:, 1]
            self._memory = self.planner.update_soft(
                self._memory, self._state, nxt, evidence
            )
            self._state = nxt
        self._last = obs.copy()

        cooperate, defect = self.tables[0, obs], self.tables[1, obs]
        moves = cooperate.copy()
        choose = np.any(cooperate != defect, axis=1)
        if choose.any():
            p = self.planner.policy(self._memory[choose], self._state[choose])
            moves[choose] = p[:, :1] * cooperate[choose] + p[:, 1:] * defect[choose]
        draws = rng.random((len(moves), 1))
        return (draws > moves.cumsum(axis=1)[:, :-1]).sum(axis=1)
