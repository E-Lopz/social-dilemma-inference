"""The Coin Game planner's own model as a simulator, as ``TypeWorld`` on matrix games.

``CoinPlannerAgent`` reasons about a partner through two behaviours, Always Cooperate
and Always Defect. Its ``Planner`` is therefore a full generative model of a board game:

    k_0 ~ prior,   k_{t+1} = k_t with prob. 1 - h, else a fresh draw from the prior
    b_t ~ p(b | z_t, m_t^k, k_t)            the partner's behaviour this step
    a_t ~ table_b(a | board),  x_t ~ K(x | a_t)      its move, then the action error
    z_{t+1} = what each player last showed (``coin_planner.shown_state``)
    m_{t+1}^k = f_k(m_t^k, z_t, z_{t+1}, evidence of step t)

``BehaviourWorld`` samples it. Everything but k is computed from what both players see,
so the planner's filter (``Planner.update_soft``) is the exact posterior of k in these
games. ``BoardWorld`` draws from a separate list of board-playing agents instead: a
different model from the planner's.

The reward is the planner's goal, on the board's real payoffs:

    r_t = u0_t + care[k_t] 1[z_{t+1}[partner] = C] u1_t        (if_returned)

In the IPD the indicator is the partner's move this round. Here most steps show nothing,
so it is what the partner last showed. "It did not rob us this step" would be too weak a
test: a defector that is still walking to our coin passes it.
"""

import numpy as np

from sdi.agents.coin_planner import CoinPlannerAgent, shown_state
from sdi.envs import START, CoinGame
from sdi.envs.tables import noise_kernel
from sdi.inference.board_world import egocentric
from sdi.inference.history_planner import Planner


class BehaviourWorld:
    """Coin Games against partners drawn from a planner's own types.

    Args:
        env: the game. We are player 0. Its errors must be the ones the agent assumes,
            or the belief would not be the exact one.
        agent: the exact agent of the same model, which reads the moves
            (``keep_shown`` on).

    Attributes:
        state: our observation of every game.
        shown: ``z_t``, the behaviour game's state.
        kind: ``k_t``, the index of each partner's type now.
        rewards: both players' payoffs of the last step, ``[game, player]``.
        theirs: the partner's executed move (one of four) of the last step.
        foreseen: the exact prediction of that move before it was made,
            p(x | h) = sum_k b(k) sum_b p(b | z, m_k, k) sum_a table_b(a) K(x | a).
    """

    def __init__(self, env: CoinGame, agent: CoinPlannerAgent) -> None:
        if env.noise != agent.noise:
            raise ValueError(
                f"the game's errors ({env.noise}) are not the agent's ({agent.noise})"
            )
        if not agent.keep_shown:
            raise ValueError("the agent must keep what was last shown (keep_shown)")
        self.env = env
        self.agent = agent
        self.planner: Planner = agent.planner
        self.n_types = len(self.planner.types)
        self.n_inputs = 3 * env.n_cells
        self.prior = self.planner.belief(self.planner.start(1))[0]
        self._kernel = noise_kernel(env.n_actions, env.noise)
        self._care = np.asarray(self.planner.care, dtype=float)
        self._rng: np.random.Generator | None = None

    def reset(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw a type per game and return our first observation."""
        self._rng = rng
        obs = self.env.reset(seed=rng, batch_size=batch_size)
        self.state, self._theirs = obs[:, 0], obs[:, 1]
        self.shown = np.full(batch_size, START)
        self.memory = self.planner.start(batch_size)
        self.kind = rng.choice(self.n_types, size=batch_size, p=self.prior)
        return self.state

    def encode(self, state: np.ndarray) -> np.ndarray:
        """Observations as a network's inputs: the board from our own cell."""
        return egocentric(self.env, state)

    def belief(self) -> np.ndarray:
        """The exact ``b_t[game, k]``, which is the exact agent's own belief."""
        return self.planner.belief(self.memory)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Play one step with our intended ``actions``.

        Returns:
            Our next observation, the goal reward ``r_t`` and our own payoff.
        """
        rng = self._rng
        if rng is None:
            raise RuntimeError("call reset first")
        n = len(self.state)
        games = np.arange(n)
        every = self.planner.said(self.memory, self.shown)  # [game, k, behaviour]
        plays = np.einsum("gk,gkb->gb", self.belief(), every)
        tables = self.agent.tables[:, self._theirs]  # [behaviour, game, move]
        self.foreseen = np.einsum("gb,bga->ga", plays, tables) @ self._kernel
        said = every[games, self.kind]
        behaviour = (rng.random(n) > said[:, 0]).astype(int)
        p = self.agent.tables[behaviour, self._theirs]
        theirs = (rng.random((n, 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
        obs, rewards, _, info = self.env.step(np.stack([actions, theirs], axis=1))

        self.theirs = info["executed"][:, 1]
        evidence = self.agent.evidence(self.state, obs[:, 0])
        shown = shown_state(evidence, self.shown)
        self.memory = self.planner.update_soft(self.memory, self.shown, shown, evidence)
        care = self._care[self.kind]
        if self.planner.if_returned:
            care = np.where((shown - 1) % 2 == 0, care, 0.0)
        own = rewards[:, 0]
        goal = own + care * rewards[:, 1]

        self.shown = shown
        self.state, self._theirs = obs[:, 0], obs[:, 1]
        self.rewards = rewards
        if self.planner.hazard > 0:
            change = rng.random(n) < self.planner.hazard
            fresh = rng.choice(self.n_types, size=n, p=self.prior)
            self.kind = np.where(change, fresh, self.kind)
        return self.state, goal, own
