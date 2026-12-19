"""The graphical model as a simulator: sample an opponent type, then play against it.

``history_planner.py`` does exact inference in the model

    k_0 ~ prior,   k_{t+1} = k_t with prob. 1 - h, else a fresh draw from the prior
    x1_t ~ p(x1 | s_t, m_t^k, k_t)          the opponent's executed move
    x0_t ~ K(x0 | a_t)                       ours, after the action error
    s_{t+1} = (x0_t, x1_t),   m_{t+1}^k = f_k(m_t^k, s_t, s_{t+1})

by summing over k and over the moves. A learned method cannot sum, it can only sample
(ancestral sampling, top to bottom of the graph). ``TypeWorld`` is that sampler, in the
form of a batched environment whose hidden state is the opponent's type and memory.

Because it follows a ``Planner``'s own types, prior and hazard, it also carries the
planner's exact belief b_t(k) for the games it samples. So every sampled game comes with
three things a learner needs: the hidden label k_t (to train a filter), the exact
posterior (to check the filter), and the reward

    r_t = u0(x0, x1) + care[k_t] 1[x1 = C] u1(x0, x1)

which is ``plan``'s reward with the type known (the indicator only with ``if_returned``).
Its expectation under the belief is the reward ``plan`` backs up, so a value function
fitted to these samples estimates the same soft value.
"""

import numpy as np

from sdi.envs import COOPERATE, START
from sdi.inference.history_planner import Planner


class TypeWorld:
    """Games against opponents drawn from a planner's own model.

    Args:
        planner: gives the game, the types, their prior, the hazard and the goal.

    Attributes:
        state: ``s_t`` of every game, from our side.
        kind: ``k_t``, the index of the type each game's opponent is now.
        memory: the planner's memory of every game (``Planner.start``): the exact
            belief and every type's memory, whatever the true type is.
        theirs: the opponent's executed move of the last round.
        foreseen: the exact prediction of that move before it was made,
            p(x | h) = sum_k b(k) p(x | s, m_k, k), shape (game, x).
    """

    def __init__(self, planner: Planner) -> None:
        self.planner = planner
        self.env = planner.env
        self.n_types = len(planner.types)
        self.n_inputs = self.env.n_states
        self.prior = planner.belief(planner.start(1))[0]
        u0, u1 = self.env.stage.payoffs
        if planner.if_returned:
            u1 = np.where(np.arange(self.env.n_actions) == COOPERATE, u1, 0.0)
        self._own = u0
        self._goal = u0 + np.asarray(planner.care)[:, None, None] * u1  # [k, x0, x1]
        self._rng: np.random.Generator | None = None

    def reset(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw a type per game and return the first state (``START``)."""
        self._rng = rng
        self.memory = self.planner.start(batch_size)
        self.state = np.full(batch_size, START)
        self.kind = rng.choice(self.n_types, size=batch_size, p=self.prior)
        return self.state

    def encode(self, state: np.ndarray) -> np.ndarray:
        """States as a network's inputs: one-hot, shape (games, n_states)."""
        return self.env.encode(state)

    def belief(self) -> np.ndarray:
        """The exact ``b_t[game, k]`` given what was played so far."""
        return self.planner.belief(self.memory)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Play one round with our intended ``actions``.

        Returns:
            The next state, the goal reward ``r_t`` (module docstring) and our own
            payoff ``u0``, one per game.
        """
        rng = self._rng
        if rng is None:
            raise RuntimeError("call reset first")
        n, a = len(self.state), self.env.n_actions
        # One prediction per type serves both the sampled move and the exact filter.
        planner = self.planner
        t, log_belief, memories = planner._split(self.memory)
        said = np.stack(
            [
                k.predict(m, self.state)
                for k, m in zip(planner.types, memories, strict=True)
            ],
            axis=1,
        )  # [game, k, x]
        games = np.arange(n)
        self.foreseen = np.einsum("gk,gkx->gx", np.exp(log_belief), said)
        p = said[games, self.kind]
        theirs = (rng.random((n, 1)) > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
        slip = rng.random(n) < self.env.noise
        other = (actions + rng.integers(1, a, size=n)) % a
        ours = np.where(slip, other, actions)
        self.theirs = theirs

        nxt = 1 + ours * a + theirs
        goal = self._goal[self.kind, ours, theirs]
        own = self._own[ours, theirs]
        memories = [
            k.update(m, self.state, nxt)
            for k, m in zip(planner.types, memories, strict=True)
        ]
        log_belief = planner._step(log_belief, said[games, :, theirs])
        self.memory = planner._join(t + 1, log_belief, memories)
        self.state = nxt
        if self.planner.hazard > 0:
            change = rng.random(n) < self.planner.hazard
            fresh = rng.choice(self.n_types, size=n, p=self.prior)
            self.kind = np.where(change, fresh, self.kind)
        return nxt, goal, own
