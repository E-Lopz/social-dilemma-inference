"""Opponents that learn during the game, as types of our graphical model.

A learner is a type theta (its learning settings) whose memory phi_t is what it has
learned so far, and whose memory update is its learning rule:

    phi_0     = start                         nothing learned yet
    b_t       ~ pi(b | s_t, phi_t)            it plays what it has learned
    phi_{t+1} = U_theta(phi_t, s_t, s_{t+1})  it learns from the round

U_theta reads only what both players saw, so phi_t is computable for every theta: the
forward filter stays Bayes' rule over theta (``opponent_types.py``), and the history
planner, which carries every type's memory down its tree, sees how our move changes what
the learner learns, and so what it will do. That is opponent shaping (LOLA, LOQA,
AdAlign shape a learner across episodes by gradients; here it is exact look-ahead within
a game, by the same backward pass as for a reciprocator).

Two learners:

- ``QLearnerType``: model-free. Tabular Q-learning on its own view of the state, moves
  epsilon-greedy, exactly ``sdi.agents.stress_opponents.QLearner``.
- ``ModelLearnerType``: a learner that plans, in the spirit of LOQA (Aghajohari et al.
  2024), where each agent acts on a model of the other's policy. It learns a model of
  *our* answers by counting, m(a | o) per state of its view (Beta(1/2, 1/2) prior), and
  plays the soft-optimal policy against that model, by soft value iteration over its
  five states (Levine 2018, Sec. 2-3):

      Q(o, b) = sum_a m(a | o) [R(b, a) + gamma V(o'(b, a))],
      V(o)    = alpha log mean_b exp(Q(o, b) / alpha),
      pi(b|o) ∝ exp(Q(o, b) / alpha).

  With gamma > 0 it cooperates with a partner it has learned to be reciprocal: our
  reciprocity is what teaches it (Kains's report, Sec. 5).

``TypeAgent`` plays any of these as an opponent in a tournament, from its own seat.
"""

import numpy as np

from sdi.envs import START, IteratedMatrixGame
from sdi.inference.opponent_models import executed_moves, noise_kernel


class _Learner:
    """What both learners share: the opponent's view of a state from ours, its payoffs
    and its executed moves."""

    def __init__(self, env: IteratedMatrixGame) -> None:
        if env.n_actions != 2:
            raise ValueError("learner types need a two-action game")
        self.env = env
        states = np.arange(env.n_states)
        self._view = env.observe(states, 1)  # its observation of each of our states
        self._ours, self._theirs = executed_moves(env)
        self._kernel = noise_kernel(env)
        self.payoff = np.asarray(env.stage.payoffs[1], dtype=float).T  # R[its, ours]

    def start(self, batch_size: int) -> np.ndarray:
        """``phi_0``: what it knows before the first round."""
        raise NotImplementedError

    def intended(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        """``pi(b | s, phi)``: its intended move, from our side of the state."""
        raise NotImplementedError

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        """``U_theta``: what it knows after the round from ``state`` to ``next_state``."""
        raise NotImplementedError

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Its executed move, from our side of the state."""
        return self.intended(memory, state) @ self._kernel


class QLearnerType(_Learner):
    """Tabular Q-learning with epsilon-greedy moves (``stress_opponents.QLearner``).

    Memory: Q[o, b] on its own view. After a round with its payoff r,

        Q(o, b) <- Q(o, b) + lr [r + gamma max_b' Q(o', b') - Q(o, b)].

    Ties go to cooperating, as ``argmax`` does in the agent.
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        *,
        lr: float,
        gamma: float,
        epsilon: float,
        q0: float,
    ) -> None:
        super().__init__(env)
        self.lr, self.gamma, self.epsilon, self.q0 = lr, gamma, epsilon, q0

    def start(self, batch_size: int) -> np.ndarray:
        return np.full((batch_size, self.env.n_states, 2), float(self.q0))

    def intended(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        q = memory[np.arange(len(memory)), self._view[state]]
        greedy = np.eye(2)[q.argmax(axis=1)]
        return self.epsilon / 2 + (1 - self.epsilon) * greedy

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        games = np.arange(len(memory))
        o, o_next = self._view[state], self._view[next_state]
        b, a = self._theirs[next_state], self._ours[next_state]
        reward = self.payoff[b, a]
        target = reward + self.gamma * memory[games, o_next].max(axis=1)
        out = memory.copy()
        out[games, o, b] += self.lr * (target - memory[games, o, b])
        return out


class ModelLearnerType(_Learner):
    """Learns how we answer by counting, and soft-plans against that model (module
    docstring).

    Memory: counts n[o, a] of our executed move a after each state o of its view.

    Args:
        gamma: its discount.
        alpha: its temperature, in payoff units.
        sweeps: rounds of value iteration; gamma ** sweeps should be small.
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        *,
        gamma: float,
        alpha: float,
        sweeps: int = 40,
    ) -> None:
        super().__init__(env)
        self.gamma, self.alpha, self.sweeps = gamma, alpha, sweeps
        # next[b, a]: its view of the state after it played b and we played a
        b, a = np.meshgrid(np.arange(2), np.arange(2), indexing="ij")
        self._next = self._view[1 + 2 * a + b]  # our state is 1 + 2 (ours) + (its)

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, self.env.n_states, 2))

    def policy(self, memory: np.ndarray) -> np.ndarray:
        """``pi[game, o, b]`` against its model of us."""
        model = (memory + 0.5) / (memory.sum(axis=2, keepdims=True) + 1.0)  # m(a | o)
        n = len(memory)
        v = np.zeros((n, self.env.n_states))
        for _ in range(self.sweeps):
            future = v[:, self._next]  # [game, b, a]
            q = np.einsum("goa,ba->gob", model, self.payoff)
            q = q + self.gamma * np.einsum("goa,gba->gob", model, future)
            top = q.max(axis=2, keepdims=True)
            v = (
                top
                + self.alpha
                * np.log(np.exp((q - top) / self.alpha).mean(axis=2, keepdims=True))
            )[..., 0]
        pi = np.exp((q - q.max(axis=2, keepdims=True)) / self.alpha)
        return pi / pi.sum(axis=2, keepdims=True)

    def intended(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        return self.policy(memory)[np.arange(len(memory)), self._view[state]]

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        out = memory.copy()
        out[np.arange(len(memory)), self._view[state], self._ours[next_state]] += 1.0
        return out


class PolicyGradientType(_Learner):
    """A policy-gradient learner (REINFORCE on each round's payoff, Williams 1992).

    Memory: logits theta[o, b] on its own view, policy softmax(theta[o]). After it played
    b in o and earned r,

        theta[o, :] <- theta[o, :] + lr (r - baseline) (1[b] - pi(. | o)).

    It credits only the round's own payoff, so it is myopic. Not one of the planner's
    families: an opponent to test whether modelling learners carries over.
    """

    def __init__(
        self, env: IteratedMatrixGame, *, lr: float, baseline: float = 1.0
    ) -> None:
        super().__init__(env)
        self.lr, self.baseline = lr, baseline

    def start(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, self.env.n_states, 2))

    def intended(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        logits = memory[np.arange(len(memory)), self._view[state]]
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        games = np.arange(len(memory))
        o, b = self._view[state], self._theirs[next_state]
        reward = self.payoff[b, self._ours[next_state]]
        pi = self.intended(memory, state)
        step = self.lr * (reward - self.baseline)[:, None] * (np.eye(2)[b] - pi)
        out = memory.copy()
        out[games, o] += step
        return out


def learner_type(env: IteratedMatrixGame, rule: str, **settings) -> _Learner:
    """A learner type from a config entry: ``rule`` "q" (``QLearnerType``), "model"
    (``ModelLearnerType``) or "pg" (``PolicyGradientType``), with its settings."""
    if rule == "q":
        return QLearnerType(env, **settings)
    if rule == "model":
        return ModelLearnerType(env, **settings)
    if rule == "pg":
        return PolicyGradientType(env, **settings)
    raise ValueError(f"rule must be 'q', 'model' or 'pg', got {rule!r}")


class TypeAgent:
    """Plays a learner type as an opponent, from its own seat (shared interface).

    The type is written from its partner's side, so the agent swaps its own observation
    into that side (``env.observe(obs, 1)`` swaps the two moves back).
    """

    def __init__(self, kind: _Learner) -> None:
        self.kind = kind
        self._memory: np.ndarray | None = None
        self._last: np.ndarray | None = None

    def reset(self, batch_size: int) -> None:
        self._memory = self.kind.start(batch_size)
        self._last = None

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._memory is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        theirs = self.kind.env.observe(obs, 1)  # the state from its partner's side
        if self._last is not None:
            self._memory = self.kind.update(self._memory, self._last, theirs)
        elif np.any(obs != START):
            raise RuntimeError("the first observation must be START; call reset first")
        self._last = theirs
        p = self.kind.intended(self._memory, theirs)
        return (rng.random(len(obs)) >= p[:, 0]).astype(int)
