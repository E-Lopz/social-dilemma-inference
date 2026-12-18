"""Learning opponents our agents do NOT model (docs/results_learning_opponent.md).

``MaxEntLearner`` (``learning_aware.py``) learns by the exact rule our agents assume. The
three learners here use other state representations and other update rules, so they test
whether the agents' edge survives a wrong model of the opponent. All three play memory-1
states from their own view: 0 = start, then ``1 + 2 * own + partner`` (CC, CD, DC, DD;
0 = cooperate, 1 = defect), as the memory-1 tables of ``sdi.agents.fixed``.

Interface (``sdi.evaluation.learning_match``): ``begin_game()``, ``act(joints, rng)`` with
the executed joint codes ``j = 2 * seat0 + seat1`` of this game so far, ``end_game(joints)``.
``seat`` says which seat the learner sits in (default 1). They are deterministic given the
rng that is passed to ``act``.

A "start" is a table ``p0[5]`` of cooperation probabilities per state. Each learner turns it
into its own initial state (logits, Q-values or a prior over the other player's play).
"""

import numpy as np

N_STATES = 5
C, D = 0, 1


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class _Memory1Learner:
    """Seat and view bookkeeping shared by the three learners."""

    def __init__(self, payoffs: np.ndarray, seat: int = 1) -> None:
        self.payoffs, self.seat = np.asarray(payoffs, dtype=float), seat

    def _moves(self, j: int) -> tuple[int, int]:
        """(own, partner) executed moves of joint code ``j``."""
        a0, a1 = j >> 1, j & 1
        return (a0, a1) if self.seat == 0 else (a1, a0)

    def _state(self, joints: np.ndarray, t: int | None = None) -> int:
        """Memory-1 state before round ``t`` (default: after all of ``joints``)."""
        t = len(joints) if t is None else t
        if t == 0:
            return 0
        own, partner = self._moves(int(joints[t - 1]))
        return 1 + 2 * own + partner

    def _reward(self, j: int) -> float:
        return float(self.payoffs[self.seat, j >> 1, j & 1])

    def begin_game(self) -> None:
        pass


class NaturalGradientLearner(_Memory1Learner):
    """Tabular softmax policy, one KL / natural-gradient step per game.

    Policy ``pi(b | s) = softmax(logits[s])`` over the 5 memory-1 states. After each game,
    mirror ascent (report.pdf Eq. 8 / Prop. 2: a natural-gradient step on a softmax table)::

        pi_new(b | s) ∝ pi_old(b | s) * exp(eta * A_hat(s, b)),
        i.e.  logits[s, b] += eta * A_hat(s, b).

    Advantage estimate from the game just played: for each visit at round t to state s with
    executed move b, ``G_t - V[s]``, where ``G_t`` is the return-to-go (sum of own payoffs
    from round t to the end of the game) and ``V[s]`` a running mean of ``G`` from state s
    over past games (``V[s] += v_lr * (G - V[s])``; the first visit sets ``V[s] = G``, so its
    advantage is 0). A visit adds its advantage to ``A_hat(s, b)``; unvisited (s, b) get 0.
    Why this: with a single game per update, a within-game baseline would be zero for every
    state visited once; the running mean is a cheap value function, and the visit-weighted
    sample is the usual unbiased estimate of ``pi(b|s) A(s, b)``. Logits are clipped to
    ``[-clip, clip]``.
    """

    def __init__(
        self,
        payoffs: np.ndarray,
        p0: np.ndarray,
        eta: float,
        v_lr: float = 0.3,
        clip: float = 6.0,
        seat: int = 1,
    ) -> None:
        super().__init__(payoffs, seat)
        self.eta, self.v_lr, self.clip = float(eta), float(v_lr), float(clip)
        half = _logit(p0) / 2
        self.logits = np.stack([half, -half], axis=1)  # (5, 2): [C, D]
        self.v = np.zeros(N_STATES)
        self.seen = np.zeros(N_STATES, dtype=bool)

    def p_coop(self, s: int) -> float:
        return _sigmoid(float(self.logits[s, C] - self.logits[s, D]))

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        return int(rng.random() >= self.p_coop(self._state(joints)))

    def end_game(self, joints: np.ndarray) -> None:
        T = len(joints)
        r = np.array([self._reward(int(j)) for j in joints])
        g = np.cumsum(r[::-1])[::-1]
        states = [self._state(joints, t) for t in range(T)]
        adv = np.zeros((N_STATES, 2))
        for t in range(T):
            s = states[t]
            if self.seen[s]:
                adv[s, self._moves(int(joints[t]))[0]] += g[t] - self.v[s]
        for t in range(T):  # value update after the advantages used the old values
            s = states[t]
            if self.seen[s]:
                self.v[s] += self.v_lr * (g[t] - self.v[s])
            else:
                self.v[s], self.seen[s] = g[t], True
        self.logits = np.clip(self.logits + self.eta * adv, -self.clip, self.clip)


class QLearner(_Memory1Learner):
    """Q-learning on the last joint move, updated every round, softmax action choice.

    ``Q[s, b]`` over the 5 memory-1 states. After round t with executed own move b, reward
    r and next state s' (Watkins 1989; Sutton & Barto Eq. 6.8)::

        Q[s, b] += alpha_q * (r + gamma * max_b' Q[s', b'] - Q[s, b]),

    with target ``r`` after the last round of a game (terminal). The update of round t runs
    at the start of ``act`` of round t + 1 (or in ``end_game`` for the last round). It acts
    by ``P(C | s) = sigmoid((Q[s, C] - Q[s, D]) / tau)``. Q persists across games. The
    start sets ``Q[s, C] - Q[s, D] = tau * logit(p0[s])``.
    """

    def __init__(
        self,
        payoffs: np.ndarray,
        p0: np.ndarray,
        alpha_q: float,
        gamma: float,
        tau: float,
        seat: int = 1,
    ) -> None:
        super().__init__(payoffs, seat)
        self.alpha_q, self.gamma, self.tau = float(alpha_q), float(gamma), float(tau)
        half = tau * _logit(p0) / 2
        self.q = np.stack([half, -half], axis=1)

    def _update(self, joints: np.ndarray, t: int, terminal: bool) -> None:
        """Update for round ``t`` (0-based) from ``joints[: t + 1]``."""
        s, s2 = self._state(joints, t), self._state(joints, t + 1)
        b = self._moves(int(joints[t]))[0]
        target = self._reward(int(joints[t])) + (
            0.0 if terminal else self.gamma * float(self.q[s2].max())
        )
        self.q[s, b] += self.alpha_q * (target - self.q[s, b])

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        t = len(joints)
        if t > 0:
            self._update(joints, t - 1, terminal=False)
        s = self._state(joints)
        p = _sigmoid(float(self.q[s, C] - self.q[s, D]) / self.tau)
        return int(rng.random() >= p)

    def end_game(self, joints: np.ndarray) -> None:
        self._update(joints, len(joints) - 1, terminal=True)


class FictitiousPlayLearner(_Memory1Learner):
    """Fictitious play: model the other player as a memory-1 strategy, soft-best-respond
    over the rest of the game.

    Model: ``q[s] = n[s, C] / (n[s, C] + n[s, D])``, the share of the other player's executed
    moves that were C when this learner was in state s (counts over all past games, started
    from a prior of ``kappa`` pseudo-counts split by ``p0[s]``). With execution noise ``eps``
    (known), the executed move of either player is flipped w.p. eps. Exact backward
    induction on the 5 states with ``h`` rounds left::

        Q_h(s, b) = sum_{b_e, a_e} P(b_e | b) P(a_e | s)
                    * [ r(b_e, a_e) + V_{h-1}(1 + 2 b_e + a_e) ],
        V_h(s) = max_b Q_h(s, b),   V_0 = 0,

    and it plays ``P(C | s) = sigmoid((Q_h(s, C) - Q_h(s, D)) / tau)``. Counts update at the
    end of each game from the executed moves. Like the Bayesian agents it ignores that its
    play changes the other player's later play (no shaping).
    """

    def __init__(
        self,
        payoffs: np.ndarray,
        p0: np.ndarray,
        kappa: float,
        tau: float,
        noise: float,
        n_rounds: int,
        seat: int = 1,
    ) -> None:
        super().__init__(payoffs, seat)
        self.tau, self.noise, self.n_rounds = float(tau), float(noise), int(n_rounds)
        p0 = np.asarray(p0, dtype=float)
        self.counts = kappa * np.stack([p0, 1 - p0], axis=1)  # (5, 2): [C, D]
        self.r = (
            self.payoffs[seat] if seat == 0 else self.payoffs[seat].T
        )  # [own, other]

    def q_values(self, s: int, h: int) -> np.ndarray:
        """``Q_h(s, .)`` against the current model of the other player."""
        e = self.noise
        q_c = self.counts[:, C] / self.counts.sum(axis=1)
        pa = np.stack([q_c * (1 - e) + (1 - q_c) * e, q_c * e + (1 - q_c) * (1 - e)], 1)
        pb = np.array([[1 - e, e], [e, 1 - e]])  # pb[b, b_e]
        v = np.zeros(N_STATES)
        q = np.zeros((N_STATES, 2))
        for _ in range(h):
            nxt = np.array([[v[1 + 2 * be + ae] for ae in (0, 1)] for be in (0, 1)])
            q = np.einsum("bx,sa,xa->sb", pb, pa, self.r + nxt)
            v = q.max(axis=1)
        return q[s]

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        h = self.n_rounds - len(joints)
        q = self.q_values(self._state(joints), h)
        return int(rng.random() >= _sigmoid(float(q[C] - q[D]) / self.tau))

    def end_game(self, joints: np.ndarray) -> None:
        for t in range(len(joints)):
            self.counts[self._state(joints, t), self._moves(int(joints[t]))[1]] += 1.0


def make_learner(
    kind: str,
    spec: dict,
    p0: np.ndarray,
    payoffs: np.ndarray,
    n_rounds: int,
    noise: float,
    seat: int = 1,
):
    """Build a learner from a config entry: ``kind`` is natural_gradient, q_learning or
    fictitious_play; ``spec`` holds its hyperparameters."""
    p0 = np.asarray(p0, dtype=float)
    if kind == "natural_gradient":
        return NaturalGradientLearner(
            payoffs, p0, spec["eta"], spec["v_lr"], spec["clip"], seat
        )
    if kind == "q_learning":
        return QLearner(payoffs, p0, spec["alpha_q"], spec["gamma"], spec["tau"], seat)
    if kind == "fictitious_play":
        return FictitiousPlayLearner(
            payoffs, p0, spec["kappa"], spec["tau"], noise, n_rounds, seat
        )
    raise ValueError(f"unknown learner {kind!r}")
