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

import itertools

import numpy as np

N_STATES = 5
C, D = 0, 1


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class _Memory1Learner:
    """Seat and view bookkeeping shared by the learners.

    ``last_p`` is the intended P(cooperate) of the last ``act`` (for tests and filters).
    """

    last_p: float = float("nan")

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


class ReinforceTableLearner(_Memory1Learner):
    """Tabular REINFORCE with a per-state baseline, one update per game.

    (Not the report's KL / natural-gradient learner: see "next run" in
    ``docs/results_learning_opponent.md``.) Policy ``pi(b | s) = softmax(logits[s])`` over the
    5 memory-1 states. After each game::

        logits[s, b] += eta * sum_{t: s_t = s, b_t = b} (G_t - V[s]),

    where ``G_t`` is the return-to-go (own payoffs from round t to the end of the game) and
    ``V[s]`` a running mean of ``G`` from state s over past games (``V[s] += v_lr * (G - V[s])``;
    the first visit sets ``V[s] = G``, so its advantage is 0). Unvisited (s, b) are unchanged.
    The mean of this estimate is ``d(s) pi(b | s) A(s, b)`` (``d`` the visit frequency): the
    vanilla policy-gradient direction on the logits without the ``- pi`` term, with a baseline
    shared by all rounds. Logits are clipped to ``[-clip, clip]``.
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
        self.last_p = self.p_coop(self._state(joints))
        return int(rng.random() >= self.last_p)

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
        self.last_p = _sigmoid(float(self.q[s, C] - self.q[s, D]) / self.tau)
        return int(rng.random() >= self.last_p)

    def end_game(self, joints: np.ndarray) -> None:
        self._update(joints, len(joints) - 1, terminal=True)


class FictitiousPlayLearner(_Memory1Learner):
    """Fictitious play: model the other player as a memory-1 strategy, soft-best-respond
    over the rest of the game.

    Model: ``q[s] = n[s, C] / (n[s, C] + n[s, D])``, the share of the other player's executed
    moves that were C when this learner was in state s (counts over all past games, started
    from a prior of ``kappa`` pseudo-counts split by ``p0[s]``; ``p0`` is a prior over the
    OTHER player's moves, so a start is a belief about us, not a disposition). The counts are
    of executed moves, so ``P(a_e | s) = q[s]`` already contains the other player's noise;
    only this learner's own move is flipped w.p. ``eps`` (known): ``P(b_e | b)``. Exact backward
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
        pa = np.stack(
            [q_c, 1 - q_c], 1
        )  # counts are of executed moves: noise is in them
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
        self.last_p = _sigmoid(float(q[C] - q[D]) / self.tau)
        return int(rng.random() >= self.last_p)

    def end_game(self, joints: np.ndarray) -> None:
        for t in range(len(joints)):
            self.counts[self._state(joints, t), self._moves(int(joints[t]))[1]] += 1.0


class KLNaturalLearner(_Memory1Learner):
    """The report's KL / natural-gradient learner (report Sec. 4.3, Eq. 8, Prop. 2) on a
    softmax table over the 5 memory-1 states.

    Report Eq. 8: ``pi'(b | s) is proportional to pi(b | s) exp(eta A(s, b))``, i.e. in
    logits ``logits[s, b] += eta * A(s, b)`` with the advantage ``A(s, b) = Q(s, b) - V(s)``
    of its own return under the current joint play (Prop. 2 (v): this is a natural policy
    gradient step, because ``(diag pi - pi pi^T) A = pi * A`` and sum_b pi A = 0).

    The learner never sees ``A``; it estimates it from the one game it played. With
    ``G_t`` the own return-to-go from round t, ``b_t`` the own EXECUTED move and
    ``pi_e(b | s) = (1 - eps) pi(b | s) + eps (1 - pi(b | s))`` the probability that it is
    EXECUTED (``eps`` the known execution noise; the learner treats its executed move as its
    action, so its advantage is that of executed moves),

        1[b_t = b] G_t / pi_e(b | s_t)    has conditional mean  Q(s_t, b)  (importance weight)
        G_t                               has conditional mean  V(s_t),

    so ``(1[b_t = b] / pi_e(b | s_t) - 1) G_t`` has mean ``Q(s_t, b) - V(s_t) = A(s_t, b)``. A
    baseline ``c_t`` that does not depend on ``b_t`` changes nothing in the mean, because
    ``E[(1[b_t = b] / pi_e(b | s_t) - 1) c_t] = 0``, and it cuts the variance. We use a
    PER-ROUND baseline ``c_t``: a running mean of ``G_t`` over the PAST games (``c_t += v_lr
    (G_t - c_t)``, the first game sets it to ``G_t``, so game 1 uses ``c = 0``); return-to-go
    falls by a payoff per round, so one baseline for all rounds would be wrong by a lot. The
    estimate SUMS over the visits of a state within the game::

        A_hat(s, b) = sum_{t: s_t = s} (1[b_t = b] / pi_e(b | s_t) - 1) (G_t - c_t).

    Its mean is ``sum_t P(s_t = s) A_t(s, b)``: unbiased for the advantage, weighted by how
    often the state is visited in each round. (Averaging over the ``n_s`` visits instead would
    be biased, because ``n_s`` depends on ``b_t`` through the later states.) Memory-1 states
    ALIAS histories with different rounds left: ``A_t(s, b)`` differs from round to round, so
    the learner's table converges to a visit-weighted mixture of them. ``pi_e >= eps``, so
    the importance weight is at most ``1 / eps`` and no cap is needed (``eps = 0``: weights
    can be large when ``pi`` is near 0; logits are clipped).
    Logits are clipped to ``[-clip, clip]``.
    """

    def __init__(
        self,
        payoffs: np.ndarray,
        p0: np.ndarray,
        eta: float,
        v_lr: float = 0.3,
        clip: float = 6.0,
        noise: float = 0.0,
        seat: int = 1,
    ) -> None:
        super().__init__(payoffs, seat)
        self.eta, self.v_lr, self.clip = float(eta), float(v_lr), float(clip)
        self.noise = float(noise)
        half = _logit(p0) / 2
        self.logits = np.stack([half, -half], axis=1)
        self.base: np.ndarray | None = None  # per-round baseline, set after game 1

    def p_coop(self, s: int) -> float:
        return _sigmoid(float(self.logits[s, C] - self.logits[s, D]))

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        self.last_p = self.p_coop(self._state(joints))
        return int(rng.random() >= self.last_p)

    def _returns(self, joints: np.ndarray) -> np.ndarray:
        r = np.array([self._reward(int(j)) for j in joints])
        return np.cumsum(r[::-1])[::-1]

    def advantage_estimate(self, joints: np.ndarray) -> np.ndarray:
        """``A_hat`` (5, 2) of one game (class docstring), with the current baseline."""
        T = len(joints)
        g = self._returns(joints)
        c = np.zeros(T) if self.base is None else self.base
        a_hat = np.zeros((N_STATES, 2))
        for t in range(T):
            s = self._state(joints, t)
            b = self._moves(int(joints[t]))[0]
            p_c = (1 - self.noise) * self.p_coop(s) + self.noise * (1 - self.p_coop(s))
            pi_e = np.array([p_c, 1.0 - p_c])
            w = -np.ones(2)
            w[b] += 1.0 / pi_e[b]
            a_hat[s] += w * (g[t] - c[t])
        return a_hat

    def end_game(self, joints: np.ndarray) -> None:
        a_hat = self.advantage_estimate(joints)
        g = self._returns(joints)
        self.logits = np.clip(self.logits + self.eta * a_hat, -self.clip, self.clip)
        if self.base is None:
            self.base = g.copy()
        else:
            self.base = self.base + self.v_lr * (g - self.base)


# --- held-out learners (never in the hypothesis set of sdi.inference.rule_belief) -------


class _Memory2Learner(_Memory1Learner):
    """Learners on memory-2 states: ``s = 5 c_{t-2} + c_{t-1}``, with ``c = 0`` for a round
    that has not happened and ``c = 1 + 2 own + partner`` otherwise (25 states). A start
    ``p0[5]`` (memory-1 table) is read through the LAST round component, ``p0[s % 5]``."""

    def _state2(self, joints: np.ndarray, t: int | None = None) -> int:
        t = len(joints) if t is None else t
        c = [0, 0]
        for k, back in enumerate((2, 1)):
            if t - back >= 0:
                own, partner = self._moves(int(joints[t - back]))
                c[k] = 1 + 2 * own + partner
        return 5 * c[0] + c[1]


class FictitiousPlayM2Learner(_Memory2Learner):
    """Fictitious play over MEMORY-2 states (held-out learner).

    As ``FictitiousPlayLearner`` but the model of the other player is a table over 25
    memory-2 states, and backward induction runs over them (the next state of ``s`` after
    executed moves ``(b_e, a_e)`` is ``5 (s % 5) + 1 + 2 b_e + a_e``). A hypothesis set of
    memory-1 learners cannot represent its model of us.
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
        p = np.asarray(p0, dtype=float)[np.arange(25) % 5]
        self.counts = kappa * np.stack([p, 1 - p], axis=1)
        self.r = self.payoffs[seat] if seat == 0 else self.payoffs[seat].T
        s = np.arange(25)
        self.nxt = np.stack(  # nxt[s, b_e, a_e]
            [
                np.stack([5 * (s % 5) + 1 + 2 * be + ae for ae in (0, 1)], axis=1)
                for be in (0, 1)
            ],
            axis=1,
        )

    def q_values(self, s: int, h: int) -> np.ndarray:
        e = self.noise
        q_c = self.counts[:, C] / self.counts.sum(axis=1)
        pa = np.stack([q_c, 1 - q_c], 1)
        pb = np.array([[1 - e, e], [e, 1 - e]])
        v = np.zeros(25)
        q = np.zeros((25, 2))
        for _ in range(h):
            val = self.r[None] + v[self.nxt]  # (25, b_e, a_e)
            q = np.einsum("bx,sa,sxa->sb", pb, pa, val)
            v = q.max(axis=1)
        return q[s]

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        q = self.q_values(self._state2(joints), self.n_rounds - len(joints))
        self.last_p = _sigmoid(float(q[C] - q[D]) / self.tau)
        return int(rng.random() >= self.last_p)

    def end_game(self, joints: np.ndarray) -> None:
        for t in range(len(joints)):
            self.counts[self._state2(joints, t), self._moves(int(joints[t]))[1]] += 1.0


class QEpsilonM2Learner(_Memory2Learner):
    """Q-learning with epsilon-greedy action choice on memory-2 states (held-out learner).

    Same update as ``QLearner`` (``Q[s,b] += alpha (r + gamma max Q[s'] - Q[s,b])``) but on 25
    states, and it plays ``argmax_b Q[s, b]`` with probability ``1 - eps`` and a fair coin
    otherwise, so ``P(C | s) = (1 - eps) 1[Q_C > Q_D] + eps / 2`` (ties: 1/2). Start:
    ``Q[s, C] = -Q[s, D] = p0[s % 5] - 1/2``.
    """

    def __init__(
        self,
        payoffs: np.ndarray,
        p0: np.ndarray,
        alpha_q: float,
        gamma: float,
        eps: float,
        seat: int = 1,
    ) -> None:
        super().__init__(payoffs, seat)
        self.alpha_q, self.gamma, self.eps = float(alpha_q), float(gamma), float(eps)
        half = np.asarray(p0, dtype=float)[np.arange(25) % 5] - 0.5
        self.q = np.stack([half, -half], axis=1)

    def _update(self, joints: np.ndarray, t: int, terminal: bool) -> None:
        s, s2 = self._state2(joints, t), self._state2(joints, t + 1)
        b = self._moves(int(joints[t]))[0]
        target = self._reward(int(joints[t])) + (
            0.0 if terminal else self.gamma * float(self.q[s2].max())
        )
        self.q[s, b] += self.alpha_q * (target - self.q[s, b])

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        t = len(joints)
        if t > 0:
            self._update(joints, t - 1, terminal=False)
        q = self.q[self._state2(joints)]
        greedy = 0.5 if q[C] == q[D] else float(q[C] > q[D])
        self.last_p = (1 - self.eps) * greedy + self.eps / 2
        return int(rng.random() >= self.last_p)

    def end_game(self, joints: np.ndarray) -> None:
        self._update(joints, len(joints) - 1, terminal=True)


class BushMostellerLearner(_Memory1Learner):
    """Aspiration learner (Bush-Mosteller; Macy & Flache 2002), per memory-1 state
    (held-out learner). It does not estimate any value: after each round it moves
    ``P(own move | s)`` by a stimulus

        sigma = tanh(beta (r - A)),   A the aspiration level,

    ``p <- p + lr sigma (1 - p)`` if ``sigma > 0`` and ``p <- p + lr sigma p`` if ``sigma < 0``,
    where ``p`` is the probability of the move it just made (the other move gets the
    complement). Probabilities are kept in ``[p_floor, 1 - p_floor]``. It reinforces what
    beat its aspiration, whatever the alternative would have paid: a learning rule outside
    the value, policy-gradient and best-response families.
    """

    def __init__(
        self,
        payoffs: np.ndarray,
        p0: np.ndarray,
        lr: float,
        beta: float,
        aspiration: float,
        p_floor: float = 0.01,
        seat: int = 1,
    ) -> None:
        super().__init__(payoffs, seat)
        self.lr, self.beta, self.asp, self.floor = lr, beta, aspiration, p_floor
        self.p = np.clip(np.asarray(p0, dtype=float).copy(), p_floor, 1 - p_floor)

    def _update(self, joints: np.ndarray, t: int) -> None:
        s = self._state(joints, t)
        b = self._moves(int(joints[t]))[0]
        sig = float(np.tanh(self.beta * (self._reward(int(joints[t])) - self.asp)))
        pb = self.p[s] if b == C else 1.0 - self.p[s]
        pb += self.lr * sig * ((1.0 - pb) if sig > 0 else pb)
        pb = min(max(pb, self.floor), 1.0 - self.floor)
        self.p[s] = pb if b == C else 1.0 - pb

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        t = len(joints)
        if t > 0:
            self._update(joints, t - 1)
        self.last_p = float(self.p[self._state(joints)])
        return int(rng.random() >= self.last_p)

    def end_game(self, joints: np.ndarray) -> None:
        self._update(joints, len(joints) - 1)


class HedgeMemory1Learner(_Memory1Learner):
    """Hedge (multiplicative weights; Freund & Schapire 1997) over the 32 DETERMINISTIC
    memory-1 strategies (held-out learner; the distant one: no state values, no policy
    table, no model of us).

    Each game it samples ONE strategy ``sigma`` from ``w`` and follows it (intended moves
    ``sigma[s]``, state ``s`` as in the other learners). After the game it scores EVERY
    strategy on the game just played: its counterfactual return when it replays ``sigma``
    deterministically against OUR executed moves of that game (our moves are held fixed; our
    reaction to its counterfactual moves is ignored, as in any regret-style learner), and

        log w[sigma] += eta * R_sigma.

    The start table ``p0`` is a prior: ``log w[sigma] = sum_s log P_p0(sigma[s] | s)``.
    """

    def __init__(
        self,
        payoffs: np.ndarray,
        p0: np.ndarray,
        eta: float,
        seat: int = 1,
    ) -> None:
        super().__init__(payoffs, seat)
        self.eta = float(eta)
        p0 = np.clip(np.asarray(p0, dtype=float), 1e-3, 1 - 1e-3)
        self.tables = np.array(
            list(itertools.product((0, 1), repeat=N_STATES))
        )  # 1 = C
        self.logw = np.where(self.tables == 1, np.log(p0), np.log(1 - p0)).sum(axis=1)
        self.current = 0

    def weights(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        if len(joints) == 0:
            self.current = int(rng.choice(len(self.tables), p=self.weights()))
        self.last_p = float(self.tables[self.current][self._state(joints)])
        return int(rng.random() >= self.last_p)

    def end_game(self, joints: np.ndarray) -> None:
        partner = np.array([self._moves(int(j))[1] for j in joints])
        gain = np.zeros(len(self.tables))
        for k, tab in enumerate(self.tables):
            s = 0
            for a in partner:
                own = 0 if tab[s] == 1 else 1
                gain[k] += (
                    self.payoffs[self.seat][a, own]
                    if self.seat == 1
                    else self.payoffs[self.seat][own, a]
                )
                s = 1 + 2 * own + int(a)
        self.logw = self.logw + self.eta * gain


def make_learner(
    kind: str,
    spec: dict,
    p0: np.ndarray,
    payoffs: np.ndarray,
    n_rounds: int,
    noise: float,
    seat: int = 1,
):
    """Build a learner from a config entry: ``kind`` is reinforce_table, q_learning or
    fictitious_play, kl_natural (families of ``sdi.inference.rule_belief``) or the held-out
    fictitious_play_m2, q_epsilon_m2, bush_mosteller, hedge_memory1; ``spec`` holds its hyperparameters."""
    p0 = np.asarray(p0, dtype=float)
    if kind == "reinforce_table":
        return ReinforceTableLearner(
            payoffs, p0, spec["eta"], spec["v_lr"], spec["clip"], seat
        )
    if kind == "q_learning":
        return QLearner(payoffs, p0, spec["alpha_q"], spec["gamma"], spec["tau"], seat)
    if kind == "fictitious_play":
        return FictitiousPlayLearner(
            payoffs, p0, spec["kappa"], spec["tau"], noise, n_rounds, seat
        )
    if kind == "kl_natural":
        return KLNaturalLearner(
            payoffs,
            p0,
            spec["eta"],
            spec.get("v_lr", 0.3),
            spec.get("clip", 6.0),
            noise,
            seat,
        )
    if kind == "fictitious_play_m2":
        return FictitiousPlayM2Learner(
            payoffs, p0, spec["kappa"], spec["tau"], noise, n_rounds, seat
        )
    if kind == "q_epsilon_m2":
        return QEpsilonM2Learner(
            payoffs, p0, spec["alpha_q"], spec["gamma"], spec["eps"], seat
        )
    if kind == "hedge_memory1":
        return HedgeMemory1Learner(payoffs, p0, spec["eta"], seat)
    if kind == "bush_mosteller":
        return BushMostellerLearner(
            payoffs, p0, spec["lr"], spec["beta"], spec["aspiration"], seat=seat
        )
    raise ValueError(f"unknown learner {kind!r}")
