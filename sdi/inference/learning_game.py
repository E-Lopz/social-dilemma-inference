"""The learning game, and its exact solution: a soft Bellman backup with a shaped Q.

We play episodes k = 0 .. K with one policy pi. The opponent plays pi2_k = softmax(phi_k)
and learns between episodes from its exact values against us,

    phi_{k+1}(x, b) = rho phi_k(x, b) + eta Q2_k(x, b).

rho = 1 is the KL-proximal (natural gradient) learner, rho = 0 the memoryless opponent of
LOQA and AdAlign. We maximise our soft return, weighted over the episodes,

    L(pi) = sum_k c_k V1(pi, phi_k),    V1 = E[sum_t gamma^t (r1_t + alpha H(pi(. | x_t)))].

``weights`` (0, 1) is the report's one-step look-ahead J (its Eq. 37), and
``episode_weights`` gives its multi-episode objective (Eq. 36).

Every method reads the same ``LearningGame``: the same states, payoffs, opponent and
learning rule. Only how they sum over the states differs (exactly here, over played
episodes in ``sdi/agents/shaped.py``).

The exact gradient (derivation: the chain rule, run backwards over episodes). With
A1(x, b) = Q1(x, b) - mean, and w_k(x) the discounted chance of reaching x,

    values     Q1_k, Q2_k, V1_k, V2_k                          backward over rounds
    reach      w_k                                             forward over rounds
    lam_k(x, b) = dL / dphi_k(x, b)                            backward over episodes
                = c_k w_k pi2_k A1_k + rho lam_{k+1} + eta m_k pi2_k A2_k
    mu_k(x, b)  = lam_{k+1}(x, b)        what we gain if the opponent leans towards b
    m_k(x)      = sensitivity of sum mu_k Q2_k to V2_k(x)      forward over rounds
    m_k(x')     = gamma sum_{x, a, b -> x'} pi(a | x) [mu_k(x, b) + m_k(x) pi2_k(b | x)]

and then, with N(x) = sum_k c_k w_k(x),

    N Q*(x, a) = sum_k [c_k w_k Q1_k(x, a) + eta sum_b (mu_k + m_k pi2_k)(x, b) Q2_k(x, a, b)]
    dL / dtheta(x, a) = N pi(a | x) [Q*(x, a) - alpha log pi(a | x) - mean over a].

So where N > 0, pi is stationary exactly when pi = softmax(Q* / alpha): Levine's (2018,
arXiv:1805.00909) soft Bellman policy with Q* for Q1. Without learning (K = 0) the last
term is gone and this is the ordinary backup. Stationary does not mean best, hence the
line search and the random starts of ``solve``.

With action errors, a and b are the intended moves and the kernel K[a, e] gives the
executed ones; states record executed moves.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from sdi.envs import START, IteratedMatrixGame
from sdi.envs.tables import noise_kernel

Memory = Callable[[tuple, int, int], tuple]


def _full(key: tuple, a: int, b: int) -> tuple:
    return (*key, (a, b))


def _last(key: tuple, a: int, b: int) -> tuple:
    return ((a, b),)


def _last_count(key: tuple, a: int, b: int) -> tuple:
    """The last joint move and how often the opponent has not cooperated (b > 0)."""
    return ((a, b), (key[1] if key else 0) + (b > 0))


MEMORIES: dict[str, Memory] = {"full": _full, "last": _last, "last_count": _last_count}
"""What both players remember: the next key from the key and the executed moves."""


@dataclass(frozen=True, eq=False)
class LearningGame:
    """One game against one learning opponent: everything the methods share.

    States of all rounds are numbered together, round 0's single state first. Index X =
    ``n_states`` stands for "the game is over".

    Attributes:
        rounds: ``rounds[t]`` is the slice of the states before round t.
        next_state: ``[x, e0, e1]``, the state after the executed moves.
        rewards: ``[x, e0, e1, i]``, player i's payoff.
        kernel: ``K[a, e]``, the action errors.
        phi0: ``[x, b]``, the opponent's logits in episode 0.
        last: ``[x]``, the last joint move in our view, numbered as the env's states.
        features: ``[x, f]``, the same state as inputs for a network.
        gamma, alpha: our (and its) discount, and our temperature.
        eta, rho: the opponent's learning rate and how much of its policy it keeps. In a
            pool of learners with different rates, eta is ``[x, 1]``, the rate of the
            learner that state x belongs to.
        weights: ``c_k``; the opponent learns ``len(weights) - 1`` times.
        initial: the chance of each state of round 0: 1 for one known learner.
        seen: ``[x]``, what our policy sees of the state, so ``pi[seen[x]]`` is its row;
            None if it sees the state itself.

    ``initial`` and ``seen`` are left at their defaults by the report's model. Only the
    experiment in ``sdi/inference/learner_pool.py`` sets them.
    """

    rounds: tuple[slice, ...]
    next_state: np.ndarray
    rewards: np.ndarray
    kernel: np.ndarray
    phi0: np.ndarray
    last: np.ndarray
    features: np.ndarray
    gamma: float
    alpha: float
    eta: float | np.ndarray
    rho: float = 1.0
    weights: tuple[float, ...] = (0.0, 1.0)
    initial: tuple[float, ...] = (1.0,)
    seen: np.ndarray | None = None

    @property
    def n_states(self) -> int:
        return len(self.phi0)

    @property
    def n_seen(self) -> int:
        """Rows of our policy."""
        return self.n_states if self.seen is None else int(self.seen.max()) + 1

    @property
    def n_actions(self) -> int:
        return len(self.kernel)


def episode_weights(survival: float, n_updates: int) -> tuple[float, ...]:
    """The report's ``(1 - lambda) lambda^k``, with all that is left on the last one."""
    c = [(1 - survival) * survival**k for k in range(n_updates)]
    return (*c, survival**n_updates)


def learning_game(
    env: IteratedMatrixGame,
    *,
    memory: str,
    gamma: float,
    alpha: float,
    eta: float,
    rho: float = 1.0,
    weights: Sequence[float] = (0.0, 1.0),
    opponent: np.ndarray | None = None,
    floor: float = 0.01,
) -> LearningGame:
    """The learning game over ``env``, with the states that ``memory`` tells apart.

    Args:
        opponent: its first policy, a memory-1 table ``pi[obs, b]`` in its own view;
            uniform if not given.
        floor: the least probability of a move in that policy. A softmax learner cannot
            hold a probability of exactly 0, and from very near 0 it would never move.
    """
    if memory not in MEMORIES:
        raise ValueError(f"unknown memory {memory}; have {list(MEMORIES)}")
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    step, n, T = MEMORIES[memory], env.n_actions, env.n_rounds
    layers, moves = [{(): 0}], []
    for t in range(T):
        after: dict[tuple, int] = {}
        table = np.zeros((len(layers[t]), n, n), dtype=np.int64)
        for key, i in layers[t].items():
            for a in range(n):
                for b in range(n):
                    table[i, a, b] = after.setdefault(step(key, a, b), len(after))
        moves.append(table)
        layers.append(after)
    starts = np.cumsum([0] + [len(layer) for layer in layers[:T]])
    rounds = tuple(slice(starts[t], starts[t + 1]) for t in range(T))
    X = int(starts[T])
    next_state = np.concatenate(
        [moves[t] + starts[t + 1] for t in range(T - 1)]
        + [np.full_like(moves[T - 1], X)]
    )

    last = np.full(X, START)
    features = np.zeros((X, T * n * n + n * n + 3))
    for t in range(T):
        for key, i in layers[t].items():
            x = starts[t] + i
            features[x, -1], features[x, -2] = 1.0, t / T
            if not key:
                continue
            a, b = key[-1] if memory == "full" else key[0]
            last[x] = 1 + n * a + b
            features[x, T * n * n + n * a + b] = 1.0
            if memory == "full":
                for k, (a_k, b_k) in enumerate(key):
                    features[x, k * n * n + n * a_k + b_k] = 1.0
            elif memory == "last_count":
                features[x, -3] = key[1] / T
    features = features[:, (features != 0).any(axis=0)]

    if opponent is None:
        opponent = np.full((env.n_states, n), 1 / n)
    policy = np.asarray(opponent, dtype=float)[env.observe(last, 1)]
    policy = (1 - n * floor) * policy + floor
    rewards = np.broadcast_to(np.moveaxis(env.stage.payoffs, 0, -1), (X, n, n, 2))
    return LearningGame(
        rounds, next_state, rewards, noise_kernel(n, env.noise),
        np.log(np.maximum(policy, 1e-300)), last, features, gamma, alpha, eta, rho, tuple(float(c) for c in weights),
    )  # fmt: skip


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


# --- the messages within one episode ------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Values:
    """Both players' values in one episode. ``q[x, a, b, i]`` is over intended moves and
    ``v[x, i]``; ours is soft, with the entropy of round t in ``v`` and not in ``q``."""

    q: np.ndarray
    v: np.ndarray


def backward(game: LearningGame, pi: np.ndarray, pi2: np.ndarray) -> Values:
    """Q_i(x, a, b) = E[r_i + gamma V_i(x')],  V_i(x) = E[Q_i] (+ alpha H(pi) for us)."""
    X, n, K = game.n_states, game.n_actions, game.kernel
    v = np.zeros((X + 1, 2))
    q = np.zeros((X, n, n, 2))
    bonus = -game.alpha * (pi * np.log(np.maximum(pi, 1e-300))).sum(axis=1)
    errors = not np.array_equal(K, np.eye(n))
    joint = (pi[:, :, None] * pi2[:, None, :])[..., None]
    for s in reversed(game.rounds):
        here = game.rewards[s] + game.gamma * v[game.next_state[s]]
        if errors:  # two products of two, much cheaper than one of three
            here = np.einsum("bf,xefi->xebi", K, here)
            here = np.einsum("ae,xebi->xabi", K, here)
        q[s] = here
        v[s] = (joint[s] * here).sum(axis=(1, 2))
        v[s, 0] += bonus[s]
    return Values(q, v[:-1])


def _push(
    game: LearningGame, pi: np.ndarray, start: np.ndarray, source: np.ndarray, rate
) -> np.ndarray:
    """The forward recursion that ``reach`` and ``m`` share:

    f(x') = start(x') + gamma sum_{x, a, b -> x'} pi(a | x) [source(x, b) + f(x) rate(x, b)].
    """
    K = game.kernel
    own = pi @ K
    f = np.append(start, 0.0)
    for s in game.rounds:
        theirs = (source[s] + f[s, None] * rate[s]) @ K
        flow = game.gamma * own[s][:, :, None] * theirs[:, None, :]
        # Every round leads only to the next one, so only that part of f is added to.
        to = game.next_state[s]
        low = to.min()
        add = np.bincount((to - low).ravel(), flow.ravel())
        f[low : low + len(add)] += add
    return f[:-1]


def reach(game: LearningGame, pi: np.ndarray, pi2: np.ndarray) -> np.ndarray:
    """``w(x) = gamma^t P(x)``: the discounted chance of reaching each state."""
    start = np.zeros(game.n_states)
    start[game.rounds[0]] = game.initial
    return _push(game, pi, start, np.zeros_like(pi2), pi2)


# --- over the episodes --------------------------------------------------------------------


def opponents(game: LearningGame, pi: np.ndarray) -> tuple[list, list]:
    """The opponent's policy in every episode, and both players' values in it."""
    phi, policies, values = game.phi0, [], []
    for k in range(len(game.weights)):
        if k:
            q2 = np.einsum("xa,xab->xb", pi, values[-1].q[..., 1])
            phi = game.rho * phi + game.eta * q2
        policies.append(softmax(phi))
        values.append(backward(game, pi, policies[-1]))
    return policies, values


def objective(game: LearningGame, pi: np.ndarray) -> float:
    """``L(pi) = sum_k c_k V1(pi, phi_k)``, averaged over the learners of a pool."""
    if game.seen is not None:
        pi = pi[game.seen]
    return _total(game, opponents(game, pi)[1])


def _total(game: LearningGame, values: list[Values]) -> float:
    starts = [v.v[game.rounds[0], 0] @ np.array(game.initial) for v in values]
    return float(np.dot(game.weights, starts))


@dataclass(frozen=True, eq=False)
class Shaped:
    """``n[x]``, ``n_q[x, a] = N Q*`` and the objective ``value`` (module docstring)."""

    n: np.ndarray
    n_q: np.ndarray
    value: float

    def gradient(self, game: LearningGame, pi: np.ndarray) -> np.ndarray:
        """``dL / dtheta(x, a)`` for a table of logits."""
        soft = self.n_q - game.alpha * self.n[:, None] * np.log(np.maximum(pi, 1e-300))
        return pi * (soft - (pi * soft).sum(axis=1, keepdims=True))


def shaped_backup(game: LearningGame, pi: np.ndarray) -> Shaped:
    """All the messages of the module docstring, for one policy of ours."""
    if game.seen is not None:
        pi = pi[game.seen]
    policies, values = opponents(game, pi)
    n, n_q, lam = np.zeros(game.n_states), np.zeros_like(pi), np.zeros_like(pi)
    for k in reversed(range(len(game.weights))):
        pi2, q = policies[k], values[k].q
        w = game.weights[k] * reach(game, pi, pi2)
        n += w
        n_q += w[:, None] * np.einsum("xb,xab->xa", pi2, q[..., 0])
        q1_b, q2_b = np.einsum("xa,xabi->ixb", pi, q)
        mu, m = lam, np.zeros(game.n_states)
        if k + 1 < len(game.weights):
            m = _push(game, pi, m, mu, pi2)
            n_q += game.eta * np.einsum("xb,xab->xa", mu + m[:, None] * pi2, q[..., 1])
        lean = w[:, None] * _centred(q1_b, pi2) + game.eta * m[:, None] * _centred(
            q2_b, pi2
        )
        lam = pi2 * lean + game.rho * mu
    if game.seen is not None:
        n = np.bincount(game.seen, n)
        n_q = np.stack([np.bincount(game.seen, column) for column in n_q.T], axis=1)
    return Shaped(n, n_q, _total(game, values))


def _centred(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    return q - (p * q).sum(axis=1, keepdims=True)


# --- solving ------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Solution:
    """``pi[x, a]``, its objective, whether it met the stationary condition, and the
    objective each start reached (they differ when there are several local optima)."""

    pi: np.ndarray
    value: float
    converged: bool
    starts: tuple[float, ...]


def solve(
    game: LearningGame,
    *,
    seed: int,
    n_starts: int = 4,
    iterations: int = 2000,
    tol: float = 1e-9,
    first: np.ndarray | None = None,
) -> Solution:
    """Climb L by stepping towards softmax(Q* / alpha), from uniform and random starts.

    Each step moves the logits a fraction s of the way,

        log pi <- log pi + s (Q* / alpha - log pi),

    which is always uphill for small s (it is the gradient above, divided by N pi). s
    doubles after a success and halves until L does not fall. Stops when the expected
    gain of a step, sum_x N Var_pi(Q* - alpha log pi), is below ``tol``.

    ``first`` replaces the uniform start, for example with the solution for fewer updates:
    with many updates the climb from uniform can end on a poor local optimum.
    """
    rng = np.random.default_rng(seed)
    best, reached = None, []
    for start in range(n_starts):
        shape = (game.n_seen, game.n_actions)
        logits = rng.normal(size=shape) * 2 if start else np.zeros(shape)
        pi, step, converged = softmax(logits), 0.5, False
        if first is not None and start == 0:
            pi = first
        now = shaped_backup(game, pi)
        for _ in range(iterations):
            log_pi = np.log(np.maximum(pi, 1e-300))
            target = now.n_q / np.maximum(now.n, 1e-300)[:, None] / game.alpha
            move = _centred(target - log_pi, pi)
            if game.alpha**2 * (now.n[:, None] * pi * move**2).sum() < tol:
                converged = True
                break
            # A rare state can ask for a huge jump; no logit needs to move more than this.
            move = np.clip(move, -20, 20)
            while step > 1e-12:
                tried = softmax(log_pi + step * move)
                value = objective(game, tried)
                if value >= now.value:
                    break
                step /= 2
            else:
                break
            pi, now = tried, shaped_backup(game, tried)
            step = min(1.0, 2 * step)
        reached.append(now.value)
        if best is None or now.value > best.value:
            best = Solution(pi, now.value, converged, ())
    assert best is not None
    return Solution(best.pi, best.value, best.converged, tuple(reached))
