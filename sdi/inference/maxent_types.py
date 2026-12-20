"""Opponent types as maximum-entropy reaction rules, and a prior over them learned by EM.

From VM's draft "a max-ent model of the other player" (2026-12-17). The opponent's move b,
given the shared history h, is log-linear in a few features (Jaynes 1957: the max-ent
distribution that matches chosen feature averages):

    pi_lambda(b | h) ∝ exp(lambda . f(h, b)),

    f = (nice        1[b = C],
         reciprocal  1[b = our last move],
         wsls        1[b = its last move] if its last payoff > 0, else 1[b != it],
         reputation  1[b = C] (2 mu_h - 1)),

with mu_h = (1 + n_C) / (2 + n) its belief that we cooperate, from our past moves counted
with forgetting rho (n_C <- rho n_C + 1[we cooperated], n <- rho n + 1). All features are
0 at the start where they are undefined. lambda is the type: one per point of a grid.

Each grid point is an ``OpponentType`` (``opponent_types.py``): its memory is (n_C, n), the
same for every type, so the forward filter stays Bayes' rule over lambda and the history
planner can ask "what will it think of me if I do this?" through mu.

The prior over the grid is learned from recorded games by EM, as a mixture whose
components are the grid's types (Dempster, Laird and Rubin 1977):

    E-step:  r[g, k] ∝ w_k prod_t p(x_t | h_t, lambda_k)    (the filter, over a whole game)
    M-step:  w_k <- mean_g r[g, k]

No step lowers the likelihood of the recorded games.
"""

import itertools
from collections.abc import Sequence

import numpy as np

from sdi.envs import COOPERATE, START, IteratedMatrixGame
from sdi.inference.opponent_models import executed_moves, noise_kernel

FEATURES = ("nice", "reciprocal", "wsls", "reputation")


class MaxEntType:
    """One lambda: a log-linear reaction rule with a reputation memory.

    Args:
        env: the iterated game, two actions. Its noise is the opponent's action error.
        weights: lambda, one weight per entry of ``FEATURES``.
        forget: rho, how much of its count of our moves it keeps each round.
    """

    def __init__(
        self, env: IteratedMatrixGame, weights: Sequence[float], *, forget: float = 0.9
    ) -> None:
        if env.n_actions != 2:
            raise ValueError("max-ent types need a two-action game")
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape != (len(FEATURES),):
            raise ValueError(f"need {len(FEATURES)} weights, got {self.weights.shape}")
        self.forget = forget
        self._kernel = noise_kernel(env)
        ours, theirs = executed_moves(env)
        static = np.zeros(
            (env.n_states, 2, 3)
        )  # [state, b, feature]: all but reputation
        static[:, COOPERATE, 0] = 1.0
        their_payoff = np.asarray(env.stage.payoffs)[1]  # [our move, its move]
        for s in range(env.n_states):
            if s == START:
                continue
            static[s, ours[s], 1] = 1.0
            stay = their_payoff[ours[s], theirs[s]] > 0
            for b in range(2):
                static[s, b, 2] = float((b == theirs[s]) == stay)
        self._logits = static @ self.weights[:3]  # [state, b]
        self._ours = ours

    def start(self, batch_size: int) -> np.ndarray:
        """``(n_C, n) = (0, 0)``: no moves of ours seen yet."""
        return np.zeros((batch_size, 2))

    def intended(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        """``pi_lambda(b | h)``, shape (B, 2)."""
        mu = (1 + memory[:, 0]) / (2 + memory[:, 1])
        logits = self._logits[state].copy()
        logits[:, COOPERATE] += self.weights[3] * (2 * mu - 1)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, memory: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Its executed move: ``pi_lambda K``."""
        return self.intended(memory, state) @ self._kernel

    def update(
        self, memory: np.ndarray, state: np.ndarray, next_state: np.ndarray
    ) -> np.ndarray:
        cooperated = (self._ours[next_state] == COOPERATE).astype(float)
        return np.column_stack(
            [self.forget * memory[:, 0] + cooperated, self.forget * memory[:, 1] + 1]
        )


def grid(
    env: IteratedMatrixGame, values: Sequence[float], *, forget: float = 0.9
) -> list[MaxEntType]:
    """One type per point of ``values`` ^ 4 (every feature takes every value)."""
    return [
        MaxEntType(env, w, forget=forget)
        for w in itertools.product(values, repeat=len(FEATURES))
    ]


def game_log_likelihoods(types: Sequence, states: np.ndarray) -> np.ndarray:
    """``log p(game g | type k)``, shape (G, K): the filter run over whole games.

    Args:
        types: ``OpponentType``s.
        states: ``states[g, t]`` from our side, ``START`` first, shape (G, T + 1).
    """
    states = np.asarray(states)
    games = np.arange(len(states))
    out = np.zeros((len(states), len(types)))
    for k, kind in enumerate(types):
        memory = kind.start(len(states))
        for t in range(states.shape[1] - 1):
            s, s_next = states[:, t], states[:, t + 1]
            theirs = (s_next - 1) % 2
            out[:, k] += np.log(kind.predict(memory, s)[games, theirs])
            memory = kind.update(memory, s, s_next)
    return out


def game_log_likelihoods_soft(
    types: Sequence, states: np.ndarray, evidence: np.ndarray
) -> np.ndarray:
    """``log p(game g | type k)`` when moves are not seen, only evidence about them
    (the Coin Game, as ``Planner.update_soft``):

        log p(g | k) = sum_t log sum_x p_k(x | s_t, m_t) evidence[g, t, 1, x].

    Args:
        states: the behaviour game's states, ``START`` first, shape (G, T).
        evidence: ``evidence[g, t, player, x]``, shape (G, T - 1, 2, 2).
    """
    out = np.zeros((len(states), len(types)))
    for k, kind in enumerate(types):
        memory = kind.start(len(states))
        for t in range(states.shape[1] - 1):
            s, e = states[:, t], evidence[:, t]
            out[:, k] += np.log(np.einsum("gx,gx->g", kind.predict(memory, s), e[:, 1]))
            memory = kind.update_soft(memory, s, states[:, t + 1], e)
    return out


def em_prior(
    log_likelihoods: np.ndarray,
    *,
    pseudo_count: float = 0.0,
    centre: np.ndarray | None = None,
    iterations: int = 500,
    tol: float = 1e-9,
) -> tuple[np.ndarray, list[float]]:
    """Mixture weights over the types that best explain the games, by EM.

    With ``pseudo_count`` c > 0 it is MAP-EM under a symmetric Dirichlet(1 + c) prior on
    the weights (Bishop 2006, Sec. 2.2.1 and 9.2): the M-step becomes

        w_k <- (sum_g r[g, k] + c) / (G + K c),

    as if every type had also been seen in c games. A type the data never shows keeps
    c / (G + K c) instead of going to 0.

    With ``centre`` p0 (a prior over the types set by hand) the pseudo-games are shared
    out as p0 says, c_k = c K p0_k, a Dirichlet centred on p0:

        w_k <- (sum_g r[g, k] + c K p0_k) / (G + K c).

    So c is how far the hand-set prior is trusted against the data: c = 0 is plain EM,
    a large c returns p0.

    Args:
        log_likelihoods: ``log p(game g | type k)``, shape (G, K).
        pseudo_count: c.
        centre: p0, shape (K,); left out, every type gets c.

    Returns:
        ``(w, history)``: the weights, and the log-likelihood of the games before each
        step (it never decreases).
    """
    n_games, n_types = log_likelihoods.shape
    log_w = np.full(n_types, -np.log(n_types))
    counts = np.full(n_types, float(pseudo_count))
    if centre is not None:
        centre = np.asarray(centre, dtype=float)
        counts = pseudo_count * n_types * centre / centre.sum()
    history: list[float] = []
    for _ in range(iterations):
        joint = log_w + log_likelihoods
        top = joint.max(axis=1, keepdims=True)
        per_game = top[:, 0] + np.log(np.exp(joint - top).sum(axis=1))
        history.append(
            float(per_game.sum())
            + float(np.sum(counts[np.isfinite(log_w)] * log_w[np.isfinite(log_w)]))
        )
        responsibilities = np.exp(joint - per_game[:, None])  # E-step
        w = (responsibilities.sum(axis=0) + counts) / (
            n_games + n_types * pseudo_count
        )  # M-step
        with np.errstate(divide="ignore"):
            log_w = np.log(w)
        if len(history) > 1 and history[-1] - history[-2] < tol:
            break
    return np.exp(log_w), history
