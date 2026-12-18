"""A reactive model of the opponent: how it answers, not who it is. Our second design.

The history planner (``sdi/inference/history_planner.py``) keeps a belief over a list of
opponents it was told about. This agent is told nothing about the field. It assumes only
that the opponent's next move depends on the last round, like every memory-1 strategy
(AllC, AllD, TFT, GTFT, WSLS, Grim's table, Extort2, Random), and learns how.

Graphical model, per game (our view; s_t is the state before round t, s_0 = START):

    phi_s ∈ [0, 1]             P(opponent intends C | context s), one per context
    k ~ Cat(w)                 archetype of the current segment: reciprocal, nice, ...
    phi_s | k ~ Beta_k(s)      the archetype's prior, on a grid
    r_t                        run length: rounds since the opponent last changed;
                               r_t = 0 with probability h (hazard), then (k, phi) are
                               drawn again from the prior
    u_t ~ Bern(phi_{s_t})      its intended move
    y_t                        its executed move: u_t, flipped with probability eps

Inference is exact on the grid: the online changepoint filter of Adams & MacKay (2007).
Each possible run length r keeps its segment's log-likelihood grid L_r[s, g]; with Z_r =
Σ_k w_k Π_s Σ_g prior_k[s, g] exp(L_r[s, g]), a new move y in context s has, for that
run, predictive Z_r(+y) / Z_r, and

    P(r_t = r + 1) ∝ P(r_{t-1} = r) (1 - h) Z_r(+y) / Z_r          (it goes on)
    P(r_t = 0)     ∝ h Σ_r P(r_{t-1} = r) Z_0(y) / Z_0               (it changed)

The table it plans against is the posterior mean, φ̄_s = Σ_r P(r) E[phi_s | segment r].

Acting: the soft Bellman backup of the remaining rounds against that memory-1 table
(``soft_backup``'s variational backup, batched over games and tested against it):

    Q_t(s, a) = Σ_{x, y} K(x | a) P(y | s) [R(x, y) + V_{t+1}(1 + 2x + y)]
    V_t(s)    = alpha log mean_a exp(Q_t(s, a) / alpha),   pi ∝ exp(Q / alpha)

It plans as if it knew the table (certainty equivalence): it does not try moves only to
learn, and it does not plan for future changes. It cares about its own payoff only.
"""

import numpy as np

from sdi.envs import START, IteratedMatrixGame
from sdi.inference.opponent_models import executed_moves, noise_kernel, soft_value

# Default archetypes: P(intends C) for [first round, after CC, CD, DC, DD], in OUR view
# (CD: we cooperated, it defected), so the swap of the memory-1 tables, which are
# written from their owner's side.
ARCHETYPES = {
    "reciprocal": [1.0, 1.0, 1.0, 0.0, 0.0],  # TFT: copies our last move
    "nice": [1.0, 1.0, 1.0, 1.0, 1.0],
    "nasty": [0.0, 0.0, 0.0, 0.0, 0.0],
    "unknown": [0.5, 0.5, 0.5, 0.5, 0.5],  # with strength 0: uniform
}
STRENGTHS = {"reciprocal": 2.0, "nice": 2.0, "nasty": 2.0, "unknown": 0.0}


def beta_grid(grid: np.ndarray, mean: np.ndarray, strength: float) -> np.ndarray:
    """``prior[s, g]``: Beta(1 + n m_s, 1 + n (1 - m_s)) on the grid, normalised."""
    mean = np.asarray(mean, dtype=float)[:, None]
    log = strength * (mean * np.log(grid) + (1 - mean) * np.log1p(-grid))
    prior = np.exp(log - log.max(axis=1, keepdims=True))
    return prior / prior.sum(axis=1, keepdims=True)


class ReactiveModel:
    """The changepoint filter of the module docstring, batched over games.

    Memory, per game: ``log_run[r]`` and ``lik[r, s, g]``, for run lengths r = 0 .. R - 1.

    Args:
        n_contexts: number of contexts.
        archetypes: ``mean[k, s]``, each archetype's expected P(C) per context.
        strengths: ``n[k]``, how many observations each archetype's prior is worth.
        weights: ``w[k]``, prior over archetypes.
        hazard: h, the chance per round that the opponent changes.
        max_run: R, the longest run length kept (the game's length is enough).
        n_grid: grid points for each phi.
    """

    def __init__(
        self,
        n_contexts: int,
        *,
        archetypes: np.ndarray,
        strengths: np.ndarray,
        weights: np.ndarray,
        hazard: float,
        max_run: int,
        n_grid: int = 21,
    ) -> None:
        if not 0.0 <= hazard < 1.0:
            raise ValueError(f"hazard must be in [0, 1), got {hazard}")
        weights = np.asarray(weights, dtype=float)
        if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
            raise ValueError("weights must be a distribution over the archetypes")
        self.grid = (np.arange(n_grid) + 0.5) / n_grid
        self.n_contexts = n_contexts
        self.hazard = hazard
        self.max_run = max_run
        self._log_weights = np.log(weights)
        # prior[k, s, g]
        self._prior = np.stack(
            [
                beta_grid(self.grid, m, n)
                for m, n in zip(archetypes, strengths, strict=True)
            ]
        )

    def start(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        log_run = np.full((batch_size, self.max_run), -np.inf)
        log_run[:, 0] = 0.0
        lik = np.zeros((batch_size, self.max_run, self.n_contexts, len(self.grid)))
        return log_run, lik

    def _per_archetype(self, lik: np.ndarray) -> np.ndarray:
        """``log Z_k[..., k, s] = log Σ_g prior_k[s, g] exp(lik[..., s, g])``."""
        top = lik.max(axis=-1, keepdims=True)
        z = np.einsum("ksg,...sg->...ks", self._prior, np.exp(lik - top))
        return np.log(z) + top[..., None, :, 0]

    def _log_z(self, lik: np.ndarray) -> np.ndarray:
        """``log Z[...]`` of the segments: mixture over the archetypes."""
        log_zk = self._per_archetype(lik).sum(axis=-1) + self._log_weights
        top = log_zk.max(axis=-1, keepdims=True)
        return top[..., 0] + np.log(np.exp(log_zk - top).sum(axis=-1))

    def update(
        self,
        memory: tuple[np.ndarray, np.ndarray],
        context: np.ndarray,
        likelihood: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Condition on one move.

        Args:
            memory: ``(log_run, lik)``.
            context: ``s[game]``, where the opponent decided.
            likelihood: ``l[game, g]``, P(what was seen | phi_s = grid[g]).
        """
        log_run, lik = memory
        n = len(context)
        add = np.zeros((n, self.n_contexts, len(self.grid)))
        add[np.arange(n), context] = np.log(likelihood)
        grown = lik + add[:, None]
        pred = self._log_z(grown) - self._log_z(lik)  # [game, r]
        fresh = self._log_z(add) - self._log_z(np.zeros_like(add))  # [game]

        h = self.hazard
        keep = log_run + pred + (np.log1p(-h) if h < 1 else -np.inf)
        with np.errstate(divide="ignore"):
            change = np.log(h) + fresh + _logsumexp(log_run)
        new_run = np.full_like(log_run, -np.inf)
        new_run[:, 0] = change
        new_run[:, 1:] = keep[:, :-1]
        # The longest run kept absorbs the one beyond it.
        new_run[:, -1] = np.logaddexp(new_run[:, -1], keep[:, -1])
        new_run -= _logsumexp(new_run)[:, None]
        new_lik = np.empty_like(lik)
        new_lik[:, 0] = add
        new_lik[:, 1:] = grown[:, :-1]
        return new_run, new_lik

    def run_lengths(self, memory: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """``P(r)[game, r]``."""
        return np.exp(memory[0])

    def mean_table(self, memory: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """``phi_bar[game, s]``: posterior mean of P(C) per context."""
        log_run, lik = memory
        log_zk = self._per_archetype(lik)  # [game, r, k, s]
        log_post_k = log_zk.sum(axis=-1) + self._log_weights
        post_k = np.exp(log_post_k - log_post_k.max(axis=-1, keepdims=True))
        post_k /= post_k.sum(axis=-1, keepdims=True)  # [game, r, k]
        top = lik.max(axis=-1, keepdims=True)
        weighted = self._prior * np.exp(lik - top)[:, :, None]  # [game, r, k, s, g]
        mean = (weighted * self.grid).sum(axis=-1) / weighted.sum(axis=-1)
        per_run = np.einsum("grk,grks->grs", post_k, mean)
        return np.einsum("gr,grs->gs", np.exp(log_run), per_run)

    def archetypes(self, memory: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """``P(k)[game, k]``, over run lengths."""
        log_run, lik = memory
        log_post_k = self._per_archetype(lik).sum(axis=-1) + self._log_weights
        post_k = np.exp(log_post_k - log_post_k.max(axis=-1, keepdims=True))
        post_k /= post_k.sum(axis=-1, keepdims=True)
        return np.einsum("gr,grk->gk", np.exp(log_run), post_k)


def _logsumexp(x: np.ndarray) -> np.ndarray:
    top = x.max(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = top[..., 0] + np.log(np.exp(x - top).sum(axis=-1))
    return np.where(np.isfinite(top[..., 0]), out, -np.inf)


def plan_against_table(
    env: IteratedMatrixGame, table: np.ndarray, t: int, state: np.ndarray, alpha: float
) -> np.ndarray:
    """``pi[game, a]`` at round ``t`` in ``state[game]``, from the backup of rounds t ..
    T - 1 against the memory-1 table ``table[game, s] = P(opponent intends C | s)``
    (our view). The variational backup of ``soft_backup``, batched over games."""
    kernel = noise_kernel(env)  # K[a, x]
    reward = env.stage.payoffs[0]  # R[x, y]
    p_c = table * kernel[0, 0] + (1 - table) * kernel[1, 0]  # P(y = C | s)
    p_y = np.stack([p_c, 1 - p_c], axis=-1)  # [game, s, y]
    nxt = 1 + 2 * np.arange(2)[:, None] + np.arange(2)  # s'[x, y]
    v = np.zeros_like(table)
    q = np.zeros((*table.shape, 2))
    for _ in range(env.n_rounds - 1, t - 1, -1):
        target = reward[None] + v[:, nxt]  # [game, x, y]
        by_x = np.einsum("gsy,gxy->gsx", p_y, target)  # [game, s, x]
        q = np.einsum("ax,gsx->gsa", kernel, by_x)
        v = soft_value(q, alpha)
    q_now = q[np.arange(len(state)), state]
    policy = np.exp((q_now - q_now.max(axis=1, keepdims=True)) / alpha)
    return policy / policy.sum(axis=1, keepdims=True)


class ReactiveAgent:
    """Learns the opponent's memory-1 table with changepoints, and plans against it.

    Args:
        env: the iterated matrix game as the agent models it; its noise is the error
            rate it assumes, and must be positive.
        alpha: temperature.
        hazard: chance per round that the opponent changes.
        archetypes, strengths, weights: the prior; defaults ``ARCHETYPES``,
            ``STRENGTHS`` and equal weights.
    """

    def __init__(
        self,
        env: IteratedMatrixGame,
        *,
        alpha: float,
        hazard: float,
        archetypes: dict[str, list[float]] | None = None,
        strengths: dict[str, float] | None = None,
        weights: list[float] | None = None,
    ) -> None:
        if env.n_actions != 2 or not 0 < env.noise < 0.5:
            raise ValueError("needs a two-action game with noise in (0, 0.5)")
        archetypes = archetypes or ARCHETYPES
        strengths = strengths or STRENGTHS
        names = list(archetypes)
        self.env = env
        self.alpha = alpha
        self.archetype_names = tuple(names)
        self.model = ReactiveModel(
            env.n_states,
            archetypes=np.array([archetypes[k] for k in names]),
            strengths=np.array([strengths[k] for k in names]),
            weights=np.full(len(names), 1 / len(names))
            if weights is None
            else np.asarray(weights, dtype=float),
            hazard=hazard,
            max_run=env.n_rounds + 1,
        )
        g, e = self.model.grid, env.noise
        p_c = e + (1 - 2 * e) * g  # P(executed C | phi = g)
        self._likelihood = np.stack([p_c, 1 - p_c])  # [y, g]
        self._theirs = executed_moves(env)[1]
        self._memory: tuple[np.ndarray, np.ndarray] | None = None
        self._last: np.ndarray | None = None
        self._t = 0

    def reset(self, batch_size: int) -> None:
        self._memory = self.model.start(batch_size)
        self._last = None
        self._t = 0

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._memory is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        if self._last is not None:
            seen = self._likelihood[self._theirs[obs]]
            self._memory = self.model.update(self._memory, self._last, seen)
            self._t += 1
        elif np.any(obs != START):
            raise RuntimeError("the first observation must be START; call reset first")
        self._last = obs.copy()
        table = self.model.mean_table(self._memory)
        policy = plan_against_table(self.env, table, self._t, obs, self.alpha)
        draws = rng.random((len(policy), 1))
        return (draws > policy.cumsum(axis=1)[:, :-1]).sum(axis=1)


class CoinReactiveAgent:
    """The reactive agent on the Coin Game, through the two behaviours of
    ``coin_planner.py`` (Always Cooperate, Always Defect).

    Contexts are the five states of the behaviour game, built from each player's last
    *revealed* behaviour: a step shows a player's behaviour only when the coin is its
    partner's, and a theft should be remembered until the next such step, as the
    game's own "last taker" memory does. A behaviour is revealed when one is at least
    twice as likely as the other. The opponent's move is evidence about phi on the
    grid: P(move | phi) = phi e[C] + (1 - phi) e[D]. It plans on the behaviour game.

    Args:
        game: the Coin Game played.
        behaviours: the iterated matrix game of the two behaviours (one round per
            step, payoffs ``behaviour_payoffs``), with the error rate assumed.
        noise: the error rate assumed when reading moves.
        alpha, hazard, weights, strengths: as ``ReactiveAgent``.
    """

    def __init__(
        self,
        game,
        behaviours: IteratedMatrixGame,
        *,
        noise: float,
        alpha: float,
        hazard: float,
        weights: list[float] | None = None,
        strengths: dict[str, float] | None = None,
    ) -> None:
        from sdi.agents.coin_baselines import always_cooperate, always_defect

        self.game = game
        self.inner = ReactiveAgent(
            behaviours, alpha=alpha, hazard=hazard, weights=weights, strengths=strengths
        )
        self.noise = noise
        self._tables = np.stack([always_cooperate(game), always_defect(game)])
        self._last: np.ndarray | None = None
        self._revealed: np.ndarray | None = None  # [game, player], -1 before any

    def reset(self, batch_size: int) -> None:
        self.inner.reset(batch_size)
        self._last = None
        self._revealed = np.full((batch_size, 2), -1)

    @staticmethod
    def _context(r: np.ndarray) -> np.ndarray:
        both = (r >= 0).all(axis=1)
        return np.where(both, 1 + 2 * r[:, 0] + r[:, 1], START)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        from sdi.agents.bayesian_tom import execution_likelihood
        from sdi.agents.bayesian_tom_coin import read_moves

        revealed, memory = self._revealed, self.inner._memory
        if revealed is None or memory is None:
            raise RuntimeError("call reset first")
        obs = np.asarray(obs)
        inner = self.inner
        if self._last is not None:
            before = self._last
            moves = read_moves(self.game, before, obs)
            games = np.arange(len(obs))
            evidence = np.stack(
                [
                    execution_likelihood(self._tables[:, view], self.noise)[
                        :, games, moves[:, p]
                    ].T
                    for p, view in enumerate((before, self.game.observe(before, 1)))
                ],
                axis=1,
            )  # [game, player, b]
            theirs = evidence[:, 1]
            seen = np.outer(theirs[:, 0], inner.model.grid) + np.outer(
                theirs[:, 1], 1 - inner.model.grid
            )
            memory = inner.model.update(memory, self._context(revealed), seen)
            inner._memory = memory
            inner._t += 1
            clear = evidence.max(axis=2) >= 2 * evidence.min(axis=2)
            revealed = np.where(clear, evidence.argmax(axis=2), revealed)
            self._revealed = revealed
        self._last = obs.copy()

        cooperate, defect = self._tables[0, obs], self._tables[1, obs]
        moves = cooperate.copy()
        choose = np.any(cooperate != defect, axis=1)
        if choose.any():
            table = inner.model.mean_table((memory[0][choose], memory[1][choose]))
            p = plan_against_table(
                inner.env, table, inner._t, self._context(revealed)[choose], inner.alpha
            )
            moves[choose] = p[:, :1] * cooperate[choose] + p[:, 1:] * defect[choose]
        draws = rng.random((len(moves), 1))
        return (draws > moves.cumsum(axis=1)[:, :-1]).sum(axis=1)
