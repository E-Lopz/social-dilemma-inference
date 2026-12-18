"""The max-ent reputation agent: plan against a belief over opponent types, play the plan.

The opponent is one of J types on a grid of max-ent weights (Jaynes 1957); a type is a
log-linear policy over five features of the history
(``sdi.inference.maxent_opponent``). The agent has a prior over types, updates it by Bayes'
rule from the executed moves it sees (forward filtering), and plans against the resulting
history-dependent world with the trust-knob backup of ``sdi.inference.bayes_adaptive``:

    Q_t(h, a) = (alpha / kappa) log E[exp(kappa X / alpha)]   (kappa = 0: E[X]),
    V_t(h)    = alpha log (1/2) sum_a exp(Q_t(h, a) / alpha),
    pi_t(a | h) = (1/2) exp((Q_t(h, a) - V_t(h)) / alpha),

where ``kappa = 1`` is exact inference in the graphical model (Levine 2018,
arXiv:1805.00909, Secs. 2.3-2.4) and ``kappa = 0`` the variational objective (Sec. 3).
Everything is computed once, over every history of the game, by ``MaxEntReputationPlanner``;
``MaxEntReputationAgent`` then only tracks the history index of each episode and samples
from the stored policy. This is exact but needs a short game: the tree has ``4^T``
histories and the belief ``4^T * J`` numbers.

Histories are those of ``sdi.inference.history_tree``: executed joint moves in our view,
``j = 2 * own + other``, child ``4 i + j``; the agent reads ``j = obs - 1`` from the env's
observation in either seat.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sdi.envs import IteratedMatrixGame
from sdi.inference.bayes_adaptive import TreeBackup, tree_backup
from sdi.inference.history_tree import HistoryTree
from sdi.inference.maxent_opponent import (
    FEATURES,
    Belief,
    FeatureConfig,
    feature_table,
    filter_tree,
    make_grid,
)

MAX_BELIEF_SIZE = 2e8  # numbers in the belief (4^T * J), a few GB at most


@dataclass(frozen=True)
class MaxEntReputationConfig:
    """Settings of the agent.

    Attributes:
        alpha: temperature (Levine 2018, Sec. 2.5), > 0.
        kappa: trust in the opponent model, >= 0: 0 is the expectation, 1 exact inference.
        grid: values of each weight in ``FEATURES``, the grid of types is their product.
        rho: reputation forgetting rate, in (0, 1].
        aspiration: the other's last payoff must exceed it to count as a "win" for WSLS.
        noise: the action-error rate the agent assumes; ``None`` means the game's.
        prior: path to a prior saved by ``save_prior`` (weights over the grid); ``None``
            means uniform.
    """

    alpha: float
    kappa: float
    grid: Mapping[str, Sequence[float]]
    rho: float = 1.0
    aspiration: float = 0.0
    noise: float | None = None
    prior: str | None = None


def save_prior(path: str | Path, weights: np.ndarray, lambdas: np.ndarray) -> None:
    """Save prior weights over a grid (``np.savez``: weights, lambdas, features)."""
    np.savez(
        path,
        weights=np.asarray(weights, dtype=float),
        lambdas=np.asarray(lambdas, dtype=float),
        features=np.array(FEATURES),
    )


def load_prior(path: str | Path, lambdas: np.ndarray) -> np.ndarray:
    """Load a prior saved by ``save_prior`` as log weights, shape (J,); log 0 = -inf.

    Raises:
        ValueError: if the stored features or grid differ from ``FEATURES`` and
            ``lambdas``, or the weights are not a distribution.
    """
    lambdas = np.asarray(lambdas, dtype=float)
    with np.load(path, allow_pickle=False) as data:
        missing = {"features", "lambdas", "weights"} - set(data.files)
        if missing:
            raise ValueError(f"prior file {path} lacks {sorted(missing)}")
        features = tuple(str(f) for f in data["features"])
        stored = np.asarray(data["lambdas"], dtype=float)
        weights = np.asarray(data["weights"], dtype=float)
    if features != FEATURES:
        raise ValueError(f"prior has features {features}, expected {FEATURES}")
    # float64 values round-trip exactly through np.savez, so the grids must be equal.
    if stored.shape != lambdas.shape or not np.array_equal(stored, lambdas):
        raise ValueError("prior was fitted on another grid of types")
    if weights.shape != (lambdas.shape[0],):
        raise ValueError(f"prior weights must have shape ({lambdas.shape[0]},)")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("prior weights must be finite and non-negative")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"prior weights must sum to 1, got {weights.sum()}")
    with np.errstate(divide="ignore"):
        return np.log(weights)


class MaxEntReputationPlanner:
    """Everything the agent needs, computed once for a game and a config.

    Attributes:
        game: the iterated game (symmetric, two actions).
        config: the settings.
        tree: the history tree of ``game.n_rounds`` rounds.
        lambdas: the grid of types, shape (J, 5).
        log_prior: shape (J,).
        phi: features per level (``feature_table``).
        belief: filtered posteriors and predictions (``filter_tree``).
        backup: the planned policy (``tree_backup``), in our own view.
        noise: the action-error rate assumed.

    Args:
        belief: a precomputed belief for this game, grid, prior and noise; skips filtering.

    Raises:
        ValueError: on a game that is not a symmetric two-action matrix game, a belief
            that would be larger than ``MAX_BELIEF_SIZE`` numbers, or bad settings.
    """

    def __init__(
        self,
        game: IteratedMatrixGame,
        config: MaxEntReputationConfig,
        belief: Belief | None = None,
    ) -> None:
        if not isinstance(game, IteratedMatrixGame) or game.n_actions != 2:
            raise ValueError("the max-ent reputation agent needs a two-action game")
        payoffs = np.asarray(game.stage.payoffs, dtype=float)
        if not np.array_equal(payoffs[1], payoffs[0].T):
            raise ValueError("the game must be symmetric: payoffs[1] == payoffs[0].T")
        self.game = game
        self.config = config
        self.noise = game.noise if config.noise is None else float(config.noise)
        self.lambdas = make_grid(config.grid)
        n_types = self.lambdas.shape[0]
        size = float(4**game.n_rounds) * n_types
        if size > MAX_BELIEF_SIZE:
            raise ValueError(
                f"4^T * J = 4^{game.n_rounds} * {n_types} = {size:.3g} exceeds "
                f"{MAX_BELIEF_SIZE:.0e}: use fewer rounds or a smaller grid"
            )
        self.tree = HistoryTree(game.n_rounds)
        if config.prior is None:
            self.log_prior = np.full(n_types, -np.log(n_types))
        else:
            self.log_prior = load_prior(config.prior, self.lambdas)
        self.phi = feature_table(
            self.tree, payoffs, FeatureConfig(config.rho, config.aspiration)
        )
        if belief is None:
            belief = filter_tree(
                self.tree, self.phi, self.lambdas, self.log_prior, self.noise
            )
        self.belief = belief
        self.backup: TreeBackup = tree_backup(
            self.tree,
            payoffs[0],
            belief.coop,
            self.noise,
            config.alpha,
            config.kappa,
        )

    def posterior_mean(self, joints: np.ndarray) -> np.ndarray:
        """``E[lambda | history]``, shape (5,), for a history of executed joint codes.

        ``joints`` has shape (t,), ``0 <= t <= n_rounds``, in our view (``2 * own + other``).
        """
        joints = np.asarray(joints)
        if joints.ndim != 1:
            raise ValueError(f"joints must be 1-D, got shape {joints.shape}")
        if joints.size and not np.issubdtype(joints.dtype, np.integer):
            raise ValueError("joints must be integer codes")
        i = int(self.tree.index_of(joints.astype(np.int64)))
        post = np.exp(self.belief.log_post[joints.size][i])
        return post @ self.lambdas


class MaxEntReputationAgent:
    """The agent of the shared interface (``FixedAgent``'s): ``reset`` then ``act`` per round.

    It keeps, per episode, the index of the history so far (child ``4 i + j`` with
    ``j = obs - 1``) and samples its move from ``planner.backup.policy[t][i]`` by inverse
    CDF with one uniform per episode, as ``FixedAgent.act`` does.

    Args:
        planner: shared between agents (read-only), so a player can make many cheaply.
    """

    def __init__(self, planner: MaxEntReputationPlanner) -> None:
        self.planner = planner
        self._index: np.ndarray | None = None
        self._round = 0

    def reset(self, batch_size: int) -> None:
        """Start ``batch_size`` new episodes at the empty history."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self._index = np.zeros(batch_size, dtype=np.int64)
        self._round = 0

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample one action per episode.

        Round 0 needs ``obs == 0`` (START); after it each ``obs`` in 1..4 is one joint code
        ``j = obs - 1`` appended to the history.

        Raises:
            ValueError: before ``reset``, after ``n_rounds`` rounds, on a batch whose size
                differs from ``reset``'s, or on an observation that cannot occur.
        """
        if self._index is None:
            raise ValueError("call reset before act")
        t = self._round
        if t >= self.planner.tree.n_rounds:
            raise ValueError(f"the episode has only {t} rounds")
        obs = np.asarray(obs)
        if obs.ndim != 1 or not np.issubdtype(obs.dtype, np.integer):
            raise ValueError(
                f"obs must be a 1-D integer array, got shape {obs.shape}, dtype {obs.dtype}"
            )
        if obs.shape[0] != self._index.shape[0]:
            raise ValueError(
                f"batch size {obs.shape[0]} differs from reset's {self._index.shape[0]}"
            )
        if t == 0:
            if np.any(obs != 0):
                raise ValueError("in round 0 every observation must be START (0)")
            index = self._index
        else:
            if np.any((obs < 1) | (obs > 4)):
                raise ValueError("after round 0 observations must be in 1..4")
            index = 4 * self._index + (obs - 1)
        pi = self.planner.backup.policy[t][index]
        u = rng.random(obs.shape[0])
        cum = np.cumsum(pi, axis=-1)[:, :-1]
        actions = (u[:, None] >= cum).sum(axis=-1)
        self._index = index
        self._round = t + 1
        return actions
