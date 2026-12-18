"""Exact matches between two history-dependent policies, on the history tree.

``sdi.envs.iterated`` can only evaluate exactly two memory-1 policies. Here a policy may
look at the whole history: a *tree policy* is a list ``policy[t]`` of arrays of shape
``(4^t, 2)``, ``t = 0 .. T-1``, whose row ``i`` is the distribution over the intended
move (C = 0, D = 1) after history ``i``, **indexed in its owner's own view** (see
``sdi.inference.history_tree``: round ``k`` is the code ``j_k = 2 * own_k + other_k``).
Player 0 reads history ``i`` directly; player 1 reads the same history as
``tree.swap(t)[i]``.

Both players act at the same time, and noise flips each executed move independently:
``K(e | a) = 1 - eps`` if ``e = a``, else ``eps`` (``game.noise``). With ``pi0``, ``pi1`` the
two intended-move distributions after history ``i``, the executed-move distributions are

    q0(e) = sum_a pi0(a | i) K(e | a),    q1(e) = sum_b pi1(b | swap(t)[i]) K(e | b),

and the forward pass over the tree, in player 0's view, is

    reach[0] = [1],   reach[t+1][4 i + 2 e0 + e1] = reach[t][i] q0(e0) q1(e1).

Everything else is a sum over ``reach``: the payoff of joint ``j = 2 o + x`` is
``payoffs[0, o, x]`` for player 0 and ``payoffs[1, o, x]`` for player 1, so

    joint_probs[t, j] = sum over histories of level t of reach[t+1][4 i + j],
    per_round[t, p]   = sum_j joint_probs[t, j] payoffs[p, j // 2, j % 2],
    returns[p]        = sum_t per_round[t, p].

Tests compare all of this against brute-force enumeration of every trajectory.
"""

from dataclasses import dataclass

import numpy as np

from sdi.envs import IteratedMatrixGame
from sdi.inference.history_tree import N_JOINT, HistoryTree

CC, CD, DC = 0, 1, 2  # joint codes j = 2 * own + other, player 0's view (DD = 3)


@dataclass(frozen=True)
class MatchStats:
    """Exact statistics of a match between two tree policies, player 0's view.

    Attributes:
        reach: ``T + 1`` arrays, ``reach[t]`` of shape ``(4^t,)``: the probability of each
            history of executed joint moves.
        returns: ``(2,)``, expected total payoff of player 0 and player 1.
        per_round: ``(T, 2)``, expected payoff of each player in each round.
        joint_probs: ``(T, 4)``, probability that round ``t``'s executed joint move is
            CC, CD, DC, DD (own = player 0 first).
    """

    reach: list[np.ndarray]
    returns: np.ndarray
    per_round: np.ndarray
    joint_probs: np.ndarray


def memory_one_to_tree(tree: HistoryTree, table: np.ndarray) -> list[np.ndarray]:
    """A memory-1 table ``pi[obs, a]`` (own view, as ``sdi.agents.fixed``) as a tree policy.

    ``obs = 0`` (START) at the root, else ``1 + last joint``: the env numbers the state
    ``1 + 2 * own + other``.
    """
    table = np.asarray(table, dtype=float)
    if table.shape != (5, 2):
        raise ValueError(f"table must have shape (5, 2), got {table.shape}")
    if np.any(table < 0) or not np.allclose(table.sum(axis=1), 1.0):
        raise ValueError("table rows must be non-negative and sum to 1")
    policy = [table[[0]].copy()]
    for t in range(1, tree.n_rounds):
        policy.append(table[1 + tree.last_joint(t)])
    return policy


# --- checks -----------------------------------------------------------------------------


def _check_game(tree: HistoryTree, game: IteratedMatrixGame) -> np.ndarray:
    """Check the game fits the tree and return its payoffs, shape (2, 2, 2)."""
    if game.stage.n_actions != 2:
        raise ValueError(f"need a two-action game, got {game.stage.n_actions} actions")
    if game.n_rounds != tree.n_rounds:
        raise ValueError(
            f"game has {game.n_rounds} rounds but the tree has {tree.n_rounds}"
        )
    payoffs = np.asarray(game.stage.payoffs, dtype=float)
    if not np.array_equal(payoffs[1], payoffs[0].T):
        raise ValueError("the game must be symmetric: payoffs[1] == payoffs[0].T")
    return payoffs


def _check_policy(tree: HistoryTree, policy: list[np.ndarray], name: str) -> None:
    if len(policy) != tree.n_rounds:
        raise ValueError(
            f"{name} needs {tree.n_rounds} levels, got {len(policy)} entries"
        )
    for t, level in enumerate(policy):
        level = np.asarray(level)
        shape = (tree.size(t), 2)
        if level.shape != shape:
            raise ValueError(f"{name}[{t}] must have shape {shape}, got {level.shape}")
        if not np.all(np.isfinite(level)) or np.any(level < 0):
            raise ValueError(f"{name}[{t}] must be finite and non-negative")
        if not np.allclose(level.sum(axis=1), 1.0):
            raise ValueError(f"each row of {name}[{t}] must sum to 1")


@dataclass(frozen=True)
class _Kernels:
    """Per-level intended and executed move distributions, in player 0's indexing."""

    pi0: list[np.ndarray]  # (4^t, 2) intended, player 0
    pi1: list[np.ndarray]  # (4^t, 2) intended, player 1, looked up at swap(t)[i]
    q0: list[np.ndarray]  # (4^t, 2) executed, player 0
    q1: list[np.ndarray]  # (4^t, 2) executed, player 1

    def joint(self, t: int) -> np.ndarray:
        """``P(executed joint j | history)``, shape ``(4^t, 4)``, j = 2 e0 + e1."""
        return (self.q0[t][:, :, None] * self.q1[t][:, None, :]).reshape(-1, N_JOINT)


def _kernels(
    tree: HistoryTree,
    game: IteratedMatrixGame,
    policy0: list[np.ndarray],
    policy1: list[np.ndarray],
) -> _Kernels:
    _check_policy(tree, policy0, "policy0")
    _check_policy(tree, policy1, "policy1")
    eps = game.noise
    # K[a, e] = P(executed e | intended a)
    K = np.array([[1 - eps, eps], [eps, 1 - eps]])
    pi0 = [np.asarray(p, dtype=float) for p in policy0]
    pi1 = [np.asarray(p, dtype=float)[tree.swap(t)] for t, p in enumerate(policy1)]
    return _Kernels(pi0, pi1, [p @ K for p in pi0], [p @ K for p in pi1])


def _reach(k: _Kernels, n_rounds: int) -> list[np.ndarray]:
    reach = [np.ones(1)]
    for t in range(n_rounds):
        reach.append((reach[t][:, None] * k.joint(t)).reshape(-1))
    return reach


# --- the match --------------------------------------------------------------------------


def evaluate_match(
    tree: HistoryTree,
    game: IteratedMatrixGame,
    policy0: list[np.ndarray],
    policy1: list[np.ndarray],
) -> MatchStats:
    """Exact reach, returns, per-round payoffs and joint-move probabilities of a match.

    ``policy0`` is player 0's tree policy in its own view and ``policy1`` player 1's in
    its own view (looked up at ``tree.swap(t)[i]``). See the module docstring for the
    forward pass.

    Raises:
        ValueError: if the game is not a symmetric two-action game with the tree's number
            of rounds, or a policy has the wrong shape or a row that is not a distribution.
    """
    payoffs = _check_game(tree, game)
    k = _kernels(tree, game, policy0, policy1)
    reach = _reach(k, tree.n_rounds)
    joint_probs = np.stack(
        [reach[t + 1].reshape(-1, N_JOINT).sum(axis=0) for t in range(tree.n_rounds)]
    )
    flat = payoffs.reshape(2, N_JOINT)  # flat[p, j] = payoffs[p, j // 2, j % 2]
    per_round = joint_probs @ flat.T
    return MatchStats(reach, per_round.sum(axis=0), per_round, joint_probs)


def soft_return(
    tree: HistoryTree,
    game: IteratedMatrixGame,
    policy0: list[np.ndarray],
    policy1: list[np.ndarray],
    alpha: float,
) -> float:
    """Player 0's soft return, the variational objective of Levine (2018), Sec. 3.

        J(pi0) = E[ sum_t r_t - alpha sum_t KL(pi0(. | h_t) || uniform) ],
        KL(pi || uniform) = sum_a pi(a) log(2 pi(a)),   0 log 0 = 0,

    the expectation over the true match (noise and the other player included). It equals
    ``E[sum_t r_t - alpha log(2 pi0(a_t | h_t))]``, the "reward minus log-probability"
    form of the entropy-regularised objective with a uniform action prior.
    Experiments put the modelling agent in seat 0.
    """
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError(f"alpha must be finite and non-negative, got {alpha}")
    stats = evaluate_match(tree, game, policy0, policy1)
    kl = 0.0
    for t in range(tree.n_rounds):
        p = np.asarray(policy0[t], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, p * np.log(2.0 * p), 0.0)
        kl += float(stats.reach[t] @ terms.sum(axis=1))
    return float(stats.returns[0] - alpha * kl)


# --- recovery ---------------------------------------------------------------------------


def _check_k(k: int) -> None:
    if int(k) != k or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k}")


def recovery(stats: MatchStats, k: int) -> float:
    """How often a break in mutual cooperation is followed by mutual cooperation ``k`` rounds on.

    Let ``joint_t`` be the executed joint move of round ``t`` and the event

        A_t = { joint_{t-1} = CC and joint_t in {CD, DC} }

    (a break: someone defected, by intent or by slip, after cooperation). Then

        recovery(k) = sum_t P(A_t and joint_{t+k} = CC) / sum_t P(A_t),

    over ``t >= 1`` and ``t + k <= T - 1`` (the later round must exist). Both sums are exact:
    they add ``reach`` over the histories whose rounds ``t-1``, ``t`` and ``t+k`` match.
    ``nan`` if the denominator is 0 (no break possible, e.g. ALLC with no noise, or no
    admissible ``t``). It counts every break, intended or not; see ``recovery_slip`` for
    breaks that are pure noise.
    """
    _check_k(k)
    n_rounds = len(stats.reach) - 1
    tree = HistoryTree(n_rounds)
    num = den = 0.0
    for t in range(1, n_rounds - k):
        reach = stats.reach[t + 1]
        joints = tree.joints[t + 1]
        brk = (joints[:, t - 1] == CC) & np.isin(joints[:, t], (CD, DC))
        den += reach[brk].sum()
        reach = stats.reach[t + k + 1]
        joints = tree.joints[t + k + 1]
        brk = (joints[:, t - 1] == CC) & np.isin(joints[:, t], (CD, DC))
        num += reach[brk & (joints[:, t + k] == CC)].sum()
    return float(num / den) if den > 0 else float("nan")


def _cc_later(kern: _Kernels, target: int, level: int) -> np.ndarray:
    """``g(node) = P(joint_target = CC | node)`` for nodes of ``level <= target``.

    Backward recursion: ``g = P(CC | node)`` at level ``target``, and below it
    ``g(node) = sum_j P(j | node) g(child_j)``.
    """
    g = kern.joint(target)[:, CC]
    for m in range(target - 1, level - 1, -1):
        g = (kern.joint(m) * g.reshape(-1, N_JOINT)).sum(axis=1)
    return g


def recovery_slip(
    tree: HistoryTree,
    game: IteratedMatrixGame,
    policy0: list[np.ndarray],
    policy1: list[np.ndarray],
    k: int,
) -> tuple[np.ndarray, float]:
    """Recovery after a pure noise break: a slip, not a choice, ended mutual cooperation.

    The event is

        S_t = { joint_{t-1} = CC, exactly one player's round-t move was a slip
                (intended C, executed D) and the other player's executed move was C },

    so the executed joint is DC (player 0 slipped) or CD (player 1 slipped). With
    ``h`` ending in CC, ``reach`` the exact history probability and ``q_p(C | .)`` the
    probability that player ``p`` executes C,

        P(S_t and joint_{t+k} = CC) = sum_{h: last = CC} reach(h) *
            [ pi0(C | h) eps q1(C | h) g(4h + DC) + pi1(C | swap h) eps q0(C | h) g(4h + CD) ],

    and ``P(S_t)`` the same sum with ``g = 1``, where ``g(node) = P(joint_{t+k} = CC | node)``
    is computed by the backward recursion ``g(node) = sum_j P(j | node) g(child_j)`` from
    level ``t + k``. The per-``t`` value is the ratio, defined for ``t >= 1`` and
    ``t + k <= T - 1`` and ``nan`` elsewhere or where ``P(S_t) = 0`` (e.g. ``eps = 0``).

    The pooled value is ``sum_t P(S_t and CC_{t+k}) / sum_t P(S_t)`` over ``t + k <= T - 2``,
    which keeps clear of the last round (where policies often defect); ``nan`` if empty.

    Returns:
        ``(per_t, pooled)`` with ``per_t`` of shape ``(T,)``.
    """
    _check_k(k)
    _check_game(tree, game)
    kern = _kernels(tree, game, policy0, policy1)
    reach = _reach(kern, tree.n_rounds)
    eps = game.noise
    n_rounds = tree.n_rounds
    per_t = np.full(n_rounds, np.nan)
    pooled_num = pooled_den = 0.0
    for t in range(1, n_rounds - k):
        at_cc = tree.last_joint(t) == CC
        w_dc = reach[t] * at_cc * kern.pi0[t][:, 0] * eps * kern.q1[t][:, 0]
        w_cd = reach[t] * at_cc * kern.pi1[t][:, 0] * eps * kern.q0[t][:, 0]
        g = _cc_later(kern, t + k, t + 1)
        den = w_dc.sum() + w_cd.sum()
        num = (w_dc * g[N_JOINT * np.arange(len(w_dc)) + DC]).sum()
        num += (w_cd * g[N_JOINT * np.arange(len(w_cd)) + CD]).sum()
        if den > 0:
            per_t[t] = num / den
        if t + k <= n_rounds - 2:
            pooled_num += num
            pooled_den += den
    pooled = float(pooled_num / pooled_den) if pooled_den > 0 else float("nan")
    return per_t, pooled


# --- sampling ---------------------------------------------------------------------------


def sample_histories(stats: MatchStats, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` whole games from the exact match distribution ``reach[T]``.

    Returns:
        int array ``(n, T)`` of executed joint codes in player 0's view; player 1's view
        is ``HistoryTree.swap_joint`` of it.
    """
    if int(n) != n or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n}")
    n_rounds = len(stats.reach) - 1
    p = np.asarray(stats.reach[-1], dtype=float)
    cum = np.cumsum(p / p.sum())
    # Inverse CDF. Round-off can leave cum[-1] just below 1; a draw above it goes to the
    # last history with positive probability (never to an impossible one).
    last = np.flatnonzero(p > 0)[-1]
    idx = np.minimum(np.searchsorted(cum, rng.random(int(n)), side="right"), last)
    return HistoryTree(n_rounds).joints[n_rounds][idx].copy()
