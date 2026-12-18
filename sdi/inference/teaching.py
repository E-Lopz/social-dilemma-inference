"""Multi-game look-ahead ("teaching") planner (docs/plan_learning_rules.md).

Before each game we choose our policy for THIS game by maximising our expected return over
the next ``H`` games, where the other player's learner state is simulated forward under our
planned play. With the belief of ``rule_belief`` (hypothesis ``i`` = rule, parameters, start,
posterior weight ``w_i``; its current learner state is known exactly),

    J(pi) = sum_i w_i E[ sum_{g=1..H} R_g | learner i, we play pi in every game ],

the expectation over the chosen moves, execution noise and the learner's moves, with the
learner's update ``U_i`` applied between simulated games. This is the finite-horizon,
open-loop version of the report's planning problem (Sec. 4: our play enters the opponent's
update through the game it reads); it is what makes teaching a multi-game investment,
which the one-game look-ahead of ``shaping`` cannot capture.

Nothing here knows about reciprocity: a conditional policy wins only if the simulated
learners respond to it.

Approximations (each is a choice; none is hidden)

1. Policy class. Candidates are (a) memory-1 reactive tables ``pi(C | s)``, 5 numbers
   (start, CC, CD, DC, DD; own view), searched by steepest coordinate ascent on a grid of
   ``levels`` values per coordinate from the best of all 32 deterministic tables and the
   uniform one (no named strategy), moving only for gains above ``se_mult`` MC standard
   errors; and (b) optionally a full history-tree policy (the Bayes-adaptive
   ``tree_backup`` against the max-ent part of the belief), compared by the same value.
2. Open loop and receding horizon. The same policy is assumed in all ``H`` simulated games
   (no replanning inside the simulated horizon), and we replan before every real game.
3. Nothing after the horizon: games ``> H`` are worth 0 (no tail term), so a larger ``H``
   values later teaching more; the last real games have ``H`` cut to the games left.
4. Monte Carlo. Each hypothesis is simulated ``N`` times with COMMON RANDOM NUMBERS: the
   same uniforms drive every candidate policy and hypothesis, so differences between
   candidates are far less noisy than the values themselves. Values carry MC error of order
   ``sd / sqrt(N)``; the search can chase it.
5. At most ``M`` hypotheses are simulated per plan (``rule_belief.RuleBelief.select``;
   by default systematic resampling of the posterior, ``top`` = the M highest weights).
"""

import itertools
from dataclasses import dataclass

import numpy as np

from sdi.inference.rule_belief import Family, Game, RuleBelief, expand

C, D = 0, 1


@dataclass(frozen=True)
class TeachingConfig:
    """Settings of the planner (see the module docstring).

    Attributes:
        horizon: games ``H`` planned over.
        top_m: hypotheses simulated per plan.
        n_samples: Monte Carlo games ``N`` per hypothesis.
        levels: grid points per probability of a reactive table (>= 2).
        max_sweeps: coordinate-ascent sweeps.
        se_mult: a coordinate move is accepted only if it improves the value by more than
            ``se_mult`` Monte Carlo standard errors of the (paired) difference.
        select: ``sample`` or ``top`` (``RuleBelief.select``).
        use_tree: also consider the Bayes-adaptive tree policy.
        alpha: temperature of that tree policy.
        prune: belief pruning threshold (``inf`` exact).
    """

    horizon: int = 3
    top_m: int = 40
    n_samples: int = 16
    levels: int = 6
    max_sweeps: int = 20
    se_mult: float = 1.0
    select: str = "sample"
    use_tree: bool = True
    alpha: float = 0.1
    prune: float = 25.0


NAMED = {  # P(C) in [start, CC, CD, DC, DD]: for tests and read-outs, NOT used by the search
    "AllC": [1, 1, 1, 1, 1],
    "AllD": [0, 0, 0, 0, 0],
    "TFT": [1, 1, 0, 1, 0],
    "WSLS": [1, 1, 0, 0, 1],
    "Grim": [1, 1, 0, 0, 0],
}


def start_tables() -> np.ndarray:
    """Starting points of the search: all 32 deterministic memory-1 tables and the uniform
    0.5 table, shape (33, 5). No hand-picked named strategy."""
    det = np.array(list(itertools.product((0.0, 1.0), repeat=5)))
    return np.vstack([det, np.full((1, 5), 0.5)])


class ReactivePolicies:
    """``K`` memory-1 tables ``(K, 5)``; our own-view state ``s = 1 + 2 own + partner``."""

    def __init__(self, tables: np.ndarray) -> None:
        self.tables = np.asarray(tables, dtype=float)

    @property
    def k(self) -> int:
        return self.tables.shape[0]

    def prob(self, t: int, s: np.ndarray, hidx: np.ndarray) -> np.ndarray:
        return self.tables[np.arange(self.k).reshape((-1,) + (1,) * (s.ndim - 1)), s]


class TreePolicy:
    """One history-tree policy ``pol[t][h, 0] = P(C | h)`` (``K = 1``)."""

    k = 1

    def __init__(self, policy: list[np.ndarray]) -> None:
        self.policy = policy

    def prob(self, t: int, s: np.ndarray, hidx: np.ndarray) -> np.ndarray:
        return self.policy[t][hidx, 0]


def simulate_family(
    fam: Family,
    st: dict,
    policy,
    horizon: int,
    u: np.ndarray,
    per_sample: bool = False,
) -> np.ndarray:
    """Our mean return over ``horizon`` games against each hypothesis of ``fam``, for each
    candidate policy: shape (K, n) (``per_sample``: (K, n, N), not averaged over samples).

    ``st`` is the family's state restricted to the selected hypotheses (leading axis n);
    ``u`` (horizon, T, 2, N) uniforms: ``u[g, t, 0]`` decides our executed move and
    ``u[g, t, 1]`` the learner's, the same for every candidate and hypothesis (common random
    numbers). Per game the learner's intended and our intended moves are drawn independently
    given the history, each executed with noise ``eps``; the learner then updates (in-game
    for Q-learning, at the end otherwise).
    """
    game: Game = fam.game
    T, N = game.n_rounds, u.shape[-1]
    K, n = policy.k, st[next(iter(st))].shape[0]
    shape = (K, n, N)
    state = expand(st, shape, axis=1)
    total = np.zeros(shape)
    pay0 = game.payoffs[0]
    for g in range(horizon):
        fam.begin_game(state)
        s_l = np.zeros(shape, dtype=np.int64)
        s_o = np.zeros(shape, dtype=np.int64)
        hidx = np.zeros(shape, dtype=np.int64)
        joints = np.zeros(shape + (T,), dtype=np.int64)
        for t in range(T):
            p_l = game.executed_coop(fam.p_coop(state, t, s_l, hidx))
            p_o = game.executed_coop(policy.prob(t, s_o, hidx))
            a = (u[g, t, 0] >= p_o).astype(np.int64)  # our executed move
            x = (u[g, t, 1] >= p_l).astype(np.int64)  # the learner's executed move
            total += pay0[a, x]
            j = 2 * a + x
            joints[..., t] = j
            if fam.in_game_updates:
                fam.in_game(state, t, s_l, x, a)
            s_l = 1 + 2 * x + a
            s_o = 1 + 2 * a + x
            hidx = 4 * hidx + j
        fam.end_game(state, joints)
    return total if per_sample else total.mean(axis=2)


def policy_values(
    belief: RuleBelief,
    selection,
    policy,
    horizon: int,
    u: np.ndarray,
    per_sample: bool = False,
) -> np.ndarray:
    """``J(pi)`` for each of the ``K`` candidate policies, shape (K,); with ``per_sample`` the
    value of each of the ``N`` common-random-number samples, shape (K, N) (their mean is J)."""
    out = np.zeros((policy.k, u.shape[-1]) if per_sample else policy.k)
    for fi, idx, w in selection:
        fam = belief.families[fi]
        st = {k: v[idx] for k, v in belief.states[fi].items()}
        sim = simulate_family(fam, st, policy, horizon, u, per_sample)
        out += np.einsum("kn...,n->k...", sim, w)
    return out


@dataclass
class Plan:
    """The result of ``plan``: ``table`` (5,) reactive table or ``None`` if the tree policy
    won, ``tree_policy`` (or ``None``), the value ``J`` of the winner and of the best
    reactive table, and the number of candidate evaluations."""

    table: np.ndarray | None
    tree_policy: list[np.ndarray] | None
    value: float
    value_reactive: float
    n_eval: int


def search_reactive(
    value_fn, levels: int, max_sweeps: int, se_mult: float = 1.0
) -> tuple[np.ndarray, float, int]:
    """Steepest coordinate ascent over reactive tables.

    ``value_fn(tables (K, 5)) -> (K, N)``: the value of each table on each of ``N`` common
    random numbers. Starts from the best of ``start_tables()`` (33 tables); each sweep scores
    every single-coordinate change on the grid ``linspace(0, 1, levels)`` in one batch and
    takes the best one, but only if it beats the current table by more than ``se_mult``
    standard errors of the paired difference (over the ``N`` samples), so the search does not
    chase Monte Carlo noise. Stops then, or after ``max_sweeps``. Returns (table, mean
    value, evaluations).
    """
    start = start_tables()
    vals = value_fn(start)
    n_eval = len(start)
    k = int(np.argmax(vals.mean(axis=1)))
    best, cur = start[k].copy(), vals[k]
    grid = np.linspace(0.0, 1.0, levels)
    for _ in range(max_sweeps):
        cand = np.repeat(best[None], 5 * levels, axis=0)
        for i in range(5):
            cand[i * levels : (i + 1) * levels, i] = grid
        vals = value_fn(cand)
        n_eval += len(cand)
        j = int(np.argmax(vals.mean(axis=1)))
        diff = vals[j] - cur
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
        if diff.mean() <= max(1e-9, se_mult * se):
            break
        best, cur = cand[j].copy(), vals[j]
    return best, float(cur.mean()), n_eval


def plan(
    belief: RuleBelief,
    cfg: TeachingConfig,
    rng: np.random.Generator,
    horizon: int,
    tree_policy: list[np.ndarray] | None = None,
) -> Plan:
    """Choose our policy for the coming game (module docstring)."""
    game = belief.families[0].game
    selection = belief.select(cfg.top_m, rng, cfg.select)
    u = rng.random((horizon, game.n_rounds, 2, cfg.n_samples))

    def value_fn(tables: np.ndarray) -> np.ndarray:
        return policy_values(
            belief, selection, ReactivePolicies(tables), horizon, u, per_sample=True
        )

    table, v_reactive, n_eval = search_reactive(
        value_fn, cfg.levels, cfg.max_sweeps, cfg.se_mult
    )
    if tree_policy is not None:
        v_tree = float(
            policy_values(belief, selection, TreePolicy(tree_policy), horizon, u)[0]
        )
        n_eval += 1
        if v_tree > v_reactive:
            return Plan(None, tree_policy, v_tree, v_reactive, n_eval)
    return Plan(table, None, v_reactive, v_reactive, n_eval)
