"""Experiments 1-3 of the max-ent reputation agent (``docs/plan_maxent_reputation.md``, Sec. 8).

1. **EM** (``run_em``): learn the prior over opponent types from recorded games.
   Games are drawn exactly from the match distribution (``tree_eval.sample_histories``),
   the observer is a Random probe or a field member, and the other player's moves are
   explained by the grid's types. The fit is the mixture-weight EM of
   ``sdi.inference.em_prior`` (Dempster, Laird & Rubin 1977) on
   ``L_gj = sum_t log l_j(x_t | h_t)``.
2. **Against fixed strategies** (``run_vs_fixed``): our agent in seat 0 against each strategy
   of the field, with a uniform, an EM and a leave-one-out prior, evaluated exactly.
3. **Trust sweep** (``run_trust``): the same, for a list of trust values kappa, and in
   self-play; kappa* is the best kappa on the field average at one noise level.

Two numbers recur. The *soft return* of our policy pi against an opponent is
``J(pi) = E[sum_t r_t - alpha sum_t KL(pi_t || uniform)]`` (Levine 2018, Sec. 3), computed
exactly by ``tree_eval.soft_return``. The agent's *value* ``V_0`` (root of its backup) is
what it *believes* it will get under its prior. The **calibration gap** is

    V_0 - sum_opp w_opp J(pi vs opp),

with w the field's mix: it is 0 when the prior describes the field and the agent's belief
about its own payoff is right (at kappa = 0, ``V_0 = sum_lam p(lam) J(pi vs lam)``; the gap
measures how far the grid's types are from the real strategies).

How much prior weight a strategy gets is read off three ways. ``mass_near`` sums the weight
of the grid types whose full tree policy (reputation included) is within L-infinity
``tol`` of the strategy's over every history, for tol = 0.15 and 0.3. ``mass_nearest``
(the main readout) gives each type to the strategy nearest to it, if that one is within
0.3. The 0.15 readout is unstable: with weights capped at +-3 a corner only cooperates
with sigma(3) = 0.953, and EM sharpens tit-for-tat with the reputation feature, which
moves its weight to types 0.15-0.3 away (found in validation; on planted data
``mass_nearest`` recovers the planted proportions to within 0.01 at 400 and 2,000 games,
and the 0.15 readout does not). ``prior_mean`` (the prior's mean weight per feature)
shows that confound: it is positive for reputation even when no planted strategy has
one.
"""

import csv
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sdi.agents.fixed import extortion, memory_one
from sdi.agents.maxent_reputation import (
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
    save_prior,
)
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.seeds import with_seed
from sdi.evaluation.tree_eval import (
    evaluate_match,
    memory_one_to_tree,
    sample_histories,
    soft_return,
)
from sdi.inference.em_prior import EMResult, em_prior
from sdi.inference.history_tree import HistoryTree
from sdi.inference.maxent_opponent import (
    FEATURES,
    FeatureConfig,
    coop_probability,
    feature_table,
    game_log_likelihoods,
    make_grid,
)

REPO = Path(__file__).resolve().parents[2]
SELF_PLAY = "self_play"
FIELD_AVERAGE = "field_average"
NEAR_TOLERANCE = 0.15  # L-infinity distance defining "near a strategy" (plan Sec. 8.1)
NEAREST_TOLERANCE = (
    0.3  # mass_nearest: farthest a type may be from its nearest strategy
)


# --- games and the field ------------------------------------------------------------------


def make_game(game_cfg: Mapping, noise: float) -> IteratedMatrixGame:
    """The iterated donation/PD game of a config's ``game`` section with action noise.

    ``game_cfg = {payoffs: {R, S, T, P}, n_rounds}``.
    """
    return IteratedMatrixGame(
        prisoners_dilemma(**game_cfg["payoffs"]),
        n_rounds=int(game_cfg["n_rounds"]),
        noise=float(noise),
    )


def build_field(spec: Mapping[str, Mapping], payoffs: Mapping[str, float]) -> dict:
    """Memory-1 tables ``pi[obs, a]`` of a field config (the style of ``tournament_ipd.yaml``).

    Each entry is ``{kind: memory_one, p: [start, cc, cd, dc, dd]}`` (probabilities of
    cooperating) or ``{kind: extortion, chi: x}`` (Press & Dyson 2012, for ``payoffs``).

    Raises:
        ValueError: on an unknown kind.
    """
    field = {}
    for name, entry in spec.items():
        kind = entry["kind"]
        if kind == "memory_one":
            field[name] = memory_one(*entry["p"])
        elif kind == "extortion":
            field[name] = extortion(
                R=payoffs["R"],
                S=payoffs["S"],
                T=payoffs["T"],
                P=payoffs["P"],
                chi=entry["chi"],
            )
        else:
            raise ValueError(f"field player {name!r} has unknown kind {kind!r}")
    return field


def field_weights(
    names: Sequence[str], weights: Mapping[str, float] | None = None
) -> dict[str, float]:
    """The mix over field strategies: uniform if ``weights`` is None, else normalised.

    Raises:
        ValueError: if a weight is negative, a name is missing, or all weights are 0.
    """
    if weights is None:
        return {n: 1.0 / len(names) for n in names}
    w = np.array([float(weights[n]) for n in names])
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("field weights must be non-negative with a positive sum")
    return dict(zip(names, (w / w.sum()).tolist(), strict=True))


# --- experiment 1: data ---------------------------------------------------------------------


@dataclass(frozen=True)
class GameData:
    """Recorded games from one observer's view.

    Attributes:
        joints: ``(G, T)`` executed joint codes ``2 * own + other``, own = the observer.
        labels: ``(G,)`` names of the *other* player in each game.
    """

    joints: np.ndarray
    labels: np.ndarray


def _concat(parts: list[GameData]) -> GameData:
    return GameData(
        np.concatenate([p.joints for p in parts]),
        np.concatenate([p.labels for p in parts]),
    )


def _sample(
    tree: HistoryTree,
    game: IteratedMatrixGame,
    table0: np.ndarray,
    table1: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """``n`` games of memory-1 ``table0`` (seat 0) against ``table1``, seat 0's view."""
    stats = evaluate_match(
        tree, game, memory_one_to_tree(tree, table0), memory_one_to_tree(tree, table1)
    )
    return sample_histories(stats, n, rng)


def planted_data(
    tree: HistoryTree,
    game: IteratedMatrixGame,
    strategies: Mapping[str, np.ndarray],
    mixture: Mapping[str, float],
    probe: np.ndarray,
    n_games: int,
    rng: np.random.Generator,
) -> GameData:
    """Games of a probe against an opponent drawn from ``mixture`` afresh for every game.

    The probe plays seat 0 and its view is recorded; each game's opponent is drawn from
    ``mixture`` (names in ``strategies``), then the whole game is drawn exactly from the
    match distribution. Games are grouped by opponent (their order carries no meaning).
    """
    names = list(mixture)
    p = np.array([mixture[n] for n in names], dtype=float)
    if np.any(p < 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError(f"mixture must be a distribution, got {mixture}")
    counts = rng.multinomial(n_games, p / p.sum())
    parts = []
    for name, n in zip(names, counts, strict=True):
        joints = _sample(tree, game, probe, strategies[name], int(n), rng)
        parts.append(GameData(joints, np.full(int(n), name)))
    return _concat(parts)


def field_data(
    tree: HistoryTree,
    game: IteratedMatrixGame,
    field: Mapping[str, np.ndarray],
    n_per_pair: int,
    n_probe: int,
    probe: np.ndarray,
    rng: np.random.Generator,
) -> GameData:
    """Games between field strategies, both views recorded, plus games against a probe.

    For every ordered pair ``(a, b)`` (self-pairs included) ``n_per_pair`` games are drawn
    exactly with ``a`` in seat 0. Each is recorded twice: in ``a``'s view (label ``b``) and
    in ``b``'s view, ``HistoryTree.swap_joint`` of it (label ``a``). Then ``n_probe`` games
    of the probe (seat 0, its view recorded) against each field strategy.
    """
    parts = []
    for a, table_a in field.items():
        for b, table_b in field.items():
            joints = _sample(tree, game, table_a, table_b, n_per_pair, rng)
            parts.append(GameData(joints, np.full(n_per_pair, b)))
            parts.append(
                GameData(HistoryTree.swap_joint(joints), np.full(n_per_pair, a))
            )
    for b, table_b in field.items():
        joints = _sample(tree, game, probe, table_b, n_probe, rng)
        parts.append(GameData(joints, np.full(n_probe, b)))
    return _concat(parts)


# --- experiment 1: fitting and scoring -----------------------------------------------------


def fit_prior(
    log_lik: np.ndarray,
    pseudocount: float = 0.0,
    n_iterations: int = 1000,
    tol: float = 1e-9,
) -> EMResult:
    """EM for the prior weights over grid types (``sdi.inference.em_prior.em_prior``)."""
    return em_prior(
        log_lik, n_iterations=n_iterations, tol=tol, pseudocount=pseudocount
    )


def em_info(fit: EMResult, n_iterations: int) -> dict:
    """Convergence record of one EM fit: steps done, last objective rise, cap reached.

    ``em_prior``'s ``tol`` is absolute while the objective is of order G (about 1e5 for
    the field data), so the ``n_iterations`` cap often stops it; record it per fit.
    """
    steps = int(len(fit.objective) - 1)
    rise = float(fit.objective[-1] - fit.objective[-2]) if steps else float("nan")
    return {"steps": steps, "last_rise": rise, "hit_cap": steps >= int(n_iterations)}


def type_distances(
    tree: HistoryTree, phi: list[np.ndarray], lambdas: np.ndarray, table: np.ndarray
) -> np.ndarray:
    """L-infinity distance between every grid type and a memory-1 strategy, shape (J,).

    ``max_{t, h} |P_type(C | h) - P_strategy(C | h)|`` over every history of every round,
    both in the owner's own view: the type's full tree policy (reputation included) against
    ``memory_one_to_tree(table)``. (``type_tree_policy`` for all types at once: the type's
    entry at its own-view history ``k`` is its our-view probability at ``swap(t)[k]``.)
    """
    policy = memory_one_to_tree(tree, table)
    dist = np.zeros(lambdas.shape[0])
    for t in range(tree.n_rounds):
        p_type = coop_probability(phi[t], lambdas)[tree.swap(t)]  # (4^t, J)
        dist = np.maximum(dist, np.abs(p_type - policy[t][:, [0]]).max(axis=0))
    return dist


def mass_near(
    weights: np.ndarray, distances: np.ndarray, tolerance: float = NEAR_TOLERANCE
) -> float:
    """Total weight of the types within ``tolerance`` (L-infinity) of a strategy."""
    return float(np.asarray(weights)[np.asarray(distances) <= tolerance].sum())


def mass_nearest(
    weights: np.ndarray,
    distances: Mapping[str, np.ndarray],
    tolerance: float = NEAREST_TOLERANCE,
) -> dict[str, float]:
    """Weight given to each strategy when every type goes to the strategy nearest to it.

    Type j goes to ``argmin_s distances[s][j]`` if that distance is at most
    ``tolerance``, else to no strategy, so the values sum to at most 1. Ties go to the
    strategy listed first.
    """
    names = list(distances)
    d = np.stack([np.asarray(distances[n], dtype=float) for n in names])
    nearest = d.argmin(axis=0)
    close = d.min(axis=0) <= tolerance
    w = np.asarray(weights, dtype=float)
    return {n: float(w[(nearest == i) & close].sum()) for i, n in enumerate(names)}


def prior_mean(weights: np.ndarray, lambdas: np.ndarray) -> dict[str, float]:
    """The prior's mean weight for each feature, ``sum_j w_j lambda_j``, by name."""
    mean = np.asarray(weights, dtype=float) @ np.asarray(lambdas, dtype=float)
    return {f: float(m) for f, m in zip(FEATURES, mean, strict=True)}


def _readouts(weights: np.ndarray, lambdas: np.ndarray, dist: Mapping) -> dict:
    return {
        "mass_nearest": mass_nearest(weights, dist),
        "mass_near_0.3": {n: mass_near(weights, d, 0.3) for n, d in dist.items()},
        "prior_mean": prior_mean(weights, lambdas),
    }


def mixture_log_likelihood(log_lik: np.ndarray, weights: np.ndarray) -> float:
    """``sum_g log sum_j w_j exp(L_gj)``: the log-likelihood of games under a prior."""
    with np.errstate(divide="ignore"):
        a = log_lik + np.log(np.asarray(weights, dtype=float))[None, :]
    m = a.max(axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return float((m[:, 0] + np.log(np.exp(a - m).sum(axis=1))).sum())


def _log_lik(tree, phi, lambdas, data: GameData, noise: float) -> np.ndarray:
    return game_log_likelihoods(tree, phi, lambdas, data.joints, noise)


def _setup(cfg: Mapping, noise: float):
    game = make_game(cfg["game"], noise)
    tree = HistoryTree(game.n_rounds)
    payoffs = np.asarray(game.stage.payoffs, dtype=float)
    feat = FeatureConfig(float(cfg.get("rho", 1.0)), float(cfg.get("aspiration", 0.0)))
    phi = feature_table(tree, payoffs, feat)
    return game, tree, phi


def run_em(cfg: Mapping, seed: int, out_dir: Path) -> dict:
    """Experiment 1 (plan Sec. 8.1): (a) planted data, (b) field data and its priors.

    Writes into ``out_dir``: ``results.json``, ``prior_em.npz`` (all field data, full
    grid), ``prior_ablation.npz`` (its own grid, reputation ``{0}``), and
    ``prior_loo_<opponent>.npz`` (fitted without the games against that opponent).
    Returns the results dict that was saved.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(seed).spawn(3)
    rng_planted, rng_heldout, rng_field = (np.random.default_rng(s) for s in seeds)
    noise = float(cfg["noise"])
    game, tree, phi = _setup(cfg, noise)
    payoffs = cfg["game"]["payoffs"]
    field = build_field(cfg["field"], payoffs)
    probe = memory_one(*cfg["probe"])
    lambdas = make_grid(cfg["grid"])
    em_cfg = cfg["em"]
    n_it = em_cfg["n_iterations"]
    result: dict = {"seed": seed, "noise": noise, "n_types": int(lambdas.shape[0])}
    dist = {
        name: type_distances(tree, phi, lambdas, tab) for name, tab in field.items()
    }
    uniform = np.full(lambdas.shape[0], 1.0 / lambdas.shape[0])

    # (a) planted
    pl = cfg["planted"]
    mixture = pl["mixture"]
    train = planted_data(tree, game, field, mixture, probe, pl["n_games"], rng_planted)
    held = planted_data(tree, game, field, mixture, probe, pl["n_heldout"], rng_heldout)
    ll_train = _log_lik(tree, phi, lambdas, train, noise)
    ll_held = _log_lik(tree, phi, lambdas, held, noise)
    fit = fit_prior(ll_train, pl.get("pseudocount", 0.0), n_it, em_cfg["tol"])
    planted_dist = {n: dist[n] for n in mixture}
    result["planted"] = {
        "mixture": dict(mixture),
        "true_proportions": {n: float(np.mean(train.labels == n)) for n in mixture},
        **_readouts(fit.weights, lambdas, planted_dist),
        "mass_near": {n: mass_near(fit.weights, dist[n]) for n in mixture},
        "mass_near_uniform": {n: mass_near(uniform, dist[n]) for n in mixture},
        "abs_error": {
            n: abs(m - mixture[n])
            for n, m in mass_nearest(fit.weights, planted_dist).items()
        },
        "heldout_ll_per_game_learned": mixture_log_likelihood(ll_held, fit.weights)
        / len(held.joints),
        "heldout_ll_per_game_uniform": mixture_log_likelihood(ll_held, uniform)
        / len(held.joints),
        "em": em_info(fit, n_it),
    }
    del fit, train, held, ll_train, ll_held

    # (b) field
    fd = cfg["field_data"]
    data = field_data(
        tree, game, field, fd["n_per_pair"], fd["n_probe"], probe, rng_field
    )
    ll = _log_lik(tree, phi, lambdas, data, noise)
    c = fd.get("pseudocount")
    c = 1.0 / lambdas.shape[0] if c is None else float(c)  # plan Sec. 0.7: 1/J
    # Fits run one at a time and keep only their weights: one (G, J) matrix of the field
    # data is about 0.4 GB, and EMResult holds another (responsibilities).
    fit = fit_prior(ll, c, n_it, em_cfg["tol"])
    w_full, ll_full, info_full = fit.weights, fit.log_likelihood, em_info(fit, n_it)
    del fit
    save_prior(out_dir / "prior_em.npz", w_full, lambdas)
    loo = {}
    for name in field:
        keep = data.labels != name  # drops every game in which ``name`` is the other
        f = fit_prior(ll[keep], c, n_it, em_cfg["tol"])
        w_loo, info_loo = f.weights, em_info(f, n_it)
        del f
        save_prior(out_dir / f"prior_loo_{name}.npz", w_loo, lambdas)
        ll_out = ll[~keep]
        n_out = int(ll_out.shape[0])
        loo[name] = {
            "mass_near_self": mass_near(w_loo, dist[name]),
            "heldout_ll_per_game_loo": mixture_log_likelihood(ll_out, w_loo) / n_out,
            "heldout_ll_per_game_full": mixture_log_likelihood(ll_out, w_full) / n_out,
            "heldout_ll_per_game_uniform": mixture_log_likelihood(ll_out, uniform)
            / n_out,
            "em": info_loo,
        }
        del ll_out
    uniform_ll = mixture_log_likelihood(ll, uniform)
    del ll
    # the ablation: same games, reputation weight fixed at 0
    abl_grid = make_grid({**cfg["grid"], "reputation": [0.0]})
    ll_abl = _log_lik(tree, phi, abl_grid, data, noise)
    fit_abl = fit_prior(ll_abl, 1.0 / abl_grid.shape[0], n_it, em_cfg["tol"])
    save_prior(out_dir / "prior_ablation.npz", fit_abl.weights, abl_grid)
    result["field"] = {
        "n_games": int(len(data.joints)),
        "pseudocount": c,
        "log_likelihood_per_game_learned": ll_full / len(data.joints),
        "log_likelihood_per_game_uniform": uniform_ll / len(data.joints),
        "log_likelihood_per_game_ablation": fit_abl.log_likelihood / len(data.joints),
        **_readouts(w_full, lambdas, dist),
        "mass_near": {n: mass_near(w_full, dist[n]) for n in field},
        "mass_near_uniform": {n: mass_near(uniform, dist[n]) for n in field},
        "leave_one_out": loo,
        "em": info_full,
        "em_ablation": em_info(fit_abl, n_it),
        # For inspection only: types the data cannot tell apart share their weight in a
        # way set by the uniform start, so single weights mean little; read mass_near.
        "top_types": _top_types(w_full, lambdas, 10),
    }
    write_json(out_dir / "results.json", result)
    return result


def _top_types(weights: np.ndarray, lambdas: np.ndarray, k: int) -> list[dict]:
    order = np.argsort(-weights)[:k]
    return [{"weight": float(weights[i]), "lambda": lambdas[i].tolist()} for i in order]


def _em_line(info: Mapping) -> str:
    cap = " (stopped by the cap, not by tol)" if info["hit_cap"] else ""
    return f"{info['steps']} steps, last rise {info['last_rise']:.3g}{cap}"


def summarize_em(result: Mapping) -> str:
    """A short readable summary of ``run_em``'s results."""
    pl, fd = result["planted"], result["field"]
    lines = [
        f"EM, {result['n_types']} types, noise {result['noise']}",
        "planted: nearest-strategy mass / within 0.3 / within 0.15 / true share:",
    ]
    for n, m in pl["mass_nearest"].items():
        lines.append(
            f"  {n:>8}  {m:.3f} / {pl['mass_near_0.3'][n]:.3f} / "
            f"{pl['mass_near'][n]:.3f} / {pl['true_proportions'][n]:.3f}"
        )
    lines.append(
        "  prior mean weights: "
        + ", ".join(f"{f} {v:.2f}" for f, v in pl["prior_mean"].items())
    )
    lines.append(
        f"  held-out ll/game: learned {pl['heldout_ll_per_game_learned']:.3f}, "
        f"uniform {pl['heldout_ll_per_game_uniform']:.3f}"
    )
    lines.append("  EM: " + _em_line(pl["em"]))
    lines.append(
        f"field ({fd['n_games']} games): ll/game learned "
        f"{fd['log_likelihood_per_game_learned']:.3f}, uniform "
        f"{fd['log_likelihood_per_game_uniform']:.3f}, ablation "
        f"{fd['log_likelihood_per_game_ablation']:.3f}"
    )
    lines.append("  EM full: " + _em_line(fd["em"]))
    lines.append("  EM ablation: " + _em_line(fd["em_ablation"]))
    capped = [n for n, lo in fd["leave_one_out"].items() if lo["em"]["hit_cap"]]
    lines.append(f"  EM leave-one-out fits stopped by the cap: {capped or 'none'}")
    lines.append(
        "  prior mean weights: "
        + ", ".join(f"{f} {v:.2f}" for f, v in fd["prior_mean"].items())
    )
    lines.append(
        "  nearest-strategy mass, within 0.15 (uniform) / leave-one-out held-out ll:"
    )
    for n, m in fd["mass_nearest"].items():
        lo = fd["leave_one_out"][n]
        lines.append(
            f"  {n:>8}  {m:.3f}, {fd['mass_near'][n]:.3f} "
            f"({fd['mass_near_uniform'][n]:.3f})  "
            f"loo {lo['heldout_ll_per_game_loo']:.3f} vs uniform "
            f"{lo['heldout_ll_per_game_uniform']:.3f}"
        )
    return "\n".join(lines)


# --- experiments 2 and 3: exact evaluation --------------------------------------------------


def calibration_gap(
    v0: float, soft_returns: Mapping[str, float], weights: Mapping[str, float]
) -> float:
    """``V_0 - sum_opp w_opp J(pi vs opp)`` with the weights renormalised over their names.

    ``soft_returns`` must have every opponent that ``weights`` names; opponents with
    weight 0 are ignored.
    """
    names = [n for n in weights if weights[n] > 0]
    total = sum(weights[n] for n in names)
    if total <= 0:
        raise ValueError("weights need a positive sum")
    mean = sum(weights[n] * soft_returns[n] for n in names) / total
    return float(v0 - mean)


def evaluate_planner(
    planner: MaxEntReputationPlanner,
    field: Mapping[str, np.ndarray],
    self_play: bool = False,
) -> dict[str, dict]:
    """Exact match of the planner's policy (seat 0) against each field strategy (seat 1).

    Per opponent: our expected return, the opponent's, our soft return ``J`` (planner's
    alpha), and P(our executed move is C) per round (``joint_probs`` CC + CD), plus the
    ``MatchStats``. With ``self_play`` also the planner's policy against itself.
    """
    tree, game, alpha = planner.tree, planner.game, planner.config.alpha
    policy = planner.backup.policy
    opponents = {n: memory_one_to_tree(tree, t) for n, t in field.items()}
    if self_play:
        opponents[SELF_PLAY] = policy
    out = {}
    for name, opp in opponents.items():
        stats = evaluate_match(tree, game, policy, opp)
        out[name] = {
            "return_ours": float(stats.returns[0]),
            "return_opp": float(stats.returns[1]),
            "soft_return": float(soft_return(tree, game, policy, opp, alpha)),
            "p_coop": (stats.joint_probs[:, 0] + stats.joint_probs[:, 1]).tolist(),
            "stats": stats,
        }
    return out


def _planner(
    game, grid, alpha, kappa, rho, aspiration, prior, belief=None
) -> MaxEntReputationPlanner:
    path = None if prior is None else str(resolve(prior))
    config = MaxEntReputationConfig(
        alpha=float(alpha),
        kappa=float(kappa),
        grid=grid,
        rho=float(rho),
        aspiration=float(aspiration),
        noise=None,
        prior=path,
    )
    return MaxEntReputationPlanner(game, config, belief=belief)


def resolve(path: str | Path) -> Path:
    """A path from a config: absolute as is, else relative to the repo root."""
    path = Path(path)
    return path if path.is_absolute() else REPO / path


def _agent_params(cfg: Mapping) -> dict:
    return {
        "grid": cfg["grid"],
        "alpha": cfg["alpha"],
        "rho": cfg.get("rho", 1.0),
        "aspiration": cfg.get("aspiration", 0.0),
    }


def belief_trajectories(
    planner: MaxEntReputationPlanner, stats, n_games: int, rng: np.random.Generator
) -> list[dict]:
    """Sample games from the match and track ``E[lambda | history]`` after each round.

    Returns one dict per game: ``joints`` (T,) and ``posterior_mean`` ``(T + 1, 5)`` (row
    ``t`` is the mean after ``t`` rounds; row 0 is the prior mean).
    """
    games = sample_histories(stats, n_games, rng)
    return [
        {
            "joints": g.tolist(),
            "posterior_mean": [
                planner.posterior_mean(g[:t]).tolist() for t in range(len(g) + 1)
            ],
        }
        for g in games
    ]


def run_vs_fixed(cfg: Mapping, seed: int, out_dir: Path) -> dict:
    """Experiment 2 (plan Sec. 8.2): our agent against every field strategy, exactly.

    For every noise level and prior (``uniform``, ``em``, ``loo``): our return, P(C) per
    round, soft return, ``V_0`` and the calibration gap. ``loo`` uses, against opponent X,
    the prior fitted without X's games (``priors.loo`` with ``{opponent}``); its gap is for
    that planner. ``gap`` weights all field strategies, ``gap_seen`` leaves X out (the
    opponents its prior was fitted on). Writes ``results.csv`` and ``results.json``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = with_seed(cfg, seed)  # {seed} in a prior path
    write_json(out_dir / "config_resolved.json", cfg)
    rng = np.random.default_rng(seed)
    params = _agent_params(cfg) | {"kappa": cfg["kappa"]}
    n_traj = int(cfg["n_belief_games"])
    rows, trajectories = [], {}
    for noise in cfg["noise"]:
        game, tree, _ = _setup(cfg, noise)
        field = build_field(cfg["field"], cfg["game"]["payoffs"])
        mix = field_weights(list(field), cfg.get("field_weights"))
        for prior_name in cfg["priors_used"]:
            shared = shared_eval = None
            if prior_name != "loo":
                path = None if prior_name == "uniform" else cfg["priors"][prior_name]
                shared = _planner(game, prior=path, **params)
                shared_eval = evaluate_planner(shared, field)
            for opp in field:
                if prior_name == "loo":
                    path = cfg["priors"]["loo"].format(opponent=opp)
                    planner = _planner(game, prior=path, **params)
                    full = evaluate_planner(planner, field)
                else:
                    # Built above for every prior but "loo".
                    assert shared is not None and shared_eval is not None
                    planner, full = shared, shared_eval
                res = full[opp]
                js = {n: r["soft_return"] for n, r in full.items()}
                v0 = float(planner.backup.v[0][0])
                seen = {n: w for n, w in mix.items() if prior_name != "loo" or n != opp}
                row = {
                    "noise": noise,
                    "prior": prior_name,
                    "opponent": opp,
                    "return_ours": res["return_ours"],
                    "return_opp": res["return_opp"],
                    "soft_return": res["soft_return"],
                    "v0": v0,
                    "gap": calibration_gap(v0, js, mix),
                    "gap_seen": calibration_gap(v0, js, seen),
                }
                for t, p in enumerate(res["p_coop"]):
                    row[f"p_coop_{t}"] = p
                rows.append(row)
                trajectories.setdefault(str(noise), {}).setdefault(prior_name, {})[
                    opp
                ] = belief_trajectories(planner, res["stats"], n_traj, rng)
    summary = _average_rows(
        rows, ("noise", "prior"), ("return_ours", "soft_return"), cfg
    )
    out = {"seed": seed, "rows": rows, "summary": summary, "trajectories": trajectories}
    write_csv(out_dir / "results.csv", rows)
    write_json(out_dir / "results.json", out)
    return out


def _average_rows(rows, keys, values, cfg) -> list[dict]:
    """Field average (the config's mix, uniform by default) of ``values`` per ``keys``."""
    names = list(cfg["field"])
    mix = field_weights(names, cfg.get("field_weights"))
    groups: dict = {}
    for r in rows:
        if r["opponent"] in mix:
            groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in groups.items():
        entry = dict(zip(keys, key, strict=True))
        for v in values:
            entry[v] = float(sum(mix[r["opponent"]] * r[v] for r in rs))
        out.append(entry)
    return out


def summarize_vs_fixed(result: Mapping) -> str:
    """A short readable summary of ``run_vs_fixed``'s results."""
    lines = ["field-average return of our agent, per noise and prior:"]
    for s in result["summary"]:
        lines.append(
            f"  noise {s['noise']:<6} {s['prior']:<8} return {s['return_ours']:.3f}  "
            f"soft return {s['soft_return']:.3f}"
        )
    lines.append("per opponent (return, calibration gap):")
    for r in result["rows"]:
        lines.append(
            f"  noise {r['noise']:<6} {r['prior']:<8} {r['opponent']:<9} "
            f"{r['return_ours']:7.3f}  gap {r['gap']:+.3f}"
        )
    return "\n".join(lines)


def select_kappa(
    rows: Sequence[Mapping], noise: float, prior: str
) -> tuple[float, dict[float, float]]:
    """The kappa with the best field-average return at ``noise`` and ``prior``.

    Reads the rows with ``opponent == FIELD_AVERAGE``; ties go to the smaller kappa (the
    more conservative agent). Returns ``(kappa_star, {kappa: field average})``.

    Raises:
        ValueError: if there are no such rows.
    """
    avg = {
        float(r["kappa"]): float(r["return_ours"])
        for r in rows
        if r["opponent"] == FIELD_AVERAGE
        and r["noise"] == noise
        and r["prior"] == prior
    }
    if not avg:
        raise ValueError(f"no field-average rows for noise {noise}, prior {prior!r}")
    best = max(avg.values())
    return min(k for k, v in avg.items() if v == best), avg


def run_trust(cfg: Mapping, seed: int, out_dir: Path) -> dict:
    """Experiment 3 (plan Sec. 8.3): sweep the trust kappa; choose kappa* (labelled tuned).

    For every prior in ``priors_used``, noise and kappa: our return against each field
    strategy and in self-play (both policies = the planner's), the field average (the
    config's mix), ``V_0`` and the calibration gap. One belief per (prior, noise) is
    reused for every kappa (the belief does not depend on kappa). kappa* maximises the
    field average at ``tune.noise`` with ``tune.prior``. Writes ``results.csv`` and
    ``results.json`` (with ``kappa_star`` and, for information, the other priors' choice).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = with_seed(cfg, seed)  # {seed} in a prior path
    write_json(out_dir / "config_resolved.json", cfg)
    params = _agent_params(cfg)
    rows = []
    for noise in cfg["noise"]:
        game, _, _ = _setup(cfg, noise)
        field = build_field(cfg["field"], cfg["game"]["payoffs"])
        mix = field_weights(list(field), cfg.get("field_weights"))
        for prior_name in cfg["priors_used"]:
            path = None if prior_name == "uniform" else cfg["priors"][prior_name]
            belief = None
            for kappa in cfg["kappas"]:
                planner = _planner(
                    game, prior=path, kappa=kappa, belief=belief, **params
                )
                belief = planner.belief
                full = evaluate_planner(planner, field, self_play=True)
                js = {n: r["soft_return"] for n, r in full.items()}
                v0 = float(planner.backup.v[0][0])
                base = {"prior": prior_name, "noise": noise, "kappa": float(kappa)}
                for opp, r in full.items():
                    rows.append(
                        base
                        | {
                            "opponent": opp,
                            "return_ours": r["return_ours"],
                            "soft_return": r["soft_return"],
                            "v0": v0,
                            "gap": None,
                        }
                    )
                rows.append(
                    base
                    | {
                        "opponent": FIELD_AVERAGE,
                        "return_ours": sum(
                            mix[n] * full[n]["return_ours"] for n in mix
                        ),
                        "soft_return": sum(mix[n] * js[n] for n in mix),
                        "v0": v0,
                        "gap": calibration_gap(v0, js, mix),
                    }
                )
    tune = cfg["tune"]
    star, avg = select_kappa(rows, float(tune["noise"]), tune["prior"])
    others = {}
    for p in cfg["priors_used"]:
        k, _ = select_kappa(rows, float(tune["noise"]), p)
        others[p] = k
    out = {
        "seed": seed,
        "kappa_star": star,
        "label": "tuned",
        "tuned_on": {"noise": tune["noise"], "prior": tune["prior"]},
        "field_average_at_tune": {str(k): v for k, v in avg.items()},
        "kappa_star_by_prior": others,
        "rows": rows,
    }
    write_csv(out_dir / "results.csv", rows)
    write_json(out_dir / "results.json", out)
    return out


def summarize_trust(result: Mapping) -> str:
    """A short readable summary of ``run_trust``'s results (field average and self-play)."""
    lines = [
        f"kappa* = {result['kappa_star']} (tuned on noise "
        f"{result['tuned_on']['noise']}, prior {result['tuned_on']['prior']})",
        "kappa  prior    noise  field-avg  self-play  gap",
    ]
    by_key = {}
    for r in result["rows"]:
        by_key.setdefault((r["prior"], r["noise"], r["kappa"]), {})[r["opponent"]] = r
    for (prior, noise, kappa), d in by_key.items():
        lines.append(
            f"{kappa:<6g} {prior:<8} {noise:<6} {d[FIELD_AVERAGE]['return_ours']:9.3f}  "
            f"{d[SELF_PLAY]['return_ours']:9.3f}  {d[FIELD_AVERAGE]['gap']:+.3f}"
        )
    return "\n".join(lines)


# --- output ---------------------------------------------------------------------------------


def write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    """Write dict rows as CSV (the keys of the first row are the columns)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Mapping) -> None:
    """Write ``data`` as indented JSON."""
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def copy_config(config_path: Path, out_dir: Path) -> None:
    """Copy the config file into the run's folder."""
    shutil.copy(config_path, Path(out_dir) / "config.yaml")
