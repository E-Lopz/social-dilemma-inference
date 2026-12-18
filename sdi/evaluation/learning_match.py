"""Matches of K games against an opponent that learns between games (plan_learning_opponent).

A match is K games of T rounds between a seat-0 player and a seat-1 player; each executed
move is the intended one flipped with probability ``noise``. Histories are kept as joint
codes ``j = 2 * a0 + a1`` (seat 0 first): our view, and the partner-first view of the
seat-1 learner. Players implement ``begin_game()``, ``act(joints, rng) -> 0/1`` and
``end_game(joints)``.
"""

import json
import time
from pathlib import Path

import numpy as np

from sdi.agents.fixed import ALLD, TFT, WSLS
from sdi.agents.learners import make_learner
from sdi.agents.learning_aware import (
    LearningAwareAgent,
    LearningAwareConfig,
    MaxEntLearner,
)
from sdi.agents.maxent_reputation import load_prior
from sdi.agents.teaching import TeachingAgent
from sdi.inference.history_tree import HistoryTree
from sdi.inference.learning_opponent import LearnerBelief
from sdi.inference.maxent_opponent import (
    FEATURES,
    FeatureConfig,
    feature_table,
    make_grid,
)
from sdi.inference.rule_belief import build_rule_belief, make_game
from sdi.inference.teaching import TeachingConfig

FIXED = {"TFT": TFT, "WSLS": WSLS, "AllD": ALLD, "TFT-D6": TFT}
LAST_ROUND_DEFECT = {"TFT-D6"}  # plays its table, but defects in the last round


class MemoryOnePlayer:
    """A memory-1 table (``sdi.agents.fixed`` convention: row ``1 + 2 own + partner``)."""

    def __init__(
        self, table: np.ndarray, seat: int, defect_at: int | None = None
    ) -> None:
        """``defect_at``: round index (0-based) from which on it always defects."""
        self.table, self.seat = np.asarray(table, dtype=float), seat
        self.defect_at = defect_at

    def begin_game(self) -> None:
        pass

    def act(self, joints: np.ndarray, rng: np.random.Generator) -> int:
        if self.defect_at is not None and len(joints) >= self.defect_at:
            return 1
        if len(joints) == 0:
            row = 0
        else:
            j = int(joints[-1])
            a0, a1 = j >> 1, j & 1
            own, partner = (a0, a1) if self.seat == 0 else (a1, a0)
            row = 1 + 2 * own + partner
        return int(rng.random() >= self.table[row, 0])

    def end_game(self, joints: np.ndarray) -> None:
        pass


def play_match(
    p0,
    p1,
    payoffs: np.ndarray,
    n_rounds: int,
    n_games: int,
    noise: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Play a match; returns the executed joint codes, shape (n_games, n_rounds)."""
    out = np.zeros((n_games, n_rounds), dtype=np.int64)
    for k in range(n_games):
        p0.begin_game()
        p1.begin_game()
        for t in range(n_rounds):
            hist = out[k, :t]
            a0, a1 = p0.act(hist, rng), p1.act(hist, rng)
            a0 ^= int(rng.random() < noise)
            a1 ^= int(rng.random() < noise)
            out[k, t] = 2 * a0 + a1
        p0.end_game(out[k])
        p1.end_game(out[k])
    return out


def legibility_counts(joints: np.ndarray) -> dict:
    """Per game, how often we cooperated in rounds 2..T after the other's executed C / D in
    the round before: ``coop_after_c / n_after_c`` and ``coop_after_d / n_after_d``. The
    legibility of our play to the learner is ``P(C | they C) - P(C | they D)`` from these."""
    a0, a1 = joints >> 1, joints & 1
    ours_c, after_c = a0[:, 1:] == 0, a1[:, :-1] == 0
    return {
        "n_after_c": after_c.sum(axis=1).astype(float),
        "coop_after_c": (ours_c & after_c).sum(axis=1).astype(float),
        "n_after_d": (~after_c).sum(axis=1).astype(float),
        "coop_after_d": (ours_c & ~after_c).sum(axis=1).astype(float),
    }


def match_stats(joints: np.ndarray, payoffs: np.ndarray) -> dict:
    """Per-game returns of both seats and cooperation rates, shape (K,) each."""
    a0, a1 = joints >> 1, joints & 1
    return {
        "return0": payoffs[0, a0, a1].sum(axis=1),
        "return1": payoffs[1, a0, a1].sum(axis=1),
        "coop0": (a0 == 0).mean(axis=1),
        "coop1": (a1 == 0).mean(axis=1),
        "coop0_last_round": (a0[:, -1] == 0).astype(float),
        **legibility_counts(joints),
    }


def _payoffs(cfg: dict) -> np.ndarray:
    p = cfg["game"]["payoffs"]
    own = np.array([[p["R"], p["S"]], [p["T"], p["P"]]], dtype=float)
    return np.stack([own, own.T])


def learner_cells(
    cfg: dict, tree, phi, payoffs: np.ndarray
) -> list[tuple[str, object]]:
    """The opponents of a config as ``(key suffix, factory)``: the max-ent learners of
    ``learner_starts`` x ``eta_grid`` (suffix ``start|eta=..``) and the unmodeled learners of
    ``learners`` x ``unmodeled_starts`` (suffix ``start|learner=name``)."""
    T, noise = cfg["game"]["n_rounds"], cfg["noise"]
    cells: list[tuple[str, object]] = []
    for start_name, start in cfg.get("learner_starts", {}).items():
        lam0 = np.array([start[f] for f in FEATURES], dtype=float)
        for eta in cfg["eta_grid"]:
            cells.append(
                (
                    f"{start_name}|eta={float(eta):g}",
                    lambda lam0=lam0, eta=eta: MaxEntLearner(
                        tree, phi, payoffs, lam0, eta, cfg["clip"]
                    ),
                )
            )
    for name, spec in cfg.get("learners", {}).items():
        if spec["kind"] == "maxent":  # starts are max-ent weight vectors, not tables
            for start_name, start in spec["lam_starts"].items():
                lam0 = np.array([start[f] for f in FEATURES], dtype=float)
                cells.append(
                    (
                        f"{start_name}|learner={name}",
                        lambda lam0=lam0, spec=spec: MaxEntLearner(
                            tree, phi, payoffs, lam0, spec["eta"], cfg["clip"]
                        ),
                    )
                )
            continue
        starts = {**cfg["unmodeled_starts"], **spec.get("extra_starts", {})}
        if "starts" in spec:  # a subset of the shared and held-out starts
            pool = {**starts, **cfg.get("heldout_starts", {})}
            starts = {k: pool[k] for k in spec["starts"]}
        for start_name, p0 in starts.items():
            cells.append(
                (
                    f"{start_name}|learner={name}",
                    lambda spec=spec, p0=p0: make_learner(
                        spec["kind"], spec, p0, payoffs, T, noise
                    ),
                )
            )
    return cells


def make_teaching_agent(cfg, a_cfg, tree, phi, payoffs, seed) -> TeachingAgent:
    """A ``TeachingAgent`` with the config's ``rule_belief`` and ``teaching`` settings and
    the agent's own ``horizon``."""
    game = make_game(cfg, payoffs, phi)
    belief = build_rule_belief(cfg, game)
    conf = TeachingConfig(**{**cfg.get("teaching", {}), "horizon": a_cfg["horizon"]})
    return TeachingAgent(belief, conf, cfg["n_games"], tree, phi, payoffs, seed=seed)


def run(cfg: dict, seed: int, out_dir: Path, agents: list[str] | None = None) -> dict:
    """Every agent (or those named) against every learner, ``cfg['n_seeds']`` matches each;
    writes ``results_<agents>[results_suffix].json``."""
    payoffs = _payoffs(cfg)
    T, K, noise = cfg["game"]["n_rounds"], cfg["n_games"], cfg["noise"]
    tree = HistoryTree(T)
    phi = feature_table(tree, payoffs, FeatureConfig(cfg["rho"], cfg["aspiration"]))
    grid = make_grid(cfg["grid"])
    log_prior = (
        np.full(grid.shape[0], -np.log(grid.shape[0]))
        if cfg.get("prior") is None
        else load_prior(cfg["prior"], grid)
    )
    eta_grid = np.asarray(cfg["eta_grid"], dtype=float)
    results: dict = {"eta_grid": eta_grid.tolist(), "matches": {}}
    names = list(cfg["agents"]) if agents is None else agents
    for a_name in names:
        a_cfg = cfg["agents"][a_name] or {}
        for suffix, make in learner_cells(cfg, tree, phi, payoffs):
            key = f"{a_name}|{suffix}"
            rows, eta_post, fam_post, secs, plan_log = [], [], [], [], []
            for s in range(cfg["n_seeds"]):
                rng = np.random.default_rng([seed, s])
                if a_cfg.get("kind") == "teaching":
                    agent = make_teaching_agent(
                        cfg, a_cfg, tree, phi, payoffs, [seed, s, 7]
                    )
                elif a_name in FIXED:
                    agent = MemoryOnePlayer(
                        FIXED[a_name],
                        seat=0,
                        defect_at=T - 1 if a_name in LAST_ROUND_DEFECT else None,
                    )
                else:
                    etas = eta_grid if a_cfg.get("learning", True) else np.array([0.0])
                    prior = LearnerBelief.from_grid(grid, log_prior, etas)
                    conf = LearningAwareConfig(
                        alpha=cfg["alpha"],
                        noise=noise,
                        clip=cfg["clip"],
                        beta=a_cfg.get("beta", 0.0),
                        memory=a_cfg.get("memory", True),
                        prune=cfg["prune"],
                        top_m=cfg["top_m"],
                        steps=cfg["steps"],
                        lr=cfg["lr"],
                    )
                    agent = LearningAwareAgent(tree, phi, payoffs, prior, conf)
                learner = make()
                t0 = time.perf_counter()
                joints = play_match(agent, learner, payoffs, T, K, noise, rng)
                secs.append(time.perf_counter() - t0)
                rows.append(
                    {k: v.tolist() for k, v in match_stats(joints, payoffs).items()}
                )
                if isinstance(agent, TeachingAgent):
                    fam_post.append(agent.belief.family_posterior())
                    plan_log.append(
                        [
                            {
                                "table": "tree"
                                if p.table is None
                                else [float(x) for x in p.table],
                                "value": p.value,
                            }
                            for p in agent.plans
                        ]
                    )
                if isinstance(agent, LearningAwareAgent) and a_cfg.get(
                    "learning", True
                ):
                    eta_post.append(agent.belief.eta_posterior(eta_grid).tolist())
            results["matches"][key] = {
                "seeds": rows,
                "eta_posterior_final": eta_post,
                "family_posterior_final": fam_post,
                "plans": plan_log,  # per match, per game: chosen table (or "tree") and value
                "seconds": secs,
            }
            mean0 = np.mean([r["return0"] for r in rows])
            print(
                f"{key:45s} ours {mean0:6.2f}  theirs {np.mean([r['return1'] for r in rows]):6.2f}",
                flush=True,
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"results_{'_'.join(names)}{cfg.get('results_suffix', '')}.json"
    tmp = final.with_name(final.name + ".tmp")
    tmp.write_text(json.dumps(results))
    tmp.replace(final)  # atomic: a finished cell always has a complete file
    return results
