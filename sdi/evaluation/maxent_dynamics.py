"""Experiments 4 and 5 of the max-ent reputation plan: self-play recovery and learners.

``docs/plan_maxent_reputation.md``, Sec. 8. Everything is exact (``sdi.evaluation.tree_eval``)
except the learners' training curves, which are sampled.

**Experiment 4, self-play recovery** (``self_play_table``). For each action-error rate
``eps`` and each pair of players (tit for tat, WSLS, our agent, its ablation without the
reputation feature, our agent against the ablation) we compute, exactly, how often a break
in mutual cooperation is repaired:

    recovery_slip(k) = P(slip at t after CC and CC at t+k) / P(slip at t after CC),
    recovery(k)      = the same for any break (``tree_eval.recovery``),

plus the probability of CC per round and the expected returns. A player that is a tree
policy (ours) is ``planner.backup.policy``, in its own view; a fixed strategy is its table
through ``memory_one_to_tree``.

**Experiment 5, learners** (``train_learner_against``). A tabular learner (naive policy
gradient or AdAlign, Duque et al. 2024, arXiv:2406.14662) is trained by
``sdi.training.against_agent.train_against`` against a partner that never changes. We log
its P(C) after each of the 5 observations, the payoffs and the critic biases. At the end
the exact match between the learner's final table and the partner is evaluated:

    returns = evaluate_match(tree, game, memory_one_to_tree(table), partner_policy).
"""

import copy
import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from sdi.agents import ALLC, ALLD, FORGIVER, GRIM, RANDOM, TFT, WSLS, FixedAgent
from sdi.agents.actor_critic import ActorCritic, TrainConfig, WeightsFn, naive_weights
from sdi.agents.adalign import adalign_weights
from sdi.agents.maxent_reputation import (
    MaxEntReputationAgent,
    MaxEntReputationConfig,
    MaxEntReputationPlanner,
)
from sdi.agents.networks import NETWORKS
from sdi.envs import IteratedMatrixGame
from sdi.evaluation.seeds import with_seed
from sdi.evaluation.tree_eval import (
    MatchStats,
    evaluate_match,
    memory_one_to_tree,
    recovery,
    recovery_slip,
)
from sdi.inference.history_tree import HistoryTree
from sdi.training.against_agent import train_against
from sdi.training.experiment import make_env, make_players

REPO = Path(__file__).resolve().parents[2]

FIXED = {
    "ALLC": ALLC,
    "ALLD": ALLD,
    "TFT": TFT,
    "WSLS": WSLS,
    "GRIM": GRIM,
    "FORGIVER": FORGIVER,
    "RANDOM": RANDOM,
}
N_OBS = 5  # START, CC, CD, DC, DD


# --- shared ------------------------------------------------------------------------------


def matrix_game(**env) -> IteratedMatrixGame:
    """``make_env`` for the config's ``env``, checked to be an iterated matrix game.

    The exact tree evaluation and the planner only handle iterated matrix games.
    """
    game = make_env(**env)
    if not isinstance(game, IteratedMatrixGame):
        raise ValueError(f"these experiments need an iterated matrix game, got {env}")
    return game


def make_planner(
    game: IteratedMatrixGame,
    agent: Mapping,
    kappa: float,
    *,
    ablation: bool = False,
    ablation_prior: str | None = None,
) -> MaxEntReputationPlanner:
    """Our agent's planner for ``game`` at trust ``kappa``, from a config's ``agent`` section.

    The section has ``alpha``, ``grid``, ``rho``, ``aspiration`` and ``prior`` (a path
    relative to the repository, or ``None`` for the uniform prior). With ``ablation`` the
    grid's ``reputation`` weights are only ``{0}`` (no reputation feature) and the prior is
    ``ablation_prior``, fitted on that smaller grid.
    """
    grid = {name: list(values) for name, values in agent["grid"].items()}
    prior = agent.get("prior")
    if ablation:
        grid["reputation"] = [0.0]
        prior = ablation_prior
    path = None if prior is None else str(_resolve(prior))
    config = MaxEntReputationConfig(
        alpha=float(agent["alpha"]),
        kappa=float(kappa),
        grid=grid,
        rho=float(agent.get("rho", 1.0)),
        aspiration=float(agent.get("aspiration", 0.0)),
        noise=None,
        prior=path,
    )
    return MaxEntReputationPlanner(game, config)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO / path


def _fixed_tree(tree: HistoryTree, name: str) -> list[np.ndarray]:
    if name not in FIXED:
        raise ValueError(f"unknown fixed strategy {name!r}; have {list(FIXED)}")
    return memory_one_to_tree(tree, FIXED[name])


# --- experiment 4: self-play recovery ------------------------------------------------------


def pair_metrics(
    tree: HistoryTree,
    game: IteratedMatrixGame,
    policy0: list[np.ndarray],
    policy1: list[np.ndarray],
    ks: tuple[int, ...] = (1, 2),
) -> dict[str, float]:
    """Exact statistics of one match, as a flat dict.

    Keys: ``recovery_slip_k{k}_pooled`` and ``recovery_slip_k{k}_t{t}`` (per round ``t``
    of the slip, nan where undefined), ``recovery_k{k}``, ``p_cc_t{t}`` (probability that
    round ``t`` is mutual cooperation), ``return0``, ``return1``. See
    ``tree_eval.recovery_slip`` and ``tree_eval.recovery``.
    """
    stats: MatchStats = evaluate_match(tree, game, policy0, policy1)
    row: dict[str, float] = {}
    for k in ks:
        per_t, pooled = recovery_slip(tree, game, policy0, policy1, k)
        row[f"recovery_slip_k{k}_pooled"] = float(pooled)
        for t, value in enumerate(per_t):
            row[f"recovery_slip_k{k}_t{t}"] = float(value)
        row[f"recovery_k{k}"] = recovery(stats, k)
    for t in range(tree.n_rounds):
        row[f"p_cc_t{t}"] = float(stats.joint_probs[t, 0])
    row["return0"] = float(stats.returns[0])
    row["return1"] = float(stats.returns[1])
    return row


def self_play_table(config: Mapping) -> list[dict]:
    """Experiment 4: one row per (noise, trust, pair).

    Config keys: ``env`` (game settings without noise), ``noise`` (list), ``ks``,
    ``fixed`` (names of fixed strategies, each paired with itself), ``agent`` (see
    ``make_planner``), ``ablation_prior`` and ``kappa_tuned`` (``null`` skips the tuned
    rows). Fixed pairs do not depend on trust and appear once per noise with
    ``kappa = nan``. Pairs with our agent are made at ``kappa = 0`` and at ``kappa_tuned``;
    each uses the planner for that noise (the agent assumes the game's noise).
    Rows have ``pair``, ``noise``, ``kappa``, ``kappa_label`` (``0``, ``tuned`` or ``-``)
    and the keys of ``pair_metrics``.
    """
    ks = tuple(int(k) for k in config.get("ks", (1, 2)))
    kappas = [("0", 0.0)]
    if config.get("kappa_tuned") is not None:
        kappas.append(("tuned", float(config["kappa_tuned"])))
    rows = []
    for noise in config["noise"]:
        game = matrix_game(**config["env"], noise=float(noise))
        tree = HistoryTree(game.n_rounds)

        def add(pair, label, kappa, p0, p1, noise=noise, tree=tree, game=game):
            row = {"pair": pair, "noise": float(noise), "kappa": kappa}
            row["kappa_label"] = label
            row.update(pair_metrics(tree, game, p0, p1, ks))
            rows.append(row)

        for name in config.get("fixed", ()):
            policy = _fixed_tree(tree, name)
            add(f"{name}-{name}", "-", float("nan"), policy, policy)
        for label, kappa in kappas:
            ours = make_planner(game, config["agent"], kappa)
            abl = make_planner(
                game,
                config["agent"],
                kappa,
                ablation=True,
                ablation_prior=config.get("ablation_prior"),
            )
            add("ours-ours", label, kappa, ours.backup.policy, ours.backup.policy)
            add("ablation-ablation", label, kappa, abl.backup.policy, abl.backup.policy)
            add("ours-ablation", label, kappa, ours.backup.policy, abl.backup.policy)
    return rows


# --- experiment 5: learners ----------------------------------------------------------------


@dataclass(frozen=True)
class LearnerRun:
    """One training run of a learner against a partner.

    Attributes:
        iteration: ``(L,)`` logged iterations.
        p_coop: ``(L, 5)``, the learner's P(C) after START, CC, CD, DC, DD.
        payoffs: ``(L, 2)``, average payoff per round of learner and partner.
        critic_bias: ``(L, 2, T)``, as ``LogEntry.critic_bias`` (side 1 is the partner
            critic's, NaN for naive learners).
        final_table: ``(5, 2)`` the learner's final policy table.
        returns: ``(2,)`` exact expected returns of learner and partner, final table
            against the partner's policy.
    """

    iteration: np.ndarray
    p_coop: np.ndarray
    payoffs: np.ndarray
    critic_bias: np.ndarray
    final_table: np.ndarray
    returns: np.ndarray


def policy_table(player: ActorCritic, n_obs: int = N_OBS) -> np.ndarray:
    """The learner's policy as a table ``pi[obs, a]`` (softmax of its logits), float64."""
    obs = torch.as_tensor(player.encode(np.arange(n_obs)))
    with torch.no_grad():
        logits, _ = player.policy(obs[:, None])
    table = logits[:, 0].double().softmax(dim=-1).cpu().numpy()
    return table / table.sum(axis=1, keepdims=True)


def make_weights(kind: str, settings: Mapping | None) -> WeightsFn:
    """``naive`` or ``adalign`` weights, the latter with the config's ``beta`` and ``weighting``."""
    if kind == "naive":
        return naive_weights
    if kind == "adalign":
        return partial(adalign_weights, **dict(settings or {}))
    raise ValueError(f"unknown learner {kind!r}; have naive, adalign")


def train_learner_against(
    learner_config: Mapping,
    kind: str,
    partner_name: str,
    partner_planners: Mapping[str, MaxEntReputationPlanner],
    seed: int,
    device: str = "cpu",
) -> LearnerRun:
    """Train one tabular learner against one partner and evaluate the result exactly.

    Args:
        learner_config: a training config as ``sdi.training.experiment.run`` reads it
            (``env``, ``network``, ``train``, ``weights``).
        kind: ``naive`` or ``adalign``. AdAlign gets a tabular partner critic, an
            ``ActorCritic`` built like the learner (its actor is never used or updated).
        partner_name: ``ours`` or ``ablation`` (taken from ``partner_planners``; a fresh
            ``MaxEntReputationAgent`` plays) or a name of ``FIXED``.
        partner_planners: planners by name, built once by the caller.
        seed: seeds the networks and the sampling. Same seed, same run.

    Torch's deterministic algorithms are switched on for the process, as in
    ``sdi.training.experiment.run``.
    """
    torch.use_deterministic_algorithms(True, warn_only=True)
    env = matrix_game(**copy.deepcopy(dict(learner_config["env"])))
    train_config = TrainConfig(**learner_config["train"])
    n_players = 2 if kind == "adalign" else 1
    players = make_players(
        env,
        NETWORKS["tabular"],
        dict(learner_config["network"]),
        train_config,
        seed,
        device,
        n_players,
    )
    learner = players[0]
    partner_critic = players[1] if kind == "adalign" else None
    weights = make_weights(kind, learner_config.get("weights"))
    tree = HistoryTree(env.n_rounds)
    if partner_name in partner_planners:
        planner = partner_planners[partner_name]
        partner = MaxEntReputationAgent(planner)
        partner_policy = planner.backup.policy
    else:
        partner = FixedAgent(FIXED[partner_name])
        partner_policy = _fixed_tree(tree, partner_name)

    rng = np.random.default_rng(seed)
    iteration, p_coop, payoffs, bias = [], [], [], []
    # The generator trains the learner in place and yields each entry before that
    # iteration's update, so the table read at a yield is the one that played the batch.
    for entry in train_against(
        env, learner, partner, train_config, rng, weights, partner_critic
    ):
        iteration.append(entry.iteration)
        p_coop.append(policy_table(learner)[:, 0])
        payoffs.append(entry.payoffs)
        bias.append(entry.critic_bias)
    table = policy_table(learner)
    stats = evaluate_match(tree, env, memory_one_to_tree(tree, table), partner_policy)
    return LearnerRun(
        iteration=np.array(iteration),
        p_coop=np.array(p_coop),
        payoffs=np.array(payoffs),
        critic_bias=np.array(bias),
        final_table=table,
        returns=stats.returns,
    )


def learner_table(config: Mapping, seed: int = 0) -> list[dict]:
    """Experiment 5: train every learner against every partner for every seed.

    Config keys: ``env`` (the game for the partners; the learners' own configs must have
    the same one), ``learners`` (name -> ``{kind, config}``, ``config`` a path to a
    training config, relative to the repository), ``partners`` (``ours``, ``ablation``
    and names of ``FIXED``), ``seeds`` (offsets), ``agent`` and ``ablation_prior`` (see
    ``make_planner``), ``kappa`` (our agent's trust, default 0), and optionally
    ``overrides`` for the ``train`` section of every learner (used by tests to shorten
    runs). The seed of a run is ``seed + s`` for each ``s`` in ``seeds``. Each planner is
    built once. Returns one dict per run with the arrays of ``LearnerRun``.
    """
    config = with_seed(config, seed)  # {seed} in a prior path
    game = matrix_game(**copy.deepcopy(dict(config["env"])))
    planners: dict[str, MaxEntReputationPlanner] = {}
    kappa = float(config.get("kappa", 0.0))
    for name in config["partners"]:
        if name == "ours":
            planners[name] = make_planner(game, config["agent"], kappa)
        elif name == "ablation":
            planners[name] = make_planner(
                game,
                config["agent"],
                kappa,
                ablation=True,
                ablation_prior=config.get("ablation_prior"),
            )
    runs = []
    for learner_name, spec in config["learners"].items():
        learner_config = yaml.safe_load(_resolve(spec["config"]).read_text("utf-8"))
        if learner_config["env"] != _env_with_noise(config["env"], learner_config):
            raise ValueError(f"{learner_name}: its env differs from the config's env")
        learner_config["train"].update(config.get("overrides", {}))
        for partner_name in config["partners"]:
            for s in config["seeds"]:
                run_seed = seed + int(s)
                run = train_learner_against(
                    learner_config, spec["kind"], partner_name, planners, run_seed
                )
                runs.append(
                    {
                        "learner": learner_name,
                        "partner": partner_name,
                        "seed": run_seed,
                        "run": run,
                    }
                )
    return runs


def _env_with_noise(env: Mapping, learner_config: Mapping) -> dict:
    """The config's env, with the learner config's noise if the config leaves it out."""
    out = dict(env)
    out.setdefault("noise", learner_config["env"].get("noise", 0.0))
    return out


# --- saving --------------------------------------------------------------------------------


def save_rows(rows: list[dict], path: Path) -> None:
    """Write dicts with the same keys as a CSV (columns in the first row's order)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(obj, path: Path) -> None:
    """Write ``obj`` as JSON; nan becomes ``null``."""

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list | tuple):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, float | np.floating):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, np.integer):
            return int(x)
        return x

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=2) + "\n", encoding="utf-8")


def learner_rows(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Flatten ``learner_table``: (curves, finals), one CSV row per log entry and per run.

    Curve rows: learner, partner, seed, iteration, ``p_coop_obs0..4``, payoff of each
    player, mean absolute critic bias of each side. Final rows: learner, partner, seed,
    exact returns of both and the final ``p_coop_obs0..4``.
    """
    curves, finals = [], []
    for r in runs:
        run: LearnerRun = r["run"]
        base = {"learner": r["learner"], "partner": r["partner"], "seed": r["seed"]}
        for i, it in enumerate(run.iteration):
            row = dict(base, iteration=int(it))
            for o in range(N_OBS):
                row[f"p_coop_obs{o}"] = float(run.p_coop[i, o])
            row["payoff_learner"] = float(run.payoffs[i, 0])
            row["payoff_partner"] = float(run.payoffs[i, 1])
            row["critic_bias_learner"] = float(np.abs(run.critic_bias[i, 0]).mean())
            row["critic_bias_partner"] = float(np.abs(run.critic_bias[i, 1]).mean())
            curves.append(row)
        final = dict(base, return_learner=float(run.returns[0]))
        final["return_partner"] = float(run.returns[1])
        for o in range(N_OBS):
            final[f"p_coop_obs{o}"] = float(run.final_table[o, 0])
        finals.append(final)
    return curves, finals
