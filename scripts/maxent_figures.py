"""Poster figures for the maxent-reputation experiments.

Reads the result files written by scripts/maxent_*.py and scripts/tournament.py and plots
them. Nothing is recomputed. Run: uv run python scripts/maxent_figures.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
TEXT, TEXT2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
FEATURES = ["opening", "nice", "reciprocal", "wsls", "reputation"]
# One colour per entity, the same in every figure.
ENT = {
    "ours": BLUE,
    "optimistic": ORANGE,
    "TFT": AQUA,
    "WSLS": YELLOW,
    "ALLD": RED,
    "ablation": VIOLET,
    "ours-ablation": MAGENTA,
}

OUT = Path("outputs/maxent_reputation")
PATHS = {
    "em": OUT / "em/maxent_em/seed0/results.json",
    "trust": OUT / "trust/maxent_trust/seed0/results.json",
    "fixed": OUT / "vs_fixed/maxent_vs_fixed/seed0/results.json",
    "self_play": OUT / "self_play/maxent_self_play/seed0/results.json",
    "learners": OUT / "vs_learners/maxent_vs_learners/seed0/results.json",
    "tournament": Path("outputs/tournament/tournament_ipd_6rounds/seed0/results.json"),
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT2,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "lines.linewidth": 2.0,
            "lines.markersize": 7,
            "legend.frameon": False,
        }
    )


def _save(fig, out: Path, name: str) -> list[Path]:
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _load(path: Path):
    return json.loads(Path(path).read_text())


def _missing(ax, what: str) -> None:
    ax.text(
        0.5,
        0.5,
        f"missing: {what}",
        ha="center",
        va="center",
        color=TEXT2,
        transform=ax.transAxes,
    )


# ----------------------------------------------------------------------------- 1. trust
def fig_trust(trust: dict, out: Path) -> list[Path]:
    rows_ = trust["rows"]
    kappas = sorted({r["kappa"] for r in rows_})
    pos = {
        k: (0.0008 if k == 0 else k) for k in kappas
    }  # kappa = 0 drawn left of the log axis
    noises = sorted({r["noise"] for r in rows_})
    rows = [
        ("field_average", "return_ours", "Field-average payoff\n(per 6-round game)"),
        ("self_play", "return_ours", "Self-play payoff\n(per 6-round game)"),
        ("field_average", "gap", "Calibration gap\n(expected - realised, payoff)"),
    ]
    fig, axes = plt.subplots(
        3, len(noises), figsize=(6.8 * len(noises), 11), squeeze=False
    )
    kstar = trust.get("kappa_star")
    for i, (opp, col, ylab) in enumerate(rows):
        for j, noise in enumerate(noises):
            ax = axes[i, j]
            for prior, color, label in (
                ("em", BLUE, "EM prior"),
                ("uniform", GRAY, "uniform prior"),
            ):
                d = sorted(
                    (
                        r
                        for r in rows_
                        if r["opponent"] == opp
                        and r["noise"] == noise
                        and r["prior"] == prior
                        and r[col] is not None
                    ),
                    key=lambda r: r["kappa"],
                )
                if not d:
                    continue
                ax.plot(
                    [pos[r["kappa"]] for r in d],
                    [r[col] for r in d],
                    "o-",
                    color=color,
                    label=label,
                )
            ax.set_xscale("log")
            ax.set_xlim(5e-4, 1.6)
            ax.set_xticks(
                [pos[k] for k in kappas], ["0"] + [f"{k:g}" for k in kappas[1:]]
            )
            ax.minorticks_off()
            ax.axvspan(5e-4, 1.5e-3, color="#f4f4f4", zorder=0)
            if kstar is not None:
                ax.axvline(pos[kstar], color=TEXT2, ls=":", lw=1.2)
                if i == 0 and j == 0:
                    ax.annotate(
                        "κ* = 0 (tuned)",
                        (pos[kstar], ax.get_ylim()[0]),
                        xytext=(12, 6),
                        textcoords="offset points",
                        color=TEXT2,
                        fontsize=12,
                    )
            if i == 0:
                ax.set_title(f"action-error rate ε = {noise:g}")
            if i == 2:
                ax.set_xlabel("optimism κ (κ = 0 at left, axis break; log scale right)")
                ax.axhline(0, color=TEXT2, lw=1)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0 and j == 0:
                ax.legend(loc="upper right")
    fig.suptitle(
        "Optimism κ costs payoff: the honest agent (κ = 0) is best",
        fontsize=16,
        y=0.995,
    )
    fig.tight_layout()
    return _save(fig, out, "fig_trust")


# -------------------------------------------------------------------------- 2. recovery
def fig_recovery(sp: dict, out: Path) -> list[Path]:
    rows_ = sp["rows"]
    pairs = [
        ("TFT-TFT", "TFT-TFT", ENT["TFT"]),
        ("WSLS-WSLS", "WSLS-WSLS", ENT["WSLS"]),
        ("ours-ours", "ours-ours", ENT["ours"]),
        ("ablation-ablation", "ablation-ablation", ENT["ablation"]),
        ("ours-ablation", "ours-ablation", ENT["ours-ablation"]),
    ]
    noises = sorted({r["noise"] for r in rows_})
    fig, ax = plt.subplots(figsize=(11, 6))
    w = 0.16
    for i, (key, label, color) in enumerate(pairs):
        vals = []
        for n in noises:
            d = [r for r in rows_ if r["pair"] == key and r["noise"] == n]
            v = d[0]["recovery_slip_k2_pooled"] if d else None
            vals.append(np.nan if v is None else float(v))
        x = np.arange(len(noises)) + (i - 2) * w
        ax.bar(x, vals, w * 0.92, color=color, label=label)
    ax.set_xticks(np.arange(len(noises)), [f"ε = {n:g}" for n in noises])
    ax.set_xlabel("action-error rate ε (self-play)")
    ax.set_ylabel("P(back to CC 2 rounds after\none accidental defection)")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Recovery after a slip: WSLS repairs it; TFT, and our agent, mostly do not"
    )
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, out, "fig_recovery")


# ------------------------------------------------------------------------- 3. tournament
def fig_tournament(tour: dict, out: Path, main_noise: str = "0.025") -> list[Path]:
    tabs = tour["tables"]
    noises = [main_noise] + [n for n in tabs if n != main_noise]
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(1, len(noises), width_ratios=[1.6] + [1] * (len(noises) - 1))
    for k, n in enumerate(noises):
        ax = fig.add_subplot(gs[0, k])
        names, avg = tabs[n]["names"], tabs[n]["averages"]
        order = np.argsort(avg)  # ascending, so the best sits on top of a barh
        cols = []
        for i in order:
            nm = names[i]
            cols.append(
                ENT["optimistic"]
                if "optimistic" in nm
                else ENT["ours"]
                if nm.startswith("Ours")
                else GRAY
            )
        alphas = [0.55 if names[i] == "Ours-uniform" else 1.0 for i in order]
        y = np.arange(len(order))
        bars = ax.barh(y, [avg[i] for i in order], color=cols, height=0.75)
        for b, a in zip(bars, alphas, strict=True):
            b.set_alpha(a)
        ax.set_yticks(y, [names[i] for i in order])
        ax.set_xlabel("average payoff per round")
        ax.set_title(f"ε = {n}" + ("  (main)" if k == 0 else ""))
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(avg) * 1.08)
    fig.suptitle(
        "6-round tournament: average payoff per round against the whole field",
        fontsize=16,
    )
    fig.text(
        0.5,
        -0.01,
        "EM prior fitted on this field; ToM told its opponents; 6-round donation game (R,S,T,P = 2,−1,3,0)."
        "  Blue: ours (pale: uniform prior); orange: ours, optimistic (κ = 0.1); gray: others.",
        ha="center",
        color=TEXT2,
        fontsize=12,
    )
    fig.tight_layout()
    return _save(fig, out, "fig_tournament")


# --------------------------------------------------------------------------- 4. beliefs
def fig_beliefs(
    fixed: dict, out: Path, noise: str = "0.05", prior: str = "em"
) -> list[Path]:
    opps = ["TFT", "WSLS", "AllD", "AllC"]
    traj = fixed["trajectories"][noise][prior]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), sharey=True)
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    marks = ["o", "s", "^", "D", "v"]
    for ax, opp in zip(axes, opps, strict=True):
        if opp not in traj:
            _missing(ax, opp)
            continue
        arr = np.mean(
            [np.array(g["posterior_mean"]) for g in traj[opp]], axis=0
        )  # (T+1, 5)
        t = np.arange(arr.shape[0])
        for f, name in enumerate(FEATURES):
            ax.plot(t, arr[:, f], marker=marks[f], color=colors[f], label=name)
        ax.set_title(f"opponent: {opp}")
        ax.set_xlabel("rounds observed")
    axes[0].set_ylabel("posterior mean of feature weight")
    axes[0].legend(loc="best", ncol=1)
    fig.suptitle(
        f"What the agent believes about each opponent (ε = {noise}, EM prior, mean of {len(traj[opps[0]])} games)",
        fontsize=16,
    )
    fig.tight_layout()
    return _save(fig, out, "fig_beliefs")


# -------------------------------------------------------------------------- 5. learners
def fig_learners(curves: list[dict], out: Path) -> list[Path]:
    learners = ["Naive-tab", "AdAlign-tab"]
    partners = [("ours", "ours"), ("ALLD", "ALLD"), ("TFT", "TFT"), ("WSLS", "WSLS")]
    obs = [("p_coop_obs1", "after CC"), ("p_coop_obs0", "at START")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    for i, (col, ctx) in enumerate(obs):
        for j, lr in enumerate(learners):
            ax = axes[i, j]
            for p, key in partners:
                d = [r for r in curves if r["learner"] == lr and r["partner"] == p]
                if not d:
                    continue
                its = sorted({r["iteration"] for r in d})
                m = [np.mean([r[col] for r in d if r["iteration"] == it]) for it in its]
                ax.plot(its, m, color=ENT[key], label=f"vs {p}")
            ax.set_ylim(-0.03, 1.03)
            if i == 0:
                ax.text(
                    0.98,
                    0.44,
                    "vs ALLD: CC never occurs, so P(C) after CC stays at its start value",
                    ha="right",
                    va="top",
                    transform=ax.transAxes,
                    color=TEXT2,
                    fontsize=11,
                )
            if i == 0:
                ax.set_title(lr.replace("-tab", " learner (tabular)"))
            if i == 1:
                ax.set_xlabel("training iteration")
            if j == 0:
                ax.set_ylabel(f"learner P(C) {ctx}")
    axes[0, 0].legend(loc="lower left")
    n = len({r["seed"] for r in curves})
    fig.suptitle(
        f"What a learning opponent does when trained against each partner (mean of {n} seeds)",
        fontsize=16,
    )
    fig.tight_layout()
    return _save(fig, out, "fig_learners")


# ------------------------------------------------------------------------------ 6. em
def fig_em(em: dict, out: Path) -> list[Path]:
    pl = em["planted"]
    names = ["TFT", "AllD", "WSLS"]
    true = [pl["true_proportions"][n] for n in names]
    learned = [pl["mass_nearest"][n] for n in names]
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(names))
    ax.bar(x - 0.19, true, 0.36, color=GRAY, label="true share in the 400 games")
    ax.bar(
        x + 0.19,
        learned,
        0.36,
        color=BLUE,
        label="EM-learned prior mass nearest to strategy",
    )
    ax.set_xticks(x, names)
    ax.set_ylabel("share of opponents / prior mass")
    ax.set_ylim(0, 0.65)
    ax.set_xlabel(
        "planted opponent strategy (mix 0.5 / 0.3 / 0.2 drawn per game, ε = 0.05)"
    )
    ax.set_title("EM recovers the planted opponent mix")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.text(
        0.02,
        0.96,
        f"held-out log-likelihood per game:\nlearned prior {pl['heldout_ll_per_game_learned']:.2f}"
        f"   uniform prior {pl['heldout_ll_per_game_uniform']:.2f}",
        transform=ax.transAxes,
        va="top",
        color=TEXT2,
        fontsize=12,
    )
    fig.tight_layout()
    return _save(fig, out, "fig_em")


def make_all(out: Path, paths: dict[str, Path] | None = None) -> list[Path]:
    _style()
    paths = paths or PATHS
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    written += fig_trust(_load(paths["trust"]), out)
    written += fig_recovery(_load(paths["self_play"]), out)
    written += fig_tournament(_load(paths["tournament"]), out)
    written += fig_beliefs(_load(paths["fixed"]), out)
    written += fig_learners(_load(paths["learners"])["curves"], out)
    written += fig_em(_load(paths["em"]), out)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "figures")
    args = ap.parse_args()
    for p in make_all(args.out):
        print(p)


if __name__ == "__main__":
    main()
