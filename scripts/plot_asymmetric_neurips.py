# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib", "pyyaml"]
# ///
"""Export Panels A, B, and C as three standalone NeurIPS-style matplotlib PDFs.

    uv run scripts/plot_asymmetric_neurips.py \
        --config configs/fig_asymmetric_clean.yaml \
        --out-dir docs/figures \
        --png-dir outputs/figures

Produces:
  - fig_asym_a.pdf: 1-step approximation share of exact shaping gain vs. eta
  - fig_asym_b.pdf: 10-episode shaper payoff curves (slow vs. fast learner)
  - fig_asym_c.pdf: Episode 0 -> 9 joint (shaper, learner) payoff trajectories
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

# Classic publication palette (Mila purple for Exact + Matplotlib tab colors + distinct markers)
PALETTE = {
    "Exact Shaped Backup (10-ep)": ("#4B2065", "o", "-"),
    "Exact Shaped Backup (1-step)": ("#9B59B6", "D", "-"),
    "First-order (q$_2$+q$_1$+w)": ("#1F77B4", "^", "-"),
    "q$_2$ term only (AdAlign / LOQA)": ("#D62728", "s", "-"),
    "Ignore learning": ("#7F7F7F", "v", "-"),
}
SHORT_LABEL = {
    "Exact Shaped Backup (10-ep)": r"Exact $L(\theta)$",
    "Exact Shaped Backup (1-step)": "Exact (1-step)",
    "First-order (q$_2$+q$_1$+w)": r"First-order ($q_2+q_1+w$)",
    "q$_2$ term only (AdAlign / LOQA)": r"$q_2$ only (opponent values)",
    "Ignore learning": "Ignore learning",
}
BC_EXCLUDE = {"Exact Shaped Backup (1-step)"}


def setup_neurips_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.85,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "legend.fontsize": 8.8,
            "grid.color": "#D0D0D0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
        }
    )


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def all_rows(spec: dict) -> list[dict]:
    return [row for group in spec["groups"] for row in group["rows"]]


def read_ablation(spec: dict) -> list[dict]:
    config = yaml.safe_load(Path(spec["config"]).read_text(encoding="utf-8"))
    folder, rows = Path(spec["results"]), []
    for part in ("fixed", *(f"seed{s}" for s in config["seeds"])):
        rows += json.loads((folder / part / "results.json").read_text(encoding="utf-8"))
    points = []
    for setting, s in config["settings"].items():
        mine = [r for r in rows if (r["game"], r["setting"]) == (spec["game"], setting)]

        def of(method: str, subset: list[dict] = mine) -> list[dict]:
            return [r for r in subset if r["method"] == method]

        ignore = max(of("ignore"), key=lambda r: r["own"])
        exact = max(of("exact"), key=lambda r: r["own"])
        gain = exact["J"] - ignore["J"]
        point = {
            "eta": s["eta"],
            "ignore": ignore["J"],
            "exact": exact["J"],
            "converged": exact["converged"],
        }
        for line in spec["lines"]:
            shares = [100 * (r["J"] - ignore["J"]) / gain for r in of(line["method"])]
            point[line["method"]] = mean_std(shares)
        points.append(point)
    return sorted(points, key=lambda p: p["eta"])


def read_tournament(spec: dict, learner: dict) -> dict:
    name = f"results_eta{learner['eta']}.json"
    runs = [
        json.loads((Path(learner["results"]) / f"seed{s}" / name).read_text("utf-8"))
        for s in spec["seeds"]
    ]
    game = runs[0]["config"]
    rounds = sum(game["gamma"] ** t for t in range(game["env"]["n_rounds"]))
    starts = [spec["right"], *spec["wrong"]]
    plans = {}
    for c in starts:
        path = Path(learner["plans"].format(start=c))
        if path.exists():
            plans[c] = json.loads(path.read_text("utf-8"))

    def curves_of(player: str, key: str) -> list[list[float]]:
        out = []
        for run in runs:
            cfg = run["config"]
            row = run[key][str(learner["eta"])][cfg["rows"].index(player)]
            out.append([v / rounds for v in row[cfg["columns"].index(spec["right"])]])
        return out

    found: dict = {
        "mutual": float(game["env"]["payoffs"]["R"]),
        "payoffs": {k: float(v) for k, v in game["env"]["payoffs"].items()},
    }
    for row in all_rows(spec):
        if "plan" in row:
            plan = plans[spec["right"]][row["plan"]]
            curves = [[v / rounds for v in plan["by_episode"][spec["right"]]]]
            theirs = [[v / rounds for v in plan["by_episode_theirs"][spec["right"]]]]
        else:
            curves = curves_of(row["row"], "by_episode")
            theirs = curves_of(row["row"], "by_episode_theirs")
        found[row["label"]] = {
            "curve": [mean_std(list(k)) for k in zip(*curves, strict=True)],
            "curve_theirs": [mean_std(list(k)) for k in zip(*theirs, strict=True)],
        }
    return found


def clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, out_dir: Path, png_dir: Path | None, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    tight = {"bbox_inches": "tight", "pad_inches": 0.04}
    fig.savefig(pdf_path, metadata={"CreationDate": None}, **tight)
    print(f"saved {pdf_path}")
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        png_path = png_dir / f"{stem}.png"
        fig.savefig(png_path, dpi=220, **tight)
        print(f"saved {png_path}")
    plt.close(fig)


def plot_panel_a(
    spec: dict, points: list[dict], out_dir: Path, png_dir: Path | None
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 2.35), facecolor="white")
    clean_axes(ax)
    etas = [p["eta"] for p in points]
    ax.set_xscale("log")

    # Reference baselines
    ax.axhline(100, color="#4B2065", lw=1.2, ls="--", zorder=1)
    ax.axhline(0, color="#7F7F7F", lw=1.1, ls="--", zorder=1)
    ax.text(
        etas[-1] * 1.15, 102.5, r"Exact $L(\theta)$, 1-step (100%)", ha="right", va="bottom",
        fontsize=8.5, color="#4B2065",
    )  # fmt: skip
    ax.text(
        etas[-1] * 1.15, 3.0, "Ignore (0%)", ha="right", va="bottom",
        fontsize=8.5, color="#666666",
    )  # fmt: skip

    styles = {
        "first_order": ("#1F77B4", "^", r"First-order ($q_2 + q_1 + w$)", 1),
        "eq7": ("#D62728", "s", r"$q_2$ only (opponent values)", -1),
    }
    for line in spec["lines"]:
        color, mk, label, side = styles[line["method"]]
        means = [p[line["method"]][0] for p in points]
        stds = [p[line["method"]][1] for p in points]
        ax.errorbar(
            etas, means, yerr=stds, color=color, marker=mk, ms=5.8, lw=1.8,
            capsize=2.5, elinewidth=1.1, label=label, zorder=3,
        )  # fmt: skip
        for x, m in zip(etas, means, strict=True):
            dy = 7.5 * side
            va = "bottom" if side > 0 else "top"
            ax.annotate(
                f"{m:.0f}%", (x, m), (0, dy), textcoords="offset points",
                ha="center", va=va, fontsize=8.8, color=color, fontweight="bold",
            )  # fmt: skip

    named = {float(k): v for k, v in spec["named"].items()}
    labels = [
        rf"$\eta={p['eta']:g}$"
        + (f"\n({named[p['eta']]})" if p["eta"] in named else "")
        for p in points
    ]
    ax.set_xticks(etas, labels)
    ax.minorticks_off()
    ax.set_xlim(etas[0] / 1.25, etas[-1] * 1.25)
    ax.set_ylim(-10, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel(r"Opponent learning rate $\eta$")
    ax.set_ylabel("Share of exact gain (%)")
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.01, 0.08), frameon=True,
        facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, borderpad=0.35,
    )  # fmt: skip
    save_fig(fig, out_dir, png_dir, "fig_asym_a")


def plot_panel_b(
    spec: dict, found: list[dict], out_dir: Path, png_dir: Path | None
) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(6.2, 2.55), sharey=True, facecolor="white",
        gridspec_kw={"wspace": 0.12},
    )  # fmt: skip
    handles = []
    for line in spec["curves"]:
        row_name = line["row"]
        if row_name in BC_EXCLUDE:
            continue
        color, mk, ls = PALETTE[row_name]
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                marker=mk,
                ms=4.8,
                lw=1.6,
                ls=ls,
                label=SHORT_LABEL[row_name],
            )
        )
        for ax, f in zip(axes, found, strict=True):
            means, stds = zip(*f[row_name]["curve"], strict=True)
            k = list(range(len(means)))
            low = [m - s for m, s in zip(means, stds, strict=True)]
            high = [m + s for m, s in zip(means, stds, strict=True)]
            ax.fill_between(k, low, high, color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(
                k, means, color=color, marker=mk, ms=4.2, lw=1.6, ls=ls,
                zorder=3, clip_on=False,
            )  # fmt: skip
            ax.annotate(
                f"{means[-1]:.2f}".replace("-", "−"), (k[-1], means[-1]), (5, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=8.2, color=color, fontweight="bold",
            )  # fmt: skip

    handles.append(
        Line2D([], [], color="#222222", lw=1.1, ls="--", label="Mutual C (2.0)")
    )
    for i, (ax, learner, f) in enumerate(
        zip(axes, spec["learners"], found, strict=True)
    ):
        clean_axes(ax)
        title = (
            rf"Slow learner ($\eta={learner['eta']:g}$)"
            if i == 0
            else rf"Fast learner ($\eta={learner['eta']:g}$)"
        )
        ax.set_title(title, pad=6)
        ax.axhspan(f["mutual"], 2.88, color="#4B2065", alpha=0.055, zorder=0)
        ax.axhline(f["mutual"], color="#222222", lw=1.1, ls="--", zorder=1)
        ax.text(
            0.15, 2.81, "extortion (> mutual C)", ha="left", va="top",
            fontsize=7.6, color="#4B2065", style="italic",
        )  # fmt: skip
        ax.set_xlim(-0.3, 10.95)
        ax.set_xticks([0, 2, 4, 6, 8, 9])
        ax.set_ylim(-0.15, 2.88)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        ax.set_xlabel("Episode")
        if i == 0:
            ax.set_ylabel("Discounted payoff / round")

    fig.legend(
        handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.51, 1.19),
        frameon=True, facecolor="white", edgecolor="#CCCCCC",
        columnspacing=1.1, handlelength=2.0, borderpad=0.35,
    )  # fmt: skip
    save_fig(fig, out_dir, png_dir, "fig_asym_b")


def plot_panel_c(
    spec: dict, found: list[dict], out_dir: Path, png_dir: Path | None
) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(6.2, 2.75), sharey=True, facecolor="white",
        gridspec_kw={"wspace": 0.12},
    )  # fmt: skip
    p = found[0]["payoffs"]
    poly_pts = [(p["P"], p["P"]), (p["T"], p["S"]), (p["R"], p["R"]), (p["S"], p["T"])]

    # Hand-tuned NeurIPS offsets (in points) for crisp readability at 6.2 in width
    offsets = {
        "Exact Shaped Backup (10-ep)": [(6, -2, "left"), (6, -2, "left")],
        "Exact Shaped Backup (1-step)": [(-12, 13, "center"), (6, 2, "left")],
        "First-order (q$_2$+q$_1$+w)": [(-6, -8, "right"), (5, 11, "center")],
        "q$_2$ term only (AdAlign / LOQA)": [(-6, 5, "right"), (-6, 5, "right")],
        "Ignore learning": [(12, 8, "center"), (6, 0, "left")],
    }

    for i, (ax, learner, f) in enumerate(
        zip(axes, spec["learners"], found, strict=True)
    ):
        clean_axes(ax)
        ax.grid(True, axis="both", zorder=0)
        title = (
            rf"Slow learner ($\eta={learner['eta']:g}$)"
            if i == 0
            else rf"Fast learner ($\eta={learner['eta']:g}$)"
        )
        ax.set_title(title, pad=6)
        ax.add_patch(
            Polygon(poly_pts, closed=True, fc="#F5F5F5", ec="#CCCCCC", lw=1.0, zorder=0)
        )
        # Equal-payoff diagonal
        ax.plot([-0.35, 2.25], [-0.35, 2.25], color="#999999", lw=1.0, ls=":", zorder=1)
        ax.text(
            0.36, 0.67, "learner exploits us", rotation=36, ha="center", va="center",
            fontsize=7.3, color="#D62728", style="italic", alpha=0.88,
        )  # fmt: skip
        ax.text(
            0.54, 0.39, "we exploit learner", rotation=36, ha="center", va="center",
            fontsize=7.3, color="#4B2065", style="italic", alpha=0.88,
        )  # fmt: skip
        # Extortion frontier
        ax.plot(
            [p["R"], p["T"]], [p["R"], p["S"]],
            color="#4B2065", lw=1.4, ls="--", alpha=0.6, zorder=1,
        )  # fmt: skip
        ax.text(
            2.36, 1.50, "extortion frontier\n(learner always C)", ha="left", va="bottom",
            fontsize=7.3, color="#4B2065", style="italic",
        )  # fmt: skip
        # Reference corners
        ax.plot(
            p["R"],
            p["R"],
            marker="*",
            ms=9.5,
            mfc="white",
            mec="#222222",
            mew=1.1,
            zorder=4,
        )
        ax.annotate(
            "Mutual C (2, 2)", (p["R"], p["R"]), (-6, 5), textcoords="offset points",
            ha="right", va="bottom", fontsize=7.8, color="#222222", fontweight="bold",
        )  # fmt: skip
        ax.plot(
            p["P"],
            p["P"],
            marker="s",
            ms=4.5,
            mfc="white",
            mec="#777777",
            mew=1.0,
            zorder=2,
        )
        ax.annotate(
            "DD (0, 0)", (p["P"], p["P"]), (-2, -10), textcoords="offset points",
            ha="left", va="top", fontsize=7.5, color="#666666",
        )  # fmt: skip

        for line in spec["curves"]:
            row_name = line["row"]
            if row_name in BC_EXCLUDE:
                continue
            color, mk, _ = PALETTE[row_name]
            xs = [m for m, _ in f[row_name]["curve"]]
            ys = [m for m, _ in f[row_name]["curve_theirs"]]
            ax.plot(xs, ys, color=color, lw=1.2, alpha=0.5, zorder=2)
            ax.plot(
                xs[0], ys[0], marker=mk, ms=4.0, mfc="white", mec=color,
                mew=1.0, alpha=0.85, zorder=3,
            )  # fmt: skip
            ax.plot(
                xs[-1], ys[-1], marker=mk, ms=6.2, mfc=color, mec="white",
                mew=0.8, zorder=5,
            )  # fmt: skip
            dx, dy, ha = offsets[row_name][i]
            coord = f"({xs[-1]:.2f}, {ys[-1]:.2f})".replace("-", "−")
            ax.annotate(
                coord, (xs[-1], ys[-1]), (dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=7.6, color=color, fontweight="bold",
                bbox={"boxstyle": "square,pad=0.04", "fc": "white", "ec": "none", "alpha": 0.78},
            )  # fmt: skip

        ax.set_xlim(-0.35, 3.35)
        ax.set_ylim(-0.62, 2.42)
        ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xlabel("Shaper payoff / round")
        if i == 0:
            ax.set_ylabel("Learner payoff / round")

    # Matching top legend (same 2x3 NeurIPS box style as Panel B)
    handles = []
    for line in spec["curves"]:
        row_name = line["row"]
        if row_name in BC_EXCLUDE:
            continue
        color, mk, ls = PALETTE[row_name]
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                marker=mk,
                ms=4.8,
                lw=1.6,
                ls=ls,
                label=SHORT_LABEL[row_name],
            )
        )
    handles += [
        Line2D(
            [],
            [],
            color="#444444",
            marker="o",
            ms=4.5,
            mfc="white",
            ls="",
            label="Episode 0",
        ),
        Line2D(
            [],
            [],
            color="#444444",
            marker="o",
            ms=5.2,
            mfc="#444444",
            ls="",
            label="Episode 9",
        ),
    ]
    fig.legend(
        handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.51, 1.18),
        frameon=True, facecolor="white", edgecolor="#CCCCCC",
        columnspacing=1.1, handlelength=2.0, borderpad=0.35,
    )  # fmt: skip
    save_fig(fig, out_dir, png_dir, "fig_asym_c")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--png-dir", type=Path)
    args = parser.parse_args()

    setup_neurips_style()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    points = read_ablation(config["ablation"])
    spec = config["tournament"]
    found = [read_tournament(spec, learner) for learner in spec["learners"]]

    plot_panel_a(config["ablation"], points, args.out_dir, args.png_dir)
    plot_panel_b(spec, found, args.out_dir, args.png_dir)
    plot_panel_c(spec, found, args.out_dir, args.png_dir)


if __name__ == "__main__":
    main()
