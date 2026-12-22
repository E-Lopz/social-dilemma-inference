# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib", "pyyaml"]
# ///
"""Draw the poster figure of the asymmetric experiments, as a vector PDF.

    uv run scripts/plot_asymmetric.py --config configs/fig_asymmetric.yaml --out docs/figures/fig_asymmetric.pdf --png outputs/figures/fig_asymmetric.png

One game and one opponent model throughout: a learner that starts uniform and updates by
phi <- phi + eta Q2 after every episode. Two panels:

A. How good is the first-order approximation? The share of what Exact gains over Ignore that first order
   recovers, (J - J_ignore) / (J_exact - J_ignore), as the learner's rate eta grows.
B. Does it shape, and what if the assumption is wrong? Ten episodes, slow and fast learner.
   Each policy's discounted payoff per round, sum_t gamma^t r_t / sum_t gamma^t, against the
   learner the shapers planned for and, joined to it, the mean against learners that start
   elsewhere. In this unit mutual cooperation is worth R, the solid line. The dashed line
   is the best fixed strategy. With ``--panel-b curves``: the same payoff in each of the ten
   episodes instead, against the learner the shapers planned for.

The config names the runs; every number is read from their results files. Every family of
methods has one colour in all panels. matplotlib is only needed here, so it is not a
dependency of the project. Run from the repository's root.
"""  # noqa: E501

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib import transforms  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

INK, MUTED = "#1F2328", "#85929E"
AXIS, TRACK, GUIDE = "#CCCCCC", "#D5D8DC", "#F2F3F4"
STYLE = {  # colour and marker of each family
    "exact": ("#5B2C6F", "o"),
    "first_order": ("#2E86C1", "o"),
    "adalign": ("#C0392B", "o"),
    "baseline": (MUTED, "o"),
}
SIZE = 20  # of the markers, in points
TITLE, LABEL, SMALL, TINY = 25, 23, 19, 17  # fonts, for a figure printed at its size
LEFT = 0.015  # the left edge of titles, legend and note, as a share of the width
DAGGER = "†"  # a climb that did not converge: the best found


# --- reading the runs ---------------------------------------------------------------------


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample std; std 0 for one value or values that are all the same."""
    if len(values) < 2:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def read_ablation(spec: dict) -> list[dict]:
    """One point per setting: eta, J of ignore and exact, and each line's share."""
    config = yaml.safe_load(Path(spec["config"]).read_text(encoding="utf-8"))
    folder, rows = Path(spec["results"]), []
    for part in ("fixed", *(f"seed{s}" for s in config["seeds"])):
        rows += json.loads((folder / part / "results.json").read_text(encoding="utf-8"))
    points = []
    for setting, s in config["settings"].items():
        mine = [r for r in rows if (r["game"], r["setting"]) == (spec["game"], setting)]

        def of(method: str, rows: list[dict] = mine) -> list[dict]:
            return [r for r in rows if r["method"] == method]

        # As scripts/shaping_ablation.py's table: the climb best on its own objective.
        ignore = max(of("ignore"), key=lambda r: r["own"])
        exact = max(of("exact"), key=lambda r: r["own"])
        gain = exact["J"] - ignore["J"]
        point = {
            "eta": s["eta"],
            "ignore": ignore["J"],
            "exact": exact["J"],
            "converged": exact["converged"],
            "starts": (sum(r["converged"] for r in of("exact")), len(of("exact"))),
        }
        for line in spec["lines"]:
            shares = [100 * (r["J"] - ignore["J"]) / gain for r in of(line["method"])]
            point[line["method"]] = mean_std(shares)
        points.append(point)
    return sorted(points, key=lambda p: p["eta"])


def read_tournament(spec: dict, learner: dict) -> dict:
    """For each row of the figure, by its label: ``right``, its score against the learner
    the shapers planned for, ``wrong``, its mean against the others, both ``(mean, std)``
    over seeds, and ``curve``, ``right`` episode by episode. Also ``oracle``: the mean over
    all the starts when each is faced by the plan made for it, and whether all converged,
    ``reference``: the best fixed strategy against the learner the shapers planned for, as
    ``(name, score)``, ``reference_all``: the best one on the mean over all the starts, and
    ``mutual``: what mutual cooperation pays.

    The files hold discounted totals per episode. Scores are per round: the total over
    sum_{t<T} gamma^t = (1 - gamma^T) / (1 - gamma), so R every round scores R."""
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

    def scores_of(player: str) -> list[dict]:
        """Per seed, a tournament row's score against each column."""
        out = []
        for run in runs:
            config = run["config"]
            table = run["discounted"][str(learner["eta"])]
            values = [v / rounds for v in table[config["rows"].index(player)]]
            out.append(dict(zip(config["columns"], values, strict=True)))
        return out

    def curves_of(player: str, key: str = "by_episode") -> list[list[float]]:
        """Per seed, the score in each episode against the ``right`` learner."""
        out = []
        for run in runs:
            if key not in run:
                return []
            config = run["config"]
            row = run[key][str(learner["eta"])][config["rows"].index(player)]
            out.append(
                [v / rounds for v in row[config["columns"].index(spec["right"])]]
            )
        return out

    found: dict = {}
    if all(c in plans for c in starts) and "oracle" in spec:
        told = [plans[c][spec["oracle"]] for c in starts]
        found["oracle"] = (
            statistics.fmean(
                t["scores"][c] / rounds for c, t in zip(starts, told, strict=True)
            ),
            all(t["converged"] for t in told),
        )
    for row in all_rows(spec):
        if "plan" in row:
            plan = plans[spec["right"]][row["plan"]]
            per_seed = [{c: v / rounds for c, v in plan["scores"].items()}]
            converged = plan["converged"]
            curves = [[v / rounds for v in plan["by_episode"][spec["right"]]]]
            theirs = (
                [[v / rounds for v in plan["by_episode_theirs"][spec["right"]]]]
                if "by_episode_theirs" in plan
                else []
            )
        else:
            per_seed, converged = scores_of(row["row"]), True
            curves = curves_of(row["row"], "by_episode")
            theirs = curves_of(row["row"], "by_episode_theirs")
        entry = {
            "right": mean_std([s[spec["right"]] for s in per_seed]),
            "wrong": mean_std(
                [statistics.fmean(s[c] for c in spec["wrong"]) for s in per_seed]
            ),
            "curve": [mean_std(list(k)) for k in zip(*curves, strict=True)],
            "converged": converged,
        }
        if theirs:
            entry["curve_theirs"] = [
                mean_std(list(k)) for k in zip(*theirs, strict=True)
            ]
        found[row["label"]] = entry
    fixed = {
        f: statistics.fmean(s[spec["right"]] for s in scores_of(f))
        for f in spec["fixed"]
    }
    best = max(fixed, key=fixed.__getitem__)
    # What the told row compares with: the fixed strategies on the same starts.
    on_all = {
        f: statistics.fmean(
            statistics.fmean(s[c] for c in starts) for s in scores_of(f)
        )
        for f in spec["fixed"]
    }
    best_all = max(on_all, key=on_all.__getitem__)
    return found | {
        "reference": (best, fixed[best]),
        "reference_all": (best_all, on_all[best_all]),
        "mutual": float(game["env"]["payoffs"]["R"]),
        "payoffs": {k: float(v) for k, v in game["env"]["payoffs"].items()},
    }


def all_rows(spec: dict) -> list[dict]:
    """The figure's rows, top to bottom."""
    return [row for group in spec["groups"] for row in group["rows"]]


# --- drawing ------------------------------------------------------------------------------


def marker(kind: str, size: float = SIZE) -> dict:
    """A filled marker. Its white ring keeps dots that overlap apart."""
    colour, shape = STYLE[kind]
    return {"marker": shape, "ms": size, "mfc": colour, "mec": "white", "mew": 2}


def hollow(colour: str, size: float = 13) -> dict:
    """The diamond of a score against the wrong learners."""
    return {"marker": "D", "ms": size, "mfc": "white", "mec": colour, "mew": 2.8}


def dot(ax, x: float, y: float, kind: str, std: float = 0.0) -> None:
    if std:  # no caps: a bar that is shorter than the dot hides behind it
        ax.errorbar(x, y, xerr=std, color=STYLE[kind][0], lw=4.5, zorder=2)
    ax.plot(x, y, ls="", zorder=3, **marker(kind))


def text(ax, x, y, words, dx=0.0, dy=0.0, ha="center", va="center", **kwargs):
    """Text at a data point, moved by ``dx, dy`` points."""
    kwargs = {"fontsize": LABEL, "color": INK} | kwargs
    return ax.annotate(
        words, (x, y), (dx, dy), textcoords="offset points", ha=ha, va=va, **kwargs
    )


def row_name(ax, y: float, words: str, dy: float = 0.0, **kwargs) -> None:
    """To the left of the axis."""
    kwargs = {"fontsize": LABEL, "color": INK} | kwargs
    ax.annotate(
        words, (0, y), (-22, dy), xycoords=("axes fraction", "data"),
        textcoords="offset points", ha="right", va="center", **kwargs,
    )  # fmt: skip


def above(ax, words: str, points: float, color: str = INK, **kwargs) -> None:
    """At the figure's left edge, ``points`` above the panel."""
    ax.annotate(
        words, (LEFT, 1), (0, points), xycoords=(ax.figure.transFigure, "axes fraction"),
        textcoords="offset points", ha="left", va="baseline", color=color, **kwargs,
    )  # fmt: skip


def clean(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", labelsize=SMALL, labelcolor=MUTED, color=AXIS, length=6)
    ax.set_yticks([])


def heading(ax, letter: str, title: str, subtitle: str, top: float) -> None:
    """Title and grey subtitle; the subtitle may have several lines, hung below it."""
    above(ax, f"{letter}  {title}", top, fontsize=TITLE, fontweight="bold")
    ax.annotate(
        subtitle, (LEFT, 1), (0, top - 12), xycoords=(ax.figure.transFigure, "axes fraction"),
        textcoords="offset points", ha="left", va="top", color=MUTED, fontsize=TINY,
        linespacing=1.4,
    )  # fmt: skip


def under_heading(ax, points: float):
    """A transform at the figure's left edge, ``points`` above the panel."""
    shift = transforms.ScaledTranslation(0, points / 72, ax.figure.dpi_scale_trans)
    return (
        transforms.blended_transform_factory(ax.figure.transFigure, ax.transAxes)
        + shift
    )


def value_box() -> dict:
    """White behind the numbers, so no line runs through them."""
    return {"boxstyle": "square,pad=0.08", "fc": "white", "ec": "none"}


def draw_ablation(ax, spec: dict, points: list[dict]) -> None:
    clean(ax)
    heading(
        ax, "A", "Full first-order tracks Exact on slow learners (94–98%), lags on fast ones",
        "Against one learner that starts uniform and updates once: the share of what the "
        "Exact Shaped Backup\ngains over Ignore that each approximation recovers, in the "
        "exact objective J. Mean over 5 seeds.", top=96,
    )  # fmt: skip
    etas = [p["eta"] for p in points]
    ax.set_xscale("log")
    for level, name in ((0, "Ignore"), (100, "Exact Shaped Backup (1-step)")):
        kind = "baseline" if level == 0 else "exact"
        ax.axhline(level, color=STYLE[kind][0], lw=1.8, ls=(0, (6, 4)), zorder=1)
        ax.annotate(
            f"{name} = {level}%", (1, level), (0, 8), xycoords=("axes fraction", "data"),
            textcoords="offset points", ha="right", va="bottom", fontsize=SMALL,
            color=STYLE[kind][0], fontweight="bold",
        )  # fmt: skip
    for line in spec["lines"]:
        colour = STYLE[line["kind"]][0]
        means = [p[line["method"]][0] for p in points]
        stds = [p[line["method"]][1] for p in points]
        ax.plot(etas, means, color=colour, lw=4, zorder=2)
        for x, m, s in zip(etas, means, stds, strict=True):
            dot(ax, x, m, line["kind"], 0.0)
            if s:
                ax.errorbar(x, m, yerr=s, color=colour, lw=4.5, zorder=2)
            dy = 30 * line.get("label_side", 1)  # -1: below the dot
            text(ax, x, m, f"{m:.0f}%", dy=dy, color=colour, fontweight="bold",
                 fontsize=LABEL - 2, bbox=value_box())  # fmt: skip
    handles = [
        Line2D([], [], color=STYLE[line["kind"]][0], lw=4, label=line["label"],
               **marker(line["kind"], 15))
        for line in spec["lines"]
    ]  # fmt: skip
    ax.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.1), frameon=False,
        fontsize=SMALL, labelcolor=INK, handlelength=1.8, borderaxespad=0.3,
    )  # fmt: skip
    named = {float(k): v for k, v in spec["named"].items()}
    labels = []
    for p in points:
        mark = "" if p["converged"] else DAGGER
        name = f"\n{named[p['eta']]}" if p["eta"] in named else "\n"
        labels.append(f"η={p['eta']:g}{mark}{name}")
    ax.set_xticks(etas, labels)
    ax.minorticks_off()
    ax.set_xlim(etas[0] / 1.25, etas[-1] * 1.25)
    ax.set_ylim(-8, 112)
    # The scale of the gain.
    ax.tick_params(axis="y", labelsize=SMALL, labelcolor=MUTED, color=AXIS, length=6)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)


def reference_line(ax, x: float, words: str, ha: str, **kwargs) -> None:
    """A vertical line, named above the panel on the side that ``ha`` leaves free."""
    ax.axvline(x, zorder=1, **kwargs)
    ax.annotate(
        words, (x, 1), (4 if ha == "left" else -4, 7), ha=ha, va="bottom",
        xycoords=("data", "axes fraction"), textcoords="offset points", color=MUTED,
        fontsize=TINY,
    )  # fmt: skip


def row_label(row: dict, found: list[dict]) -> str:
    converged = all(f[row["label"]]["converged"] for f in found)
    return row["label"] + ("" if converged else DAGGER)


def place_rows(groups: list[dict]) -> tuple[dict, list[float], list[float], float]:
    """Heights in Panel B, from 0 down: each row's, by its label, each group name's, each
    divider's between two groups, and the bottom of the panel."""
    rows, names, dividers, y = {}, [], [], 0.0
    for i, group in enumerate(groups):
        if i:
            dividers.append(y + 0.2)
            y -= 0.25
        names.append(y)
        y -= 0.75
        for row in group["rows"]:
            rows[row["label"]] = y
            y -= 1.0
    return rows, names, dividers, y + 0.35


def draw_groups(axes, spec: dict, names: list[float], dividers: list[float]) -> None:
    """The group names at the figure's left edge, and lines between the groups."""
    figure = axes[0].figure
    for group, y in zip(spec["groups"], names, strict=True):
        axes[0].annotate(
            group["label"], (LEFT, y), xycoords=(figure.transFigure, "data"),
            ha="left", va="center", fontsize=TINY - 2, color=MUTED, fontweight="bold",
        )  # fmt: skip
    # Drawn by the right panel, whose white background would hide it otherwise.
    across = transforms.blended_transform_factory(figure.transFigure, axes[1].transData)
    for y in dividers:
        axes[1].plot([LEFT, axes[1].get_position().x1], [y, y], transform=across,
                     color=TRACK, lw=1.8, clip_on=False, zorder=0)  # fmt: skip


def draw_tournament(axes, spec: dict, found: list[dict]) -> None:
    rows = all_rows(spec)
    heights, names, dividers, bottom = place_rows(spec["groups"])
    heading(
        axes[0], "B", "10-ep exact shaping beats mutual C when right, overfits its assumed start",
        f"Ten episodes; the learner updates after each. The shapers plan for a learner that "
        f"starts {spec['right']}: 1-step plans\none update, 10-ep all ten episodes. Discounted "
        "payoff per round; mean ± std over 5 seeds.", top=168,
    )  # fmt: skip
    handles = [
        Line2D([], [], ls="", label=f"learner starts {spec['right']}, as the shapers assume",
               **marker("baseline", 15)),
        Line2D([], [], ls="", label=f"starts elsewhere: mean of {len(spec['wrong'])}",
               **hollow(MUTED, 11)),
    ]  # fmt: skip
    axes[0].legend(
        handles=handles, ncols=2, loc="lower left", frameon=False, borderpad=0,
        bbox_to_anchor=(LEFT, 1), borderaxespad=0,
        bbox_transform=under_heading(axes[0], 76), handlelength=1, handletextpad=0.3,
        columnspacing=1.6, fontsize=TINY, labelcolor=INK,
    )  # fmt: skip
    for ax, learner, f in zip(axes, spec["learners"], found, strict=True):
        clean(ax)
        ax.set_title(learner["name"], fontsize=LABEL, color=INK, pad=38, loc="left")
        best, ref = f["reference"]
        reference_line(ax, ref, f"best fixed: {best} {ref:.2f}", "right",
                       color=MUTED, lw=1.8, ls=(0, (6, 4)))  # fmt: skip
        reference_line(ax, f["mutual"], f"mutual C {f['mutual']:.1f}", "left",
                       color=AXIS, lw=2.5)  # fmt: skip
        for row in rows:
            y = heights[row["label"]]
            got = f[row["label"]]
            right, rs = got["right"]
            colour = STYLE[row["kind"]][0]
            ax.axhline(y, color=GUIDE, lw=2, zorder=0)
            value = {"color": colour, "fontweight": "bold", "fontsize": LABEL - 3}
            value["bbox"] = value_box()
            if ax is axes[0]:
                row_name(ax, y, row_label(row, found), fontsize=LABEL - 3)
            wrong, ws = got["wrong"]
            ax.plot([right, wrong], [y, y], color=colour, lw=2.5, zorder=2)
            dot(ax, right, y, row["kind"], rs)
            if ws:
                ax.errorbar(wrong, y, xerr=ws, color=colour, lw=4.5, zorder=2)
            ax.plot(wrong, y, ls="", zorder=4, **hollow(colour))
            # Each number on its own outer side, away from the line that joins them.
            side = 1 if right >= wrong else -1
            sides = {1: "left", -1: "right"}
            text(ax, right + side * rs, y, f"{right:.2f}", 14 * side,
                 ha=sides[side], **value)  # fmt: skip
            text(ax, wrong - side * ws, y, f"{wrong:.2f}", -14 * side,
                 ha=sides[-side], **value)  # fmt: skip
        ax.set_xlim(*spec["xlim"])
        ax.set_xticks(spec["xticks"])
        ax.set_ylim(bottom, 0.4)
    draw_groups(axes, spec, names, dividers)
    axes[0].annotate(
        "Discounted payoff per round", (1.06, 0), (0, -52),
        xycoords="axes fraction", textcoords="offset points", ha="center", va="top",
        fontsize=SMALL, color=MUTED,
    )  # fmt: skip


def draw_curves(axes, spec: dict, found: list[dict]) -> None:
    """Panel B as curves: the payoff in each episode, against the ``right`` learner."""
    kinds = {row["label"]: row["kind"] for row in all_rows(spec)}
    heading(
        axes[0], "B", "10-ep exact shaping steers both learners past mutual C, Ignore collapses",
        f"Ten episodes against the learner that the shapers plan for: it starts "
        f"{spec['right']} and updates after each episode.\nDiscounted payoff per round in "
        "each episode; mean ± std over 5 seeds.", top=188,
    )  # fmt: skip
    handles = []
    for line in spec["curves"]:
        colour = line.get("colour", STYLE[kinds[line["row"]]][0])
        look = {"color": colour, "lw": 4, "ls": line.get("style", "-"), "marker": "o",
                "ms": 11, "mec": "white", "mew": 1.5}  # fmt: skip
        handles.append(Line2D([], [], label=line["row"], **look))
        for ax, f in zip(axes, found, strict=True):
            means, stds = zip(*f[line["row"]]["curve"], strict=True)
            k = range(len(means))
            low = [m - s for m, s in zip(means, stds, strict=True)]
            high = [m + s for m, s in zip(means, stds, strict=True)]
            ax.fill_between(k, low, high, color=colour, alpha=0.2, lw=0, zorder=2)
            ax.plot(k, means, zorder=3, clip_on=False, **look)
            if line.get("value"):  # only where no other line ends nearby
                text(ax, k[-1], means[-1], f"{means[-1]:.2f}".replace("-", "−"), dy=20, color=colour,
                     fontweight="bold", fontsize=LABEL - 3)  # fmt: skip
    mutual = {"color": INK, "lw": 2, "ls": (0, (6, 4))}
    name = f"mutual C ({found[0]['mutual']:.1f})"
    handles.append(Line2D([], [], label=name, **mutual))
    axes[0].legend(
        handles=handles, ncols=3, loc="lower left", frameon=False, borderpad=0,
        bbox_to_anchor=(LEFT, 1), borderaxespad=0,
        bbox_transform=under_heading(axes[0], 46), handlelength=2.6,
        columnspacing=1.6, fontsize=TINY, labelcolor=INK,
    )  # fmt: skip
    for ax, learner, f in zip(axes, spec["learners"], found, strict=True):
        clean(ax)
        ax.set_title(learner["name"], fontsize=LABEL, color=INK, pad=12, loc="left")
        ax.axhline(f["mutual"], zorder=1, **mutual)
        ax.set_xlim(-0.3, 9.5)
        ax.set_xticks(range(10))
        ax.set_xlabel("Episode", fontsize=SMALL, color=MUTED, labelpad=10)
        ax.set_ylim(-0.1, 2.75)
        ax.set_yticks(spec["xticks"])
        ax.grid(axis="y", color=GUIDE, lw=2)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=SMALL, labelcolor=MUTED, length=0)


def draw_asymmetric_curves(axes, spec: dict, found: list[dict]) -> None:
    """Panel B of the 3-panel asymmetric figure: shaper payoff episode by episode."""
    kinds = {row["label"]: row["kind"] for row in all_rows(spec)}
    heading(
        axes[0],
        "B",
        "Against a repeated learner, Ignore collapses to DD while Exact pushes past mutual C",
        f"Ten episodes against one learner starting {spec['right']} and updating after "
        "each episode.\nShaper's discounted payoff per round; mean ± std over 5 seeds.",
        top=154,
    )
    handles = []
    for line in spec["curves"]:
        colour = line.get("colour", STYLE[kinds[line["row"]]][0])
        look = {
            "color": colour, "lw": 4, "ls": line.get("style", "-"),
            "marker": "o", "ms": 10.5, "mec": "white", "mew": 1.5,
        }  # fmt: skip
        handles.append(Line2D([], [], label=line["row"], **look))
        for i, (ax, f) in enumerate(zip(axes, found, strict=True)):
            means, stds = zip(*f[line["row"]]["curve"], strict=True)
            k = range(len(means))
            low = [m - s for m, s in zip(means, stds, strict=True)]
            high = [m + s for m, s in zip(means, stds, strict=True)]
            ax.fill_between(k, low, high, color=colour, alpha=0.2, lw=0, zorder=2)
            ax.plot(k, means, zorder=3, clip_on=False, **look)
            dy = line.get("dy", [0, 0])[i]
            text(
                ax, k[-1], means[-1], f"{means[-1]:.2f}".replace("-", "−"),
                dx=11, dy=dy, ha="left", va="center", color=colour,
                fontweight="bold", fontsize=LABEL - 4, bbox=value_box(),
            )  # fmt: skip
    mutual = {"color": INK, "lw": 2, "ls": (0, (6, 4))}
    handles.append(
        Line2D([], [], label=f"mutual C ({found[0]['mutual']:.1f})", **mutual)
    )
    axes[0].legend(
        handles=handles, ncols=3, loc="lower left", frameon=False, borderpad=0,
        bbox_to_anchor=(LEFT, 1), borderaxespad=0,
        bbox_transform=under_heading(axes[0], 42), handlelength=2.4,
        columnspacing=1.4, fontsize=TINY, labelcolor=INK,
    )  # fmt: skip
    for ax, learner, f in zip(axes, spec["learners"], found, strict=True):
        clean(ax)
        ax.set_title(learner["name"], fontsize=LABEL, color=INK, pad=10, loc="left")
        ax.axhspan(f["mutual"], 2.8, color="#5B2C6F", alpha=0.055, zorder=0)
        ax.axhline(f["mutual"], zorder=1, **mutual)
        ax.annotate(
            "extortion (> mutual C)",
            (0.02, 2.74),
            xycoords=("axes fraction", "data"),
            ha="left",
            va="top",
            fontsize=TINY - 2,
            color="#5B2C6F",
            style="italic",
        )
        ax.set_xlim(-0.3, 10.6)
        ax.set_xticks(range(10))
        ax.set_xlabel("Episode", fontsize=SMALL, color=MUTED, labelpad=8)
        ax.set_ylim(-0.15, 2.8)
        ax.set_yticks(spec["xticks"])
        ax.grid(axis="y", color=GUIDE, lw=2)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=SMALL, labelcolor=MUTED, length=0)


def draw_joint_payoff(axes, spec: dict, found: list[dict]) -> None:
    """Panel C: episode 0 -> 9 trajectory in joint (shaper, learner) payoff space."""
    kinds = {row["label"]: row["kind"] for row in all_rows(spec)}
    heading(
        axes[0],
        "C",
        "Unilateral exact shaping converges to extortion, not mutual cooperation",
        "Episode 0 (open) → episode 9 (filled) discounted payoff per round in the IPD "
        "feasible region.\nExact 10-ep lands on the extortion frontier; Ignore collapses to "
        "mutual D (0, 0).",
        top=112,
    )
    p = found[0]["payoffs"]
    poly_pts = [(p["P"], p["P"]), (p["T"], p["S"]), (p["R"], p["R"]), (p["S"], p["T"])]
    for i, (ax, learner, f) in enumerate(
        zip(axes, spec["learners"], found, strict=True)
    ):
        clean(ax)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(AXIS)
        ax.set_title(learner["name"], fontsize=LABEL, color=INK, pad=10, loc="left")
        # Feasible IPD payoff region
        ax.add_patch(
            Polygon(poly_pts, closed=True, fc="#F6F7F8", ec=TRACK, lw=1.8, zorder=0)
        )
        # Equal-payoff diagonal with directional region cues on either side
        ax.plot([-0.4, 2.25], [-0.4, 2.25], color=AXIS, lw=1.6, ls=":", zorder=1)
        ax.annotate(
            "learner exploits us",
            (0.42, 0.68),
            rotation=37,
            ha="center",
            va="center",
            fontsize=TINY - 3,
            color="#C0392B",
            style="italic",
            alpha=0.85,
        )
        ax.annotate(
            "we exploit learner",
            (0.60, 0.44),
            rotation=37,
            ha="center",
            va="center",
            fontsize=TINY - 3,
            color="#5B2C6F",
            style="italic",
            alpha=0.85,
        )
        # Extortion Pareto frontier: (R, R) -> (T, S) where learner always cooperates
        ax.plot(
            [p["R"], p["T"]],
            [p["R"], p["S"]],
            color="#5B2C6F",
            lw=2.6,
            ls="--",
            alpha=0.55,
            zorder=1,
        )
        ax.annotate(
            "extortion frontier\n(learner always C)",
            (2.38, 1.48),
            ha="left",
            va="bottom",
            fontsize=TINY - 3,
            color="#5B2C6F",
            style="italic",
        )
        # Mutual C and Mutual D reference corners
        ax.plot(
            p["R"], p["R"], marker="*", ms=18, mfc="white", mec=INK, mew=2.0, zorder=4
        )
        text(
            ax,
            p["R"],
            p["R"],
            "Mutual C (2, 2)",
            dx=-12,
            dy=12,
            ha="right",
            va="bottom",
            fontsize=TINY - 1,
            color=INK,
            fontweight="bold",
        )
        ax.plot(
            p["P"], p["P"], marker="s", ms=8, mfc="white", mec=MUTED, mew=1.8, zorder=2
        )
        text(
            ax,
            p["P"],
            p["P"],
            "DD (0, 0)",
            dx=-4,
            dy=-22,
            ha="left",
            va="top",
            fontsize=TINY - 2,
            color=MUTED,
        )
        # Trajectories and ep-9 endpoints for each asymmetric method
        for line in spec["curves"]:
            colour = line.get("colour", STYLE[kinds[line["row"]]][0])
            xs = [m for m, _ in f[line["row"]]["curve"]]
            ys = [m for m, _ in f[line["row"]]["curve_theirs"]]
            ax.plot(xs, ys, color=colour, lw=2.2, alpha=0.45, zorder=2)
            ax.plot(
                xs[0],
                ys[0],
                marker="o",
                ms=7,
                mfc="white",
                mec=colour,
                mew=1.8,
                alpha=0.75,
                zorder=3,
            )
            ax.plot(
                xs[-1],
                ys[-1],
                marker="o",
                ms=15,
                mfc=colour,
                mec="white",
                mew=2.0,
                zorder=5,
            )
            callout = line.get("joint_label", [None, None])[i]
            if callout is not None:
                dx, dy, ha = callout
                coord = f"({xs[-1]:.2f}, {ys[-1]:.2f})".replace("-", "−")
                text(
                    ax,
                    xs[-1],
                    ys[-1],
                    coord,
                    dx=dx,
                    dy=dy,
                    ha=ha,
                    va="center",
                    color=colour,
                    fontweight="bold",
                    fontsize=TINY - 1,
                    bbox=value_box(),
                )
        ax.set_xlim(-0.35, 3.25)
        ax.set_ylim(-0.65, 2.45)
        ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
        ax.set_yticks([-0.5, 0, 0.5, 1, 1.5, 2])
        ax.tick_params(
            axis="y", labelsize=SMALL, labelcolor=MUTED, color=AXIS, length=6
        )
        ax.set_xlabel(
            "Shaper payoff per round", fontsize=SMALL, color=MUTED, labelpad=8
        )
        if i == 0:
            ax.set_ylabel(
                "Learner payoff per round", fontsize=SMALL, color=MUTED, labelpad=8
            )


def spread(rows: list[dict], found: list[dict]) -> str:
    """The lowest and highest ``wrong`` score of these rows over both learners."""
    scores = [f[row["label"]]["wrong"][0] for f in found for row in rows]
    return f"{min(scores):.2f}–{max(scores):.2f}"


def note(spec: dict, points: list[dict], found: list[dict], panel_b: str) -> str:
    exact = ", ".join(
        f"η={p['eta']:g}: J {p['ignore']:.1f} → {p['exact']:.1f}" for p in points
    )
    lines = [
        "Both panels: 49-round donation game (2, −1, 3, 0), γ=0.9, α=0.2, no action errors.",
        "The approximations (first order, q$_2$ term) estimate the learner's policy from its "
        "moves.",
        "Std not drawn is narrower than the markers.",
        f"J of Ignore → Exact in A: {exact}.",
    ]
    if not all(p["converged"] for p in points):
        lines.append(f"{DAGGER} Best found: the exact climb did not converge.")
    if panel_b == "asymmetric":
        shapers = spread(spec["groups"][0]["rows"], found)
        lines[0] = (
            "All panels: 49-round donation game (2, −1, 3, 0), γ=0.9, α=0.2, no action errors."
        )
        return "\n".join(
            [
                f"Selfish asymmetric shaping yields extortion (Exact 10-ep welfare 2.84–3.18 "
                f"vs. 4.00 at mutual C) and drops to {shapers} on\n"
                f"{len(spec['wrong'])} non-{spec['right']} starts — motivating mutual "
                "shaping in self-play (right).",
                *lines,
            ]
        )
    if panel_b == "curves":
        shapers = spread(spec["groups"][0]["rows"], found)
        steady = [r for r in all_rows(spec) if r["label"] in spec["steady"]]
        names = "/".join(s.split(" (")[0] for s in spec["steady"])
        return "\n".join(
            [
                f"When tested on {len(spec['wrong'])} non-{spec['right']} starts, "
                f"single-opponent shapers drop to {shapers} while\n"
                f"{names} stay {spread(steady, found)}, "
                "motivating self-play (right).",
                *lines,
            ]
        )
    scores = " and ".join(
        f"{f['oracle'][0]:.2f} ({name})"
        for f, name in zip(found, ("slow", "fast"), strict=True)
    )
    best = " and ".join(f"{f['reference_all'][1]:.2f}" for f in found)
    bound = [
        n for f, n in zip(found, ("slow", "fast"), strict=True) if not f["oracle"][1]
    ]
    limit = f"\n({', '.join(bound)}: a lower bound, not every climb converged)"
    return "\n".join(
        [
            f"Told each learner's start, Exact 10-ep averages {scores} across all "
            f"{1 + len(spec['wrong'])} starts vs. best fixed {best}"
            f"{limit if bound else ''}.",
            *lines,
            f"Starts elsewhere: {', '.join(spec['wrong'])}.   Best fixed: of "
            f"{', '.join(spec['fixed'])}.",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--panel-b",
        choices=["dumbbell", "curves", "asymmetric"],
        default="dumbbell",
        help="dumbbell: right and wrong starts; curves: payoff in each episode; "
        "asymmetric: 3-panel ablation + curves + joint payoff space",
    )
    parser.add_argument("--png", type=Path, help="also save a PNG copy here")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    points = read_ablation(config["ablation"])
    spec = config["tournament"]
    found = [read_tournament(spec, learner) for learner in spec["learners"]]

    plt.rcParams |= {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.default": "regular",  # subscripts in the same font
        "pdf.fonttype": 42,  # text stays text, for the poster's editor
    }
    curves = args.panel_b == "curves"
    asymmetric = args.panel_b == "asymmetric"
    layout = config["layout"][args.panel_b]
    width, height = (cm / 2.54 for cm in layout["size_cm"])
    figure = plt.figure(figsize=(width, height), facecolor="white")
    if asymmetric:
        grid = figure.add_gridspec(3, 2, left=0.075, right=0.97, **layout["grid"])
        top = figure.add_subplot(grid[0, :])
        mid = [figure.add_subplot(grid[1, i]) for i in range(2)]
        bot = [figure.add_subplot(grid[2, i]) for i in range(2)]
        draw_ablation(top, config["ablation"], points)
        draw_asymmetric_curves(mid, spec, found)
        draw_joint_payoff(bot, spec, found)
    else:
        grid = figure.add_gridspec(2, 2, left=0.335, right=0.97, **layout["grid"])
        top = figure.add_subplot(grid[0, :])
        axes = [figure.add_subplot(grid[1, i]) for i in range(2)]
        # Only the dumbbell has row names to its left; everything else fills the width.
        box = top.get_position()
        top.set_position([0.08, box.y0, box.x1 - 0.08, box.height])
        if curves:
            half = (box.x1 - 0.06 - 0.06) / 2
            for i, ax in enumerate(axes):
                low = ax.get_position()
                ax.set_position([0.06 + i * (half + 0.06), low.y0, half, low.height])
        draw_ablation(top, config["ablation"], points)
        (draw_curves if curves else draw_tournament)(axes, spec, found)
    words = note(spec, points, found, args.panel_b)
    figure.text(LEFT, 0.012 if asymmetric else 0.02, words, fontsize=TINY, color=MUTED)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Cropped to what is drawn plus a margin, so nothing is cut at the edge.
    tight = {"bbox_inches": "tight", "pad_inches": 0.15}
    # No date in the file, so the same numbers give the same bytes.
    figure.savefig(args.out, metadata={"CreationDate": None}, **tight)
    print(f"saved {args.out}")
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.png, dpi=110, **tight)
        print(f"saved {args.png}")


if __name__ == "__main__":
    main()
