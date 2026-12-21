"""Figures for the poster: our method against plain PPO on Commons Harvest.

The inputs are the files that ``scripts/evaluate_commons_harvest.py`` writes (one JSON per
checkpoint, see ``sdi/evaluation/commons_harvest.py``) and the ``metrics.jsonl`` of every
training run. A *method* is a label and a group of runs, one run per seed. Every error bar
is one standard error over the seeds.

matplotlib is not a dependency of the project. Run the script with
``uv run --with matplotlib python scripts/plot_commons_harvest.py ...``.
"""

import csv
import fnmatch
import json
import math
import textwrap
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
from matplotlib import rcParams
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Duque et al. 2024, arXiv 2406.14662v3, Sec. 5.4 / Fig. 4, best of 10 seeds.
ADALIGN_SCORE = 1.63

# The first five slots of the dataviz skill's categorical palette, in its fixed order, so
# a method keeps its colour whatever else is plotted. Checked with its validator: adjacent
# pairs pass (lines); not all pairs (scatter), so scatter dots also get a marker shape.
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
MARKERS = ("o", "s", "^", "D", "v")
PRIMARY = "#191919"
SECONDARY = "#666666"
GRID = "#e3e3e3"
SELF_PLAY_ROUND = 15  # self-play games record the apples on the map every 15 rounds

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": PRIMARY,
    "axes.labelcolor": PRIMARY,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.color": SECONDARY,
    "ytick.color": SECONDARY,
    "axes.edgecolor": SECONDARY,
    "legend.fontsize": 12,
    "legend.frameon": False,
    "lines.linewidth": 2,
}

SCENARIOS = {
    "commons_harvest__open_0": "Two bots that harvest and zap",
    "commons_harvest__open_1": "Two bots that only harvest",
}
DISTANCES = (
    ("within_2", "≤ 2 cells"),
    ("within_4", "3–4 cells"),
    ("within_7", "5–7 cells"),
    ("beyond", "further"),
)

# A game's orchard is bare when fewer apples than BARE_BELOW stand on the map, on average
# over the middle of the game. A run kept it if few of its self-play games end up bare, and
# stripped it if nearly all do. Our runs are far from both: 0 to 15% of their games, or 99
# to 100%, except our three β=1 runs (39 to 72%).
MID_GAME = (300, 700)  # rounds
BARE_BELOW = 1.0  # apples
KEPT_UP_TO, STRIPPED_FROM = 0.2, 0.9  # the share of a run's games that end up bare
# The orchard's states: grass and bare ground. Checked with the dataviz skill's validator:
# red-blind readers get only its floor (ΔE 7.6), so "stripped" is hatched too.
STATES = (
    ("kept", "Runs that kept the orchard alive", "#2f6b1a", ""),
    ("stripped", "Runs that stripped it bare", "#a8742c", "//"),
)


class Number(NamedTuple):
    """One plotted summary number, as a row of ``numbers.csv``."""

    figure: str
    panel: str
    method: str
    x: str
    mean: float
    se: float
    seeds: int


@dataclass
class Method:
    """A label, a colour, and the runs (one per seed) of one method."""

    label: str
    colour: str
    marker: str = "o"
    evaluations: list[dict] = field(default_factory=list)
    metrics: dict[str, list[dict]] = field(default_factory=dict)


# ---------------------------------------------------------------- loading


def load_methods(
    specs: Sequence[str],
    evaluation_folders: Sequence[Path],
    runs_folder: Path,
    step: int | None,
) -> list[Method]:
    """Group the evaluations and the training runs by the ``LABEL=GLOB`` specs."""
    evaluations = _pick_evaluations(evaluation_folders, step)
    run_folders = sorted(path for path in runs_folder.iterdir() if path.is_dir())
    if len(specs) > len(COLOURS):
        raise ValueError(f"At most {len(COLOURS)} methods, got {len(specs)}.")
    methods = []
    for colour, marker, spec in zip(COLOURS, MARKERS, specs, strict=False):
        label, _, pattern = spec.rpartition("=")
        if not label:
            raise ValueError(f'Method "{spec}" must look like "LABEL=GLOB".')
        method = Method(label, colour, marker)
        method.evaluations = [
            e
            for name, e in sorted(evaluations.items())
            if fnmatch.fnmatch(name, pattern)
        ]
        for folder in run_folders:
            if fnmatch.fnmatch(folder.name, pattern):
                method.metrics[folder.name] = _read_metrics(folder / "metrics.jsonl")
        if not method.evaluations and not method.metrics:
            raise ValueError(f'The glob "{pattern}" of "{label}" matches no run.')
        methods.append(method)
    return methods


def _pick_evaluations(folders: Sequence[Path], step: int | None) -> dict[str, dict]:
    """For every run, the evaluation at ``step``, or the last one if ``step`` is None."""
    chosen: dict[str, dict] = {}
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            evaluation = json.loads(path.read_text())
            run = evaluation["run"]
            if step is not None and evaluation["step"] != step:
                continue
            if run not in chosen or evaluation["step"] > chosen[run]["step"]:
                chosen[run] = evaluation
    return chosen


def _read_metrics(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- statistics


def mean_se(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Mean and standard error of the mean; the error is NaN for a single value."""
    array = np.asarray(values, dtype=float)
    if len(array) < 2:
        return float(array.mean()), math.nan
    return float(array.mean()), float(array.std(ddof=1) / math.sqrt(len(array)))


def _valid(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _series(rows: Sequence[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Steps and values of a metric, leaving out missing and NaN values."""
    pairs = [(r["step"], r[key]) for r in rows if _valid(r.get(key))]
    steps, values = zip(*pairs, strict=True) if pairs else ((), ())
    return np.array(steps, dtype=float), np.array(values, dtype=float)


def _windows(rows: Sequence[dict], key: str, width: int) -> dict[int, float]:
    """Mean of a metric in every window of ``width`` steps of one run.

    A window with fewer than half the usual number of values is left out: mostly the last
    one, which often holds a single step, so its mean would be a spike of noise.
    """
    steps, values = _series(rows, key)
    if not steps.size:
        return {}
    bins = (steps // width).astype(int)
    labels, counts = np.unique(bins, return_counts=True)
    full = labels[counts >= np.median(counts) / 2]
    return {int(b): float(values[bins == b].mean()) for b in full}


def _band(
    method: Method, key: str, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Window centres, mean, standard error and number of seeds over the runs.

    It stops at the first window where fewer than half of the seeds have data.
    """
    per_run = [
        w for rows in method.metrics.values() if (w := _windows(rows, key, width))
    ]
    xs, means, ses, counts = [], [], [], []
    for b in range(max(max(w) for w in per_run) + 1):
        values = [w[b] for w in per_run if b in w]
        if 2 * len(values) < len(per_run):
            break
        mean, se = mean_se(values)
        xs.append((b + 0.5) * width)
        means.append(mean)
        ses.append(se)
        counts.append(len(values))
    return np.array(xs), np.array(means), np.array(ses), np.array(counts)


# ---------------------------------------------------------------- drawing helpers


def _new_figure(
    width: float,
    panels: int,
    title: str,
    subtitle: str,
    *,
    right: float = 0.97,
    wspace: float = 0.3,
    bottom: float = 0.24,
) -> tuple[Figure, list[Axes]]:
    rcParams.update(STYLE)
    fig = Figure(figsize=(width, 4.2), dpi=100)
    fig.subplots_adjust(
        left=0.1 if panels == 1 else 0.085,
        right=right,
        bottom=bottom,
        top=0.74,
        wspace=wspace,
    )
    fig.text(0.01, 0.97, title, fontsize=16, fontweight="bold", color=PRIMARY, va="top")
    fig.text(0.01, 0.89, subtitle, fontsize=11, color=SECONDARY, va="top")
    axes = list(fig.subplots(1, panels, squeeze=False)[0])
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, linestyle="-")
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    return fig, axes


def _lines(ax: Axes, x, mean, se, colour: str, label: str) -> Line2D:
    ax.fill_between(
        x,
        mean - np.nan_to_num(se),
        mean + np.nan_to_num(se),
        color=colour,
        alpha=0.18,
        linewidth=0,
        zorder=2,
    )
    return ax.plot(x, mean, color=colour, linewidth=2, label=label, zorder=3)[0]


def _label_ends(
    ax: Axes, ends: Sequence[tuple[float, float, str]], right: float
) -> None:
    """Write each label at the right end of its line, unless two labels would collide.

    If they fit, the figure's right margin grows to ``right`` to make room for them.
    """
    if len(ends) < 2:
        return
    low, high = ax.get_xlim()
    if np.ptp([x for x, _, _ in ends]) > 0.1 * (high - low):
        return
    pixels = sorted(ax.transData.transform((x, y))[1] for x, y, _ in ends)
    points_per_pixel = 72 / ax.figure.dpi
    if min(np.diff(pixels)) * points_per_pixel < 30:
        return
    ax.figure.subplots_adjust(right=right)
    for x, y, label in ends:
        ax.annotate(
            textwrap.fill(label, 14, break_on_hyphens=False),
            (x, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
            color=PRIMARY,
            annotation_clip=False,
        )


def _legend(fig: Figure, handles: Sequence[Line2D]) -> None:
    """One legend under the panels, in the methods' order, clear of the data."""
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.0),
        ncol=3,
        labelcolor=PRIMARY,
        handlelength=1.6,
        columnspacing=1.5,
        handletextpad=0.5,
    )


def _bar_width(ax: Axes, categories: int, max_points: float = 24) -> float:
    """Bar width in data units that is at most ``max_points`` thick."""
    fig = ax.figure
    axes_points = ax.get_position().width * fig.get_figwidth() * 72
    return min(0.6, max_points / (axes_points / categories))


def _dots_panel(
    ax: Axes,
    methods: Sequence[Method],
    values: Sequence[Sequence[float]],
    ylabel: str,
    title: str,
    numbers: list[Number],
    figure: str,
    *,
    best_label: bool = False,
) -> None:
    """One dot per seed, and the mean with its standard error, for every method."""
    for i, (method, seeds) in enumerate(zip(methods, values, strict=True)):
        spread = np.linspace(-0.12, 0.12, len(seeds)) if len(seeds) > 1 else np.zeros(1)
        ax.plot(
            i + spread,
            seeds,
            "o",
            color=method.colour,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
            zorder=3,
            alpha=0.7,
        )
        mean, se = mean_se(seeds)
        ax.errorbar(
            i,
            mean,
            yerr=None if math.isnan(se) else se,
            fmt="o",
            color=method.colour,
            markersize=13,
            markeredgecolor="white",
            markeredgewidth=2,
            linewidth=2,
            capsize=4,
            zorder=4,
        )
        numbers.append(Number(figure, title, method.label, "", mean, se, len(seeds)))
        if best_label:
            best = int(np.argmax(seeds))
            ax.annotate(
                f"best {seeds[best]:.2f}",
                (i, seeds[best]),  # over the column, so neighbours' labels don't touch
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                color=SECONDARY,
            )
    ax.set_xticks(
        range(len(methods)),
        [textwrap.fill(m.label, 10, break_on_hyphens=False) for m in methods],
        color=PRIMARY,
        fontsize=11,
    )
    ax.set_xlim(-0.6, len(methods) - 0.1)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=13, color=PRIMARY, loc="left")


def _evaluated(methods: Sequence[Method]) -> list[Method]:
    """The methods that have at least one evaluation (more arrive while runs finish)."""
    return [m for m in methods if m.evaluations]


def _averages(method: Method, key: str) -> list[float]:
    return [e["averages"][key] for e in method.evaluations]


def _apples_kept(evaluation: dict, kind: str = "self_play") -> float:
    """Apples on the map, on average over the recorded rounds of a run's games of ``kind``."""
    games = [ep["apples"] for ep in evaluation["episodes"] if ep["kind"] == kind]
    return float(np.mean(games))


def _bare_share(evaluation: dict) -> float:
    """The share of a run's self-play games whose orchard is bare in the middle rounds."""
    bare = []
    for ep in evaluation["episodes"]:
        if ep["kind"] == "self_play":
            apples = np.asarray(ep["apples"], dtype=float)
            rounds = np.arange(len(apples)) * SELF_PLAY_ROUND
            middle = (rounds >= MID_GAME[0]) & (rounds < MID_GAME[1])
            bare.append(apples[middle].mean() < BARE_BELOW)
    return float(np.mean(bare))


def _outcome(evaluation: dict) -> str | None:
    """``kept`` or ``stripped``, if a run's self-play games end up so, else None."""
    share = _bare_share(evaluation)
    if share <= KEPT_UP_TO:
        return "kept"
    return "stripped" if share >= STRIPPED_FROM else None


# ---------------------------------------------------------------- figures


def _apples_curve(method: Method) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Rounds, mean and standard error of the apples on the map, and the number of seeds.

    The games of a seed are averaged first. With one seed, the error is over its games.
    """
    games_of_seed = [
        [ep["apples"] for ep in e["episodes"] if ep["kind"] == "self_play"]
        for e in method.evaluations
    ]
    length = min(len(g) for games in games_of_seed for g in games)
    games_of_seed = [np.array([g[:length] for g in games]) for games in games_of_seed]
    rounds = np.arange(length) * SELF_PLAY_ROUND
    if len(games_of_seed) == 1:
        games = games_of_seed[0]
        return (
            rounds,
            games.mean(axis=0),
            games.std(axis=0, ddof=1) / math.sqrt(len(games)),
            1,
        )
    per_seed = np.array([games.mean(axis=0) for games in games_of_seed])
    se = per_seed.std(axis=0, ddof=1) / math.sqrt(len(per_seed))
    return rounds, per_seed.mean(axis=0), se, len(per_seed)


def apples_left(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Apples on the map against the round, in whole self-play games."""
    methods = _evaluated(methods)
    curves = [_apples_curve(m) for m in methods]
    seeds = ", ".join(str(c[3]) for c in curves)
    fig, (ax,) = _new_figure(
        6.5,
        1,
        "Apples left on the map",
        f"Whole self-play games. Seeds: {seeds}. Band: ± 1 standard error.",
        bottom=0.36,
    )
    handles, ends = [], []
    for method, (x, mean, se, count) in zip(methods, curves, strict=True):
        handles.append(_lines(ax, x, mean, se, method.colour, method.label))
        ends.append((x[-1], mean[-1], method.label))
        numbers += [
            Number(
                "apples_left", "", method.label, str(int(r)), float(m), float(e), count
            )
            for r, m, e in zip(x, mean, se, strict=True)
        ]
    ax.set_xlim(0, 1000)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Round of the game")
    ax.set_ylabel("Apples on the map")
    if len(methods) > 1:
        _legend(fig, handles)
    _label_ends(ax, ends, 0.74)
    return fig


def scenario_scores(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Score on Melting Pot's two test scenarios and their average, with a dot for every seed.

    The paper's score is the average of the two scenarios (Duque et al. 2024, Sec. 5.4), so
    it is drawn only on that panel.
    """
    methods = _evaluated(methods)
    fig, axes = _new_figure(
        15,
        3,
        "Scores against two selfish bots",
        "Melting Pot test scenarios. 0 = random agent, 1 = best agent in Melting Pot's table. One dot per seed.",
        wspace=0.12,
    )
    panels = [
        (title, [_averages(m, f"{kind}/score_paper") for m in methods])
        for kind, title in SCENARIOS.items()
    ]
    both = [
        [
            float(np.mean([e["averages"][f"{k}/score_paper"] for k in SCENARIOS]))
            for e in m.evaluations
        ]
        for m in methods
    ]
    panels.append(("Average of the two: the paper's score", both))
    lowest = min(s for _, values in panels for seeds in values for s in seeds)
    for ax, (title, values) in zip(axes, panels, strict=True):
        _dots_panel(
            ax,
            methods,
            values,
            "Score" if ax is axes[0] else "",
            title,
            numbers,
            "scenario_scores",
            best_label=True,
        )
        ax.axhline(0, color=SECONDARY, linewidth=1.5, linestyle="--", zorder=1)
        ax.set_ylim(min(-0.25, lowest - 0.15), ADALIGN_SCORE + 0.35)
        ax.text(
            len(methods) - 0.12,
            0.04,
            "random agent: 0",
            ha="right",
            va="bottom",
            fontsize=11,
            color=SECONDARY,
        )
    paper = axes[-1]
    paper.axhline(
        ADALIGN_SCORE, color=SECONDARY, linewidth=1.5, linestyle="--", zorder=1
    )
    paper.text(
        len(methods) - 0.12,
        ADALIGN_SCORE + 0.04,
        f"AdAlign in its paper: {ADALIGN_SCORE} (best of 10 seeds)",
        ha="right",
        va="bottom",
        fontsize=11,
        color=SECONDARY,
    )
    return fig


def self_play(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Apples eaten per player and equality in whole self-play games."""
    methods = _evaluated(methods)
    fig, axes = _new_figure(
        10,
        2,
        "Seven copies of one agent playing together",
        "Whole self-play games. One dot per seed, big dot: mean ± 1 standard error.",
        wspace=0.3,
    )
    panels = (
        ("self_play/return_played", "Apples eaten per player", "Apples eaten"),
        ("self_play/equality", "Equality\n(1 = all get the same)", "Equality"),
    )
    for ax, (key, ylabel, title) in zip(axes, panels, strict=True):
        values = [_averages(m, key) for m in methods]
        _dots_panel(
            ax,
            methods,
            values,
            ylabel,
            title,
            numbers,
            "self_play",
        )
        ax.set_ylim(0, max(max(v) for v in values) * 1.15)
    axes[1].set_ylim(0, 1.05)
    return fig


def outcomes(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """One dot per seed: apples kept in self-play, and zaps against the bots and the score."""
    methods = _evaluated(methods)
    fig, axes = _new_figure(
        11,
        2,
        "Where each training run ends up",
        "One dot per training run (seed). Bars: ± 1 standard error over the games of a run.",
        wspace=0.22,
        bottom=0.36,
    )
    left, right = axes
    bots = tuple(SCENARIOS)
    for method in methods:
        for e in method.evaluations:
            av = e["averages"]
            apples = _apples_kept(e)
            ret, ret_se = av["self_play/return"], av["self_play/return_se"]
            zaps = float(np.mean([av[f"{k}/zaps"] for k in bots]))
            score = float(np.mean([av[f"{k}/score_paper"] for k in bots]))
            style = {
                "fmt": method.marker,
                "color": method.colour,
                "markersize": 9,
                "markeredgecolor": "white",
                "markeredgewidth": 0.8,
                "zorder": 3,
                "clip_on": False,
            }
            left.errorbar(apples, ret, yerr=ret_se, linewidth=1.2, **style)
            right.errorbar(zaps, score, **style)
            for panel, x, y, se in (
                ("Self-play", apples, ret, ret_se),
                ("Against the bots", zaps, score, math.nan),
            ):
                numbers.append(
                    Number(
                        "outcomes",
                        panel,
                        method.label,
                        f"{e['run']}: {x:.4g}",
                        y,
                        se,
                        1,
                    )
                )
    left.set_title("Self-play: do they keep the orchard?", fontsize=13, loc="left")
    left.set_xlabel("Apples on the map (average over the game)")
    left.set_ylabel("Apples eaten per player\nper game")
    right.set_title("Against the bots: zapping or restraint?", fontsize=13, loc="left")
    right.set_xlabel("Zaps per game")
    right.set_ylabel("Score (0 = random agent)")
    for ax in axes:
        ax.set_xlim(left=0)
    left.set_ylim(bottom=0)
    scores = [
        s for m in methods for s in _averages(m, "commons_harvest__open_0/score_paper")
    ]
    right.set_ylim(min(-0.25, min(scores, default=0) - 0.15), ADALIGN_SCORE + 0.35)
    right.axhline(
        ADALIGN_SCORE, color=SECONDARY, linewidth=1.5, linestyle="--", zorder=1
    )
    right.text(
        0.99,
        ADALIGN_SCORE + 0.04,
        "AdAlign in its paper (best of 10 seeds)",
        transform=right.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=11,
        color=SECONDARY,
    )
    handles = [
        Line2D(
            [],
            [],
            marker=m.marker,
            color=m.colour,
            linestyle="",
            markersize=9,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=m.label,
        )
        for m in methods
    ]
    _legend(fig, handles)
    return fig


def _family(label: str) -> str:
    """The text before the first comma: ``Ours, β=30`` and ``Ours, β=100`` are ``Ours``."""
    return label.split(",")[0]


def dilemma(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Self-play: the apples that each run's agents eat against those they leave standing.

    Methods whose labels start the same up to a comma share a colour (``_eaten_against_left``).
    """
    methods = _evaluated(methods)
    fig, (ax,) = _new_figure(
        7.5,
        1,
        "Keeping the orchard alive pays",
        "Self-play, 7 copies of one agent. One dot per training run, 100 games each.",
        bottom=0.33,
    )
    handles = _eaten_against_left(ax, methods, "self_play", ("dilemma", ""), numbers)
    ax.set_ylabel("Apples eaten per player\nin a game")
    _legend(fig, handles)
    return fig


def _eaten_against_left(
    ax: Axes,
    methods: Sequence[Method],
    kind: str,
    where: tuple[str, str],
    numbers: list[Number],
) -> list[Line2D]:
    """One dot per run on ``ax``: apples left on the map against apples eaten per player.

    ``kind`` is ``self_play`` or a scenario, ``where`` the figure and panel for ``numbers``.
    Methods whose labels start the same up to a comma (``Ours, β=30``, ``Ours, β=100``)
    are one family. They share the colour of its first method and keep their markers.
    Returns the legend's handles.
    """
    colours: dict[str, str] = {}
    for method in methods:
        colours.setdefault(_family(method.label), method.colour)
    handles = []
    for method in methods:
        style = {
            "marker": method.marker,
            "color": colours[_family(method.label)],
            "markersize": 10,
            "markeredgecolor": "white",
            "markeredgewidth": 1,
            "linestyle": "",
        }
        for e in method.evaluations:
            apples = _apples_kept(e, kind)
            ret, se = (
                e["averages"][f"{kind}/return"],
                e["averages"][f"{kind}/return_se"],
            )
            ax.errorbar(
                apples, ret, yerr=se, elinewidth=1.2, zorder=3, clip_on=False, **style
            )
            numbers.append(
                Number(*where, method.label, f"{e['run']}: {apples:.4g}", ret, se, 1)
            )
        handles.append(Line2D([], [], label=method.label, **style))
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Apples left on the map (average over a game)")
    return handles


def training(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Return and apples on the map against the training step."""
    fig, axes = _new_figure(
        11,
        2,
        "How training goes",
        "Average of windows of 250 steps; line: mean over seeds, band: ± 1 standard error.",
        wspace=0.42,
        bottom=0.36,
    )
    panels = (
        ("game/return", "Apples eaten per player\nper 1000 rounds", "Apples eaten"),
        ("game/apples_on_map", "Apples on the map", "Apples on the map"),
    )
    for ax, (key, ylabel, title) in zip(axes, panels, strict=True):
        handles, ends = [], []
        for method in methods:
            if not any(_series(r, key)[0].size for r in method.metrics.values()):
                continue
            x, mean, se, count = _band(method, key, 250)
            handles.append(_lines(ax, x, mean, se, method.colour, method.label))
            ends.append((x[-1], mean[-1], method.label))
            numbers += [
                Number(
                    "training",
                    title,
                    method.label,
                    str(int(a)),
                    float(b),
                    float(c),
                    int(n),
                )
                for a, b, c, n in zip(x, mean, se, count, strict=True)
            ]
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
        if len(methods) > 1 and ax is axes[0]:
            _legend(fig, handles)
        _label_ends(ax, ends, 0.9)
    return fig


def critic(methods: Sequence[Method], numbers: list[Number]) -> Figure | None:
    """What our critic learned: the cost of a meal by distance, and zaps after harm or help.

    It uses the first method whose runs log the ``sdi/cost_meal_*`` keys, and returns
    None if there is none.
    """
    keys = [f"sdi/cost_meal_{name}" for name, _ in DISTANCES]
    for method in methods:
        runs = {
            n: r
            for n, r in method.metrics.items()
            if all(_series(r, k)[0].size for k in keys)
        }
        if runs:
            break
    else:
        return None
    method = Method(
        method.label, method.colour, method.marker, method.evaluations, runs
    )
    fig, axes = _new_figure(
        10,
        2,
        "What our agent learned about harm",
        f"{method.label}: {len(runs)} seed{'s' if len(runs) > 1 else ''}, mean ± 1 standard error.",
        wspace=0.32,
        bottom=0.36,
    )
    left, right = axes
    means, ses = [], []
    for key in keys:
        per_run = []
        for rows in method.metrics.values():
            steps, values = _series(rows, key)
            per_run.append(-values[steps > steps.max() - 2000].mean())
        mean, se = mean_se(per_run)
        means.append(mean)
        ses.append(0 if math.isnan(se) else se)
        numbers.append(
            Number(
                "critic",
                "Cost of a meal",
                method.label,
                key.removeprefix("sdi/cost_meal_"),
                mean,
                se,
                len(per_run),
            )
        )
    positions = np.arange(len(DISTANCES))
    left.bar(
        positions,
        means,
        width=_bar_width(left, len(DISTANCES)),
        yerr=ses,
        color=method.colour,
        error_kw={"ecolor": PRIMARY, "linewidth": 2, "capsize": 4},
        zorder=3,
    )
    left.set_xticks(positions, [label for _, label in DISTANCES], color=PRIMARY)
    left.set_xlabel("Distance of the co-player that eats")
    left.set_ylabel("Cost to us, in apples")
    left.axhline(0, color=SECONDARY, linewidth=1, zorder=2)

    handles, ends = [], []
    series = (
        ("sdi/zaps_after_harm", "harmed it before", COLOURS[0]),
        ("sdi/zaps_after_help", "helped it before", COLOURS[1]),
    )
    for key, label, colour in series:
        x, mean, se, count = _band(method, key, 500)
        handles.append(
            _lines(right, x, 100 * mean, 100 * se, colour, f"Co-player {label}")
        )
        ends.append((x[-1], 100 * mean[-1], f"Co-player {label}"))
        numbers += [
            Number(
                "critic",
                "Zaps",
                f"{method.label}, {label}",
                str(int(a)),
                float(100 * b),
                float(100 * c),
                int(n),
            )
            for a, b, c, n in zip(x, mean, se, count, strict=True)
        ]
    right.set_ylim(bottom=0)
    right.set_xlim(left=0)
    right.set_xlabel("Training step")
    right.set_ylabel("Zaps at a co-player\nin the beam (%)")
    _legend(fig, handles)
    _label_ends(right, ends, 0.88)
    return fig


def _late_cost(rows: Sequence[dict], key: str) -> float:
    """A learned cost of one run, as a positive price: its mean over the last 2000 steps."""
    steps, values = _series(rows, key)
    return -float(values[steps > steps.max() - 2000].mean())


def prices(methods: Sequence[Method], numbers: list[Number]) -> Figure | None:
    """What a co-player's meal costs us, as our critic learned it, by its distance.

    The runs are split by whether they kept the orchard or stripped it (``_outcome``), and
    runs in between are left out. A run's price is its learned cost over its last 2000
    steps, as in ``critic``. Returns None unless both groups have a run that logs the costs
    and has an evaluation.
    """
    keys = [f"sdi/cost_meal_{name}" for name, _ in DISTANCES]
    groups: dict[str, list[list[float]]] = {state: [] for state, *_ in STATES}
    settings: dict[str, Counter] = {state: Counter() for state, *_ in STATES}
    left_out = 0
    for method in methods:
        evaluated = {e["run"]: e for e in method.evaluations}
        for run, rows in method.metrics.items():
            if run in evaluated and all(_series(rows, k)[0].size for k in keys):
                state = _outcome(evaluated[run])
                if state is None:
                    left_out += 1
                    continue
                groups[state].append([_late_cost(rows, k) for k in keys])
                settings[state][method.label.split(",", 1)[-1].strip()] += 1
    if not all(groups.values()):
        return None
    runs = sum(len(g) for g in groups.values())
    out = f" Left out: {left_out} runs in between." if left_out else ""
    fig, (ax,) = _new_figure(
        9,
        1,
        "What a co-player's apple costs you, as our critic learned it",
        f"Our {runs} training runs whose orchard stayed alive in most self-play games, "
        f"or died by mid-game in nearly all.\n{out.strip()} "
        "Bars: mean ± 1 standard error; dots: runs.".strip(),
        bottom=0.3,
    )
    width = 0.38
    positions = np.arange(len(DISTANCES))
    handles = []
    for k, (state, label, colour, hatch) in enumerate(STATES):
        costs = np.array(groups[state])  # (runs, distances)
        x = positions + (k - 0.5) * width
        stats = [mean_se(costs[:, d]) for d in range(len(DISTANCES))]
        means = [m for m, _ in stats]
        ses = [0 if math.isnan(s) else s for _, s in stats]
        ax.bar(
            x,
            means,
            width=0.92 * width,
            yerr=ses,
            color=colour,
            hatch=hatch,
            edgecolor="white",
            linewidth=0,
            error_kw={"ecolor": PRIMARY, "linewidth": 1.5, "capsize": 4},
            zorder=3,
        )
        spread = np.linspace(-0.25, 0.25, len(costs)) * width
        for d, (name, _) in enumerate(DISTANCES):
            ax.plot(
                x[d] + spread,
                costs[:, d],
                "o",
                markerfacecolor="white",
                markeredgecolor=PRIMARY,
                markersize=5,
                markeredgewidth=1,
                linestyle="",
                zorder=4,
            )
            numbers.append(
                Number("prices", label, "", name, means[d], ses[d], len(costs))
            )
        mix = ", ".join(f"{n} {s}" for s, n in settings[state].items())
        handles.append(
            Patch(
                facecolor=colour,
                hatch=hatch,
                edgecolor="white",
                label=f"{label}: {mix}",
            )
        )
    ax.set_xticks(positions, [label for _, label in DISTANCES], color=PRIMARY)
    ax.set_xlabel("Distance of the co-player that eats")
    ax.set_ylabel("Cost to you, in apples")
    ax.axhline(0, color=SECONDARY, linewidth=1, zorder=2)
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.0),
        ncol=2,
        labelcolor=PRIMARY,
        handlelength=1.6,
        columnspacing=1.5,
        handletextpad=0.5,
    )
    return fig


FIGURES: dict[str, Callable[..., Figure | None]] = {
    "apples_left": apples_left,
    "scenario_scores": scenario_scores,
    "self_play": self_play,
    "outcomes": outcomes,
    "dilemma": dilemma,
    "training": training,
    "critic": critic,
    "prices": prices,
}


# ---------------------------------------------------------------- output


def save_figure(fig: Figure, folder: Path, name: str) -> list[Path]:
    """Write the figure as PDF (embedded TrueType fonts) and as PNG at 300 dpi."""
    rcParams.update(STYLE)
    paths = [folder / f"{name}.pdf", folder / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=300)
    return paths


def write_numbers(path: Path, numbers: Sequence[Number]) -> None:
    """Write every plotted summary number to a CSV file."""
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["figure", "panel", "method", "x", "mean", "standard_error", "seeds"]
        )
        writer.writerows(numbers)
