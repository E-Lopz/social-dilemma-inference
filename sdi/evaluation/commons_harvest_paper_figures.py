"""Commons Harvest figures in the style of a NeurIPS paper: one plot per figure.

Each figure has a title that names what it plots, axis labels, tick labels and, where it
needs one, a legend; anything else (what the error bars are, what the plot shows) goes in
the caption. The inputs and the methods are those of ``commons_harvest_figures.py``.

matplotlib is not a dependency of the project. Run the script with
``uv run --with matplotlib python scripts/plot_commons_harvest_paper.py ...``.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib import rcParams
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sdi.evaluation.commons_harvest_figures import (
    SCENARIOS,
    SELF_PLAY_ROUND,
    Method,
    Number,
    _apples_kept,
    _averages,
    _evaluated,
    mean_se,
)

WIDTH, HEIGHT = 3.4, 2.5  # inches: one column of a two-column figure row
# Colour and marker of the methods in their order on the command line, matching our IPD
# figure on the poster: ours is blue up-triangles, as "First-order (q2 + q1 + w)" there;
# AdAlign red squares, as "q2 only (opponent values)", the advantage alignment term alone;
# PPO teal, a colour that figure does not use.
PALETTE = (("#3b75af", "^"), ("#c53a32", "s"), ("#2a9d8f", "v"), ("#d08c2b", "D"))
SCENARIO_NAMES = {
    "commons_harvest__open_0": "bots that harvest and zap",
    "commons_harvest__open_1": "bots that only harvest",
}


def setup_neurips_style() -> None:
    rcParams.update(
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


def _figure(title: str) -> tuple[Figure, Axes]:
    setup_neurips_style()
    fig = Figure(figsize=(WIDTH, HEIGHT))
    ax = fig.subplots()
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    return fig, ax


def _runs_and_means(
    methods: Sequence[Method],
    values: Sequence[Sequence[float]],
    ylabel: str,
    title: str,
    numbers: list[Number],
    name: str,
) -> Figure:
    """One small dot per run and the mean ± 1 standard error over runs, per method."""
    fig, ax = _figure(title)
    for i, (method, runs) in enumerate(zip(methods, values, strict=True)):
        spread = np.linspace(-0.15, 0.15, len(runs)) if len(runs) > 1 else np.zeros(1)
        ax.scatter(
            i + spread,
            runs,
            s=16,
            color=method.colour,
            alpha=0.55,
            linewidths=0,
            zorder=3,
        )
        mean, se = mean_se(runs)
        ax.errorbar(
            i,
            mean,
            yerr=None if np.isnan(se) else se,
            fmt="o",
            color=method.colour,
            markersize=6,
            markeredgecolor="#333333",
            markeredgewidth=0.6,
            elinewidth=1.2,
            capsize=3,
            zorder=4,
        )
        numbers.append(Number(name, "", method.label, "", mean, se, len(runs)))
    ax.set_xticks(range(len(methods)), [m.label for m in methods])
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_ylabel(ylabel)
    return fig


def _eaten_vs_left(
    methods: Sequence[Method], kind: str, title: str, numbers: list[Number], name: str
) -> Figure:
    """One marker per run: apples left on the map against apples eaten per player."""
    fig, ax = _figure(title)
    ax.grid(True, axis="x")
    for method in methods:
        for e in method.evaluations:
            left = _apples_kept(e, kind)
            eaten = e["averages"][f"{kind}/return"]
            se = e["averages"][f"{kind}/return_se"]
            ax.errorbar(
                left,
                eaten,
                yerr=se,
                fmt=method.marker,
                color=method.colour,
                markersize=5.5,
                markeredgecolor="white",
                markeredgewidth=0.5,
                elinewidth=0.8,
                zorder=3,
                clip_on=False,
            )
            numbers.append(
                Number(name, "", method.label, f"{e['run']}: {left:.4g}", eaten, se, 1)
            )
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Apples left on the map")
    ax.set_ylabel("Apples eaten per player")
    ax.legend(handles=_marker_handles(methods), frameon=False, loc="lower right")
    return fig


def _marker_handles(methods: Sequence[Method]) -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            marker=m.marker,
            color=m.colour,
            linestyle="",
            markersize=5.5,
            label=m.label,
        )
        for m in methods
    ]


def _self_play_games(evaluation: dict) -> list[dict]:
    return [ep for ep in evaluation["episodes"] if ep["kind"] == "self_play"]


# ---------------------------------------------------------------- figures


def eaten_vs_left_self_play(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Self-play: apples left on the map against apples eaten per player, per run."""
    return _eaten_vs_left(
        methods,
        "self_play",
        "Apples eaten vs. apples left",
        numbers,
        "eaten_vs_left_self_play",
    )


def _eaten_vs_left_bots(
    kind: str,
) -> Callable[[Sequence[Method], list[Number]], Figure]:
    def draw(methods: Sequence[Method], numbers: list[Number]) -> Figure:
        """A test scenario: 5 copies of the agent and 2 bots. The apples left count the
        whole map, bots' eating included; the apples eaten are those of the 5 copies, as
        AdAlign's ``evaluate_agents_on_scenario`` gives them (greedy moves)."""
        return _eaten_vs_left(
            methods,
            kind,
            f"Apples eaten vs. apples left ({SCENARIO_NAMES[kind]})",
            numbers,
            f"eaten_vs_left_{kind}",
        )

    return draw


def efficiency(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Efficiency: apples eaten per player in a whole self-play game."""
    fig = _runs_and_means(
        methods,
        [_averages(m, "self_play/return") for m in methods],
        "Apples eaten per player",
        "Efficiency",
        numbers,
        "efficiency",
    )
    fig.axes[0].set_ylim(0, None)
    return fig


def sustainability(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Sustainability of Perolat et al. (2017): the mean round in which a player eats."""
    fig = _runs_and_means(
        methods,
        [_averages(m, "self_play/sustainability") for m in methods],
        "Mean round of eating",
        "Sustainability",
        numbers,
        "sustainability",
    )
    fig.axes[0].set_ylim(0, None)
    return fig


def apples_over_time(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Apples on the map against the round, one line per run (its games averaged)."""
    fig, ax = _figure("Apples on the map over a game")
    for method in methods:
        for e in method.evaluations:
            games = _self_play_games(e)
            length = min(len(ep["apples"]) for ep in games)
            curve = np.mean([ep["apples"][:length] for ep in games], axis=0)
            rounds = np.arange(length) * SELF_PLAY_ROUND
            ax.plot(rounds, curve, color=method.colour, linewidth=1.1, alpha=0.85)
            numbers += [
                Number("apples_over_time", e["run"], method.label, str(r), a, np.nan, 1)
                for r, a in zip(rounds.tolist(), curve.tolist(), strict=True)
            ]
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, None)
    ax.set_xlabel("Round")
    ax.set_ylabel("Apples on the map")
    handles = [Line2D([], [], color=m.colour, label=m.label) for m in methods]
    ax.legend(handles=handles, frameon=False, loc="upper right")
    return fig


def equality(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Equality of Perolat et al. (2017): 1 minus the Gini coefficient of the returns."""
    fig = _runs_and_means(
        methods,
        [_averages(m, "self_play/equality") for m in methods],
        "1 − Gini coefficient",
        "Equality",
        numbers,
        "equality",
    )
    fig.axes[0].set_ylim(0, 1.02)
    return fig


def top_share(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """The top player's share of the apples eaten in a game, averaged over a run's games.

    The dashed line is equal shares, 1/7.
    """
    shares = [
        [
            float(
                np.nanmean(
                    [
                        max(ep["returns"]) / sum(ep["returns"])
                        if sum(ep["returns"]) > 0
                        else np.nan
                        for ep in _self_play_games(e)
                    ]
                )
            )
            for e in m.evaluations
        ]
        for m in methods
    ]
    fig = _runs_and_means(
        methods,
        shares,
        "Share of the apples",
        "Top player's share",
        numbers,
        "top_share",
    )
    ax = fig.axes[0]
    line = ax.axhline(1 / 7, color="#555555", linewidth=0.9, linestyle="--", zorder=1)
    ax.legend([line], ["Equal shares"], frameon=False, loc="upper right")
    ax.set_ylim(0, 0.5)
    return fig


def zaps_fired(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Peace: zaps fired per player in a self-play game."""
    fig = _runs_and_means(
        methods,
        [_averages(m, "self_play/zaps") for m in methods],
        "Zaps per player",
        "Zaps fired",
        numbers,
        "zaps_fired",
    )
    fig.axes[0].set_ylim(0, None)
    return fig


def times_zapped(methods: Sequence[Method], numbers: list[Number]) -> Figure:
    """Peace: times a player is zapped (and out for 4 rounds) in a self-play game."""
    fig = _runs_and_means(
        methods,
        [_averages(m, "self_play/times_zapped") for m in methods],
        "Times zapped per player",
        "Times zapped",
        numbers,
        "times_zapped",
    )
    fig.axes[0].set_ylim(0, None)
    return fig


FIGURES: dict[str, Callable[[Sequence[Method], list[Number]], Figure]] = {
    "eaten_vs_left_self_play": eaten_vs_left_self_play,
    **{f"eaten_vs_left_{kind}": _eaten_vs_left_bots(kind) for kind in SCENARIOS},
    "efficiency": efficiency,
    "sustainability": sustainability,
    "apples_over_time": apples_over_time,
    "equality": equality,
    "top_share": top_share,
    "zaps_fired": zaps_fired,
    "times_zapped": times_zapped,
}


def draw_all(methods: Sequence[Method]) -> tuple[dict[str, Figure], list[Number]]:
    """Every figure of ``FIGURES`` for the evaluated ``methods``, and the plotted numbers."""
    if len(methods) > len(PALETTE):
        raise ValueError(f"At most {len(PALETTE)} methods, got {len(methods)}.")
    methods = [
        replace(m, colour=colour, marker=marker)
        for m, (colour, marker) in zip(_evaluated(methods), PALETTE, strict=False)
    ]
    numbers: list[Number] = []
    return {name: draw(methods, numbers) for name, draw in FIGURES.items()}, numbers


def save(fig: Figure, folder: Path, name: str) -> list[Path]:
    """Write the figure as PDF (embedded TrueType fonts) and PNG at 300 dpi."""
    paths = [folder / f"{name}.pdf", folder / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    return paths
