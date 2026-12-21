"""Print-ready figures and tables of a matrix-game tournament (``scripts/plot_tournament.py``).

Everything is drawn as vectors (PDF and SVG), so it can be scaled to any size for a poster.
The style is that of ``sdi.evaluation.commons_harvest_figures``, so the poster's figures
match.

- ``matrix_figure``: every match, drawn like the league figures of AdAlign (Duque et al.
  2024, Fig. 2) and LOQA (Aghajohari et al. 2024, Fig. 2). A cell is split along its
  diagonal: the lower-left triangle is the row agent's payoff per round, the upper-right
  one its column opponent's. Self-play cells are whole. The last column is the row's mean
  over the field, itself included (as ``Tournament.averages``).
- ``table_figure``: a booktabs-style table, for the rankings, the matches against the
  players that learn during them, and the learned policies.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

from sdi.evaluation.commons_harvest_figures import PRIMARY, SECONDARY, STYLE

# Groups of the field, in the order of the axes. Players that no group names go last.
GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("trained, then fixed", ("sdi-agent", "AdAlign-tab", "Naive-tab")),
    ("learn during the match", ("REINFORCE", "Q-learner")),
    ("Bayesian", ("ToM",)),
    ("memory-1 strategies", ("TFT", "GTFT", "WSLS", "Forgiver", "Grim", "Extort2")),
    ("unconditional", ("AllC", "AllD", "Random")),
)
# What one player of each group is, for the ranking's "kind" column.
KINDS = {
    "learn during the match": "learns during the match",
    "memory-1 strategies": "memory-1 strategy",
    "unconditional": "unconditional",
    "Bayesian": "Bayesian theory of mind",
}
# Shorter names for print. All trained players are tabular, which the caption says.
LABELS = {"AdAlign-tab": "AdAlign", "Naive-tab": "Naive"}
OURS = "sdi-agent"

# Payoff colours: the dataviz skill's diverging pair, red <-> blue with a grey midpoint at 0
# (mutual defection), on the donation game's range [S, T] = [-1, 3]. The blue arm is its
# sequential blue ramp (steps 200, 500, 700); mutual cooperation (2) is step 500.
PAYOFF_RANGE = (-1.0, 3.0)
PAYOFF_NODES = (
    (-1.0, "#8c1a1b"),
    (-0.5, "#ec4647"),
    (0.0, "#efefef"),
    (1.0, "#9dc8f7"),
    (2.0, "#2370cd"),
    (3.0, "#0e3d7e"),
)
# Probabilities: the sequential blue ramp, from near the surface to step 500.
PROBABILITY_NODES = ((0.0, "#f4f8fd"), (0.5, "#84b9f3"), (1.0, "#2370cd"))
RULE = "#191919"
OUTLINE = "#191919"


def _cmap(nodes, lo: float, hi: float) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "nodes", [((v - lo) / (hi - lo), c) for v, c in nodes]
    )


PAYOFF_CMAP = _cmap(PAYOFF_NODES, *PAYOFF_RANGE)
PAYOFF_NORM = Normalize(*PAYOFF_RANGE)
PROBABILITY_CMAP = _cmap(PROBABILITY_NODES, 0.0, 1.0)


def payoff_colour(value: float):
    return PAYOFF_CMAP(PAYOFF_NORM(value))


def probability_colour(value: float):
    return PROBABILITY_CMAP(value)


def ink(fill) -> str:
    """Text colour on a fill: white or the primary ink, whichever contrasts more (WCAG)."""
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in to_rgb(fill)
    ]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    # White contrasts more below 0.2: (1.05 / (L + 0.05) = (L + 0.05) / 0.0597 there.
    return "white" if luminance < 0.2 else PRIMARY


def number(value: float, digits: int = 2) -> str:
    """A number with a typographic minus, and no "-0.00"."""
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "\u2212")


def layout(
    names: Sequence[str], groups=GROUPS
) -> tuple[list[int], list[tuple[str, int, int]]]:
    """The players' order on the axes, and each group's (label, first, stop) in that order."""
    order: list[int] = []
    spans = []
    for label, members in groups:
        present = [names.index(m) for m in members if m in names]
        if present:
            spans.append((label, len(order), len(order) + len(present)))
            order += present
    rest = [i for i in range(len(names)) if i not in order]
    if rest:
        spans.append(("others", len(order), len(order) + len(rest)))
        order += rest
    return order, spans


def group_of(names: Sequence[str], groups=GROUPS) -> dict[str, str]:
    """Each player's group label."""
    order, spans = layout(names, groups)
    return {names[order[k]]: label for label, a, b in spans for k in range(a, b)}


def matrix_figure(
    names: Sequence[str],
    payoffs: np.ndarray,
    *,
    groups=GROUPS,
    labels=LABELS,
    ours: str | None = OURS,
    unit: float = 0.6,
) -> Figure:
    """Every match of the tournament, the row agent's and the column opponent's payoff.

    Args:
        payoffs: ``[row, column]``, the row player's average payoff per round.
        unit: inches per unit of the drawing; a cell is 1.5 by 0.8 units.
    """
    rcParams.update(STYLE)
    payoffs = np.asarray(payoffs, dtype=float)
    order, spans = layout(names, groups)
    means = payoffs.mean(axis=1)
    w, h, gap_x, gap_y, pad = 1.5, 0.8, 0.3, 0.22, 0.025
    group = {k: g for g, (_, a, b) in enumerate(spans) for k in range(a, b)}
    xs = [k * w + group[k] * gap_x for k in range(len(order))]
    ys = [k * h + group[k] * gap_y for k in range(len(order))]  # down from the top
    right = xs[-1] + w
    mean_x = right + 1.6 * gap_x
    bottom = ys[-1] + h
    left_margin, top_margin, bottom_margin = 3.0, 2.3, 3.0

    x_lo, x_hi = -left_margin, mean_x + w + 0.1
    y_lo, y_hi = -top_margin, bottom + bottom_margin
    fig = Figure(figsize=((x_hi - x_lo) * unit, (y_hi - y_lo) * unit))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_hi, y_lo)  # rows run down
    ax.axis("off")

    value_size, name_size = 10.5, 11.5

    def full(x0, y0, value):
        fill = payoff_colour(value)
        ax.add_patch(
            Rectangle(
                (x0 + pad, y0 + pad), w - 2 * pad, h - 2 * pad, fc=fill, ec="none"
            )
        )
        ax.text(
            x0 + w / 2,
            y0 + h / 2,
            number(value),
            ha="center",
            va="center",
            fontsize=value_size,
            color=ink(fill),
        )

    def split(x0, y0, agent, opponent):
        a, b = x0 + pad, x0 + w - pad
        top, low = y0 + pad, y0 + h - pad
        agent_fill, opponent_fill = payoff_colour(agent), payoff_colour(opponent)
        ax.add_patch(Polygon([(a, low), (a, top), (b, low)], fc=agent_fill, ec="none"))
        ax.add_patch(
            Polygon([(a, top), (b, top), (b, low)], fc=opponent_fill, ec="none")
        )
        ax.plot([a, b], [top, low], color="white", linewidth=1.0, solid_capstyle="butt")
        ax.text(
            a + 0.06,
            low - 0.05,
            number(agent),
            ha="left",
            va="bottom",
            fontsize=value_size,
            color=ink(agent_fill),
        )
        ax.text(
            b - 0.06,
            top + 0.05,
            number(opponent),
            ha="right",
            va="top",
            fontsize=value_size,
            color=ink(opponent_fill),
        )

    for r, i in enumerate(order):
        for c, j in enumerate(order):
            if i == j:
                full(xs[c], ys[r], payoffs[i, i])
            else:
                split(xs[c], ys[r], payoffs[i, j], payoffs[j, i])
        full(mean_x, ys[r], means[i])

    bold = {names.index(ours)} if ours in names else set()

    def name(i: int) -> str:
        return labels.get(names[i], names[i])

    # Row and column names, group labels.
    for r, i in enumerate(order):
        ax.text(
            xs[0] - 0.18,
            ys[r] + h / 2,
            name(i),
            ha="right",
            va="center",
            fontsize=name_size,
            fontweight="bold" if i in bold else "normal",
        )
    for c, j in enumerate(order):
        ax.text(
            xs[c] + w / 2,
            -0.14,
            name(j),
            ha="center",
            va="bottom",
            fontsize=name_size,
            fontweight="bold" if j in bold else "normal",
        )
    ax.text(mean_x + w / 2, -0.14, "Mean", ha="center", va="bottom", fontsize=name_size)
    for label, a, b in spans:
        x0, x1 = xs[a] + 0.08, xs[b - 1] + w - 0.08
        ax.plot([x0, x1], [-0.82, -0.82], color=SECONDARY, linewidth=0.8)
        ax.text(
            (x0 + x1) / 2,
            -0.92,
            label,
            ha="center",
            va="bottom",
            fontsize=10,
            color=SECONDARY,
            style="italic",
        )
    ax.text(
        (xs[0] + right) / 2,
        -1.55,
        "opponent (column)",
        ha="center",
        va="bottom",
        fontsize=13,
    )
    ax.text(
        -left_margin + 0.25,
        bottom / 2,
        "agent (row)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=13,
    )

    # Our row, outlined.
    for r, i in enumerate(order):
        if i in bold:
            ax.add_patch(
                Rectangle(
                    (xs[0] - 0.04, ys[r] - 0.04),
                    mean_x + w - xs[0] + 0.08,
                    h + 0.08,
                    fill=False,
                    ec=OUTLINE,
                    linewidth=2.0,
                )
            )

    # Key: how to read a cell.
    ky = bottom + 0.75
    kw, kh = 1.9, 1.15
    kx = xs[0]
    a, b, top, low = kx, kx + kw, ky, ky + kh
    ax.add_patch(Polygon([(a, low), (a, top), (b, low)], fc="#c9c9c9", ec="none"))
    ax.add_patch(Polygon([(a, top), (b, top), (b, low)], fc="#e6e6e6", ec="none"))
    ax.plot([a, b], [top, low], color="white", linewidth=1.0)
    ax.text(a + 0.08, low - 0.07, "agent", ha="left", va="bottom", fontsize=10.5)
    ax.text(b - 0.08, top + 0.07, "opponent", ha="right", va="top", fontsize=10.5)
    sx = b + 0.25
    ax.add_patch(Rectangle((sx, top), 1.3, kh, fc="#e6e6e6", ec="none"))
    ax.text(
        sx + 0.65,
        top + kh / 2,
        "self-\nplay",
        ha="center",
        va="center",
        fontsize=10.5,
        linespacing=1.1,
    )

    # Colour scale, drawn as vector strips.
    cx0, cx1 = sx + 1.3 + 1.6, right
    cy, ch = ky + 0.35, 0.42
    lo, hi = PAYOFF_RANGE
    steps = 400
    edges = np.linspace(cx0, cx1, steps + 1)
    for k in range(steps):
        value = lo + (hi - lo) * (k + 0.5) / steps
        ax.add_patch(
            Rectangle(
                (edges[k], cy),
                (edges[k + 1] - edges[k]) * 1.6,
                ch,
                fc=payoff_colour(value),
                ec="none",
                linewidth=0,
            )
        )
    ax.add_patch(
        Rectangle((cx0, cy), cx1 - cx0, ch, fill=False, ec=SECONDARY, linewidth=0.6)
    )
    ax.text(
        (cx0 + cx1) / 2,
        cy - 0.12,
        "payoff per round",
        ha="center",
        va="bottom",
        fontsize=11.5,
    )
    meaning = {-1: "exploited", 0: "both defect", 2: "both cooperate", 3: "exploiting"}
    for tick in range(int(lo), int(hi) + 1):
        x = cx0 + (cx1 - cx0) * (tick - lo) / (hi - lo)
        ax.plot([x, x], [cy + ch, cy + ch + 0.1], color=SECONDARY, linewidth=0.8)
        ax.text(
            x, cy + ch + 0.14, number(tick, 0), ha="center", va="top", fontsize=10.5
        )
        if tick in meaning:
            ax.text(
                x,
                cy + ch + 0.55,
                meaning[tick],
                ha="center",
                va="top",
                fontsize=10,
                color=SECONDARY,
            )
    return fig


@dataclass(frozen=True)
class Column:
    """A table column: its header, alignment ("l", "r" or "c") and width in inches."""

    header: str
    align: str = "r"
    width: float = 0.9


def table_figure(
    columns: Sequence[Column],
    rows: Sequence[Sequence[str]],
    *,
    spans: Sequence[tuple[str, int, int]] = (),
    bold_rows: Sequence[int] = (),
    fills: Callable[[int, int], object | None] | None = None,
    rules_after: Sequence[int] = (),
    row_height: float = 0.34,
    size: float = 12.0,
) -> Figure:
    """A booktabs-style table: rules above and below, and under the header.

    Args:
        spans: headers over several columns, ``(label, first, stop)``, with a rule under.
        bold_rows: rows to set in bold (ours).
        fills: ``fills(row, column)`` gives a cell's background, or None for none; its
            text then takes the ink that contrasts more.
        rules_after: rows after which to draw a thin rule, to separate groups.
    """
    rcParams.update(STYLE)
    pad_x = 0.09
    header_rows = 2 if spans else 1
    width = sum(c.width for c in columns)
    height = (header_rows + len(rows)) * row_height + 0.16
    fig = Figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    lefts = np.concatenate([[0], np.cumsum([c.width for c in columns])])

    def cell_x(col: int) -> tuple[float, str]:
        c = columns[col]
        if c.align == "l":
            return lefts[col] + pad_x, "left"
        if c.align == "c":
            return (lefts[col] + lefts[col + 1]) / 2, "center"
        return lefts[col + 1] - pad_x, "right"

    y = 0.06
    ax.plot([0, width], [y, y], color=RULE, linewidth=1.4)
    y += 0.02
    if spans:
        for label, a, b in spans:
            x0, x1 = lefts[a] + pad_x / 2, lefts[b] - pad_x / 2
            ax.text(
                (x0 + x1) / 2,
                y + row_height / 2,
                label,
                ha="center",
                va="center",
                fontsize=size - 1,
                color=SECONDARY,
            )
            ax.plot([x0, x1], [y + row_height - 0.02] * 2, color=RULE, linewidth=0.6)
        y += row_height
    for col, c in enumerate(columns):
        x, ha = cell_x(col)
        ax.text(
            x,
            y + row_height / 2,
            c.header,
            ha=ha,
            va="center",
            fontsize=size - 1,
            color=SECONDARY,
        )
    y += row_height
    ax.plot([0, width], [y, y], color=RULE, linewidth=0.8)
    for r, row in enumerate(rows):
        weight = "bold" if r in bold_rows else "normal"
        for col, text in enumerate(row):
            fill = fills(r, col) if fills else None
            colour = PRIMARY
            if fill is not None:
                ax.add_patch(
                    Rectangle(
                        (lefts[col] + 0.015, y + 0.02),
                        columns[col].width - 0.03,
                        row_height - 0.04,
                        fc=fill,
                        ec="none",
                    )
                )
                colour = ink(fill)
            x, ha = cell_x(col)
            ax.text(
                x,
                y + row_height / 2,
                text,
                ha=ha,
                va="center",
                fontsize=size,
                fontweight=weight,
                color=colour,
            )
        y += row_height
        if r in rules_after:
            ax.plot([0, width], [y, y], color=SECONDARY, linewidth=0.4)
    ax.plot([0, width], [y + 0.02, y + 0.02], color=RULE, linewidth=1.4)
    return fig


@dataclass(frozen=True)
class Table:
    """A table's content, drawn by ``table_figure`` or written by ``latex_table``."""

    columns: tuple[Column, ...]
    rows: tuple[tuple[str, ...], ...]
    spans: tuple[tuple[str, int, int], ...] = ()
    bold_rows: tuple[int, ...] = ()
    fills: Callable[[int, int], object | None] | None = None
    rules_after: tuple[int, ...] = ()

    def figure(self, **kwargs) -> Figure:
        return table_figure(
            self.columns,
            self.rows,
            spans=self.spans,
            bold_rows=self.bold_rows,
            fills=self.fills,
            rules_after=self.rules_after,
            **kwargs,
        )


def _label(name: str, labels=LABELS, ours: str | None = OURS) -> str:
    text = labels.get(name, name)
    return f"{text} (ours)" if name == ours else text


def ranking_table(
    names: Sequence[str],
    payoffs: np.ndarray,
    learners: Sequence[str],
    *,
    groups=GROUPS,
    labels=LABELS,
    ours: str | None = OURS,
) -> Table:
    """Every player's mean payoff per round: against the whole field (itself included,
    as ``Tournament.averages``), against the players that keep one policy, and against
    those that learn during the match. Sorted by the first."""
    payoffs = np.asarray(payoffs, dtype=float)
    learning = [names.index(n) for n in learners]
    fixed = [i for i in range(len(names)) if i not in learning]
    kind = group_of(names, groups)
    means = payoffs.mean(axis=1)
    order = [int(i) for i in np.argsort(-means, kind="stable")]
    rows = tuple(
        (
            str(rank),
            _label(names[i], labels, ours),
            KINDS.get(kind[names[i]], kind[names[i]]),
            number(means[i], 3),
            number(payoffs[i, fixed].mean(), 3),
            number(payoffs[i, learning].mean(), 3),
        )
        for rank, i in enumerate(order, start=1)
    )
    columns = (
        Column("", "r", 0.4),
        Column("player", "l", 2.05),
        Column("kind", "l", 2.55),
        Column(f"all {len(names)}", "r", 0.95),
        Column(f"{len(fixed)} fixed", "r", 0.95),
        Column(f"{len(learning)} learners", "r", 1.1),
    )
    bold = tuple(r for r, i in enumerate(order) if names[i] == ours)
    return Table(columns, rows, (("mean payoff per round against", 3, 6),), bold)


def learners_table(
    names: Sequence[str],
    payoffs: np.ndarray,
    learners: Sequence[str],
    players: Sequence[str],
    *,
    labels=LABELS,
    ours: str | None = OURS,
) -> Table:
    """How each of ``players`` and each learner did in their match, and the learners
    against a copy of themselves (the last row)."""
    payoffs = np.asarray(payoffs, dtype=float)
    values, rows = [], []
    for name in [*players, None]:
        cells = []
        for learner in learners:
            j = names.index(learner)
            i = j if name is None else names.index(name)
            cells += [payoffs[i, j], payoffs[j, i]]
        values.append(cells)
        rows.append(
            ("itself" if name is None else _label(name, labels, ours),)
            + tuple(number(v) for v in cells)
        )
    columns = [Column("", "l", 2.05)]
    spans = []
    for k, learner in enumerate(learners):
        columns += [Column("player", "r", 0.95), Column("learner", "r", 0.95)]
        spans.append((f"against {labels.get(learner, learner)}", 1 + 2 * k, 3 + 2 * k))

    def fills(r: int, c: int):
        return None if c == 0 else payoff_colour(values[r][c - 1])

    bold = tuple(r for r, n in enumerate(players) if n == ours)
    return Table(
        tuple(columns), tuple(rows), tuple(spans), bold, fills, (len(players) - 1,)
    )


OBSERVATIONS = ("start", "CC", "CD", "DC", "DD")


def policies_table(
    tables: dict[str, np.ndarray], *, labels=LABELS, ours: str | None = OURS
) -> Table:
    """Each policy's probability of cooperating in the first round and after each pair of
    moves (its own first). ``tables[name]`` is ``pi[obs, action]``, cooperation first."""
    names = list(tables)
    probabilities = [np.asarray(tables[n], dtype=float)[:, 0] for n in names]
    rows = tuple(
        (_label(n, labels, ours),) + tuple(number(p) for p in probs)
        for n, probs in zip(names, probabilities, strict=True)
    )
    columns = (Column("policy", "l", 2.05),) + tuple(
        Column(o, "c", 0.78) for o in OBSERVATIONS
    )

    def fills(r: int, c: int):
        return None if c == 0 else probability_colour(probabilities[r][c - 1])

    bold = tuple(r for r, n in enumerate(names) if n == ours)
    return Table(
        columns,
        rows,
        (("P(cooperate) after (own move, opponent's move)", 1, 6),),
        bold,
        fills,
    )


def game_table(R: float, S: float, T: float, P: float) -> Table:
    """The stage game: the row agent's payoff first."""

    def pair(a: float, b: float) -> str:
        return f"{number(a, 0)}, {number(b, 0)}"

    rows = (("cooperate", pair(R, R), pair(S, T)), ("defect", pair(T, S), pair(P, P)))
    columns = (
        Column("agent", "l", 1.3),
        Column("cooperate", "c", 1.3),
        Column("defect", "c", 1.3),
    )
    return Table(columns, rows, (("opponent", 1, 3),))


def latex_table(table: Table) -> str:
    """The table in LaTeX, with booktabs (no colours)."""

    def escape(text: str) -> str:
        return text.replace("\u2212", "$-$").replace("&", r"\&").replace("_", r"\_")

    lines = [
        r"\begin{tabular}{" + "".join(c.align for c in table.columns) + "}",
        r"\toprule",
    ]
    if table.spans:
        cells, rules, at = [], [], 0
        for label, a, b in table.spans:
            cells += [""] * (a - at) + [
                rf"\multicolumn{{{b - a}}}{{c}}{{{escape(label)}}}"
            ]
            rules.append(rf"\cmidrule(lr){{{a + 1}-{b}}}")
            at = b
        cells += [""] * (len(table.columns) - at)
        lines += [" & ".join(cells) + r" \\", " ".join(rules)]
    lines += [" & ".join(escape(c.header) for c in table.columns) + r" \\", r"\midrule"]
    for r, row in enumerate(table.rows):
        cells = [escape(c) for c in row]
        if r in table.bold_rows:
            cells = [rf"\textbf{{{c}}}" if c else c for c in cells]
        lines.append(" & ".join(cells) + r" \\")
        if r in table.rules_after:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)
