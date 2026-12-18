"""Draw a round-robin heatmap from `compare_designs.py` results: one row per design, one
column per opponent, each cell the design's mean score per round over the seeds.

The best design in each column is outlined. One panel per action-error rate. Plain SVG,
no plotting library.

    uv run python scripts/plot_round_robin.py --config configs/final_ipd.yaml \
        --noise 0 0.1 --row "A-h+plan+EM-map=A*" --out docs/figures/round_robin_ipd.svg
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

CELL_W, CELL_H, LEFT, GAP = 46, 30, 120, 8


def load(folder: Path, noise: str) -> tuple[list[str], list[str], np.ndarray]:
    """Rows, opponents and mean scores[row, opponent] from every saved file at a rate."""
    rows, scores, opponents = [], [], None
    for path in sorted(folder.glob(f"results_noise{noise}_*.json")):
        result = next(iter(json.loads(path.read_text())["results"].values()))
        payoffs = np.asarray(result["payoffs"], dtype=float)  # [seed, cand, opp]
        for i, name in enumerate(result["candidates"]):
            rows.append(name)
            scores.append(payoffs[:, i].mean(axis=0))
        opponents = result["opponents"]
    if not rows or opponents is None:
        raise SystemExit(f"no results for noise {noise} in {folder}")
    return rows, opponents, np.array(scores)


def colour(value: float, low: float, high: float) -> tuple[str, str]:
    """Light to dark blue; white text on dark cells."""
    t = 0.0 if high == low else (value - low) / (high - low)
    t = min(max(t, 0.0), 1.0)
    light, dark = np.array([239, 246, 255]), np.array([8, 69, 148])
    r, g, b = (light + t * (dark - light)).round().astype(int)
    return f"rgb({r},{g},{b})", "#ffffff" if t > 0.55 else "#1f2328"


def panel(out, y0, title, rows, opponents, groups, scores, low, high):
    """One heatmap panel at height y0; returns the height used."""
    out.append(f'<text class="title" x="{LEFT}" y="{y0 + 18}">{title}</text>')
    names = max(len(name) for _, members in groups for name in members)
    labels = int(names * 6.2 * 0.77) + 14  # rotated names: length times sin(50 deg)
    top = y0 + 44 + labels
    x, columns = LEFT, []
    for group, members in groups:
        start = x
        for name in members:
            columns.append((name, x))
            x += CELL_W
        mid = (start + x) / 2
        out.append(f'<text class="grp" x="{mid}" y="{y0 + 40}">{group}</text>')
        out.append(
            f'<line class="sep" x1="{start}" x2="{x - 2}" y1="{y0 + 46}" y2="{y0 + 46}"/>'
        )
        x += GAP
    for name, cx in columns:
        out.append(
            f'<text class="opp" transform="translate({cx + CELL_W / 2 + 4},{top - 4})'
            f' rotate(-50)">{name}</text>'
        )
    index = {name: j for j, name in enumerate(opponents)}
    for i, row in enumerate(rows):
        y = top + i * CELL_H
        out.append(
            f'<text class="row" x="{LEFT - 8}" y="{y + CELL_H / 2}">{row}</text>'
        )
        for name, cx in columns:
            j = index[name]
            value = scores[i, j]
            shown = 0.0 if abs(value) < 0.005 else value  # no "-0.00"
            fill, ink = colour(value, low, high)
            out.append(
                f'<rect x="{cx}" y="{y}" width="{CELL_W - 2}" height="{CELL_H - 2}"'
                f' fill="{fill}"/>'
            )
            if np.isclose(value, scores[:, j].max(), atol=5e-3):
                out.append(
                    f'<rect class="best" x="{cx + 1}" y="{y + 1}" width="{CELL_W - 4}"'
                    f' height="{CELL_H - 4}"/>'
                )
            out.append(
                f'<text class="val" x="{cx + CELL_W / 2 - 1}" y="{y + CELL_H / 2}"'
                f' fill="{ink}">{shown:.2f}</text>'
            )
        mean = scores[i].mean()
        out.append(
            f'<text class="mean" x="{x + 6}" y="{y + CELL_H / 2}">{mean:.3f}</text>'
        )
    out.append(f'<text class="grp" x="{x + 26}" y="{y0 + 40}">mean</text>')
    return top - y0 + len(rows) * CELL_H + 40, x + 70


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--noise", nargs="+", required=True)
    parser.add_argument("--row", action="append", default=[], help="old=new row name")
    parser.add_argument("--order", nargs="*", help="row order, by new names")
    parser.add_argument("--title", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    folder = Path("outputs/compare_designs") / args.config.stem
    rename = dict(item.split("=", 1) for item in args.row)
    panels = []
    for noise in args.noise:
        rows, opponents, scores = load(folder, noise)
        rows = [rename.get(r, r) for r in rows]
        if args.order:
            keep = [rows.index(r) for r in args.order]
            rows, scores = [rows[k] for k in keep], scores[keep]
        groups = [
            (g, [m for m in ms if m in opponents]) for g, ms in config["groups"].items()
        ]
        panels.append((noise, rows, opponents, groups, scores))
    low = min(p[4].min() for p in panels)
    high = max(p[4].max() for p in panels)

    body, y, width = [], 34 if args.title else 0, 0
    if args.title:
        body.append(f'<text class="head" x="{LEFT}" y="22">{args.title}</text>')
    for noise, rows, opponents, groups, scores in panels:
        h, w = panel(
            body,
            y,
            f"action-error rate {noise}",
            rows,
            opponents,
            groups,
            scores,
            low,
            high,
        )
        y, width = y + h, max(width, w)
    body.append(
        f'<text class="cap" x="{LEFT}" y="{y}">Mean score per round over the seeds'
        f" (row player's payoff). Outlined: the best design against that opponent."
        f" Same colour scale in every panel ({low:.2f} to {high:.2f}).</text>"
    )
    style = """<style>
text{font-family:Helvetica,Arial,sans-serif;fill:#1f2328}
.head{font-size:19px;font-weight:bold}.title{font-size:15px;font-weight:bold}
.grp{font-size:12px;fill:#57606a;text-anchor:middle}.sep{stroke:#8c959f;stroke-width:1}
.opp{font-size:11.5px}.row{font-size:13px;font-weight:bold;text-anchor:end;
dominant-baseline:central}.val{font-size:11px;text-anchor:middle;dominant-baseline:central}
.mean{font-size:12.5px;font-weight:bold;dominant-baseline:central}
.best{fill:none;stroke:#d1242f;stroke-width:2.2}.cap{font-size:12px;fill:#57606a}
</style>"""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{y + 16}"'
        f' viewBox="0 0 {width} {y + 16}">\n<rect width="100%" height="100%"'
        f' fill="#ffffff"/>\n{style}\n' + "\n".join(body) + "\n</svg>\n"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
