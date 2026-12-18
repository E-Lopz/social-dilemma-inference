"""Draw the learning curves of ``scripts/train_learned_planner.py`` runs as plain SVG.

    uv run python scripts/plot_learned_planner.py --config configs/learned_em_ipd.yaml \\
        --noise 0.025 --variants base --out docs/figures/learned_curves.svg

Two panels against the number of sampled games: our own payoff per round in the training
games (with their exploring moves), and the filter's error, KL from the exact belief in
nats. One line per variant and seed. If ``in_model.json`` has the exact planner's score
(``scripts/evaluate_learned_planner.py --exact``) it is drawn as a dashed line.
"""

import argparse
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
COLOURS = ("#1f5fa8", "#c2410c", "#15803d", "#7e22ce", "#b45309", "#0e7490")
W, H, PAD = 380, 230, 46


def panel(x0: int, title: str, lines, ymax: float, xmax: float, dashed=None) -> str:
    def px(x: float) -> float:
        return x0 + PAD + (W - PAD - 10) * x / xmax

    def py(y: float) -> float:
        return 30 + (H - 60) * (1 - min(y, ymax) / ymax)

    out = [f'<text class="t" x="{x0 + PAD}" y="18">{title}</text>']
    for i in range(5):
        y = ymax * i / 4
        out.append(
            f'<line class="g" x1="{px(0)}" x2="{px(xmax)}" y1="{py(y)}" y2="{py(y)}"/>'
            f'<text class="a" x="{px(0) - 4}" y="{py(y) + 3}" text-anchor="end">{y:.2f}</text>'
        )
    for i in range(4):
        x = xmax * i / 3
        out.append(
            f'<text class="a" x="{px(x)}" y="{H - 12}" text-anchor="middle">{x / 1000:.0f}k</text>'
        )
    if dashed is not None:
        out.append(
            f'<line class="d" x1="{px(0)}" x2="{px(xmax)}" y1="{py(dashed)}" y2="{py(dashed)}"/>'
        )
    for colour, points in lines:
        path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
        out.append(f'<polyline fill="none" stroke="{colour}" points="{path}"/>')
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--noise", type=float, required=True)
    parser.add_argument("--variants", nargs="+", default=["base"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--runs", type=Path, default=REPO / "outputs" / "learned_planner"
    )
    args = parser.parse_args()
    yaml.safe_load(args.config.read_text(encoding="utf-8"))  # the config must exist
    folder = args.runs / args.config.stem
    own, kl, legend, xmax = [], [], [], 1.0
    for i, variant in enumerate(args.variants):
        colour = COLOURS[i % len(COLOURS)]
        legend.append((colour, variant))
        for path in sorted(
            (folder / variant / f"noise{args.noise:g}").glob("*/log.json")
        ):
            log = json.loads(path.read_text())["log"]
            own.append((colour, [(r["games"], r["own"]) for r in log]))
            kl.append((colour, [(r["games"], r["filter_kl"]) for r in log]))
            xmax = max(xmax, log[-1]["games"])
    exact = None
    scores = folder / "in_model.json"
    if scores.exists():
        exact = json.loads(scores.read_text()).get(f"{args.noise:g}", {}).get("exact")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * W + 10}" height="{H + 24}" '
        'font-family="sans-serif">',
        "<style>.t{font-size:12px;font-weight:600}.a{font-size:10px;fill:#555}"
        ".g{stroke:#e5e7eb}.d{stroke:#111;stroke-dasharray:5 4}"
        "polyline{stroke-width:1.5}</style>",
        '<rect width="100%" height="100%" fill="white"/>',
        panel(
            0,
            "Own payoff per round in training games (dashed: exact planner)",
            own,
            2.0,
            xmax,
            exact["own"] if exact else None,
        ),
        panel(W + 10, "Filter error: KL(exact || learned), nats", kl, 1.0, xmax),
    ]
    for i, (colour, name) in enumerate(legend):
        parts.append(
            f'<rect x="{PAD + 110 * i}" y="{H + 6}" width="10" height="10" fill="{colour}"/>'
            f'<text class="a" x="{PAD + 110 * i + 14}" y="{H + 15}">{name}</text>'
        )
    parts.append(
        f'<text class="a" x="{2 * W}" y="{H + 15}" text-anchor="end">x: sampled games</text>'
    )
    parts.append("</svg>")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
