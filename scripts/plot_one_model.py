"""Draw the field test of `evaluate_one_model.py`: for each player, what it earns and what
its partner earns, averaged over the opponents. One panel per game. Plain SVG.

    uv run python scripts/plot_one_model.py --out docs/figures/one_model_field.svg
"""

import argparse
import json
from pathlib import Path

import numpy as np

FIELD = Path("outputs/one_model_evaluation/field")
PANELS = [
    ("prisoners_dilemma", "0.025", "Prisoner's Dilemma", (0.0, 2.0), "round"),
    ("stag_hunt", "0.025", "Stag Hunt", (2.0, 4.0), "round"),
    ("coin_game", "0.1", "Coin Game", (-0.1, 0.4), "step"),
]
PLAYERS = {
    "V1": "V1: reaction rule, selfish",
    "V1-net": "V1, network",
    "V2": "V2: random machines",
    "V3": "V3: half act as we do",
    "V4": "V4: caring",
    "Named-types": "List of named types",
    "TFT": "Tit for tat",
}
OURS, THEIRS = "#257de0", "#f47230"
LEFT, WIDTH, GAP, ROW, TOP = 190, 200, 50, 32, 84


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/figures/one_model_field.svg")
    args = parser.parse_args()
    height = TOP + ROW * len(PLAYERS) + 50
    width = LEFT + len(PANELS) * (WIDTH + GAP)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'font-family="system-ui, sans-serif" font-size="12" fill="#191919">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<circle cx="{LEFT + 5}" cy="20" r="5" fill="{OURS}"/>',
        f'<text x="{LEFT + 16}" y="24">its own payoff</text>',
        f'<circle cx="{LEFT + 125}" cy="20" r="5" fill="{THEIRS}"/>',
        f'<text x="{LEFT + 136}" y="24">its partner\'s payoff</text>',
    ]
    for i, label in enumerate(PLAYERS.values()):
        y = TOP + ROW * i + ROW / 2
        out.append(
            f'<text x="{LEFT - 14}" y="{y + 4}" text-anchor="end">{label}</text>'
        )
    for p, (game, noise, title, (low, high), unit) in enumerate(PANELS):
        x0, bottom = LEFT + p * (WIDTH + GAP), TOP + ROW * len(PLAYERS)

        def at(value: float, x0=x0, low=low, high=high) -> float:
            return x0 + WIDTH * (value - low) / (high - low)

        out.append(
            f'<text x="{x0}" y="{TOP - 24}" font-weight="600" font-size="13">{title}'
            f'</text><text x="{x0}" y="{TOP - 8}" fill="#666666">errors {noise}</text>'
        )
        for tick in np.linspace(low, high, 5 if p < 2 else 6):
            out.append(
                f'<line x1="{at(tick):.1f}" x2="{at(tick):.1f}" y1="{TOP}" '
                f'y2="{bottom}" stroke="#e6e6e6"/><text x="{at(tick):.1f}" '
                f'y="{bottom + 18}" fill="#666666" text-anchor="middle">{tick:.1f}</text>'
            )
        out.append(
            f'<text x="{x0 + WIDTH / 2}" y="{bottom + 38}" fill="#666666" '
            f'text-anchor="middle">payoff per {unit}</text>'
        )
        for i, player in enumerate(PLAYERS):
            rows = json.loads(
                (FIELD / game / f"noise{noise}/{player}.json").read_text()
            )
            ours, theirs = (
                float(np.mean([r[side] for r in rows.values()]))
                for side in ("ours", "theirs")
            )
            y = TOP + ROW * i + ROW / 2
            out.append(
                f'<line x1="{at(ours):.1f}" x2="{at(theirs):.1f}" y1="{y}" y2="{y}" '
                'stroke="#b5b5b5" stroke-width="2"/>'
            )
            for value, colour, up in ((theirs, THEIRS, -4), (ours, OURS, 4)):
                out.append(
                    f'<circle cx="{at(value):.1f}" cy="{y - up}" r="5" fill="{colour}" '
                    f'stroke="#ffffff" stroke-width="2"><title>{player}: {value:.2f}'
                    "</title></circle>"
                )
    out.append("</svg>")
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
