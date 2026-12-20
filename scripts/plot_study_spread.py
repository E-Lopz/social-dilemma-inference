"""Draw how far a design's score moves when one thing about it is changed.

    uv run python scripts/plot_study_spread.py --config configs/study_ipd.yaml \
        --family "Handout design (Base)=Base,T-,P-,Pr-" --family "Standard model (S)=S" \
        --out docs/figures/study_spread.svg

One panel per action-error rate. In a panel each family is a row of dots, one dot per
variant (its mean score over all opponents and seeds); the family's own design is the
larger outlined dot. A tight row is a design that does not depend on its details. Dots
further than ``--label`` from the family's design are named. Plain SVG.
"""

import argparse
from pathlib import Path

import yaml
from study_fields import REPO, load

W, LEFT, RIGHT, ROW, TOP = 760, 190, 30, 64, 44
COLOURS = ["#b45309", "#1d4ed8", "#047857"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--family",
        action="append",
        required=True,
        help="'Title=Design,name,name': the design, then its variants (a name that is no candidate is read as a prefix)",
    )
    parser.add_argument("--noise", type=float, nargs="*", help="only these rates")
    parser.add_argument("--skip", nargs="*", default=[])
    parser.add_argument("--label", type=float, default=0.04)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results = load(REPO / "outputs" / "compare_designs" / args.config.stem)
    families = []
    for spec in args.family:
        title, rest = spec.split("=")
        design, *prefixes = rest.split(",")
        families.append((title, design, prefixes or [design]))
    if args.noise:
        results = {n: r for n, r in results.items() if n in args.noise}
    shown = {d for _, d, _ in families} | {m for _, _, ms in families for m in ms}
    every = [
        p[:, i].mean()
        for _, (names, _, p) in results.items()
        for i, n in enumerate(names)
        if n in shown or any(n.startswith(m) for m in shown if m not in names)
    ]
    low, high = min(every) - 0.03, max(every) + 0.03

    def x(v: float) -> float:
        return LEFT + (v - low) / (high - low) * (W - LEFT - RIGHT)

    panel_h = TOP + ROW * len(families) + 34
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {panel_h * len(results)}" '
        'font-family="system-ui, sans-serif" font-size="12">',
        "<style>.t{font-weight:600;font-size:13px}.a{fill:#57606a;font-size:11px}"
        ".n{font-size:10px;fill:#24292f}.g{stroke:#d0d7de}</style>",
        f'<rect width="{W}" height="{panel_h * len(results)}" fill="#ffffff"/>',
    ]
    for k, (noise, (names, _, payoffs)) in enumerate(results.items()):
        y0 = k * panel_h
        score = {n: float(payoffs[:, i].mean()) for i, n in enumerate(names)}
        out.append(
            f'<text class="t" x="12" y="{y0 + 22}">Action-error rate {noise:g}</text>'
        )
        base_y = y0 + TOP + ROW * len(families)
        tick = round(low, 1)
        while tick <= high:
            if tick >= low:
                out.append(
                    f'<line class="g" x1="{x(tick)}" x2="{x(tick)}" y1="{y0 + TOP - 8}" y2="{base_y}"/>'
                )
                out.append(
                    f'<text class="a" text-anchor="middle" x="{x(tick)}" y="{base_y + 16}">{tick:.1f}</text>'
                )
            tick = round(tick + 0.1, 1)
        out.append(
            f'<text class="a" text-anchor="end" x="{W - RIGHT}" y="{base_y + 30}">mean payoff per round, all opponents</text>'
        )
        for r, (title, design, prefixes) in enumerate(families):
            y = y0 + TOP + ROW * r + ROW / 2
            colour = COLOURS[r % len(COLOURS)]
            members = [
                n
                for n in names
                if n not in args.skip
                and n != design
                and (
                    n in prefixes
                    or any(n.startswith(p) for p in prefixes if p not in names)
                )
                and not any(n == d for _, d, _ in families)
            ]
            out.append(f'<text x="12" y="{y - 4}">{title}</text>')
            out.append(
                f'<text class="a" x="12" y="{y + 12}">{len(members)} variants</text>'
            )
            placed: list[float] = []
            for n in sorted(members, key=lambda n: score[n]):
                out.append(
                    f'<circle cx="{x(score[n]):.1f}" cy="{y}" r="4.5" fill="{colour}" fill-opacity="0.45"/>'
                )
                if abs(score[n] - score.get(design, score[n])) > args.label:
                    lift = 12 + 11 * sum(abs(x(score[n]) - q) < 60 for q in placed)
                    placed.append(x(score[n]))
                    out.append(
                        f'<text class="n" text-anchor="middle" x="{x(score[n]):.1f}" y="{y - lift}">{n}</text>'
                    )
            if design in score:
                out.append(
                    f'<circle cx="{x(score[design]):.1f}" cy="{y}" r="7" fill="{colour}" stroke="#1f2328" stroke-width="1.5"/>'
                )
    out.append("</svg>")
    args.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
