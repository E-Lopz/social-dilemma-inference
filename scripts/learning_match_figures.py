"""Summary table and figures of the learning-opponent matches (docs/plan_learning_opponent.md).

Reads every ``results_*.json`` in ``--dir`` and writes ``summary.md``, ``fig_learning_payoff``
and ``fig_learning_eta`` (png and pdf) there.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ORDER = ["shaping", "adaptive", "fixed_memory", "no_memory", "TFT", "WSLS", "AllD"]
COLORS = {
    "shaping": "#d1495b",
    "adaptive": "#2e86ab",
    "fixed_memory": "#66a182",
    "no_memory": "#8d6a9f",
    "TFT": "#edae49",
    "WSLS": "#444444",
    "AllD": "#999999",
}


def load(d: Path) -> tuple[dict, list[float]]:
    matches, eta_grid = {}, []
    for f in sorted(d.glob("results_*.json")):
        r = json.loads(f.read_text())
        matches.update(r["matches"])
        eta_grid = r["eta_grid"]
    return matches, eta_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="outputs/learning_match/seed0")
    args = parser.parse_args()
    d = Path(args.dir)
    matches, eta_grid = load(d)
    agents = [a for a in ORDER if any(k.startswith(a + "|") for k in matches)]
    starts = sorted({k.split("|")[1] for k in matches})

    def stack(
        agent: str, eta: float, field: str, start: str | None = None
    ) -> np.ndarray:
        rows = [
            np.array(s[field])
            for k, m in matches.items()
            if k.split("|")[0] == agent
            and k.endswith(f"eta={eta:g}")
            and (start is None or k.split("|")[1] == start)
            for s in m["seeds"]
        ]
        return np.stack(rows)  # (matches, K)

    lines = [
        "# Learning-opponent matches",
        "",
        f"Per-game means over {len(starts)} learner starts and all seeds.",
        "",
    ]
    head = (
        "| agent | "
        + " | ".join(f"ours, eta={e:g}" for e in eta_grid)
        + " | theirs (all eta) | their coop, last 5 games | our last-round coop |"
    )
    lines += [head, "|" + "---|" * (len(eta_grid) + 4)]
    for a in agents:
        ours = [stack(a, e, "return0").mean() for e in eta_grid]
        theirs = np.mean([stack(a, e, "return1").mean() for e in eta_grid])
        coop1 = np.mean([stack(a, e, "coop1")[:, -5:].mean() for e in eta_grid])
        last = np.mean([stack(a, e, "coop0_last_round").mean() for e in eta_grid])
        lines.append(
            f"| {a} | "
            + " | ".join(f"{v:.2f}" for v in ours)
            + f" | {theirs:.2f} | {coop1:.2f} | {last:.2f} |"
        )
    lines += ["", "Per learner start (ours / theirs per game, all eta):", ""]
    lines += [
        "| agent | " + " | ".join(starts) + " |",
        "|" + "---|" * (len(starts) + 1),
    ]
    for a in agents:
        cells = []
        for s in starts:
            o = np.mean([stack(a, e, "return0", s).mean() for e in eta_grid])
            t = np.mean([stack(a, e, "return1", s).mean() for e in eta_grid])
            cells.append(f"{o:.2f} / {t:.2f}")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(
        1, len(eta_grid), figsize=(3.6 * len(eta_grid), 3.2), sharey=True
    )
    for ax, e in zip(np.atleast_1d(axes), eta_grid, strict=True):
        for a in agents:
            y = stack(a, e, "return0").mean(axis=0)
            ax.plot(np.arange(1, y.size + 1), y, color=COLORS[a], lw=2, label=a)
        ax.set_title(f"learner's rate eta = {e:g}")
        ax.set_xlabel("game")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("our payoff per game")
    np.atleast_1d(axes)[-1].legend(fontsize=8, frameon=False)
    fig.suptitle(
        "Our payoff over a match against a learning opponent (mean of starts and seeds)"
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(d / f"fig_learning_payoff.{ext}", dpi=200)

    post = []
    for e in eta_grid:
        rows = [
            p
            for k, m in matches.items()
            if k.startswith("adaptive|") and k.endswith(f"eta={e:g}")
            for p in m["eta_posterior_final"]
        ]
        post.append(np.mean(rows, axis=0) if rows else np.full(len(eta_grid), np.nan))
    if not np.all(np.isnan(post)):
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(np.array(post), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(eta_grid)), [f"{e:g}" for e in eta_grid])
        ax.set_yticks(range(len(eta_grid)), [f"{e:g}" for e in eta_grid])
        ax.set_xlabel("believed learning rate")
        ax.set_ylabel("true learning rate")
        for i, row in enumerate(post):
            for j, v in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    color="white" if v > 0.6 else "black",
                    fontsize=9,
                )
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("Agent A's belief after the match")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(d / f"fig_learning_eta.{ext}", dpi=200)


if __name__ == "__main__":
    main()
