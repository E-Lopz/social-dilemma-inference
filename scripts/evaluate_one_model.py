"""The robust test and the round-robin of the one model (configs/one_model_evaluation.yaml).

    uv run python scripts/evaluate_one_model.py field --game coin_game --noise 0.1 --player V1
    uv run python scripts/evaluate_one_model.py round-robin --game coin_game --noise 0.1 --player V1
    uv run python scripts/evaluate_one_model.py report

``field`` plays one candidate against every opponent of the groups, and ``round-robin`` one
entrant against itself and the entrants after it. One process per player, so they can run
side by side. Every match has its own seed, from the seed, the error rate and the two
names. ``report`` reads what was saved and prints the tables:

- **field**: mean payoff per group, every opponent counting once. The interval is over
  opponents (2,000 bootstrap draws of the list of opponents, the same draw for everyone), because
  *who we meet* is the main thing that could have been different.
- **round-robin**: mean payoff against the field, the partner's payoff and the payoff
  against a copy. And the *ecological* share (Axelrod 1984): start with equal shares of
  every entrant, let each grow with its payoff against the current mix, and see who is
  left after 1,000 generations. It asks whether a score came from feeding on players who
  would not last.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml

from sdi.evaluation.compare import _seed
from sdi.evaluation.players import make_players
from sdi.training.experiment import make_env
from sdi.training.rollout import play

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "one_model_evaluation"


def needed(names: list[str], players: dict[str, dict]) -> dict[str, dict]:
    """The settings of ``names`` and of the players that they are built from."""
    found: dict[str, dict] = {}

    def add(name: str) -> None:
        if name in found:
            return
        s = players[name]
        for other in [s.get("first"), s.get("then"), *s.get("knows", [])]:
            if other is not None:
                add(other)
        found[name] = s

    for name in names:
        add(name)
    return found


def run(config: dict, part: str, game: str, noise: float, player: str) -> None:
    """Play ``player``'s matches of ``part`` and save them."""
    settings = config["games"][game]
    every = {
        k: {a: b.replace("GAME", game) if a == "run" else b for a, b in v.items()}
        for k, v in config["every_game"].items()
    }
    described = every | settings["players"]
    if part == "field":
        others = [o for group in settings["groups"].values() for o in group]
    else:
        entrants = settings["round_robin"]
        others = entrants[entrants.index(player) :]
    model = yaml.safe_load((REPO / "configs/one_model.yaml").read_text())
    env = make_env(**model["games"][game], noise=noise)
    built = make_players(env, needed([player, *others], described))
    made = {p.name: p for p in built}
    rows = {}
    for other in others:
        games = []
        for seed in config["seeds"]:
            rng = np.random.default_rng(_seed(seed, noise, player, other))
            agents = [made[player].make(), made[other].make()]
            games.append(play(env, agents, config["n_games"], rng).rewards.mean(1))
        ours, theirs = np.concatenate(games).T
        rows[other] = dict(
            ours=ours.mean(),
            theirs=theirs.mean(),
            error=ours.std(ddof=1) / len(ours) ** 0.5,
        )
    folder = OUT / part / game / f"noise{noise:g}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{player}.json").write_text(json.dumps(rows, indent=1))
    mean = np.mean([r["ours"] for r in rows.values()])
    print(f"{part} {game} {noise:g} {player}: {mean:.3f}", flush=True)


def ecology(payoffs: np.ndarray, generations: int = 1000) -> np.ndarray:
    """Shares after discrete replicator dynamics x_i <- x_i f_i / sum_j x_j f_j, with f
    the payoff against the current mix, shifted so that the game's worst cell is 0."""
    shifted = payoffs - payoffs.min()
    shares = np.full(len(payoffs), 1 / len(payoffs))
    for _ in range(generations):
        fitness = shifted @ shares
        shares = shares * fitness / (shares @ fitness)
    return shares


def report_field(config: dict, game: str, noise: float) -> str:
    settings = config["games"][game]
    folder = OUT / "field" / game / f"noise{noise:g}"
    groups = settings["groups"]
    names = [c for c in settings["candidates"] if (folder / f"{c}.json").exists()]
    if not names:
        return ""
    saved = {c: json.loads((folder / f"{c}.json").read_text()) for c in names}
    others = list(saved[names[0]])
    ours = np.array([[saved[c][o]["ours"] for o in others] for c in names])
    theirs = np.array([[saved[c][o]["theirs"] for o in others] for c in names])
    draw = np.random.default_rng(0).integers(len(others), size=(2000, len(others)))
    boot = ours[:, draw].mean(-1)  # [candidate, draw]
    versus = boot - boot[0]
    head = ["player", *groups, "all", "partner", f"minus {names[0]} (95%)"]
    lines = [f"### {game}, errors {noise:g}", "", "| " + " | ".join(head) + " |"]
    lines.append("|" + "---|" * len(head))
    for i, c in enumerate(names):
        cells = [
            f"{ours[i, [others.index(o) for o in members]].mean():.3f}"
            for members in groups.values()
        ]
        low, high = np.quantile(versus[i], [0.025, 0.975])
        gap = ours[i].mean() - ours[0].mean()
        cells += [f"**{ours[i].mean():.3f}**", f"{theirs[i].mean():.3f}"]
        cells.append("" if i == 0 else f"{gap:+.3f} [{low:+.3f}, {high:+.3f}]")
        lines.append("| " + " | ".join([c, *cells]) + " |")
    return "\n".join(lines)


def report_opponents(config: dict, game: str, noise: float) -> str:
    """What every player earns against each opponent, and in brackets what it leaves the
    opponent. The best own payoff of a row is in bold. Runs of one network (``-s1``,
    ``-s2``) are averaged; the versions with one assumption changed are left out."""
    folder = OUT / "field" / game / f"noise{noise:g}"
    runs: dict[str, list[dict]] = {}
    for c in config["games"][game]["candidates"]:
        name = re.sub(r"-s\d+$", "", c)
        changed = name.startswith("V1-") and name != "V1-net"
        if not changed and (folder / f"{c}.json").exists():
            saved = json.loads((folder / f"{c}.json").read_text())
            runs.setdefault(name, []).append(saved)
    if not runs:
        return ""

    def mean(name: str, other: str, whose: str) -> float:
        return float(np.mean([run[other][whose] for run in runs[name]]))

    lines = [f"### {game}, errors {noise:g}", ""]
    lines += ["| against | " + " | ".join(runs) + " |"]
    lines += ["|" + "---|" * (len(runs) + 1)]
    for other in next(iter(runs.values()))[0]:
        ours = {name: mean(name, other, "ours") for name in runs}
        best, cells = max(ours.values()), []
        for name, value in ours.items():
            shown = f"**{value:.2f}**" if value == best else f"{value:.2f}"
            cells.append(f"{shown} ({mean(name, other, 'theirs'):.2f})")
        lines.append("| " + " | ".join([other, *cells]) + " |")
    return "\n".join(lines)


def round_robin_matrix(
    config: dict, game: str, noise: float
) -> tuple[list[str], np.ndarray]:
    """``payoffs[row, column]``, the row player's."""
    names = config["games"][game]["round_robin"]
    folder = OUT / "round-robin" / game / f"noise{noise:g}"
    payoffs = np.full((len(names), len(names)), np.nan)
    for i, name in enumerate(names):
        for other, cell in json.loads((folder / f"{name}.json").read_text()).items():
            j = names.index(other)
            payoffs[i, j], payoffs[j, i] = cell["ours"], cell["theirs"]
            if i == j:
                payoffs[i, i] = (cell["ours"] + cell["theirs"]) / 2
    return names, payoffs


def report_round_robin(config: dict, game: str, noise: float) -> str:
    try:
        names, payoffs = round_robin_matrix(config, game, noise)
    except FileNotFoundError:
        return ""
    shares, score = ecology(payoffs), payoffs.mean(1)
    lines = [f"### {game}, errors {noise:g}", ""]
    lines += ["| rank | player | score | partner | against a copy | ecological share |"]
    lines += ["|---|---|---|---|---|---|"]
    for rank, i in enumerate(np.argsort(-score), 1):
        lines.append(
            f"| {rank} | {names[i]} | {score[i]:.3f} | {payoffs[:, i].mean():.3f} "
            f"| {payoffs[i, i]:.3f} | {100 * shares[i]:.0f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["field", "round-robin", "report"])
    parser.add_argument("--config", default="configs/one_model_evaluation.yaml")
    parser.add_argument("--game")
    parser.add_argument("--noise", type=float)
    parser.add_argument("--player", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = yaml.safe_load((REPO / args.config).read_text(encoding="utf-8"))
    if args.part != "report":
        for player in args.player:
            run(config, args.part, args.game, args.noise, player)
        return
    for title, table in (
        ("Field", report_field),
        ("Against each opponent", report_opponents),
        ("Round-robin", report_round_robin),
    ):
        print(f"## {title}\n")
        for game, rates in config["error_rates"].items():
            for noise in rates:
                text = table(config, game, noise)
                if text:
                    print(text + "\n")


if __name__ == "__main__":
    main()
