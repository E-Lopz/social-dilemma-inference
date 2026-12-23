"""A tournament against opponents that learn between episodes.

    uv run python scripts/learning_tournament.py --config configs/learning_tournament_asymmetric_slow.yaml --seed 42

Rows are policies that are played unchanged in every episode, as in the model. Columns are
learners: each starts from a strategy and after every episode takes the model's step,
phi <- phi + eta Q2, against the row's policy. A cell is the row's average payoff per round
over all the episodes, computed exactly (no sampling); ``by_episode`` holds the discounted
total of each episode, in order, so its mean is ``discounted``. Saves ``results.json`` in
``outputs/learning_tournament/<config name>/seed<seed>/``.

The shapers were trained by ``scripts/train_shapers.py`` against one learner only (uniform
start, one update), so every other column is a test outside what they were told.

The tournament itself is exact: the seed picks which trained policies play (``by_seed``).
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.agents.fixed import TFT
from sdi.evaluation.players import make_players
from sdi.inference.learning_game import (
    backward,
    learning_game,
    objective,
    opponents,
    solve,
)
from sdi.training.experiment import make_env

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--eta", type=float, help="only this rate, to run them in parallel"
    )
    parser.add_argument(
        "--assume", help="a column: solve exactly, assuming this learner"
    )
    parser.add_argument("--start", choices=["uniform", "tft"], default="uniform")
    parser.add_argument(
        "--steps", type=int, nargs=2, default=[250, 80], metavar=("ONE", "TEN"),
        help="with --assume: the most steps of the one-update and the ten-episode climb",
    )  # fmt: skip
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env = make_env(**config["env"], noise=config["noise"])
    players = {p.name: p for p in make_players(env, players_of(config, args.seed))}

    folder = REPO / "outputs" / "learning_tournament" / args.config.stem
    folder = folder / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.assume:
        control = assumed(config, env, players, args)
        # Longer climbs are saved apart, so the default ones stay as they were.
        steps = "" if args.steps == [250, 80] else "_steps{}-{}".format(*args.steps)
        path = folder / f"assume_{args.assume}_{args.start}_eta{args.eta}{steps}.json"
        path.write_text(json.dumps(control, indent=2), encoding="utf-8")
        return

    out: dict = {"config": config, "ours": {}, "theirs": {}, "discounted": {}}
    out["by_episode"] = {}
    out["by_episode_theirs"] = {}
    for eta in config["eta"] if args.eta is None else [args.eta]:
        ours = np.zeros((len(config["rows"]), len(config["columns"])))
        theirs = np.zeros_like(ours)
        by_episode = np.zeros((*ours.shape, config["episodes"]))
        by_episode_theirs = np.zeros((*ours.shape, config["episodes"]))
        for j, column in enumerate(config["columns"]):
            # gamma 1: the score is the plain payoff. The learner's own gamma is below.
            game = learning_game(
                env, memory="last_count", gamma=config["gamma"], alpha=1.0, eta=eta,
                weights=np.full(config["episodes"], 1 / config["episodes"]),
                opponent=players[column].table,
            )  # fmt: skip
            for i, row in enumerate(config["rows"]):
                pi = state_table(players[row], game, env.n_rounds)
                policies, _ = opponents(game, pi)
                plain = dataclasses.replace(game, gamma=1.0)
                score = np.mean([payoffs(plain, pi, p) for p in policies], axis=0)
                ours[i, j], theirs[i, j] = score / env.n_rounds
                # What the shapers maximise, without the entropy: rounds count gamma^t.
                disc = [payoffs(game, pi, p) for p in policies]
                by_episode[i, j] = [d[0] for d in disc]
                by_episode_theirs[i, j] = [d[1] for d in disc]
        discounted = by_episode.mean(axis=2)
        out["ours"][eta], out["theirs"][eta] = ours.tolist(), theirs.tolist()
        out["discounted"][eta] = discounted.tolist()
        out["by_episode"][eta] = by_episode.tolist()
        out["by_episode_theirs"][eta] = by_episode_theirs.tolist()
        print(f"\neta {eta}, our payoff per round, {config['episodes']} episodes")
        show(config["rows"], config["columns"], ours)
        print("the same, discounted total of an episode (gamma as in training)")
        show(config["rows"], config["columns"], discounted)
    name = "results.json" if args.eta is None else f"results_eta{args.eta}.json"
    (folder / name).write_text(json.dumps(out, indent=2), encoding="utf-8")


def players_of(config: dict, seed: int) -> dict:
    """The config's players, with the settings that ``by_seed`` replaces for this seed."""
    changes = config.get("by_seed", {}).get(seed, {})
    if unknown := changes.keys() - config["players"].keys():
        raise ValueError(f"by_seed {seed} names players that do not exist: {unknown}")
    return {k: v | changes.get(k, {}) for k, v in config["players"].items()}


def assumed(config: dict, env, players: dict, args) -> dict:
    """The control: what the exact solver gets when it assumes one learner, for planning one
    update or the whole tournament, scored (discounted) against every column.

    The entry of the assumed column itself is "told who it faces"; the row of one fixed
    assumption is "not told". ``--start`` is where the climb begins, since the objective has
    several local optima, and ``--steps`` how long each climb may go on.
    """
    n = config["episodes"]

    def game_for(name: str):
        return learning_game(
            env, memory="last_count", gamma=config["gamma"], alpha=0.2, eta=args.eta,
            weights=np.full(n, 1 / n), opponent=players[name].table,
        )  # fmt: skip

    game = game_for(args.assume)
    first = 0.9 * TFT[game.last] + 0.05 if args.start == "tft" else None
    climb = {"seed": args.seed, "n_starts": 1, "tol": 1e-6}
    one = dataclasses.replace(game, weights=(0.0, 1.0))
    one = solve(one, iterations=args.steps[0], first=first, **climb)
    # From uniform, ten episodes at once is a hard climb, so it continues from one update.
    ten = solve(
        game,
        iterations=args.steps[1],
        first=one.pi if first is None else first,
        **climb,
    )
    out = {}
    for name, plan in (("one update", one), ("ten episodes", ten)):
        scores, by_episode, by_episode_theirs = {}, {}, {}
        for column in config["columns"]:
            other = game_for(column)
            policies, _ = opponents(other, plan.pi)
            disc = [payoffs(other, plan.pi, p) for p in policies]
            totals = [float(d[0]) for d in disc]
            by_episode[column], scores[column] = totals, float(np.mean(totals))
            by_episode_theirs[column] = [float(d[1]) for d in disc]
        out[name] = {
            "scores": scores,
            "by_episode": by_episode,
            "by_episode_theirs": by_episode_theirs,
            "objective": objective(game, plan.pi),
            "converged": plan.converged,
        }
        cells = " ".join(f"{v:6.2f}" for v in scores.values())
        print(f"assume {args.assume:8s} start {args.start:8s} {name:13s} {cells}")
    return out


def state_table(player, game, n_rounds: int) -> np.ndarray:
    """A player's policy in every state of ``game``: a shaper's own table, or a memory-1
    table read at the last joint move."""
    if player.states is not None:
        return player.states
    if player.table is None:
        raise ValueError(f"{player.name} has no policy table, so it cannot be a row")
    return np.asarray(player.table)[game.last]


def payoffs(game, pi: np.ndarray, pi2: np.ndarray) -> np.ndarray:
    """Both players' expected total payoff in one episode, without entropy."""
    values = backward(dataclasses.replace(game, alpha=0.0), pi, pi2)
    return values.v[0]


def show(rows, columns, table: np.ndarray) -> None:
    width = 13
    print(" " * width + "".join(f"{c:>{width}}" for c in (*columns, "average")))
    for name, row in zip(rows, table, strict=True):
        cells = "".join(f"{round(x, 2) + 0.0:>{width}.2f}" for x in (*row, row.mean()))
        print(f"{name:<{width}}{cells}")


if __name__ == "__main__":
    main()
