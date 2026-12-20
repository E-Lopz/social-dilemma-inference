"""Do the shapers still shape an opponent that learns from sampled episodes?

    uv run python scripts/sampled_learner_tournament.py --config configs/sampled_learner_tournament.yaml --seed 0 --kind reinforce --eta 1.0 --episodes 64

One run is one learner (kind, learning rate, episodes per update) against every row and
column, so different learners can run side by side. Prints our discounted total per episode
and our payoff per round, each over the first 10 batches and over the last 10 of the run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from learning_tournament import players_of, show, state_table

from sdi.evaluation.episode_learners import learn
from sdi.evaluation.players import make_players
from sdi.evaluation.tournament import match_seed
from sdi.inference.learning_game import learning_game
from sdi.training.experiment import make_env

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--kind", choices=["counting", "reinforce"], required=True)
    parser.add_argument("--eta", type=float, required=True)
    parser.add_argument("--episodes", type=int, required=True, help="per update")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((REPO / config["base"]).read_text(encoding="utf-8"))
    env = make_env(**base["env"], noise=base["noise"])
    needed = {*config["rows"], *config["columns"]}
    everyone = players_of(base, args.seed)
    chosen = {k: v for k, v in everyone.items() if k in needed}
    players = {p.name: p for p in make_players(env, chosen)}

    scores = np.zeros((6, len(config["rows"]), len(config["columns"])))
    for j, column in enumerate(config["columns"]):
        game = learning_game(
            env, memory="last_count", gamma=base["gamma"], alpha=1.0, eta=args.eta,
            opponent=players[column].table,
        )  # fmt: skip
        for i, name in enumerate(config["rows"]):
            run = learn(
                game, state_table(players[name], game, env.n_rounds), args.kind,
                episodes=args.episodes, updates=config["updates"],
                copies=config["copies"],
                rng=np.random.default_rng(match_seed(args.seed, name, column)),
            )  # fmt: skip
            early, late = run.discounted[:, :10], run.discounted[:, -10:]
            scores[0, i, j], scores[1, i, j] = early.mean(), late.mean()
            scores[2, i, j] = run.ours[:, :10].mean()
            scores[3, i, j] = run.ours[:, -10:].mean()
            for part, x in ((4, early), (5, late)):
                scores[part, i, j] = x.mean(axis=1).std(ddof=1) / np.sqrt(len(x))
    titles = ("discounted, first 10", "discounted, last 10", "per round, first 10",
              "per round, last 10")  # fmt: skip
    print(f"{args.kind}, eta {args.eta}, {args.episodes} episodes per update; largest "
          f"standard error of a discounted cell {scores[4:].max():.2f}")  # fmt: skip
    for title, table in zip(titles, scores, strict=False):
        print(title)
        show(config["rows"], config["columns"], table)
    folder = REPO / "outputs" / "sampled_learner_tournament" / args.config.stem
    folder = folder / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    out = {"rows": config["rows"], "columns": config["columns"]}
    out |= dict(zip((*titles, "sem first", "sem last"), scores.tolist(), strict=True))
    path = folder / f"{args.kind}_eta{args.eta}_n{args.episodes}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
