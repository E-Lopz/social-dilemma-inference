"""Do the exact agent and the network answer the shared model in the same way?

    uv run python scripts/compare_solvers.py --config configs/learned_shared.yaml \\
        --game prisoners_dilemma --noise 0.025 --player exact --seed 0

Plays one solver of the config's ``shared_model`` in games drawn from that model, and
scores it on the goal both were built for. ``--player`` is ``exact`` or the training seed
of a network of ``scripts/train_learned_planner.py``. One solver per call, so calls can run
at the same time; the same ``--seed`` gives every solver the same first draw of opponents.

With ``--against`` (a training seed) it also asks that network what it would do in every
situation the player meets, and records how far apart the two are: the difference in the
probability of defecting. In the Coin Game that is the probability of a move that gets us
closest to the partner's coin, on the steps where the coin is the partner's.

Saves one JSON file per call in
``outputs/shared_model/<config name>/<game>/<variant>/noise<rate>/``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from sdi.agents.learned_planner import load, soft_policy
from sdi.evaluation.learned import choose, model_world
from sdi.inference.behaviour_world import BehaviourWorld
from sdi.inference.shared_model import SharedModel

REPO = Path(__file__).resolve().parents[1]


class Network:
    """A trained network's policy, one step at a time."""

    def __init__(self, path: Path) -> None:
        self.network, settings = load(path)
        self.alpha = settings["alpha"]
        self.memory, self.t = None, 0

    def policy(self, inputs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            now = torch.as_tensor(inputs, dtype=torch.float32)[:, None]
            _, q, self.memory = self.network(now, self.t, self.memory)
        self.t += 1
        return soft_policy(q[:, 0].double(), self.alpha).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--game", help="which of the config's games, if it has several")
    parser.add_argument("--variant", default="base")
    parser.add_argument("--noise", type=float, required=True)
    parser.add_argument("--player", required=True, help="'exact' or a training seed")
    parser.add_argument("--against", type=int, help="a training seed to compare with")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = choose(config, args.variant, args.game)
    world = model_world({**config, "depth": args.depth}, args.noise)
    names = list(SharedModel.load(REPO / config["shared_model"]).types)
    trained = REPO / "outputs/learned_planner" / args.config.stem
    trained = trained / (args.game or "") / args.variant
    trained = trained / f"noise{args.noise:g}"
    board = isinstance(world, BehaviourWorld)

    def network(seed: int | str) -> Network:
        return Network(trained / f"seed{seed}" / "model.pt")

    player = None if args.player == "exact" else network(args.player)
    other = None if args.against is None else network(args.against)
    n, rng = args.games, np.random.default_rng(args.seed)
    state = world.reset(n, rng)
    games, rows = np.arange(n), []

    for _ in range(world.env.n_rounds):
        inputs = world.encode(state)
        if player is not None:
            policy = player.policy(inputs)
        elif board:
            b = world.planner.policy(world.memory, world.shown)
            tables = world.agent.tables[:, state]  # [behaviour, game, move]
            policy = np.einsum("gb,bgm->gm", b, tables)
        else:
            policy = world.planner.policy(world.memory, state)
        if board:
            cooperate, defect = world.agent.tables[:, state]
            choice = np.any(cooperate != defect, axis=1)
            selfish = defect > 0
        else:
            choice = np.ones(n, dtype=bool)
            selfish = np.tile([False, True], (n, 1))
        defects = np.where(selfish, policy, 0).sum(axis=1)
        gap = np.full(n, np.nan)
        if other is not None:
            q = np.where(selfish, other.policy(inputs), 0).sum(axis=1)
            gap = np.where(choice, np.abs(defects - q), np.nan)
        kind = world.kind.copy()
        draws = rng.random((n, 1))
        moves = (draws > policy.cumsum(axis=1)[:, :-1]).sum(axis=1)
        state, goal, own = world.step(moves)
        if board:
            partner = world.rewards[:, 1]
        else:
            x0, x1 = np.divmod(state - 1, 2)
            partner = world.env.stage.payoffs[1][x0, x1]
        defects = np.where(choice, defects, np.nan)
        rows.append(np.stack([goal, own, partner, defects, gap, kind[games]]))

    goal, own, partner, defects, gap, kind = np.stack(rows, axis=2)  # [game, round]

    def summary(mask: np.ndarray) -> dict:
        out = {"steps": int(mask.sum()), "goal": goal[mask].mean()}
        out |= {"own": own[mask].mean(), "partner": partner[mask].mean()}
        out["defects"] = np.nanmean(defects[mask])
        if other is not None:
            g = gap[mask]
            out["gap"] = np.nanmean(g)
            out["opposite"] = (g[~np.isnan(g)] > 0.5).mean()
        return {k: float(v) for k, v in out.items()}

    per_game = goal.mean(axis=1)
    result = {
        "player": args.player,
        "against": args.against,
        "games": n,
        "seed": args.seed,
        "goal_sem": float(per_game.std(ddof=1) / np.sqrt(n)),
        "all": summary(np.ones_like(kind, dtype=bool)),
        "types": {
            m: summary(kind == k) for k, m in enumerate(names) if (kind == k).any()
        },
    }
    label = args.player if player else f"exact-depth{args.depth}"
    label += "" if args.against is None else f"-against{args.against}"
    out = REPO / "outputs/shared_model" / args.config.stem / (args.game or "")
    out = out / args.variant / f"noise{args.noise:g}"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        args.player,
        "goal",
        round(result["all"]["goal"], 3),
        "+-",
        round(result["goal_sem"], 3),
    )
    for name, row in {"all": result["all"], **result["types"]}.items():
        print(f"  {name:18}", {k: round(v, 3) for k, v in row.items()})


if __name__ == "__main__":
    main()
