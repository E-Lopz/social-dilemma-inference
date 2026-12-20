"""The sdi-agent with exact gradients on the IPD, for several weights beta.

Two memory-1 players start from uniform policies and climb one of the learning game's
objectives together, with weight beta on what the other learns (``train_exact_sdi`` in
``sdi/training/sdi_agent.py``). Each row has player 0's policy at the end and what both
get. The last columns are player 0's value now, and after its opponent's next update: to
first order, and exactly. Where those two differ, beta is large for the first-order
objective.

uv run python scripts/learning_game_ipd.py --config configs/learning_game_ipd.yaml

The computation is exact and deterministic, so it takes no seed. All rows are printed and
saved to ``outputs/learning_game_ipd/<config name>/results.csv``.
"""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path

import torch
import yaml

from sdi.inference.learning_game import LearningGame
from sdi.training.experiment import OUTPUTS, make_env
from sdi.training.sdi_agent import train_exact_sdi

OBJECTIVES = {
    "first_order": lambda beta: partial(LearningGame.first_order, beta=beta),
    "look_ahead": lambda beta: partial(LearningGame.look_ahead, eta=beta),
}
COOPERATE = 0


def row(env, objective: str, beta: float, config: dict) -> dict:
    """Train two players and measure the result."""
    games = [LearningGame(env, i, config["gamma"], config["alpha"]) for i in range(2)]
    shape = (env.n_states, env.n_actions)
    tables = [
        torch.zeros(shape, dtype=torch.float64, requires_grad=True) for _ in range(2)
    ]
    climb = OBJECTIVES[objective](beta)
    train_exact_sdi(games, tables, climb, config["lr"], config["iterations"])

    with torch.no_grad():
        policies = [table.softmax(dim=-1).numpy() for table in tables]
        returns = env.expected_returns(*policies)
        pair = games[0].memory_one(tables[0], 0), games[0].memory_one(tables[1], 1)
        names = ["p_c_first", "p_c_CC", "p_c_CD", "p_c_DC", "p_c_DD"]
        return {
            "objective": objective,
            "beta": beta,
            **dict(zip(names, policies[0][:, COOPERATE], strict=True)),
            "payoff0": returns[0] / env.n_rounds,
            "payoff1": returns[1] / env.n_rounds,
            "value": games[0].value(*pair).item(),
            "first_order": games[0].first_order(*pair, beta).item(),
            "look_ahead": games[0].look_ahead(*pair, beta).item(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())

    env = make_env(**config["env"])
    rows = []
    for objective, beta in product(config["objectives"], config["betas"]):
        rows.append(row(env, objective, beta, config))
        if len(rows) == 1:
            print("  ".join(name.rjust(11) for name in rows[0]))
        cells = [x if isinstance(x, str) else f"{x:.3f}" for x in rows[-1].values()]
        print("  ".join(cell.rjust(11) for cell in cells), flush=True)

    out = OUTPUTS / "learning_game_ipd" / args.config.stem
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nsaved to", out / "results.csv")
