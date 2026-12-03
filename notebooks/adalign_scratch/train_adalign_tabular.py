"""Train tabular AdAlign from a config, print the final policies and save the run.

Run it from the repo root, with ``D=notebooks/adalign_assignment``:

    uv run python $D/train_adalign_tabular.py --config $D/adalign_tabular_ipd.yaml --seed 0

Saves every field of ``TrainResult`` and a copy of the config under
``outputs/adalign_assignment/<config name>/``. Running the same config and seed again
overwrites that run.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from adalign_tabular import AdAlignConfig, train

from sdi.envs import IteratedMatrixGame, prisoners_dilemma, stag_hunt

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs" / "adalign_assignment"
GAMES = {"prisoners_dilemma": prisoners_dilemma, "stag_hunt": stag_hunt}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tabular AdAlign.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    game = config["env"]
    stage = GAMES[game["game"]](**game["payoffs"])
    env = IteratedMatrixGame(stage, n_rounds=game["n_rounds"], noise=game["noise"])
    result = train(env, AdAlignConfig(**config["train"]), args.seed)

    # One column per observation, named by the player's (own, other) last actions.
    names = stage.action_names
    columns = ["START", *(f"{own}/{other}" for own in names for other in names)]
    print(f"P({names[0]} | own/other last action)")
    print(" " * 10 + "".join(f"{column:>11}" for column in columns))
    for i, pi in enumerate(result.policies[-1]):
        print(f"player {i}: " + "".join(f"{p:11.2f}" for p in pi[:, 0]))
    print("average payoff per round:", np.round(result.returns[-1], 2))

    out = OUTPUTS / args.config.stem / f"seed{args.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **asdict(result))
    out.with_suffix(".yaml").write_text(args.config.read_text())
    print("saved to", out)


if __name__ == "__main__":
    main()
