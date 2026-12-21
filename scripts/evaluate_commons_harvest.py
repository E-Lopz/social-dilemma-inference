"""Evaluate agents that ``scripts/commons_harvest.py`` trained.

    python scripts/evaluate_commons_harvest.py --adalign PATH --seed 0 --out OUT \
        --runs outputs/commons_harvest/sdi_seed0 outputs/commons_harvest/sdi_seed1

For every run it plays ``--episodes`` episodes of each test scenario and of self-play with
the last checkpoint, or with that of ``--step``. ``sdi/evaluation/commons_harvest.py`` says
what they are. It writes ``OUT/RUN_stepN.json`` with every episode and the averages, and
logs both to W&B. It runs on CPUs and needs AdAlign's dependencies, as training does.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
import yaml

from sdi.evaluation.commons_harvest import SCENARIOS, SELF_PLAY, normalised, play_many


def checkpoint_of(run: Path, step: int | None) -> tuple[int, Path]:
    """The step and the file of a run's last checkpoint, or of the one at ``step``."""
    found = {
        int(path.parent.name.removeprefix("step_")): path
        for path in run.glob("checkpoint/*/step_*/agent.pt")
    }
    step = max(found) if step is None else step
    return step, found[step].resolve()


def averages(episodes: list[dict], baselines: pd.DataFrame) -> dict[str, float]:
    """The mean of every number, with its standard error over the episodes."""
    result = {}
    for kind in (*SCENARIOS, SELF_PLAY):
        chosen = [episode for episode in episodes if episode["kind"] == kind]
        for key, example in chosen[0].items():
            if key == "seed" or not isinstance(example, int | float):
                continue
            values = np.array([episode[key] for episode in chosen], dtype=float)
            n = int(np.isfinite(values).sum())
            result[f"{kind}/{key}"] = float(np.nanmean(values))
            result[f"{kind}/{key}_se"] = float(np.nanstd(values, ddof=1) / math.sqrt(n))
        if kind != SELF_PLAY:
            score = normalised(result[f"{kind}/return"], kind, baselines)
            result |= {f"{kind}/score_{key}": value for key, value in score.items()}
    for scale in ("paper", "exploiter"):
        scores = [result[f"{kind}/score_{scale}"] for kind in SCENARIOS]
        result[f"score_{scale}"] = float(np.mean(scores))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adalign", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=int, help="default: the last checkpoint")
    parser.add_argument("--episodes", type=int, default=100, help="of each kind")
    parser.add_argument("--workers", type=int, default=8)
    args, extra = parser.parse_known_args()
    adalign, out = args.adalign.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    table = adalign / "data/melting_pot_2_scenario_results.feather"
    baselines = pd.read_feather(table).reset_index()

    for run in args.runs:
        about = yaml.safe_load((run / "run.yaml").read_text())
        step, checkpoint = checkpoint_of(run, args.step)
        overrides = [x for x in about.pop("overrides") if not x.startswith("--")]
        jobs = [
            (str(checkpoint), kind, args.seed + episode)
            for episode in range(args.episodes)
            for kind in (*SCENARIOS, SELF_PLAY)
        ]
        episodes = play_many(
            adalign, [*overrides, "device=cpu", *extra], jobs, args.workers
        )
        result = {"run": run.name, "step": step, "about": about}
        result |= {"averages": averages(episodes, baselines), "episodes": episodes}
        name = f"{run.name}_step{step}"
        (out / f"{name}.json").write_text(json.dumps(result))
        print(name, json.dumps(result["averages"], indent=1), flush=True)

        wandb.init(
            project="commons-harvest",
            name=f"{name}_eval",
            group=about["name"],
            job_type="eval",
            tags=[about["method"]],
            config=about | {"step": step, "episodes": args.episodes},
            dir=out,
            reinit=True,
        )
        wandb.summary.update(result["averages"])
        columns = [
            k for k, v in episodes[0].items() if isinstance(v, int | float | str)
        ]
        rows = [[episode[column] for column in columns] for episode in episodes]
        wandb.log({"episodes": wandb.Table(columns=columns, data=rows)})
        wandb.finish()


if __name__ == "__main__":
    main()
