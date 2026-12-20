"""Run a ``compare_designs.py`` config on many cores, one match per task.

    uv run python scripts/run_study.py --config configs/study_types_ipd.yaml --jobs 14

Same matches, seeds and saved files as ``compare_designs.py --noise N --candidate C``
(one ``results_noise<N>_<C>.json`` per rate and candidate), so ``compare_designs.py
--report`` and ``plot_round_robin.py`` read them. A file that exists is skipped, so a
run can be stopped and started again, and a config can grow.
"""

import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from sdi.evaluation.compare import _seed
from sdi.evaluation.players import make_players
from sdi.training.experiment import make_env
from sdi.training.rollout import play

REPO = Path(__file__).resolve().parents[1]
_CONFIG: dict = {}
_PLAYERS: dict = {}


def _start(config: dict) -> None:
    _CONFIG.update(config)


def _match(task: tuple[float, int, str, str]) -> tuple:
    """One candidate against one opponent, at one rate and seed."""
    noise, seed, c, o = task
    if noise not in _PLAYERS:  # built once per process and rate
        env = make_env(**_CONFIG["env"], noise=noise)
        _PLAYERS[noise] = (
            env,
            {p.name: p for p in make_players(env, _CONFIG["players"])},
        )
    env, players = _PLAYERS[noise]
    rng = np.random.default_rng(_seed(seed, noise, c, o))
    agents = [players[c].make(), players[o].make()]
    rewards = play(env, agents, _CONFIG["n_games"], rng).rewards
    return task, rewards.mean(axis=(0, 1)).tolist()


def file_name(noise: float, candidate: str) -> str:
    tag = re.sub(r"[^\w.+-]", "_", candidate)  # safe on Windows
    return f"results_noise{noise:g}_{tag}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=REPO / "outputs" / "compare_designs"
    )
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--candidate", action="append", help="only these candidates")
    parser.add_argument("--noise", type=float, action="append", help="only these rates")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = args.out / args.config.stem
    out.mkdir(parents=True, exist_ok=True)
    candidates = args.candidate or config["candidates"]
    rates = args.noise or config["noise"]
    opponents = list(dict.fromkeys(o for g in config["groups"].values() for o in g))
    seeds = config["seeds"]
    todo = [
        (noise, c)
        for noise in rates
        for c in candidates
        if not (out / file_name(noise, c)).exists()
    ]
    tasks = [(n, s, c, o) for n, c in todo for s in seeds for o in opponents]
    cells: dict[tuple, dict] = {key: {} for key in todo}
    with Pool(args.jobs, initializer=_start, initargs=(config,)) as pool:
        for (noise, seed, c, o), pair in pool.imap_unordered(_match, tasks):
            done = cells[(noise, c)]
            done[(seed, o)] = pair
            if len(done) < len(seeds) * len(opponents):
                continue
            both = np.array([[done[(s, o)] for o in opponents] for s in seeds])
            saved = {
                "config": {**config, "candidates": [c]},
                "results": {
                    str(noise): {
                        "candidates": [c],
                        "opponents": opponents,
                        "seeds": seeds,
                        "payoffs": both[:, None, :, 0].tolist(),
                        "theirs": both[:, None, :, 1].tolist(),
                    }
                },
            }
            (out / file_name(noise, c)).write_text(json.dumps(saved, indent=2) + "\n")
            print(f"noise {noise:g} {c}: {both[..., 0].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
