"""Score a saved Melting Pot agent with the Advantage Alignment authors' evaluation code.

Their ``evaluation.py`` ``main()`` cannot be used from here: it reads the checkpoint from a
folder hardcoded to their cluster (``/home/mila/j/juan.duque/...``) and writes
``evaluation_results.txt`` into the working directory. So we import the two functions it is
made of, ``evaluate_agents_on_scenario`` and ``normalize``, and do what ``main()`` does:
play the trained agent as every focal player of each scenario of the substrate, then
normalise the focal per-capita return with ``data/melting_pot_2_scenario_results.feather``
(Melting Pot 2.0 baseline results, min-max per scenario).

One difference, on purpose. Their ``evaluate_agents_on_scenario(num_repeats=100)`` returns
the return of the LAST repeat only (``trajectory`` is overwritten in its loop, then used
after it), so "evaluated 100 times" would be 1 episode. We call it once per repeat and
average the returns ourselves.

Their ``train.py`` saves ``agent.state_dict()`` (keys ``actor.*``, ``critic.*``, ...), while
their ``evaluation.py`` and their resume code read ``["actor_state_dict"]``, which that file
does not have; we load the layout that is there.

Imports of Melting Pot, torch and their modules happen inside ``evaluate``, so this module
loads on Windows (where only the pure helpers can run).
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from pathlib import Path

from sdi.training.meltingpot_adalign import (
    BASE_CONFIG,
    SUBMODULE,
    latest_checkpoint,
    load_config,
    run_dirs,
    train_overrides,
)


def scenario_order(names: list[str]) -> list[str]:
    """Scenarios sorted by their trailing number, as their ``train.py`` does."""
    return sorted(names, key=lambda x: int(x.split("_")[-1]))


def summarise(returns: list[float]) -> dict[str, float]:
    return {
        "n": len(returns),
        "mean_return": statistics.fmean(returns),
        "std_return": statistics.stdev(returns) if len(returns) > 1 else 0.0,
    }


def write_table(rows: list[dict], out_dir: Path) -> Path:
    """Write ``normalized_scores.csv`` and ``normalized_scores.md`` under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["scenario", "n_focal", "repeats", "mean_return", "std_return", "normalized"]
    with open(out_dir / "normalized_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({c: r[c] for c in cols} for r in rows)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    if rows:
        mean = statistics.fmean(r["normalized"] for r in rows)
        lines.append(f"\nMean normalized return over {len(rows)} scenarios: {mean:.4f}")
    (out_dir / "normalized_scores.md").write_text("\n".join(lines) + "\n")
    return out_dir / "normalized_scores.csv"


def evaluate(
    mode: str,
    seed: int,
    tag: str | None = None,
    checkpoint: Path | None = None,
    repeats: int | None = None,
    scenarios: list[str] | None = None,
    device: str | None = None,
    extra: list[str] = (),
    root: Path | None = None,
) -> Path:
    """Evaluate a checkpoint on the substrate's scenarios; return the csv path."""
    cfg = load_config()
    kwargs = {"root": root} if root else {}
    dirs = run_dirs(tag or mode, seed, **kwargs)
    ckpt = Path(checkpoint) if checkpoint else latest_checkpoint(dirs["checkpoints"])
    repeats = repeats or cfg["evaluation"]["repeats"]

    # Their modules import each other by bare name and read data/ by relative path.
    sys.path.insert(0, str(SUBMODULE))
    os.chdir(SUBMODULE)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True

    import torch
    from evaluation import evaluate_agents_on_scenario, normalize  # their module
    from hydra import compose, initialize_config_dir
    from meltingpot import scenario as scene
    from omegaconf import OmegaConf
    from utils import instantiate_agent, seed_all  # their module

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    overrides = train_overrides(cfg, mode, seed, dirs, device, extra)
    with initialize_config_dir(str(SUBMODULE / "configs"), version_base="1.3"):
        main_cfg = compose(config_name=BASE_CONFIG, overrides=overrides)

    seed_all(seed)
    agent = instantiate_agent(main_cfg)
    state = torch.load(ckpt, map_location=torch.device(main_cfg["device"]))
    if "actor_state_dict" in state:  # the layout their evaluation.py expects
        agent.actor.load_state_dict(state["actor_state_dict"])
    else:  # what their train.py saves: agent.state_dict(), keys "actor.*", "critic.*", ...
        agent.load_state_dict(state)
    print(f"loaded {ckpt}", flush=True)

    substrate = cfg["substrate"]
    names = scenario_order(scene._scenarios_by_substrate()[substrate])
    if scenarios:
        names = [n for n in names if n in scenarios]
        if not names:
            raise ValueError(f"none of {scenarios} is a scenario of {substrate}")

    rows, raw = [], {}
    for name in names:
        n_focal = len(scene.build_from_config(scene.get_config(name)).action_spec())
        agents = [agent] * n_focal
        returns = []
        for r in range(repeats):
            info = evaluate_agents_on_scenario(
                agents,
                name,
                num_frames=-1,
                cxt_len=main_cfg["max_cxt_len"],
                num_repeats=1,
                run_until_done=True,
                max_env_steps=main_cfg["env"]["max_env_steps"],
            )
            returns.append(info[name]["avg_return"].item())
            print(
                f"{name} repeat {r + 1}/{repeats}: return {returns[-1]:.3f}", flush=True
            )
        stats = summarise(returns)
        row = {
            "scenario": name,
            "n_focal": n_focal,
            "repeats": repeats,
            "mean_return": stats["mean_return"],
            "std_return": stats["std_return"],
            "normalized": float(normalize(name, stats["mean_return"])),
        }
        rows.append(row)
        raw[name] = returns
        print(row, flush=True)

    csv_path = write_table(rows, dirs["eval"])
    (dirs["eval"] / "raw_returns.json").write_text(
        json.dumps({"checkpoint": str(ckpt), "returns": raw}, indent=1)
    )
    return csv_path
