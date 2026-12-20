"""Score a saved Melting Pot agent with the Advantage Alignment authors' evaluation code.

Their ``evaluation.py`` ``main()`` cannot be used from here: it reads the checkpoint from a
folder hardcoded to their cluster (``/home/mila/j/juan.duque/...``) and writes
``evaluation_results.txt`` into the working directory. So we import the two functions it is
made of, ``evaluate_agents_on_scenario`` and ``normalize``, and do what ``main()`` does:
play the trained agent as every focal player of each scenario of the substrate, then
normalise the focal per-capita return with ``data/melting_pot_2_scenario_results.feather``
(Melting Pot 2.0 baseline results).

Two normalisations are written, both from that file, for each scenario:

* ``normalized_their``: their ``normalize``, (x - min) / (max - min) over ALL rows of the
  scenario. The min is the random agent's row, but the max is the best row of any
  baseline (acb_prosocial: 11.55 on ``_0``, 12.90 on ``_1``), not the exploiter.
* ``normalized_exploiter``: the scale of the paper's Fig. 4 caption, (x - random) /
  (exploiter - random), where the exploiter is the feather's ``exploiter`` row (10.67 on
  ``_0``, 10.24 on ``_1``).

One difference from their code, on purpose. Their ``evaluate_agents_on_scenario(
num_repeats=100)`` returns the return of the LAST repeat only (``trajectory`` is
overwritten in its loop, then used after it), and the repeats reuse one episode (the env
is reset once). We call it once per repeat, so each repeat is a fresh episode, and average
the returns ourselves.

Quirks of their evaluation that we keep, because the paper's numbers come from it: episodes
are cut after about 1005 frames (the loop stops once more than ``max_env_steps`` steps are
played, in chunks of 15) while the substrate runs 1000 to 5000; about 1 in 15 rewards is
dropped per 15-step chunk (the reward of the last step of a chunk is only recorded at the
start of the next one); an episode that ends in the middle of a chunk is padded with
``torch.ones`` in their trajectory buffer, which can inflate its return.

Their ``train.py`` saves ``agent.state_dict()`` (keys ``actor.*``, ``critic.*``, ...), while
their ``evaluation.py`` and their resume code read ``["actor_state_dict"]``, which that file
does not have; we load the layout that is there (and the other, if present).

Imports of Melting Pot, torch and their modules happen inside ``evaluate``, so this module
loads on Windows (where only the pure helpers can run).
"""

from __future__ import annotations

import csv
import json
import math
import os
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from sdi.training.meltingpot_adalign import (
    BASE_CONFIG,
    DEFAULT_PROFILE,
    DEFAULT_TAG,
    SUBMODULE,
    checkpoint_step,
    latest_checkpoint,
    load_config,
    read_launch,
    run_dirs,
    train_overrides,
)

COLUMNS = [
    "scenario",
    "n_focal",
    "repeats",
    "mean_return",
    "std_return",
    "normalized_their",
    "normalized_exploiter",
]


def scenario_order(names: list[str]) -> list[str]:
    """Scenarios sorted by their trailing number, as their ``train.py`` does."""
    return sorted(names, key=lambda x: int(x.split("_")[-1]))


def summarise(returns: list[float]) -> dict[str, float]:
    return {
        "n": len(returns),
        "mean_return": statistics.fmean(returns),
        "std_return": statistics.stdev(returns) if len(returns) > 1 else 0.0,
    }


def score_scales(baselines: Sequence[tuple[str, float]]) -> dict[str, float]:
    """The two scales of one scenario from its (agent name, return) rows in the feather.

    ``min`` and ``max`` are the ones their ``normalize`` uses (over all rows); ``random``
    and ``exploiter`` are the rows of those agents.
    """
    values = [v for _, v in baselines]
    named = {name: v for name, v in baselines}
    return {
        "min": min(values),
        "max": max(values),
        "random": named["random"],
        "exploiter": named["exploiter"],
    }


def normalize_exploiter(value: float, scales: dict[str, float]) -> float:
    """Fig. 4's scale: 0 is the random agent, 1 the exploiter."""
    return (value - scales["random"]) / (scales["exploiter"] - scales["random"])


def seed_summary(scores: dict[int, float]) -> dict:
    """Best seed, and the mean and standard error over seeds, of one score per seed."""
    values = list(scores.values())
    n = len(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    best = max(scores, key=lambda s: scores[s])
    return {
        "best_seed": best,
        "best": scores[best],
        "mean": statistics.fmean(values),
        "se": sd / math.sqrt(n) if n > 1 else 0.0,
        "n": n,
    }


def write_table(rows: list[dict], out_dir: Path, meta: dict | None = None) -> Path:
    """Write ``normalized_scores.csv`` and ``.md`` under ``out_dir``.

    ``meta`` (checkpoint, step, mode, seed, ...) goes into every csv row and the md header.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = meta or {}
    cols = COLUMNS + list(meta)
    with open(out_dir / "normalized_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({**r, **meta} for r in rows)
    lines = [f"- {k}: {v}" for k, v in meta.items()] + [""]
    lines += ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        cells = [
            f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in COLUMNS
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if rows:
        for key in ("normalized_their", "normalized_exploiter"):
            mean = statistics.fmean(r[key] for r in rows)
            lines.append(f"\nMean {key} over {len(rows)} scenarios: {mean:.4f}")
    (out_dir / "normalized_scores.md").write_text("\n".join(lines) + "\n")
    return out_dir / "normalized_scores.csv"


def write_summary(
    mode: str, per_seed: dict[int, dict], out_dir: Path, note: str = ""
) -> dict:
    """Per-seed table, the best seed, and mean and standard error over seeds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        key: seed_summary({s: v[key] for s, v in per_seed.items()})
        for key in ("normalized_their", "normalized_exploiter")
    }
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "step", "normalized_their", "normalized_exploiter"])
        for s, v in sorted(per_seed.items()):
            w.writerow([s, v["step"], v["normalized_their"], v["normalized_exploiter"]])
    lines = [
        f"Mode {mode}: mean over the scenarios, of each seed's final checkpoint.",
        "",
        "| seed | step | normalized_their | normalized_exploiter |",
        "|---|---|---|---|",
    ]
    for s, v in sorted(per_seed.items()):
        lines.append(
            f"| {s} | {v['step']} | {v['normalized_their']:.4f} "
            f"| {v['normalized_exploiter']:.4f} |"
        )
    for key, sm in summary.items():
        lines.append(
            f"\n{key}: best seed {sm['best_seed']} = {sm['best']:.4f} (the paper's "
            f"protocol: best of {sm['n']}, optimistic); mean {sm['mean']:.4f} +- "
            f"{sm['se']:.4f} (standard error over {sm['n']} seeds, the honest number)."
        )
    if note:
        lines.append("\n" + note)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def resolve_checkpoint(
    checkpoint: Path | None, checkpoint_dir: Path, run_id: str | None = None
) -> Path:
    """An absolute path to the agent.pt to score.

    A given path is resolved here, before ``evaluate`` changes directory into the
    submodule, where a relative one would point to the wrong place.
    """
    if checkpoint:
        return Path(checkpoint).resolve()
    return latest_checkpoint(checkpoint_dir, run_id)


def load_agent_state(agent, state: dict) -> None:
    """Load a saved checkpoint into ``agent``, in either layout.

    Their ``evaluation.py`` expects ``{"actor_state_dict": ...}``; their ``train.py`` saves
    ``agent.state_dict()`` (keys ``actor.*``, ``critic.*``, ...).
    """
    if "actor_state_dict" in state:
        agent.actor.load_state_dict(state["actor_state_dict"])
    else:
        agent.load_state_dict(state)


def evaluate(
    mode: str,
    seed: int,
    tag: str | None = None,
    checkpoint: Path | None = None,
    repeats: int | None = None,
    scenarios: Sequence[str] | None = None,
    device: str | None = None,
    extra: Sequence[str] = (),
    root: Path | None = None,
    run_id: str | None = None,
) -> tuple[Path, list[dict], dict]:
    """Evaluate a checkpoint on the substrate's scenarios.

    Returns the csv path, the rows, and the metadata written with them.
    """
    cfg = load_config()
    kwargs = {"root": root} if root else {}
    dirs = run_dirs(tag or DEFAULT_TAG, mode, seed, **kwargs)
    launch = read_launch(dirs["base"])
    if launch and launch["mode"] != mode:
        raise ValueError(f"{dirs['base']} was launched with mode {launch['mode']}")
    profile = launch["profile"] if launch else DEFAULT_PROFILE
    ckpt = resolve_checkpoint(checkpoint, dirs["checkpoints"], run_id)
    repeats = repeats or cfg["evaluation"]["repeats"]

    # Their modules import each other by bare name and read data/ by relative path.
    sys.path.insert(0, str(SUBMODULE))
    os.chdir(SUBMODULE)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True

    import pandas as pd
    import torch
    from evaluation import evaluate_agents_on_scenario, normalize  # their module
    from hydra import compose, initialize_config_dir
    from meltingpot import scenario as scene
    from omegaconf import OmegaConf
    from utils import instantiate_agent, seed_all  # their module

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    overrides = train_overrides(cfg, mode, seed, dirs, device, extra, profile)
    with initialize_config_dir(str(SUBMODULE / "configs"), version_base="1.3"):
        main_cfg = compose(config_name=BASE_CONFIG, overrides=overrides)

    seed_all(seed)
    agent = instantiate_agent(main_cfg)
    state = torch.load(ckpt, map_location=torch.device(main_cfg["device"]))
    load_agent_state(agent, state)
    print(f"loaded {ckpt}", flush=True)

    feather = pd.read_feather(
        "data/melting_pot_2_scenario_results.feather"
    ).reset_index()
    substrate = cfg["substrate"]
    names = scenario_order(scene._scenarios_by_substrate()[substrate])
    if scenarios:
        names = [n for n in names if n in scenarios]
        if not names:
            raise ValueError(f"none of {list(scenarios)} is a scenario of {substrate}")

    rows, raw = [], {}
    for name in names:
        n_focal = int(sum(scene.get_config(name).is_focal))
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
        sub = feather[feather["scenario"] == name]
        scales = score_scales(
            list(zip(sub["mapla"], sub["focal_per_capita_return"], strict=True))
        )
        row = {
            "scenario": name,
            "n_focal": n_focal,
            "repeats": repeats,
            "mean_return": stats["mean_return"],
            "std_return": stats["std_return"],
            "normalized_their": float(normalize(name, stats["mean_return"])),
            "normalized_exploiter": normalize_exploiter(stats["mean_return"], scales),
        }
        rows.append(row)
        raw[name] = returns
        print(row, flush=True)

    meta = {
        "mode": mode,
        "seed": seed,
        "step": checkpoint_step(ckpt),
        "checkpoint": str(ckpt),
    }
    csv_path = write_table(rows, dirs["eval"], meta)
    (dirs["eval"] / "raw_returns.json").write_text(
        json.dumps({**meta, "returns": raw}, indent=1)
    )
    return csv_path, rows, meta


def select(
    mode: str,
    seeds: Sequence[int],
    tag: str | None = None,
    repeats: int | None = None,
    scenarios: Sequence[str] | None = None,
    device: str | None = None,
    extra: Sequence[str] = (),
    root: Path | None = None,
) -> dict:
    """Evaluate every seed's final checkpoint, with one rule for every method.

    Score of a seed: the mean over the scenarios of its normalized return (both scales are
    reported; the best seed is picked by ``normalized_their``, the scale of their code).
    Writes ``summary.csv``, ``.md`` and ``.json`` next to the seed folders.
    """
    per_seed = {}
    for seed in seeds:
        _, rows, meta = evaluate(
            mode, seed, tag, None, repeats, scenarios, device, extra, root
        )
        per_seed[seed] = {
            "step": meta["step"],
            "normalized_their": statistics.fmean(r["normalized_their"] for r in rows),
            "normalized_exploiter": statistics.fmean(
                r["normalized_exploiter"] for r in rows
            ),
        }
    kwargs = {"root": root} if root else {}
    out_dir = run_dirs(tag or DEFAULT_TAG, mode, seeds[0], **kwargs)["base"].parent
    return write_summary(
        mode,
        per_seed,
        out_dir,
        "Best of N is the paper's protocol (Fig. 4: best of 10 seeds, evaluated 100 times)"
        " and is optimistic; compare methods by the mean and its standard error.",
    )
