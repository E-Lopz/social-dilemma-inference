"""Run the Advantage Alignment authors' Melting Pot training from this repo.

Their ``train.py`` (``third_party/advantage-alignment``, pinned) runs unchanged, as a
subprocess started inside their folder: it reads ``configs/`` and ``data/`` by relative
path. We only build the Hydra override list: the paper's settings from
``configs/meltingpot_adalign.yaml``, the loss mode, the seed, and every output directory
under ``outputs/adalign_mp/<tag>/seed<seed>/``.

This module imports only the standard library and PyYAML, so it also runs where Melting
Pot is not installed (Windows) and can be tested there.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBMODULE = ROOT / "third_party" / "advantage-alignment"
CONFIG = ROOT / "configs" / "meltingpot_adalign.yaml"
# Their base config for the directory-free version of their yaml.
BASE_CONFIG = "meltingpot_new"


def load_config(path: Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_dirs(tag: str, seed: int, root: Path = ROOT) -> dict[str, Path]:
    """Every directory a run writes to; nothing goes into the submodule."""
    base = root / "outputs" / "adalign_mp" / tag / f"seed{seed}"
    return {
        "base": base,
        "wandb": base / "wandb",
        "memmap": base / "memmap",
        "hydra": base / "hydra",
        "videos": base / "videos",
        "checkpoints": base / "checkpoints",
        "eval": base / "eval",
    }


def _fmt(value) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def train_overrides(
    cfg: dict,
    mode: str,
    seed: int,
    dirs: dict[str, Path],
    device: str | None = None,
    extra: list[str] = (),
) -> list[str]:
    """Hydra overrides for their ``train.py``, in the order they are applied.

    Later ones win: paper settings, then the mode, then our run settings, then ``extra``
    (the caller's own overrides, which beat everything).
    """
    if mode not in cfg["modes"]:
        raise ValueError(f"unknown mode {mode!r}, choose from {sorted(cfg['modes'])}")
    out = [f"{k}={_fmt(v)}" for k, v in cfg["overrides"].items()]
    out += [f"{k}={_fmt(v)}" for k, v in cfg["modes"][mode].items()]
    out += [
        f"wandb={cfg['run']['wandb']}",
        f"device={device or cfg['run']['device']}",
        f"seed={seed}",
        f"env.scenario={cfg['substrate']}",
        f"wandb_dir_arg={dirs['wandb']}",
        f"memmap_dir_arg={dirs['memmap']}",
        f"hydra_run_dir_arg={dirs['hydra']}",
        f"video_dir_arg={dirs['videos']}",
        f"checkpoint_dir_arg={dirs['checkpoints']}",
    ]
    return out + list(extra)


def latest_checkpoint(checkpoint_dir: Path) -> Path:
    """The ``agent.pt`` of the highest step of the most recent run under ``checkpoint_dir``.

    Their ``train.py`` saves to ``<checkpoint_dir>/<wandb run id>/step_<n>/agent.pt``; with
    wandb disabled the run id is random, so a seed folder can hold several runs.
    """
    runs = [
        d for d in Path(checkpoint_dir).glob("*") if list(d.glob("step_*/agent.pt"))
    ]
    if not runs:
        raise FileNotFoundError(f"no <run>/step_*/agent.pt under {checkpoint_dir}")
    run = max(runs, key=lambda d: d.stat().st_mtime_ns)
    return max(
        run.glob("step_*/agent.pt"), key=lambda a: int(a.parent.name.split("_")[1])
    )


def run_train(
    mode: str,
    seed: int,
    tag: str | None = None,
    device: str | None = None,
    extra: list[str] = (),
    root: Path = ROOT,
) -> int:
    """Start their ``train.py`` with our overrides. Returns its exit code."""
    cfg = load_config()
    dirs = run_dirs(tag or mode, seed, root)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    # Their train.py wants every directory to exist already (README, "Usage").
    cmd = [
        sys.executable,
        "-u",
        "train.py",
        f"--config-name={BASE_CONFIG}",
        *train_overrides(cfg, mode, seed, dirs, device, extra),
    ]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", WANDB_MODE="disabled")
    print("running in", SUBMODULE, ":", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=SUBMODULE, env=env)
