"""Run the Advantage Alignment authors' Melting Pot training from this repo.

Their ``train.py`` (``third_party/advantage-alignment``, pinned) runs unchanged, as a
subprocess started inside their folder: it reads ``configs/`` and ``data/`` by relative
path. We only build the Hydra override list: the paper's settings from
``configs/meltingpot_adalign.yaml``, the loss mode, the seed, and every output directory
under ``outputs/adalign_mp/<tag>/<mode>/seed<seed>/``.

This module imports only the standard library and PyYAML, so it also runs where Melting
Pot is not installed (Windows) and can be tested there.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBMODULE = ROOT / "third_party" / "advantage-alignment"
CONFIG = ROOT / "configs" / "meltingpot_adalign.yaml"
BASE_CONFIG = "meltingpot_new"  # their yaml with the directories as arguments
DEFAULT_TAG = "main"
DEFAULT_PROFILE = "paper"


def load_config(path: Path = CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_dirs(tag: str, mode: str, seed: int, root: Path = ROOT) -> dict[str, Path]:
    """Every directory a run writes to; nothing goes into the submodule.

    The mode is in the path, so a PPO checkpoint cannot be read as an AdAlign one.
    """
    base = root / "outputs" / "adalign_mp" / tag / mode / f"seed{seed}"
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
    extra: Sequence[str] = (),
    profile: str = DEFAULT_PROFILE,
) -> list[str]:
    """Hydra overrides for their ``train.py``, in the order they are applied.

    Later ones win: common settings, the profile, the mode, our run settings, then
    ``extra`` (the caller's own overrides, which beat everything).
    """
    if mode not in cfg["modes"]:
        raise ValueError(f"unknown mode {mode!r}, choose from {sorted(cfg['modes'])}")
    if profile not in cfg["profiles"]:
        raise ValueError(
            f"unknown profile {profile!r}, choose from {sorted(cfg['profiles'])}"
        )
    prof = cfg["profiles"][profile]
    settings = [
        cfg["overrides"],
        prof.get("overrides", {}),
        prof.get("mode_overrides", {}).get(mode, {}),
        cfg["modes"][mode],
    ]
    out = [f"{k}={_fmt(v)}" for part in settings for k, v in part.items()]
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


def checkpoint_step(checkpoint: Path) -> int:
    return int(Path(checkpoint).parent.name.split("_")[1])


def latest_checkpoint(checkpoint_dir: Path, run_id: str | None = None) -> Path:
    """The ``agent.pt`` of the highest step of the run under ``checkpoint_dir``.

    Their ``train.py`` saves to ``<checkpoint_dir>/<wandb run id>/step_<n>/agent.pt``; with
    wandb disabled the run id is random, so one seed folder can hold several runs (a
    re-run). Picking one silently could score the wrong run, so with several runs this
    raises unless ``run_id`` names one.
    """
    root = Path(checkpoint_dir)
    runs = sorted(d.name for d in root.glob("*") if list(d.glob("step_*/agent.pt")))
    if run_id is not None:
        if run_id not in runs:
            raise FileNotFoundError(f"no run {run_id!r} under {root} (has: {runs})")
        runs = [run_id]
    if not runs:
        raise FileNotFoundError(f"no <run>/step_*/agent.pt under {root}")
    if len(runs) > 1:
        raise ValueError(
            f"{len(runs)} runs under {root}: {runs}. Pass --run-id or --checkpoint."
        )
    return max(
        (root / runs[0]).glob("step_*/agent.pt"),
        key=lambda a: int(a.parent.name.split("_")[1]),
    )


def read_launch(base: Path) -> dict | None:
    path = Path(base) / "launch.json"
    return json.loads(path.read_text()) if path.exists() else None


def write_launch(
    dirs: dict[str, Path],
    mode: str,
    profile: str,
    seed: int,
    tag: str,
    overrides: Sequence[str],
) -> Path:
    """Record what a seed folder was launched with, so evaluation can check it."""
    path = dirs["base"] / "launch.json"
    path.write_text(
        json.dumps(
            {
                "mode": mode,
                "profile": profile,
                "seed": seed,
                "tag": tag,
                "overrides": list(overrides),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=1,
        )
    )
    return path


def build_train_command(overrides: Sequence[str]) -> list[str]:
    return [
        sys.executable,
        "-u",
        "train.py",
        f"--config-name={BASE_CONFIG}",
        *overrides,
    ]


PATCHES = Path(__file__).resolve().parent / "adalign_mp_patches"


def train_env(base: dict | os._Environ) -> dict[str, str]:
    """Environment of their ``train.py``: wandb off, no bytecode in the submodule, and our
    compatibility patch (``adalign_mp_patches/sitecustomize.py``) on ``PYTHONPATH``."""
    path = os.pathsep.join(p for p in (str(PATCHES), base.get("PYTHONPATH", "")) if p)
    return dict(
        base, PYTHONDONTWRITEBYTECODE="1", WANDB_MODE="disabled", PYTHONPATH=path
    )


def run_train(
    mode: str,
    seed: int,
    tag: str | None = None,
    device: str | None = None,
    extra: Sequence[str] = (),
    root: Path = ROOT,
    profile: str = DEFAULT_PROFILE,
) -> int:
    """Start their ``train.py`` with our overrides. Returns its exit code."""
    cfg = load_config()
    tag = tag or DEFAULT_TAG
    dirs = run_dirs(tag, mode, seed, root)
    # Their train.py wants every directory to exist already (README, "Usage").
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    overrides = train_overrides(cfg, mode, seed, dirs, device, extra, profile)
    write_launch(dirs, mode, profile, seed, tag, overrides)
    cmd = build_train_command(overrides)
    env = train_env(os.environ)
    print("running in", SUBMODULE, ":", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=SUBMODULE, env=env)
