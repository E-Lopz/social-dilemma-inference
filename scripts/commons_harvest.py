"""Train the sdi-agent, AdAlign or PPO on Melting Pot's Commons Harvest Open.

    python scripts/commons_harvest.py --config configs/commons_harvest.yaml \
        --adalign PATH --method sdi --seed 0 --out outputs/commons_harvest

PATH is a checkout of AdAlign's public code, which we run and don't copy.
``sdi/training/commons_harvest.py`` has everything that we change in it. It needs that
code's dependencies, not this project's. Arguments at the end, such as ``env.batch=2``,
override that code's settings.

The run goes to ``OUT/METHOD_seedN``, or to ``OUT/NAME_seedN`` with ``--name``:
``metrics.jsonl`` has one line per log entry, ``wandb`` the same for W&B (offline, upload it
with ``wandb sync``), ``checkpoint`` the networks and ``video`` the test episodes.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

import yaml

from sdi.training import commons_harvest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adalign", type=Path, required=True)
    parser.add_argument("--method", choices=["sdi", "adalign", "ppo"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", help="default: the method")
    parser.add_argument("--buffers", type=Path, help="for large temporary files")
    parser.add_argument("--beta", type=float, help="instead of the config's, for sdi")
    parser.add_argument("--parts", nargs="+", help="instead of the config's, for sdi")
    args, extra = parser.parse_known_args()
    config = yaml.safe_load(args.config.read_text())
    ours = config["sdi"]
    ours |= {k: v for k in ("beta", "parts") if (v := getattr(args, k)) is not None}

    group = args.name or args.method
    out = (args.out / f"{group}_seed{args.seed}").resolve()
    if (out / "metrics.jsonl").exists():
        raise SystemExit(f"{out} already has a run")
    folders = {name: out / name for name in ("wandb", "hydra", "video", "checkpoint")}
    folders["memmap"] = (args.buffers or out / "buffers").resolve() / out.name
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    settings = config["overrides"] | config["methods"][args.method]
    settings |= {"seed": args.seed}
    settings |= {
        f"{'hydra_run' if name == 'hydra' else name}_dir_arg": folder
        for name, folder in folders.items()
    }
    # Hydra looks for the configs next to this script unless we say where they are.
    overrides = [f"--config-path={args.adalign.resolve() / 'configs'}"]
    overrides += [f"{key}={value}" for key, value in settings.items()] + extra
    about = {"method": args.method, "name": group, "seed": args.seed}
    about |= {"sdi": ours} if args.method == "sdi" else {}
    (out / "run.yaml").write_text(yaml.safe_dump(about | {"overrides": overrides}))

    sys.path.insert(0, str(args.adalign.resolve()))
    import train  # AdAlign's train.py
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval)  # as its own __main__ does
    commons_harvest.fix_crashes()
    commons_harvest.speed_up(train, settings["use_ss_loss"])
    algorithm = train.AdvantageAlignment
    if args.method == "sdi":
        algorithm = commons_harvest.with_shaping(train, algorithm, ours)
    train.AdvantageAlignment = commons_harvest.with_metrics(train, algorithm)
    run = {"project": config["wandb_project"], "name": out.name, "group": group}
    run |= {"tags": [args.method], "job_type": "train", "config": about}
    commons_harvest.log_to(train, out / "metrics.jsonl", run)

    sys.argv = ["train.py", *overrides]
    os.chdir(args.adalign)  # its evaluation reads data/ from there
    try:
        train.main()
    except BaseException:
        # The games run in other processes, which would keep a failed job alive.
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
