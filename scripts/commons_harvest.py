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

To train a run for longer, start a new one from its checkpoint and give the new number of
steps at the end::

    ... --method sdi --name longer --resume-from RUN/checkpoint/ID/step_34000 \
        training.total_steps=68001

Their code resumes the networks but not the optimisers or the buffers of past games and
past agents, which start again as at step 0. So do our regressions of the spread and our
buffer of recent games. The new run starts from a copy, and the old one stays as it was.

To make the learner play with trained agents that don't learn, give them the last seats,
such as ``--co-player adalign:3:A/agent.pt --co-player ppo:3:P/agent.pt``. The learner
keeps the other seats, the only ones its update learns from.

To make other methods learn in the same games, give them the seats before any
co-players, such as ``--co-learner adalign:3 --co-learner ppo:3``. Each co-learner starts
from a new network with its own optimisers and its method's settings, and learns only
from its own seats. Its agent is saved as ``agent_METHOD.pt`` next to the learner's
``agent.pt``.
"""

import argparse
import os
import shutil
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
    parser.add_argument(
        "--resume-from", type=Path, help="a step_N folder of a run, to continue it"
    )
    parser.add_argument(
        "--co-player",
        action="append",
        default=[],
        metavar="NAME:SEATS:AGENT",
        help="a trained agent.pt in the last seats, which doesn't learn (repeatable)",
    )
    parser.add_argument(
        "--co-learner",
        action="append",
        default=[],
        metavar="METHOD:SEATS",
        help="another method in the last seats, before any co-players, which learns "
        "from scratch in the same games (repeatable)",
    )
    args, extra = parser.parse_known_args()
    config = yaml.safe_load(args.config.read_text())
    learners = []
    for spec in args.co_learner:
        method, seats = spec.split(":")
        learners.append((method, int(seats)))
    names = [method for method, _ in learners]
    for method, seats in learners:
        if method not in config["methods"]:
            parser.error(f"--co-learner {method}: not one of {list(config['methods'])}")
        if method == args.method:
            parser.error(f"--co-learner {method} is the learner's own method")
        if names.count(method) > 1:
            parser.error(f"--co-learner {method} appears twice")
        if seats < 1:
            parser.error(f"--co-learner {method}: seats must be at least 1")
        missing = [
            key
            for key in config["methods"][args.method]
            if key not in config["methods"][method]
        ]
        if missing:
            parser.error(
                f"--co-learner {method} would inherit the learner's value for {missing}"
            )
    if learners and args.resume_from is not None:
        parser.error(
            "a run with co-learners can't be resumed: their code resumes only the "
            "learner's agent"
        )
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
    about = {"method": args.method, "name": group, "seed": args.seed}
    if args.resume_from is not None:
        start = args.resume_from.resolve()
        # Their code continues the run that the W&B id names, from its latest step_N.
        run_id = start.parent.name
        copy = folders["checkpoint"] / run_id / start.name
        shutil.copytree(start, copy, dirs_exist_ok=True)
        commons_harvest.for_their_resume(copy / "agent.pt")
        settings |= {"resume": True, "run_id": f"'{run_id}'"}
        about |= {"resumed_from": str(start)}
    co_players = tuple(commons_harvest.co_player(spec) for spec in args.co_player)
    if co_players or learners:
        # Their loop would put past copies of the learner in these seats.
        settings |= {"agent_rb_mode": "off"}
    if co_players:
        about |= {
            "co_players": [c._asdict() | {"agent": str(c.agent)} for c in co_players]
        }
    if learners:
        about |= {"co_learners": [{"method": m, "seats": s} for m, s in learners]}
    settings |= {
        f"{'hydra_run' if name == 'hydra' else name}_dir_arg": folder
        for name, folder in folders.items()
    }
    # Hydra looks for the configs next to this script unless we say where they are.
    overrides = [f"--config-path={args.adalign.resolve() / 'configs'}"]
    overrides += [f"{key}={value}" for key, value in settings.items()] + extra
    about |= {"sdi": ours} if "sdi" in [args.method, *names] else {}
    (out / "run.yaml").write_text(yaml.safe_dump(about | {"overrides": overrides}))

    sys.path.insert(0, str(args.adalign.resolve()))
    import train  # AdAlign's train.py
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval)  # as its own __main__ does
    commons_harvest.fix_crashes()
    commons_harvest.speed_up(train, settings["use_ss_loss"])
    theirs = train.AdvantageAlignment
    algorithm = theirs
    if args.method == "sdi":
        algorithm = commons_harvest.with_shaping(train, theirs, ours)
    co_learners = tuple(
        commons_harvest.CoLearner(
            method,
            seats,
            commons_harvest.with_shaping(train, theirs, ours)
            if method == "sdi"
            else theirs,
            config["methods"][method],
        )
        for method, seats in learners
    )
    train.AdvantageAlignment = commons_harvest.with_metrics(
        train, algorithm, co_players, co_learners, name=args.method
    )
    run = {"project": config["wandb_project"], "name": out.name, "group": group}
    mixed = ["mixed"] if co_players or co_learners else []
    run |= {"tags": [args.method, *mixed], "job_type": "train", "config": about}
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
