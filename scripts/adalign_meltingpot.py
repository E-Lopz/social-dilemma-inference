"""CLI for the Melting Pot runs of the Advantage Alignment authors' code.

Normally started through scripts/run_adalign_meltingpot.sh, which sets up the environment
(their code needs Melting Pot, torchrl and pinned versions; see the script).

    train   --mode adalign --seed 42 [HYDRA OVERRIDES...]   one training run
    sweep   --mode adalign [--seeds 42 43 ...]              train each seed in turn
    eval    --mode adalign --seed 42 [--repeats 100]        score one seed's checkpoint
    select  --mode adalign [--seeds 42 43 ...]              score every seed, pick the best

Hydra overrides are any arguments the CLI does not know, passed to their train.py (and,
for eval, to the config their agent is built from).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdi.training.meltingpot_adalign import (  # noqa: E402
    DEFAULT_PROFILE,
    load_config,
    run_train,
)


def build_parser(cfg: dict) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "sweep", "eval", "select"])
    p.add_argument("--mode", choices=sorted(cfg["modes"]), default="adalign")
    p.add_argument(
        "--profile", choices=sorted(cfg["profiles"]), default=DEFAULT_PROFILE
    )
    p.add_argument("--seed", type=int, help="train, eval")
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="sweep, select (default: the paper's 42-51)",
    )
    p.add_argument(
        "--tag", help="output folder under outputs/adalign_mp (default: main)"
    )
    p.add_argument("--device", help="default: the config's (cuda)")
    p.add_argument(
        "--checkpoint", type=Path, help="eval: an agent.pt (default: latest)"
    )
    p.add_argument("--run-id", help="eval: the run folder when a seed has several")
    p.add_argument("--repeats", type=int, help="eval, select: episodes per scenario")
    p.add_argument(
        "--scenarios",
        help="eval, select: comma-separated scenario names (default: all)",
    )
    return p


def check_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    train_only = args.command in ("train", "sweep")
    if args.command in ("train", "eval") and args.seed is None:
        parser.error(f"{args.command} needs --seed")
    if train_only and (
        args.checkpoint or args.repeats or args.scenarios or args.run_id
    ):
        parser.error(
            "--checkpoint, --run-id, --repeats, --scenarios are for eval/select"
        )
    if args.command in ("sweep", "select") and args.seed is not None:
        parser.error(f"{args.command} takes --seeds, not --seed")
    if args.command == "select" and (args.checkpoint or args.run_id):
        parser.error("select scores each seed's own final checkpoint")


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    p = build_parser(cfg)
    args, extra = p.parse_known_args(argv)
    check_args(args, p)
    seeds = args.seeds or cfg["evaluation"]["seeds"]
    scenarios = args.scenarios.split(",") if args.scenarios else None

    if args.command == "train":
        return run_train(
            args.mode, args.seed, args.tag, args.device, extra, profile=args.profile
        )
    if args.command == "sweep":
        # One after the other; on a cluster, launch one `train` per seed instead.
        codes = [
            run_train(args.mode, s, args.tag, args.device, extra, profile=args.profile)
            for s in seeds
        ]
        return max(codes)

    from sdi.evaluation.meltingpot_adalign import evaluate, select

    if args.command == "eval":
        csv_path, _, _ = evaluate(
            args.mode,
            args.seed,
            args.tag,
            args.checkpoint,
            args.repeats,
            scenarios,
            args.device,
            extra,
            run_id=args.run_id,
        )
        print("wrote", csv_path)
    else:
        summary = select(
            args.mode, seeds, args.tag, args.repeats, scenarios, args.device, extra
        )
        print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
