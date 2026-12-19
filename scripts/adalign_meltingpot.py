"""CLI for the Melting Pot runs of the Advantage Alignment authors' code.

Normally started through scripts/run_adalign_meltingpot.sh, which sets up the environment
(their code needs Melting Pot, torchrl and pinned versions; see the script).

    python scripts/adalign_meltingpot.py train  --mode adalign --seed 0 [HYDRA OVERRIDES...]
    python scripts/adalign_meltingpot.py eval   --mode adalign --seed 0 [--repeats 100]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdi.training.meltingpot_adalign import load_config, run_train  # noqa: E402


def main() -> int:
    modes = sorted(load_config()["modes"])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "eval"])
    p.add_argument("--mode", choices=modes, default="adalign")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--tag", help="output folder name under outputs/adalign_mp (default: mode)"
    )
    p.add_argument("--device", help="default: the config's (cuda)")
    p.add_argument("--checkpoint", type=Path, help="eval: agent.pt (default: latest)")
    p.add_argument("--repeats", type=int, help="eval: episodes per scenario")
    p.add_argument("--scenarios", nargs="+", help="eval: only these scenarios")
    args, extra = p.parse_known_args()

    if args.command == "train":
        return run_train(args.mode, args.seed, args.tag, args.device, extra)

    from sdi.evaluation.meltingpot_adalign import evaluate

    csv_path = evaluate(
        args.mode,
        args.seed,
        args.tag,
        args.checkpoint,
        args.repeats,
        args.scenarios,
        args.device,
        extra,
    )
    print("wrote", csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
