"""One scripted game, round by round: what the planner believes and intends.

    uv run python scripts/study_trace.py --config configs/study_ipd.yaml \
        --design S-min3 --script slip

The opponent follows a script, we play the planner's most likely move, with no other
randomness, so the trace is the planner's reasoning and nothing else:

- ``slip``: tit for tat that defects once by mistake in round 6.
- ``turn``: tit for tat that becomes Always Defect from round 8.
- ``repent``: Always Defect that becomes tit for tat from round 8.
- ``grim``: cooperates until we defect once.

Columns: the round, our intended p(cooperate), both moves, then the belief before the
round on each type.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from sdi.evaluation.players import make_players
from sdi.training.experiment import make_env

C, D = 0, 1


def opponent(script: str, t: int, ours: list[int]) -> int:
    last = ours[-1] if ours else C
    if script == "slip":
        return D if t == 5 else last
    if script == "turn":
        return last if t < 7 else D
    if script == "repent":
        return D if t < 7 else (C if t == 7 else last)
    if script == "grim":
        return D if D in ours else C
    raise ValueError(script)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--design", required=True)
    parser.add_argument("--script", required=True)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--noise", type=float, default=0.025)
    parser.add_argument("--labels", nargs="*")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env = make_env(**config["env"], noise=args.noise)
    planner = (
        {p.name: p for p in make_players(env, config["players"])}[args.design]
        .make()
        .planner
    )
    k = len(planner.types)
    labels = args.labels or [type(x).__name__[:8] for x in planner.types]
    memory, state, ours = planner.start(1), np.array([0]), []
    print(f"{args.design}, script {args.script}")
    print("round  p(C)  us them  " + "  ".join(f"{name[:8]:>8}" for name in labels[:k]))
    for t in range(args.rounds):
        belief = planner.belief(memory)[0]
        p = planner.policy(memory, state)[0, C]
        mine = C if p >= 0.5 else D
        theirs = opponent(args.script, t, ours)
        cells = "  ".join(f"{b:8.2f}" for b in belief)
        print(f"{t + 1:5d}  {p:4.2f}   {'CD'[mine]}    {'CD'[theirs]}  {cells}")
        ours.append(mine)
        nxt = np.array([1 + 2 * mine + theirs])
        memory = planner.update(memory, state, nxt)
        state = nxt


if __name__ == "__main__":
    main()
