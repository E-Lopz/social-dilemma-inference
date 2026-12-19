"""Tables of the learning-rules run (docs/plan_learning_rules.md): in-family vs held-out.

Reads ``results_*.json`` under ``<dir>/seed*/`` (output of ``scripts/learning_match.py``) and
writes ``summary.md`` into ``<dir>``. Learners are split as the config fixed BEFORE the run:
``holdout`` lists those never in the hypothesis set; the rest are in-family. A cell is
(agent, start, learner); a match is one (seed dir, repetition); mean +- standard error is
over matches; paired differences pair matches of the same (learner, start, seed dir,
repetition). Reuses the table helpers of ``learning_match_analysis.py``.

Legibility of our play to the learner: ``P(we C in round t | they C in t-1) - P(we C | they
D)`` from executed moves, rounds 2..T, pooled over the games counted.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learning_match_analysis import (  # noqa: E402
    LAST,
    load,
    mean_se,
    our_coop_rounds_1_to_T1,
)

PAIRS = [
    ("teaching_H1", "TFT"),
    ("teaching_H3", "TFT"),
    ("teaching_H5", "TFT"),
    ("teaching_H20", "TFT"),
    ("adaptive", "TFT"),
    ("teaching_H1", "adaptive"),
    ("teaching_H3", "adaptive"),
    ("teaching_H5", "adaptive"),
    ("teaching_H20", "adaptive"),
    ("teaching_H20", "teaching_H1"),
    ("TFT", "TFT-D6"),
]


def legibility(row: dict, last: int | None = None) -> float:
    """``P(C | they C) - P(C | they D)`` of one match over the last ``last`` games (all)."""
    sl = slice(None) if last is None else slice(-last, None)
    nc, cc = np.sum(row["n_after_c"][sl]), np.sum(row["coop_after_c"][sl])
    nd, cd = np.sum(row["n_after_d"][sl]), np.sum(row["coop_after_d"][sl])
    if nc == 0 or nd == 0:
        return float("nan")
    return float(cc / nc - cd / nd)


def mean_se_nan(x) -> str:
    """Mean ± SE of the finite values; says how many matches were undefined (no round after
    their C or none after their D)."""
    x = np.asarray(x, dtype=float)
    ok = x[np.isfinite(x)]
    if not len(ok):
        return f"- ({len(x)} undefined)"
    drop = f" ({len(x) - len(ok)} undefined)" if len(ok) < len(x) else ""
    return mean_se(ok) + drop


def group_tables(
    title: str, matches: dict, agents: list[str], n_rounds: int
) -> list[str]:
    n_games = len(next(iter(matches.values()))["return0"])
    lines = [
        f"### {title}",
        "",
        f"Our payoff per game, mean ± SE over matches (n); learner's cooperation and our own "
        f"in rounds 1-{n_rounds - 1}, last {LAST} games; legibility = P(we C | they C) − "
        f"P(we C | they D).",
        "",
        f"| agent | n | all {n_games} games | last {LAST} games | learner coop, last {LAST} "
        f"| our coop rounds 1-{n_rounds - 1}, last {LAST} | legibility, all | legibility, last {LAST} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in agents:
        rows = [v for k, v in matches.items() if k[0] == a]
        if not rows:
            continue
        lines.append(
            f"| {a} | {len(rows)} "
            f"| {mean_se([np.mean(r['return0']) for r in rows])} "
            f"| {mean_se([np.mean(r['return0'][-LAST:]) for r in rows])} "
            f"| {mean_se([np.mean(r['coop1'][-LAST:]) for r in rows])} "
            f"| {mean_se([our_coop_rounds_1_to_T1(r, n_rounds) for r in rows])} "
            f"| {mean_se_nan([legibility(r) for r in rows])} "
            f"| {mean_se_nan([legibility(r, LAST) for r in rows])} |"
        )
    lines += [
        "",
        "Paired differences in our payoff per game (A − B), same learner, start and seed:",
        "",
        f"| A − B | n pairs | all games | last {LAST} games |",
        "|---|---|---|---|",
    ]
    for a, b in PAIRS:
        pa = {k[1:]: v for k, v in matches.items() if k[0] == a}
        pb = {k[1:]: v for k, v in matches.items() if k[0] == b}
        common = sorted(set(pa) & set(pb))
        if not common:
            continue
        d_all = [np.mean(pa[k]["return0"]) - np.mean(pb[k]["return0"]) for k in common]
        d_last = [
            np.mean(pa[k]["return0"][-LAST:]) - np.mean(pb[k]["return0"][-LAST:])
            for k in common
        ]
        lines.append(
            f"| {a} − {b} | {len(common)} | {mean_se(d_all)} | {mean_se(d_last)} |"
        )
    lines.append("")
    return lines


def completeness(
    matches: dict, agents: list[str], expected: int
) -> tuple[list[str], dict]:
    """Expected vs found matches per (agent, learner, start), and the matches restricted to
    those (learner, start, seed dir, repetition) that EVERY agent in the data completed (so
    unpaired tables compare the same matches)."""
    present = sorted({k[0] for k in matches} & set(agents), key=agents.index)
    found: dict = {}
    for k in matches:
        found[k[0], k[1], k[2]] = found.get((k[0], k[1], k[2]), 0) + 1
    cells = sorted({(k[1], k[2]) for k in matches})
    lines = [
        f"### Completeness (expected {expected} matches per agent, learner, start)",
        "",
        "| learner | start | " + " | ".join(present) + " |",
        "|---|---|" + "---|" * len(present),
    ]
    short = 0
    for lr, st in cells:
        counts = [found.get((a, lr, st), 0) for a in present]
        short += sum(c != expected for c in counts)
        cols = [str(c) if c == expected else f"**{c}**" for c in counts]
        lines.append(f"| {lr} | {st} | " + " | ".join(cols) + " |")
    lines.append("")
    keys = {a: {k[1:] for k in matches if k[0] == a} for a in present}
    common = set.intersection(*keys.values()) if keys else set()
    kept = {k: v for k, v in matches.items() if k[1:] in common}
    lines += [
        f"{short} (agent, learner, start) cells are short of {expected}. Tables below use the "
        f"{len(common)} (learner, start, seed, repetition) matches that every agent completed "
        f"({len(matches) - len(kept)} of {len(matches)} agent-matches left out).",
        "",
    ]
    return lines, kept


def tables(matches: dict, cfg: dict, expected: int) -> list[str]:
    agents, n_rounds = list(cfg["agents"]), cfg["game"]["n_rounds"]
    held = set(cfg.get("holdout", []))
    lines, matches = completeness(matches, agents, expected)
    learners = sorted({k[1] for k in matches})
    for name in learners:  # per-learner tables are the primary result
        tag = "held-out" if name in held else "in-family"
        sub = {k: v for k, v in matches.items() if k[1] == name}
        lines += group_tables(f"Learner {name} ({tag})", sub, agents, n_rounds)
    groups = {
        "SECONDARY: IN-FAMILY learners pooled": [x for x in learners if x not in held],
        "SECONDARY: HELD-OUT learners pooled": [x for x in learners if x in held],
    }
    for title, names in groups.items():
        sub = {k: v for k, v in matches.items() if k[1] in names}
        if sub:
            lines += group_tables(f"{title}: {', '.join(names)}", sub, agents, n_rounds)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dir", action="append", required=True)
    parser.add_argument(
        "--expected",
        type=int,
        default=None,
        help="matches per cell (default: seed dirs)",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path(args.config).read_text())
    for d in args.dir:
        raw = load(Path(d))
        # key: (agent, learner, start, suffix, seed dir, repetition) -> (agent, learner, start, seed dir, rep)
        matches = {(k[0], k[1], k[2], k[4], k[5]): v for k, v in raw.items()}
        expected = args.expected or len(list(Path(d).glob("seed*")))
        lines = [f"# {d}", ""] + tables(matches, cfg, expected)
        (Path(d) / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
