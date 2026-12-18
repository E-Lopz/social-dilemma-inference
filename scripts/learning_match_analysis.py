"""Tables of the learning-match runs: payoff per game, paired differences, learner cooperation.

Reads every ``results_*.json`` under ``<dir>/seed*/`` for each ``--dir`` (output of
``scripts/learning_match.py``) and writes ``summary.md`` into each. Agent order comes from
``--config``. A cell is (agent, start, learner); a match is one (seed dir, repetition) in
a cell. Mean +- standard error is over matches; paired differences are over matches of the
same (learner, start, seed dir, repetition), where both agents faced the same random stream
seed (the streams diverge once the agents act differently).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

PAIRS = [
    ("shaping", "adaptive"),
    ("shaping", "TFT"),
    ("adaptive", "TFT"),
    ("adaptive", "fixed_memory"),
    ("adaptive", "no_memory"),
    ("adaptive", "AllD"),
]
LAST = 5


def learner_name(suffix: str) -> str:
    """Third part of a result key: ``eta=..`` is the max-ent learner, ``learner=x`` is x."""
    return "maxent" if suffix.startswith("eta=") else suffix.split("=", 1)[1]


def load(d: Path) -> dict:
    """{(agent, learner, start, suffix, seed dir, repetition): match stats}."""
    out = {}
    for f in sorted(d.glob("seed*/results_*.json")):
        for key, m in json.loads(f.read_text())["matches"].items():
            agent, start, suffix = key.split("|")
            for s, row in enumerate(m["seeds"]):
                out[agent, learner_name(suffix), start, suffix, f.parent.name, s] = row
    return out


def mean_se(x) -> str:
    x = np.asarray(x, dtype=float)
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return f"{x.mean():.2f} ± {se:.2f}"


def tables(matches: dict, agents: list[str]) -> list[str]:
    learners = sorted({k[1] for k in matches})
    groups = learners + (["pooled"] if len(learners) > 1 else [])

    def pick(agent, group):
        return {
            k[2:]: v
            for k, v in matches.items()
            if k[0] == agent and (group == "pooled" or k[1] == group)
        }

    lines = []
    for group in groups:
        n_games = len(next(iter(matches.values()))["return0"])
        lines += [f"### Learner: {group}", ""]
        shared = set(pick("shaping", group))
        for title, keep in (
            ("all matches", None),
            ("only matches where shaping was run", shared),
        ):
            if keep is not None and not shared:
                continue
            lines += [
                f"Our payoff per game, mean ± SE over matches (n), {title}; learner's "
                f"cooperation rate over the last {LAST} games.",
                "",
                f"| agent | n | all {n_games} games | last {LAST} games | learner coop, last {LAST} |",
                "|---|---|---|---|---|",
            ]
            for a in agents:
                rows = [
                    v for k, v in pick(a, group).items() if keep is None or k in keep
                ]
                if not rows:
                    continue
                allp = [np.mean(r["return0"]) for r in rows]
                last = [np.mean(r["return0"][-LAST:]) for r in rows]
                coop = [np.mean(r["coop1"][-LAST:]) for r in rows]
                lines.append(
                    f"| {a} | {len(rows)} | {mean_se(allp)} | {mean_se(last)} | {mean_se(coop)} |"
                )
            lines.append("")
        lines += [
            "Paired differences in our payoff per game (A − B), same learner, start and seed:",
            "",
            f"| A − B | n pairs | all games | last {LAST} games |",
            "|---|---|---|---|",
        ]
        for a, b in PAIRS:
            pa, pb = pick(a, group), pick(b, group)
            common = sorted(set(pa) & set(pb))
            if not common:
                continue
            d_all = [
                np.mean(pa[k]["return0"]) - np.mean(pb[k]["return0"]) for k in common
            ]
            d_last = [
                np.mean(pa[k]["return0"][-LAST:]) - np.mean(pb[k]["return0"][-LAST:])
                for k in common
            ]
            lines.append(
                f"| {a} − {b} | {len(common)} | {mean_se(d_all)} | {mean_se(d_last)} |"
            )
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dir", action="append", required=True)
    args = parser.parse_args()
    agents = list(yaml.safe_load(Path(args.config).read_text())["agents"])
    for d in args.dir:
        matches = load(Path(d))
        lines = [f"# {d}", ""] + tables(matches, agents)
        (Path(d) / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
