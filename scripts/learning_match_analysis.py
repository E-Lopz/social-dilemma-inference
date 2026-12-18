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
    ("TFT", "TFT-D6"),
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


def our_coop_rounds_1_to_T1(row: dict, n_rounds: int, last: int = LAST) -> float:
    """Our cooperation rate in rounds 1..T-1 (all but the last round), last ``last`` games."""
    coop = np.asarray(row["coop0"][-last:])
    last_round = np.asarray(row["coop0_last_round"][-last:])
    return float(((n_rounds * coop - last_round) / (n_rounds - 1)).mean())


def tables(matches: dict, agents: list[str], n_rounds: int = 6) -> list[str]:
    """Tables per learner and pooled. ``pooled`` skips ``*_oldnoise`` learners (results from
    a superseded version); ``pooled_policy`` also skips fictitious play."""
    learners = sorted({k[1] for k in matches})
    current = [x for x in learners if not x.endswith("_oldnoise")]
    groups = learners + (["pooled"] if len(current) > 1 else [])
    if "fictitious_play" in current and len(current) > 2:
        groups.append("pooled_policy")

    def pick(agent, group):
        def ok(learner):
            if group == "pooled":
                return learner in current
            if group == "pooled_policy":
                return learner in current and learner != "fictitious_play"
            return learner == group

        return {k[2:]: v for k, v in matches.items() if k[0] == agent and ok(k[1])}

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
                f"cooperation rate and our own in rounds 1-{n_rounds - 1}, last {LAST} games.",
                "",
                f"| agent | n | all {n_games} games | last {LAST} games | learner coop, last {LAST} | our coop rounds 1-{n_rounds - 1}, last {LAST} |",
                "|---|---|---|---|---|---|",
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
                ours = [our_coop_rounds_1_to_T1(r, n_rounds) for r in rows]
                lines.append(
                    f"| {a} | {len(rows)} | {mean_se(allp)} | {mean_se(last)} | {mean_se(coop)} | {mean_se(ours)} |"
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
    fp = [k for k in matches if k[1] == "fictitious_play"]
    if fp:
        starts = sorted({k[2] for k in fp})
        lines += [
            "### Fictitious play, by start (our payoff per game, all games)",
            "",
            "| agent | " + " | ".join(starts) + " |",
            "|---|" + "---|" * len(starts),
        ]
        for a in agents:
            cells = []
            for st in starts:
                v = [
                    np.mean(m["return0"])
                    for k, m in matches.items()
                    if k[0] == a and k[1] == "fictitious_play" and k[2] == st
                ]
                cells.append(f"{mean_se(v)} (n={len(v)})" if v else "-")
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dir", action="append", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    agents = list(cfg["agents"])
    for d in args.dir:
        matches = load(Path(d))
        lines = [f"# {d}", ""] + tables(matches, agents, cfg["game"]["n_rounds"])
        (Path(d) / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
