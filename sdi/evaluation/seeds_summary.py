"""Mean and standard error over seeds of the max-ent reputation experiments.

Each experiment writes one ``results.json`` per seed. Here the per-seed numbers are
stacked and reported as ``mean ± SE``, with ``SE = std / sqrt(n)`` (``std`` with
``ddof = 1``) over the ``n`` seeds. What varies between seeds is not the same in every
experiment: for the EM, the trust sweep and the fixed-opponent evaluation (all scored
exactly on the history tree) it is only the EM training data; for the tournament it is
also the sampled games and the learners' training.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from sdi.evaluation.maxent_experiments import FIELD_AVERAGE, SELF_PLAY
from sdi.evaluation.seeds import with_seed


def mean_se(values) -> tuple[float, float, int]:
    """Mean, standard error and count of a list of numbers (SE is 0 for one value)."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return float(x.mean()), se, n


def fmt(values, digits: int = 3) -> str:
    mean, se, _ = mean_se(values)
    return f"{mean:.{digits}f} ± {se:.{digits}f}"


def load(config: Mapping, key: str, root: Path) -> dict[int, dict]:
    """The results of one experiment, by seed, for the seeds whose file exists."""
    found = {}
    for seed in config["seeds"]:
        path = root / with_seed(config["files"][key], seed)
        if path.exists():
            found[seed] = json.loads(path.read_text(encoding="utf-8"))
    return found


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def em_tables(runs: Mapping[int, dict], names: list[str]) -> str:
    """EM recovery: weight the learned prior gives each planted strategy vs its true share."""
    rows = []
    for name in names:
        learned = [r["planted"]["mass_nearest"][name] for r in runs.values()]
        true = [r["planted"]["true_proportions"][name] for r in runs.values()]
        rows.append([name, fmt(learned), fmt(true)])
    out = _table(["strategy", "learned share", "true share in the data"], rows)

    def column(part: str, key: str) -> list[float]:
        return [r[part][key] for r in runs.values()]

    out += (
        "\n\nlog-likelihood per game: "
        f"planted (held-out) learned {fmt(column('planted', 'heldout_ll_per_game_learned'), 2)}, "
        f"uniform {fmt(column('planted', 'heldout_ll_per_game_uniform'), 2)}; "
        f"field (training games) learned {fmt(column('field', 'log_likelihood_per_game_learned'), 2)}, "
        f"uniform {fmt(column('field', 'log_likelihood_per_game_uniform'), 2)}."
    )
    return out


def vs_fixed_table(runs: Mapping[int, dict]) -> str:
    """Field average per game, exact, for each noise and prior (uniform, loo, em)."""
    keys = {(s["noise"], s["prior"]) for r in runs.values() for s in r["summary"]}
    priors = sorted({p for _, p in keys}, key=["uniform", "loo", "em"].index)
    rows = []
    for noise in sorted({n for n, _ in keys}):
        row = [f"{noise}"]
        for prior in priors:
            vals = [
                s["return_ours"]
                for r in runs.values()
                for s in r["summary"]
                if s["noise"] == noise and s["prior"] == prior
            ]
            row.append(fmt(vals, 2))
        rows.append(row)
    return _table(["error rate", *priors], rows)


def trust_table(runs: Mapping[int, dict], noise: float, priors: list[str]) -> str:
    """Field average and self-play per game at each kappa, and the calibration gap."""
    out = []
    for prior in priors:
        by_kappa: dict[float, dict[str, list]] = {}
        for r in runs.values():
            for row in r["rows"]:
                if (
                    row["prior"] == prior
                    and row["noise"] == noise
                    and row["opponent"] in (FIELD_AVERAGE, SELF_PLAY)
                ):
                    cell = by_kappa.setdefault(row["kappa"], {})
                    cell.setdefault(row["opponent"], []).append(row["return_ours"])
                    if row["gap"] is not None:
                        cell.setdefault("gap", []).append(row["gap"])
        rows = [
            [
                f"{k:g}",
                fmt(v[FIELD_AVERAGE], 2),
                fmt(v[SELF_PLAY], 2),
                fmt(v["gap"], 2),
            ]
            for k, v in sorted(by_kappa.items())
        ]
        header = ["kappa", "field average", "self-play", "expects minus gets"]
        out.append(f"prior {prior}, error rate {noise}\n\n" + _table(header, rows))
    out.append(f"kappa* by seed: {[r['kappa_star'] for r in runs.values()]}")
    return "\n\n".join(out)


def tournament_tables(
    runs: Mapping[int, dict], ours: list[str], in_sample: list[str]
) -> str:
    """Average payoff per round against the field, per player and error rate.

    ``rank`` is the rank of the mean; ``first`` the number of seeds in which the player
    has the highest average. Below each table, for each of our entries, its average
    minus the best player that is not ours, seed by seed.
    """
    noises = list(next(iter(runs.values()))["tables"])
    out = []
    for noise in noises:
        names = next(iter(runs.values()))["tables"][noise]["names"]
        avg = np.array([r["tables"][noise]["averages"] for r in runs.values()])
        n = len(avg)
        firsts = np.bincount(avg.argmax(axis=1), minlength=len(names))
        rows = []
        for rank, i in enumerate(np.argsort(-avg.mean(axis=0)), start=1):
            label = names[i] + (" (in-sample)" if names[i] in in_sample else "")
            rows.append([str(rank), label, fmt(avg[:, i]), f"{firsts[i]}/{n}"])
        text = f"error rate {noise}, {n} seeds\n\n" + _table(
            ["rank", "player", "average per round", "first"], rows
        )
        others = [i for i, name in enumerate(names) if name not in ours]
        best_other = avg[:, others].max(axis=1)
        for name in ours:
            if name in names:
                gap = avg[:, names.index(name)] - best_other
                text += f"\n\n{name} minus the best player that is not ours: {fmt(gap)}"
        out.append(text)
    return "\n\n".join(out)


def summarize(config: Mapping, root: Path) -> str:
    """All tables of the config as one markdown text."""
    sections = []

    def add(title: str, key: str, build) -> None:
        runs = load(config, key, root)
        if not runs:
            sections.append(f"## {title}\n\nno results found for {key}")
            return
        head = f"## {title} (seeds {sorted(runs)}, n = {len(runs)}, mean ± SE)"
        sections.append(f"{head}\n\n{build(runs)}")

    add(
        "Tournament",
        "tournament",
        lambda r: tournament_tables(r, config["ours"], config["in_sample"]),
    )
    add("EM recovery", "em", lambda r: em_tables(r, config["recovery"]))
    add("Against fixed strategies, field average per game", "vs_fixed", vs_fixed_table)
    add(
        "Trust sweep",
        "trust",
        lambda r: trust_table(r, config["trust"]["noise"], config["trust"]["priors"]),
    )
    return "\n\n".join(sections)
