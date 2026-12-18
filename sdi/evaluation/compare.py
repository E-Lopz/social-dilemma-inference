"""Compare a few candidate agents on a field of opponents, over several seeds.

A tournament (``tournament.py``) plays every pair once. To say that one design beats
another we need more: the same comparison repeated over seeds, an interval for each
score, and the difference between two candidates measured on the same seeds (paired),
which cancels the luck they share.

For each error rate, seed, candidate c and opponent o, the candidate plays ``n_games``
games in seat 0 against o, and its payoff per round is averaged. A candidate's score in
a group of opponents is the plain mean over the group. Over seeds, a score has the
t-interval  mean ± t_{0.975, n-1} sd / sqrt(n).
"""

import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sdi.evaluation.players import make_players
from sdi.training.experiment import make_env
from sdi.training.rollout import play


@dataclass(frozen=True)
class Comparison:
    """``payoffs[seed, candidate, opponent]`` and ``theirs`` (the opponent's payoff),
    per round, at one error rate."""

    noise: float
    candidates: tuple[str, ...]
    opponents: tuple[str, ...]
    seeds: tuple[int, ...]
    payoffs: np.ndarray
    theirs: np.ndarray


def _seed(seed: int, noise: float, first: str, second: str) -> np.random.SeedSequence:
    return np.random.SeedSequence(
        [seed, zlib.crc32(f"{noise:g}".encode()), zlib.crc32(first.encode()),
         zlib.crc32(second.encode())]
    )  # fmt: skip


def compare(config: Mapping, noise: float) -> Comparison:
    """Play every candidate against every opponent, for every seed of the config."""
    env = make_env(**config["env"], noise=noise)
    players = {p.name: p for p in make_players(env, config["players"])}
    candidates = tuple(config["candidates"])
    opponents = tuple(dict.fromkeys(o for g in config["groups"].values() for o in g))
    for name in candidates + opponents:
        if name not in players:
            raise ValueError(f"{name} is not among the config's players")
    seeds = tuple(config["seeds"])
    shape = (len(seeds), len(candidates), len(opponents))
    payoffs, theirs = np.zeros(shape), np.zeros(shape)
    for s, seed in enumerate(seeds):
        for i, c in enumerate(candidates):
            for j, o in enumerate(opponents):
                rng = np.random.default_rng(_seed(seed, noise, c, o))
                agents = [players[c].make(), players[o].make()]
                rewards = play(env, agents, config["n_games"], rng).rewards
                payoffs[s, i, j], theirs[s, i, j] = rewards.mean(axis=(0, 1))
    return Comparison(noise, candidates, opponents, seeds, payoffs, theirs)


# t_{0.975, df} for df = 1 .. 10, from the standard table; past 10 we use 2.228 (df 10),
# which only makes the interval a little wider than it needs to be.
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228)


def interval(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and half-width of the 95% t-interval along ``axis`` (at least 2 values)."""
    n = x.shape[axis]
    if n < 2:
        raise ValueError("an interval needs at least two seeds")
    t = T975[min(n - 1, len(T975)) - 1]
    half = t * x.std(axis=axis, ddof=1) / np.sqrt(n)
    return x.mean(axis=axis), half


def group_scores(
    result: Comparison, groups: Mapping[str, Sequence[str]]
) -> dict[str, np.ndarray]:
    """``scores[group][seed, candidate]``: the mean payoff over the group, plus "all",
    the mean over every opponent once."""
    index = {o: j for j, o in enumerate(result.opponents)}
    scores = {
        name: result.payoffs[:, :, [index[o] for o in members]].mean(axis=2)
        for name, members in groups.items()
    }
    scores["all"] = result.payoffs.mean(axis=2)
    return scores


def summary(result: Comparison, groups: Mapping[str, Sequence[str]]) -> str:
    """Tables: each candidate's score per group with its interval, then every paired
    difference over all opponents, with the number of seeds the first one won."""
    scores = group_scores(result, groups)
    names = list(scores)
    width = max(len(c) for c in result.candidates)
    lines = [f"action-error rate {result.noise:g}, {len(result.seeds)} seeds"]
    lines.append(" " * width + "".join(f"{g:>16}" for g in names))
    for i, c in enumerate(result.candidates):
        cells = []
        for g in names:
            mean, half = interval(scores[g][:, i])
            cells.append(f"{mean:9.3f} +-{half:5.3f}")
        lines.append(f"{c:<{width}}" + "".join(f"{x:>16}" for x in cells))
    lines.append("paired differences over all opponents (row minus column):")
    total = scores["all"]
    for i, a in enumerate(result.candidates):
        for k, b in enumerate(result.candidates):
            if k <= i:
                continue
            diff = total[:, i] - total[:, k]
            mean, half = interval(diff)
            wins = int((diff > 0).sum())
            lines.append(
                f"  {a} - {b}: {mean:+.3f} +-{half:.3f}"
                f" ({a} ahead on {wins} of {len(diff)} seeds)"
            )
    return "\n".join(lines)
