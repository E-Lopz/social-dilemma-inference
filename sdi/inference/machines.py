"""Opponents as small machines: one way to write down every opponent we may meet.

In each round a player does something *kind* (the act that is better for the other) or
*unkind*. A machine k is an opponent that remembers the whole game so far in a finite
memory m:

    m_0 = start[k]
    P(it means to be kind) = kind[k, m]
    m' = after_them[k, after_us[k, m, x0], x0, x1]

with x0 our act and x1 its own, as both were seen (0 kind, 1 unkind). So m is a function
of the public history, the machine is the only hidden variable, and an opponent that
"remembers what we did to it" is simply one whose memory moves with x0.

Two families fill these tables. Neither names a strategy.

**One reaction rule with unknown numbers** (``reaction_rules``). The memory is two
feelings on a scale from -1 to 1:

    goodwill    g <- clip(g + up)  after we were kind,   clip(g - down)  after we were not
    experience  e <- clip(e + step * y r)     y = +1 if it was kind, -1 if not,
                                              r = its payoff that round, from -1 (the
                                              game's worst) to 1 (its best)

    logit P(kind) = disposition + reciprocity * g + learning * e

It is a maximum-entropy (log-linear) model of a move given features of the history (the
max-ent reputation idea, VM). Goodwill is the running sum of how our moves helped or hurt
it, which a learning-aware player turns into reciprocity (the learning-game report,
Theorem 3, KK). Experience is reinforcement: do again what paid (Bush and Mosteller).
Familiar players are settings of the numbers: ``named_rules``.

The numbers are drawn once, from broad priors, with one assumption about people in it:
reciprocity and learning are never negative. People may ignore us, but they do not reward
harm.

**Random machines** (``random_machines``). Memory cells with random arrows and random
chances of being kind. Nothing is assumed about how people react.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from sdi.inference.round_game import RoundGame

LEVELS = np.linspace(-1, 1, 9)
"""The values goodwill and experience can take."""

STEPS = (0.25, 0.5, 1.0, 2.0)
"""How far one round can move a feeling. 2 crosses the whole scale at once."""


@dataclass(frozen=True)
class Machines:
    """K opponents with M memory cells each (module docstring).

    Attributes:
        prior: how likely each is, (K,).
        start: first memory, (K,).
        kind: chance that it means to be kind, (K, M).
        after_us: memory after our act, (K, M, 2).
        after_them: memory after its own act, (K, M, 2, 2), by our act and its own.
        regard: how much it values our payoff, in [0, 1], (K, M). Only the caring goal
            reads it.
    """

    prior: np.ndarray
    start: np.ndarray
    kind: np.ndarray
    after_us: np.ndarray
    after_them: np.ndarray
    regard: np.ndarray

    def __post_init__(self) -> None:
        k, m = self.kind.shape
        shapes = {
            "prior": (k,),
            "start": (k,),
            "after_us": (k, m, 2),
            "after_them": (k, m, 2, 2),
            "regard": (k, m),
        }
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(
                    f"{name} must have shape {shape}, got {getattr(self, name).shape}"
                )
        if not np.isclose(self.prior.sum(), 1.0) or np.any(self.prior < 0):
            raise ValueError("the prior must be a distribution")

    def __len__(self) -> int:
        return len(self.prior)


def _nearest(x: np.ndarray) -> np.ndarray:
    """Index of the level nearest to x, after clipping to [-1, 1]."""
    last = len(LEVELS) - 1
    return np.rint((np.clip(x, -1, 1) + 1) / 2 * last).astype(int)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def rules(
    game: RoundGame,
    *,
    disposition: np.ndarray,
    reciprocity: np.ndarray,
    learning: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    step: np.ndarray,
    goodwill: np.ndarray,
    prior: np.ndarray | None = None,
) -> Machines:
    """The reaction rule with the given numbers, one machine per entry. ``goodwill`` is
    where it starts; experience starts at 0."""
    d, c, lam, u, dn, s, g0 = (
        np.atleast_1d(np.asarray(x, dtype=float))
        for x in (disposition, reciprocity, learning, up, down, step, goodwill)
    )
    k, n = len(d), len(LEVELS)
    g, e = np.repeat(LEVELS, n), np.tile(LEVELS, n)  # memory m = n * i_g + i_e
    logit = d[:, None] + c[:, None] * g
    i_g, i_e = np.arange(n * n) // n, np.arange(n * n) % n
    after_us = np.stack(
        [
            _nearest(g + u[:, None]) * n + i_e,
            _nearest(g - dn[:, None]) * n + i_e,
        ],
        axis=-1,
    )
    paid = game.theirs  # [x0, x1]
    r = 2 * (paid - paid.min()) / (paid.max() - paid.min()) - 1
    signed = r * np.array([1.0, -1.0])  # [x0, x1]
    after_them = i_g[None, :, None, None] * n + _nearest(
        e[None, :, None, None] + s[:, None, None, None] * signed
    )
    return Machines(
        prior=np.full(k, 1 / k) if prior is None else np.asarray(prior, dtype=float),
        start=_nearest(g0) * n + n // 2,
        kind=_sigmoid(logit + lam[:, None] * e),
        after_us=after_us,
        after_them=after_them,
        regard=_sigmoid(logit),
    )


def reaction_rules(game: RoundGame, n: int, seed: int, **spread: float) -> Machines:
    """``n`` draws of the reaction rule's numbers, equally likely.

    Args:
        spread: ``disposition`` (standard deviation, mean 0), ``reciprocity`` and
            ``learning`` (means of exponentials), in units of log-odds. A spread of 3
            covers players from almost random to almost deterministic.
            ``neutral=1`` lets reciprocity be negative too: the ablation that drops the
            assumption about people.
    """
    s = {"disposition": 3.0, "reciprocity": 3.0, "learning": 1.5, "neutral": 0.0}
    if set(spread) - set(s):
        raise ValueError(f"unknown spreads {sorted(set(spread) - set(s))}")
    s |= spread
    rng = np.random.default_rng(seed)
    reciprocity = rng.exponential(1.0, n) * s["reciprocity"]
    if s["neutral"]:
        reciprocity = reciprocity * rng.choice([-1, 1], n)
    return rules(
        game,
        disposition=rng.normal(0, 1, n) * s["disposition"],
        reciprocity=reciprocity,
        learning=rng.exponential(1.0, n) * s["learning"],
        up=rng.choice((0.0, *STEPS), n),
        down=rng.choice(STEPS, n),
        step=rng.choice(STEPS, n),
        goodwill=rng.choice(LEVELS, n),
    )


NAMED: Mapping[str, Mapping[str, float]] = {
    "AllC": dict(disposition=9),
    "AllD": dict(disposition=-9),
    "Random": dict(),
    "TFT": dict(reciprocity=9, up=2, down=2, goodwill=1),
    "STFT": dict(reciprocity=9, up=2, down=2, goodwill=-1),
    "GTFT": dict(disposition=4.8, reciprocity=4.2, up=2, down=2, goodwill=1),
    "Tit for two tats": dict(disposition=4.5, reciprocity=9, up=2, down=1, goodwill=1),
    "Grim": dict(reciprocity=9, up=0, down=2, goodwill=1),
    "WSLS": dict(disposition=1, learning=12, step=2, goodwill=0),
}
"""Familiar strategies as settings of the rule. For tests and for explaining; the agent
never sees this table."""


def named_rules(game: RoundGame, names: list[str]) -> Machines:
    """The familiar strategies in ``names``, as settings of the reaction rule."""
    base = dict(
        disposition=0, reciprocity=0, learning=0, up=0, down=0, step=0, goodwill=0
    )
    rows = [{**base, **NAMED[name]} for name in names]
    return rules(game, **{key: np.array([r[key] for r in rows]) for key in base})


def random_machines(n: int, seed: int, *, cells: int = 4) -> Machines:
    """``n`` machines with ``cells`` memory cells. Arrows are uniform; chances of being
    kind are Beta(1/2, 1/2), so most cells nearly always do one thing."""
    rng = np.random.default_rng(seed)
    stay = np.broadcast_to(np.arange(cells)[None, :, None], (n, cells, 2)).copy()
    kind = rng.beta(0.5, 0.5, (n, cells))
    return Machines(
        prior=np.full(n, 1 / n),
        start=rng.integers(cells, size=n),
        kind=kind,
        after_us=stay,
        after_them=rng.integers(cells, size=(n, cells, 2, 2)),
        regard=kind,
    )


def reweighted(machines: Machines, prior: np.ndarray) -> Machines:
    """The same machines with another prior."""
    prior = np.asarray(prior, dtype=float)
    return replace(machines, prior=prior / prior.sum())


def memory_one_machines(n: int, seed: int) -> Machines:
    """``n`` players that answer the last round with chances drawn uniformly from [0, 1]:
    the random crowd of Weis et al. (2026). The memory is that round, or the start."""
    rng = np.random.default_rng(seed)
    stay = np.broadcast_to(np.arange(5)[None, :, None], (n, 5, 2)).copy()
    last = 1 + np.arange(4).reshape(2, 2)
    kind = rng.random((n, 5))
    return Machines(
        prior=np.full(n, 1 / n),
        start=np.zeros(n, dtype=int),
        kind=kind,
        after_us=stay,
        after_them=np.broadcast_to(last, (n, 5, 2, 2)).copy(),
        regard=kind,
    )
