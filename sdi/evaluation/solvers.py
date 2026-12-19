"""Do the two solvers of the one model agree? (exact: ``machine_planner``, learned:
``one_network``)

Both play the same simulated opponents (``machine_worlds``). Then, at every step of the
games that one of them plays, both say what they would do and what they expect:

- **prediction**: KL(exact || network) of the opponent's next action, in nats. Next to it
  the KL of a player that only knows the average opponent, so 0 is perfect and that is the
  size of what there is to learn.
- **decision** (matrix games): how far apart the chances of being kind are, and how often
  the two would rather do opposite things. Opposite choices between near-equal acts cost
  nothing, so also the **cost**: what the network's choice loses per decision by the exact
  agent's own values, as a share of the payoff range.
- **payoff**: what each earns, against the same kind of opponents. The exact agent is near
  the best possible there, so this is the cost of the approximation. The script also plays
  three simple strategies there, because in a game where they all earn about the same a
  similar payoff says little.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from sdi.inference.machine_worlds import World


def play_world(
    world: World, driver: Any, batch: int, steps: int, seed: int, watch: Callable
) -> float:
    """Our payoff per step when ``driver`` plays. ``watch(obs, rng)`` is called before
    each of its actions."""
    rng = np.random.default_rng(seed)
    obs = world.reset(batch)
    driver.reset(batch)
    total = 0.0
    for _ in range(steps):
        seen = obs.cpu().numpy()
        actions = driver.act(seen, rng)
        watch(seen, rng)
        obs, reward, _ = world.step(torch.as_tensor(actions, device=world.views.device))
        total += reward.mean().item()
    return total / steps


def compare_solvers(
    make_world: Callable[[int], World],
    exact: Any,
    network: Any,
    *,
    batch: int = 500,
    steps: int = 50,
    seed: int = 0,
) -> dict[str, float]:
    """The numbers of the module docstring. ``make_world(seed)`` gives a fresh simulator."""
    rows: list[tuple[np.ndarray, ...]] = []

    def watch(obs: np.ndarray, rng: np.random.Generator) -> None:
        network.act(obs, rng)
        rows.append((exact.predict(), np.exp(network.log_next)))
        if hasattr(exact, "chance_kind"):
            chance = network.policy[:, exact.action[0]]
            q = exact.q.cpu().numpy()
            chosen = chance * q[:, 0] + (1 - chance) * q[:, 1]
            decisions.append((exact.chance_kind, chance, q.max(1) - chosen))

    decisions: list[tuple[np.ndarray, ...]] = []
    network.reset(batch)
    paid_exact = play_world(make_world(seed), exact, batch, steps, seed, watch)
    paid_network = play_world(
        make_world(seed), network, batch, steps, seed, lambda obs, rng: None
    )
    p, q = (np.stack([r[i] for r in rows]) for i in (0, 1))
    mean = p.mean(axis=(0, 1))

    def kl(other: np.ndarray) -> float:
        safe = np.clip(p, 1e-12, 1)
        return float(
            (p * (np.log(safe) - np.log(np.clip(other, 1e-12, 1)))).sum(-1).mean()
        )

    out = {
        "payoff_exact": paid_exact,
        "payoff_network": paid_network,
        "prediction_kl": kl(q),
        "prediction_kl_average_opponent": kl(np.broadcast_to(mean, p.shape)),
    }
    if decisions:
        ours, theirs, lost = (np.stack(x) for x in zip(*decisions, strict=True))
        out["kind_exact"], out["kind_network"] = (
            float(ours.mean()),
            float(theirs.mean()),
        )
        out["chance_gap"] = float(np.abs(ours - theirs).mean())
        out["cost"] = float(lost.mean() / exact.planner.game.payoff_range)
        out["opposite"] = float(((ours > 0.5) != (theirs > 0.5)).mean())
    return out
