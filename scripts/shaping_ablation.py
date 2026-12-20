"""How much of the gain from shaping one learner does each method recover?

    uv run python scripts/shaping_ablation.py fixed --config configs/shaping_ablation.yaml
    uv run python scripts/shaping_ablation.py run --config configs/shaping_ablation.yaml --seed 42
    uv run python scripts/shaping_ablation.py table --config configs/shaping_ablation.yaml
    uv run python scripts/shaping_ablation.py check --config configs/shaping_ablation.yaml --seed 0

Every method trains against the same learner: it starts uniform and updates once. Whatever a
method believes or maximises, its policy is scored by the exact J = V1(pi, softmax(phi +
eta Q2)), entropy included, so what differs is only what the method leaves out:

- ignore: believes that the opponent does not learn.
- loqa_temp1: exact, but believes pi2' = softmax(Q2 / 1), LOQA's model of the opponent. From a
  uniform start the true opponent is softmax(eta Q2), so this is exact with the wrong eta.
- eq7: first order with AdAlign's Eq. 7 only (q2, how we move the opponent's values).
- first_order: all of the report's terms (q2, q1 and w), ``sdi/agents/shaped.py``.
- exact: no approximation, the best possible if its climb finds the top.

A config may name the ``methods`` to run (default all; ignore and exact are always needed).
``fixed`` runs what uses no seed and ``run`` the rest, for one seed. An exact climb can end on
a local optimum, so it has several starts, and ``table`` keeps the one that does best on the
method's *own* objective: picking by J would use what the method does not know. Saves
``outputs/shaping_ablation/<config name>/<fixed or seed<seed>>/results.json``.
"""

import argparse
import dataclasses
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml
from learning_game_checks import climb, exact_path_values, surrogate_gradient

from sdi.agents.fixed import TFT
from sdi.agents.shaped import PathValues, centred, shaped_signal
from sdi.inference.learning_game import (
    LearningGame,
    learning_game,
    objective,
    softmax,
    solve,
)
from sdi.training import shaped as training
from sdi.training.experiment import make_env

REPO = Path(__file__).resolve().parents[1]
METHODS = ("ignore", "loqa_temp1", "eq7", "first_order", "exact")


def build(config: dict, name: str, setting: str, **change) -> LearningGame:
    s = config["settings"][setting]
    env = make_env(**config["games"][name], n_rounds=s["n_rounds"], noise=0.0)
    options = {"gamma": s["gamma"], "alpha": config["alpha"], "eta": s["eta"]} | change
    return learning_game(env, memory=s["memory"], **options)


# --- AdAlign's Eq. 7 ----------------------------------------------------------------------


def eq7_signal(
    values: PathValues,
    played: np.ndarray,
    kernel: np.ndarray,
    *,
    alpha: float,
    eta: float,
) -> np.ndarray:
    """``shaped_signal`` with only the q2 part of the shaping,

        S_t(a) = Q1(x_t, a) - alpha log pi(a | x_t)
                 + eta [sum_{k<t} A1(x_k, b_k) Q2(x_t, a)
                        + sum_b pi2(b) A1(x_t, b) Q2(x_t, a, b)],

    that is without A2 (how we move our own values, q1) and W (which states we visit, w).
    Only for games without action errors, where ``kernel`` is the identity.
    """
    if not np.allclose(kernel, np.eye(len(kernel))):
        raise ValueError("eq7_signal does not handle action errors")
    v = values
    a1 = centred(np.einsum("...a,...ab->...b", v.pi, v.q[..., 0]), v.old)
    q1 = np.einsum("...b,...ab->...a", v.old, v.q[..., 0])
    q2 = np.einsum("...b,...ab->...a", v.old, v.q[..., 1])
    credit = np.take_along_axis(a1, played[..., None], axis=-1)[..., 0]
    before = np.cumsum(credit, axis=1) - credit
    same_round = np.einsum("...b,...ab->...a", v.old * a1, v.q[..., 1])
    soft = q1 - alpha * np.log(np.maximum(v.pi, 1e-300))
    return centred(soft + eta * (before[..., None] * q2 + same_round), v.pi)


class Eq7Learner(training.ShapedLearner):
    """The first-order method, critics and all, climbing along ``eq7_signal``."""

    def step(self) -> None:
        with mock.patch.object(training, "shaped_signal", eq7_signal):
            super().step()


# --- runs ---------------------------------------------------------------------------------


def methods(config: dict) -> tuple[str, ...]:
    """The config's ``methods``, all of them if it names none. ignore and exact are needed
    for the share of the gain."""
    chosen = tuple(config.get("methods", METHODS))
    if unknown := set(chosen) - set(METHODS):
        raise ValueError(f"unknown methods {unknown}")
    if not {"ignore", "exact"} <= set(chosen):
        raise ValueError("methods must include ignore and exact")
    return chosen


def jobs(config: dict, seed: int | None) -> list[tuple]:
    """``(game, setting, method, start)``, the longest first. ``start`` is where an exact
    climb begins; the sampled methods always begin at uniform."""
    out = []
    for name, (setting, s) in itertools.product(
        config["games"], config["settings"].items()
    ):
        if seed is None:
            starts = {"ignore": ["uniform"], "loqa_temp1": ["uniform", "tft"],
                      "exact": ["uniform", "tft", "first_order"]}  # fmt: skip
        else:
            starts = {m: ["random"] for m in ("loqa_temp1", "exact")}
            starts |= {m: ["uniform"] for m in ("eq7", "first_order")}
        if s["eta"] == 1.0:
            del starts["loqa_temp1"]  # its eta is the true one, so it is exact
        out += [(name, setting, m, start) for m in starts for start in starts[m]
                if m in methods(config)]  # fmt: skip
    return sorted(out, key=lambda j: config["settings"][j[1]]["n_rounds"], reverse=True)


def first_policy(game: LearningGame, start: str, seed: int | None) -> np.ndarray | None:
    if start == "tft":
        return 0.9 * TFT[game.last] + 0.05
    if start == "first_order":
        return climb(game, "all", steps=800)
    if start == "random":
        return softmax(2 * np.random.default_rng(seed).normal(size=game.phi0.shape))
    return None  # uniform


def work(config: dict, seed: int | None, job: tuple) -> dict:
    torch.set_num_threads(1)
    name, setting, method, start = job
    game, began, extra = build(config, name, setting), time.perf_counter(), {}
    if method in ("eq7", "first_order"):
        assert seed is not None
        learner = {"eq7": Eq7Learner, "first_order": training.ShapedLearner}[method](
            game, training.ShapedConfig(**config["training"]), seed
        )
        for _ in range(config["training"]["iterations"]):
            learner.step()
        pi = learner.policy()
    else:
        believed, iterations = game, config["settings"][setting]["iterations"]
        if method == "ignore":
            believed = dataclasses.replace(game, weights=(1.0,))
        elif method == "loqa_temp1":
            believed = build(config, name, setting, rho=0.0, eta=1.0)
        else:
            more = config["exact_iterations"].get(name, {})
            iterations = more.get(setting, iterations)
        # The climb has one start, given by ``first``, so ``solve`` never uses its seed.
        best = solve(believed, seed=0, n_starts=1, iterations=iterations, tol=1e-6,
                     first=first_policy(game, start, seed))  # fmt: skip
        pi, extra = best.pi, {"own": best.value, "converged": best.converged}
    seconds = time.perf_counter() - began
    row = {"game": name, "setting": setting, "method": method, "start": start}
    return row | {"J": objective(game, pi), "seconds": seconds} | extra


def run(config: dict, seed: int | None, workers: int) -> list[dict]:
    done, todo = [], jobs(config, seed)
    with ProcessPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(work, config, seed, j) for j in todo]):
            r = future.result()
            done.append(r)
            print(f"{len(done):3d}/{len(todo)} {r['game']:9s} {r['setting']:11s} "
                  f"{r['method']:11s} {r['start']:11s} J {r['J']:8.4f} "
                  f"converged {r.get('converged', '-')} ({r['seconds']:.0f}s)", flush=True)  # fmt: skip
    return done


# --- table --------------------------------------------------------------------------------


def table(config: dict, folder: Path) -> None:
    """J of every method, and its share of the gain, (J - ignore) / (exact - ignore)."""
    rows = []
    for part in ("fixed", *(f"seed{s}" for s in config["seeds"])):
        rows += json.loads((folder / part / "results.json").read_text(encoding="utf-8"))
    for name, setting in itertools.product(config["games"], config["settings"]):
        found = {m: [r for r in rows
                     if (r["game"], r["setting"], r["method"]) == (name, setting, m)]
                 for m in methods(config)}  # fmt: skip
        best = {m: max(found[m], key=lambda r: r["own"])
                for m in ("ignore", "loqa_temp1", "exact") if found.get(m)}  # fmt: skip
        low, gain = best["ignore"]["J"], best["exact"]["J"] - best["ignore"]["J"]
        print(f"\n{name}, {setting}")
        for method in methods(config):
            if not found[method]:
                print(f"  {method:12s} the same as exact, as eta is 1")
                continue
            J = np.array([r["J"] for r in found[method]])
            if method in best:
                b = best[method]
                J_mean, spread = b["J"], ""
                note = (
                    f"{sum(r['converged'] for r in found[method])}/{len(J)} converged"
                )
                note += f", this one {'did' if b['converged'] else 'did NOT'} ({b['start']} start)"
                note += f", J from {J.min():.4f} to {J.max():.4f}"
            else:
                J_mean, spread = J.mean(), f" +- {J.std(ddof=1):.4f}"
                note = f"{len(J)} seeds"
            share = (J_mean - low) / gain
            print(f"  {method:12s} {J_mean:8.4f}{spread:10s} {share:5.0%}   {note}")


# --- check --------------------------------------------------------------------------------


def check(config: dict, seed: int) -> None:
    """Two claims this rests on: both sampled signals average to the gradient of their
    objective (every episode enumerated, against autograd), and from a uniform start
    LOQA's model with the true eta is the true learner."""
    rng = np.random.default_rng(seed)
    T, setting = 4, "T4 eta1"
    for name in config["games"]:
        game = build(config, name, setting)
        pi, old = softmax(rng.normal(size=game.phi0.shape)), softmax(game.phi0)
        v = exact_path_values(game, pi)
        e = np.array(list(itertools.product(range(2), repeat=2 * T))).reshape(-1, T, 2)
        x, chance = np.zeros((len(e), T), dtype=int), np.ones(len(e))
        for t in range(T):
            a, b = e[:, t].T
            chance *= pi[x[:, t], a] * old[x[:, t], b]
            if t < T - 1:
                x[:, t + 1] = game.next_state[x[:, t], a, b]
        on_paths = PathValues(pi[x], old[x], v.q[x], v.w[x])
        for terms, signal in (("q2", eq7_signal), ("all", shaped_signal)):
            s = signal(on_paths, e[..., 1], game.kernel, alpha=game.alpha, eta=game.eta)
            s = s * game.gamma ** np.arange(T)[:, None] * chance[:, None, None]
            ours = np.zeros_like(pi)
            np.add.at(ours, x, pi[x] * s)
            error = np.abs(ours - surrogate_gradient(game, pi, terms)).max()
            print(f"{name}, terms {terms}: signal against autograd, error {error:.1e}")
    worst = 0.0
    for name, setting in itertools.product(config["games"], config["settings"]):
        true, loqa = build(config, name, setting), build(config, name, setting, rho=0.0)
        for _ in range(5):
            pi = softmax(2 * rng.normal(size=true.phi0.shape))
            J = objective(true, pi)
            worst = max(worst, abs(objective(loqa, pi) - J) / abs(J))
    print(
        f"LOQA's model with the true eta: largest relative difference in J {worst:.1e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["fixed", "run", "table", "check"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="for run and check")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if (args.seed is None) != (args.part in ("fixed", "table")):
        parser.error("run and check need --seed; fixed and table take none")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    folder = REPO / "outputs" / "shaping_ablation" / args.config.stem
    if args.part == "table":
        table(config, folder)
    elif args.part == "check":
        check(config, args.seed)
    else:
        rows = run(config, args.seed, args.workers)
        folder /= "fixed" if args.seed is None else f"seed{args.seed}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "results.json"
        path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
