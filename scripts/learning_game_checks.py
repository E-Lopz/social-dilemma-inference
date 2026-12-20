"""Check the learning game's claims, the sampled gradient's variance, and that the methods agree.

    uv run python scripts/learning_game_checks.py claims --config configs/learning_game.yaml --seed 0
    uv run python scripts/learning_game_checks.py variance --config ... --seed 0
    uv run python scripts/learning_game_checks.py agree --config ... --seed 0 --setting 1 --method mixture
    uv run python scripts/learning_game_checks.py compare --config ... --seed 0

The parts do not depend on each other, so they can run side by side.
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from sdi.agents.fixed import TFT
from sdi.agents.shaped import PathValues, alignment, shaped_signal, switch_probabilities
from sdi.inference.learning_game import (
    LearningGame,
    episode_weights,
    learning_game,
    objective,
    opponents,
    reach,
    shaped_backup,
    softmax,
    solve,
)
from sdi.training.experiment import make_env
from sdi.training.shaped import ShapedConfig, ShapedLearner, play_paths, train_shaped

REPO = Path(__file__).resolve().parents[1]


def build(
    config: dict, n_rounds: int, memory: str, eta: float, **kwargs
) -> LearningGame:
    env = make_env(**config["env"], n_rounds=n_rounds, noise=0.0)
    settings = {"gamma": config["gamma"], "alpha": config["alpha"]} | kwargs
    return learning_game(env, memory=memory, eta=eta, **settings)


# --- the report's objectives, by autograd (no messages: an independent referee) -----------


def surrogate(game: LearningGame, theta: torch.Tensor, terms: str) -> torch.Tensor:
    """``V1 + eta * shaping`` against today's opponent. ``terms``: "all" is Align (Eq. 40),
    "q2" only G_Q2 (AdAlign's Eq. 7), "joint" AdAlign's estimate of it (the report's
    S_joint, Eq. 56: our own move of the round held fixed)."""
    pi, old = theta.softmax(-1), torch.as_tensor(game.phi0).softmax(-1)
    rewards, X = torch.as_tensor(game.rewards.copy()), game.n_states
    over = torch.zeros(1, 3, dtype=torch.float64)
    after, start, layers = over, X, []
    for s in reversed(game.rounds):
        nexts = torch.as_tensor(game.next_state[s] - start)
        q = game.gamma * after[nexts]
        q = torch.cat([q[..., :2] + rewards[s], q[..., 2:]], dim=-1)
        p, o = pi[s], old[s]
        by_b = torch.einsum("xa,xabi->xbi", p, q)
        mean = torch.einsum("xb,xbi->xi", o, by_b)
        adv = by_b - mean[:, None]
        if terms == "all":
            gain = (o * adv[..., 0] * adv[..., 1]).sum(-1)
        elif terms == "q2":
            gain = (o * adv[..., 0].detach() * by_b[..., 1]).sum(-1)
        else:
            joint = (q[..., 0] - mean[:, None, None, 0]).detach()
            gain = torch.einsum("xa,xb,xab->x", p.detach(), o, joint * q[..., 1])
        entropy = -(p * torch.log_softmax(theta[s], -1)).sum(-1)
        shaping = mean[..., 2]
        if terms != "all":  # visits are held fixed: only the terms' Q2 moves
            fixed = torch.einsum("xa,xb,xab->x", p.detach(), o, q[..., 2])
            shaping = fixed
        after = torch.stack(
            [mean[..., 0] + game.alpha * entropy, mean[..., 1], shaping + gain], dim=-1
        )
        start = s.start
        layers.append(after)
    return after[0, 0] + game.eta * after[0, 2]


def surrogate_gradient(game: LearningGame, pi: np.ndarray, terms: str) -> np.ndarray:
    theta = torch.tensor(np.log(pi), requires_grad=True)
    return torch.autograd.grad(surrogate(game, theta, terms), theta)[0].numpy()


def climb(
    game: LearningGame, terms: str, steps: int = 1500, lr: float = 0.05
) -> np.ndarray:
    """The report's Section 7.2: Adam from the uniform policy."""
    theta = torch.zeros(game.phi0.shape, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr)
    for _ in range(steps):
        optimizer.zero_grad()
        (-surrogate(game, theta, terms)).backward()
        optimizer.step()
    return softmax(theta.detach().numpy())


# --- claims -------------------------------------------------------------------------------


def claims(config: dict, seed: int) -> dict:
    out: dict = {}
    rng = np.random.default_rng(seed)

    print(
        "Table 6 (exact J of each trained policy): report 4.945/5.313/5.679 first order,"
    )
    print(
        "4.944/5.167/4.983 naive + Eq. 7; S_joint at eta 1: report 5.092, second doc 4.98"
    )
    for eta in (0.2, 0.5, 1.0):
        game = build(config, 4, "full", eta)
        row = {}
        for terms in ("all", "q2", "joint"):
            pi = climb(game, terms)
            row[terms] = objective(game, pi)
            if terms == "all" and eta == 1.0:
                values = opponents(game, pi)[1][0]
                old = softmax(game.phi0)
                q2 = np.einsum("xa,xab->xb", pi, values.q[..., 1])
                a2 = q2 - (old * q2).sum(1, keepdims=True)
                g2 = np.zeros(game.n_states + 1)
                for s in game.rounds[:-1]:
                    for b in range(2):
                        g2[game.next_state[s][:, :, b]] = (g2[s] + a2[s, b])[:, None]
                out["min 1 + eta g2 at the first-order optimum"] = 1 + g2[:-1].min()
        row["ignore learning"] = objective(
            game,
            solve(dataclasses.replace(game, weights=(1.0,)), seed=0, n_starts=1).pi,
        )
        out[f"table 6, eta {eta}"] = row

    # The opponent's update needs our whole policy, not just the episode it saw.
    game = build(config, 2, "full", 1.0)
    pi = np.full((game.n_states, 2), 0.5)
    other = pi.copy()
    other[game.next_state[0, 1, 1]] = [0.9, 0.1]  # changed only after DD
    change = opponents(game, other)[0][1][0] - opponents(game, pi)[0][1][0]
    out["opponent's first move shifts by, if we change only after an unseen DD"] = (
        change[0]
    )

    # First order needs a small eta, not just a small beta = eta lambda / (1 - lambda).
    for survival in (0.01, 0.1, 0.5, 0.9):
        eta = 0.1 * (1 - survival) / survival
        n = int(np.ceil(np.log(1e-4) / np.log(survival)))
        weights = episode_weights(survival, n)
        game = build(config, 4, "full", eta, weights=weights)
        pi = climb(dataclasses.replace(game, eta=0.1, weights=(0.0, 1.0)), "all", 400)
        base = objective(dataclasses.replace(game, weights=(1.0,)), pi)
        theta = torch.tensor(np.log(pi))
        first = (
            surrogate(dataclasses.replace(game, eta=0.1), theta, "all").item() - base
        )
        true = objective(game, pi) - base
        out[f"beta 0.1, lambda {survival}: first-order gain / true gain"] = first / true

    # One-round matching game: uniform is stationary but not the best.
    game = build(config, 1, "full", 2.0, alpha=0.1)
    match = np.broadcast_to(np.eye(2)[None, :, :, None], (1, 2, 2, 2))
    grid = np.linspace(0.001, 0.999, 999)
    for eta in (2.0, 2.5, 3.0):
        g = dataclasses.replace(game, rewards=match, eta=eta)
        uniform = np.full((1, 2), 0.5)
        best = max(objective(g, np.array([[p, 1 - p]])) for p in grid)
        slope = np.abs(shaped_backup(g, uniform).gradient(g, uniform)).max()
        out[f"matching game, eta {eta}: slope at uniform, uniform, best"] = [
            slope, objective(g, uniform), best]  # fmt: skip

    # Theorem 3c: the analytic entropy does not always lower the variance.
    alpha, q = 0.5, np.array([1.0, 0.0])
    p = softmax(q / alpha)
    score = np.eye(2) - p
    soft = q - alpha * np.log(p)
    for name, adv in (("plain", soft - p @ soft), ("analytic entropy", q - p @ q)):
        g = adv[:, None] * score
        out[f"variance at the optimum, {name}"] = float(
            p @ (g**2).sum(1) - ((p @ g) ** 2).sum()
        )

    # Appendix A: with geometric termination the sampled learner's mean step has w, not P.
    # Seen while alive: gamma^t P(h). Undiscounted return over survived rounds: mean Q2.
    game = build(config, 3, "full", 1.0)
    pi = softmax(rng.normal(size=game.phi0.shape))
    old = softmax(game.phi0)
    draws = 400_000
    paths = play_paths(game, lambda s: pi[s], lambda s: old[s], lambda s: old[s],
                       np.array([1.0, 0, 0, 0]), draws, rng)  # fmt: skip
    alive = np.cumprod(
        np.c_[np.ones(draws), rng.random((draws, 2)) < game.gamma], axis=1
    )
    r2 = game.rewards[paths.x[:, :-1], paths.e[..., 0], paths.e[..., 1], 1] * alive
    togo = np.cumsum(r2[:, ::-1], axis=1)[:, ::-1]
    x = game.next_state[0, 0, 0]
    seen = (paths.x[:, 1] == x) & (alive[:, 1] > 0)
    step = np.mean(seen * ((paths.e[:, 1, 1] == 0) / old[x, 0] - 1) * togo[:, 1])
    q2 = np.einsum("a,ab->b", pi[x], opponents(game, pi)[1][0].q[x, ..., 1])
    a2, w = q2[0] - old[x] @ q2, reach(game, pi, old)[x]
    out["sampled learner after CC: mean step / A2, w, P"] = [
        step / a2,
        w,
        w / game.gamma,
    ]

    # LOQA / AdAlign: their gradient at a self-consistent opponent phi = eta Q2(pi, phi).
    errors = []
    for _ in range(20):
        g = build(config, 3, "full", 1.0, rho=0.0, weights=(0.0,) * 80 + (1.0,))
        g = dataclasses.replace(g, rewards=rng.normal(size=g.rewards.shape))
        pi = softmax(rng.normal(size=g.phi0.shape))
        policies, _ = opponents(g, pi)
        if np.abs(policies[-1] - policies[-2]).max() > 1e-10:
            continue
        total = shaped_backup(g, pi).gradient(g, pi)
        frozen = dataclasses.replace(g, phi0=np.log(policies[-1]), weights=(0.0, 1.0))
        one = shaped_backup(frozen, pi).gradient(frozen, pi)
        errors.append(np.linalg.norm(one - total) / np.linalg.norm(total))
    out["Eq. 44 at a fixed point, relative error (min, median, max)"] = [
        min(errors), float(np.median(errors)), max(errors)]  # fmt: skip

    ratios = []
    for _ in range(50):
        g = build(config, 3, "full", 1.0)
        g = dataclasses.replace(g, rewards=rng.normal(size=g.rewards.shape),
                                phi0=rng.normal(size=g.phi0.shape))  # fmt: skip
        pi = softmax(rng.normal(size=g.phi0.shape))
        v1 = surrogate_gradient(dataclasses.replace(g, eta=0.0), pi, "all")
        kept = surrogate_gradient(g, pi, "q2") - v1
        left = surrogate_gradient(g, pi, "all") - v1 - kept
        ratios.append(np.linalg.norm(left) / np.linalg.norm(kept))
    out["omitted / kept shaping terms, random games (5%, median, 95%)"] = list(
        np.quantile(ratios, [0.05, 0.5, 0.95])
    )
    return out


# --- variance -----------------------------------------------------------------------------


def exact_path_values(game: LearningGame, pi: np.ndarray, linear: bool) -> PathValues:
    (old, new), values = opponents(game, pi)
    q = np.stack([values[0 if linear else 1].q[..., 0], values[0].q[..., 1]], axis=-1)
    w, v = (
        np.zeros_like(q[..., 0]),
        PathValues(pi, old, new, q, np.zeros_like(q[..., 0])),
    )
    if linear:
        cov, W = alignment(v), np.zeros(game.n_states + 1)
        for s in reversed(game.rounds):
            w[s] = game.gamma * W[game.next_state[s]]
            W[s] = cov[s] + np.einsum("xa,xb,xab->x", pi[s], old[s], w[s])
    return dataclasses.replace(v, w=w)


def effective_share(game: LearningGame, pi: np.ndarray) -> float:
    """``1 / E[R_T^2]``, exactly: the share of today's episodes that still count after
    weighting them to the updated opponent. E[R^2] is a forward pass with pi2'^2 / pi2."""
    old, new = opponents(game, pi)[0]
    mass = np.zeros(game.n_states + 1)
    mass[0] = 1.0
    for s in game.rounds:
        flow = np.einsum("x,xa,xb->xab", mass[s], pi[s], new[s] ** 2 / old[s])
        np.add.at(mass, game.next_state[s], flow)
    return float(1 / mass[-1])


def variance(config: dict, seed: int) -> dict:
    settings, out = config["variance"], {}
    rng = np.random.default_rng(seed)
    print("error of one gradient estimate / size of the true gradient, "
          f"{settings['batch']} episodes, exact critics (median of repeats)")  # fmt: skip
    for T in settings["rounds"]:
        for eta in settings["eta"]:
            game = build(config, T, settings["memory"], eta)
            solution = solve(game, seed=seed, n_starts=1, iterations=300)
            # Halfway to the solution: at the solution itself the true gradient is 0.
            pi = softmax(0.5 * np.log(np.maximum(solution.pi, 1e-12)))
            truth = shaped_backup(game, pi).gradient(game, pi)
            row = {"share of episodes that count": effective_share(game, pi)}
            for name in ("linear", "ratio", "mixture", "ratio, own move sampled",
                         "mixture, own move sampled"):  # fmt: skip
                estimator = name.split(",")[0]
                switch = switch_probabilities(T, estimator)
                v = exact_path_values(game, pi, estimator == "linear")
                errors = []
                for _ in range(settings["repeats"]):
                    paths = play_paths(
                        game, v.pi.__getitem__, v.old.__getitem__,
                        v.new.__getitem__, switch, settings["batch"], rng,
                    )  # fmt: skip
                    x = paths.x[:, :-1]
                    on = PathValues(
                        *(getattr(v, f)[x] for f in ("pi", "old", "new", "q", "w"))
                    )
                    signal = shaped_signal(
                        on, paths.e[..., 1], game.kernel, switch,
                        alpha=game.alpha, eta=eta, estimator=estimator,
                    )  # fmt: skip
                    grads = pi[x] * signal
                    if "sampled" in name:
                        own = paths.e[..., 0, None]
                        grads = np.take_along_axis(signal, own, -1) * (
                            (np.arange(2) == own) - pi[x]
                        )
                    grads = grads * game.gamma ** np.arange(T)[:, None] / len(x)
                    estimate = np.zeros_like(pi)
                    np.add.at(estimate, x, grads)
                    errors.append(
                        np.linalg.norm(estimate - truth) / np.linalg.norm(truth)
                    )
                row[name] = float(np.median(errors))
            first = surrogate_gradient(game, pi, "all")
            row["linear, bias alone"] = np.linalg.norm(first - truth) / np.linalg.norm(
                truth
            )
            out[f"T {T}, eta {eta}"] = row
            show({f"T {T}, eta {eta}": row})
    return out


# --- agreement ----------------------------------------------------------------------------


class ExactCritics(ShapedLearner):
    """The sampled method with the true values in place of its learned critics: what is
    left is the noise of the episodes and, with a network, the policy's own error."""

    def step(self) -> None:
        linear = self.config.estimator == "linear"
        v = exact_path_values(self.game, self.policy(), linear)
        self._true = (v.q[..., 0], v.q[..., 1], v.w)
        super().step()

    def _update_critic(self, i: int, paths) -> None:
        pass

    def _q(self, i: int, states: np.ndarray) -> np.ndarray:
        return self._true[i][states]


def agree(config: dict, seed: int, setting: int, method: str, folder: Path) -> dict:
    """One method on one setting. Saves its policy, so ``compare`` can put them together."""
    settings = config["agree"]
    game = build(config, **settings["settings"][setting])
    start, extra = time.perf_counter(), {}
    if method in ("exact", "exact_tft"):
        near = 0.9 * TFT[game.last] + 0.05 if method == "exact_tft" else None
        best = solve(game, seed=seed, n_starts=1, iterations=800, tol=1e-6, first=near)
        pi, extra = best.pi, {"converged": best.converged}
    elif method == "ignore":
        one = dataclasses.replace(game, weights=(1.0,))
        pi = solve(one, seed=0, n_starts=1, iterations=800, tol=1e-6).pi
    else:
        estimator, _, variant = method.partition("_")
        lr, hidden = settings["lr"], 0
        if variant.startswith("net"):
            lr, hidden = settings["net"]["lr"], settings["net"]["hidden"]
        run = ShapedConfig(
            estimator, settings["iterations"], settings["batch_size"], lr, hidden
        )
        if variant.endswith("exactq"):
            learner = ExactCritics(game, run, seed)
            for _ in range(run.iterations):
                learner.step()
        else:
            *_, (_, learner) = train_shaped(game, run, seed, log_every=10**9)
        pi = learner.policy()
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"agree{setting}_{method}.npy", pi)
    seconds = time.perf_counter() - start
    return {"value": objective(game, pi), "seconds": seconds} | extra


def compare(config: dict, folder: Path) -> dict:
    """Every method's J, and how far its policy is from the exact one where play goes:
    the chance of cooperating, averaged with the reach w of the exact solution."""
    out = {}
    for i, setting in enumerate(config["agree"]["settings"]):
        game, row = build(config, **setting), {}
        best = np.load(folder / f"agree{i}_exact.npy")
        w = reach(game, best, opponents(game, best)[0][1])
        for method in METHODS:
            path = folder / f"agree{i}_{method}.npy"
            if path.exists():
                pi = np.load(path)
                gap = float(w @ np.abs(pi - best)[:, 0] / w.sum())
                row[method] = [round(objective(game, pi), 3), round(gap, 3)]
        out[json.dumps(setting)] = row
    return out


METHODS = ("ignore", "exact", "exact_tft", "mixture", "ratio", "linear",
           "mixture_exactq", "linear_exactq", "mixture_net", "linear_net",
           "mixture_net_exactq", "linear_net_exactq")  # fmt: skip


def show(out: dict) -> None:
    for name, value in out.items():
        print(f"  {name}: {json.dumps(value, default=float)}"[:400], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["claims", "variance", "agree", "compare"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--setting", type=int, default=0, help="for agree")
    parser.add_argument("--method", choices=METHODS, default="exact", help="for agree")
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = REPO / "outputs" / args.config.stem / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.part == "agree":
        out = agree(config, args.seed, args.setting, args.method, folder)
        name = f"agree{args.setting}_{args.method}"
    else:
        parts = {"claims": claims, "variance": variance}
        name = args.part
        out = (
            compare(config, folder)
            if name == "compare"
            else parts[name](config, args.seed)
        )
    if args.part != "variance":
        show(out)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
