"""Look inside the planner while it plays: what it believes, predicts and intends.

    uv run python scripts/study_probe.py --config configs/study_ipd.yaml \
        --design Base --design Astar --jobs 6
    uv run python scripts/study_probe.py --config configs/study_ipd.yaml --report

Three questions, per opponent of the config (seeds and games as the config says):

1. How good could a reply be? For a memory-1 opponent the best reply is exact, by
   dynamic programming over the rounds (hard max, own payoff, the game's true errors):

       Q_t(s, a) = sum_{x0, x1} K(x0 | a) e(x1 | s) [u0(x0, x1) + V_{t+1}(s')],
       V_t(s) = max_a Q_t(s, a),  V_T = 0.

2. What does not knowing the opponent cost? ``oracle`` is the design's own planner
   told the opponent's true type (one type, prior 1), so what it loses to the best
   reply is the planner's, and what the design loses to the oracle is the filter's.

3. Is the filter's prediction any good? Before each round the filter gives
   p(opponent's executed move); we record its log score log p(move seen) (a proper
   scoring rule: the truth scores best on average), and how often the opponent
   cooperated when it said so (calibration).

It also records, per round, the belief over the types and how often we intend to
cooperate, and how we answer each outcome of the last round (our own "memory-1
table" as played). Saved to ``outputs/study_probe/<config>/``; ``--report`` prints
the tables of a saved run.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from sdi.agents.bayesian_tom import SymmetricGameBeliefs
from sdi.agents.planner_agent import PlannerAgent
from sdi.agents.tom_type import ReciprocatorType
from sdi.envs import START, IteratedMatrixGame
from sdi.evaluation.compare import _seed
from sdi.evaluation.players import make_players
from sdi.inference.history_planner import Planner
from sdi.inference.learner_types import QLearnerType, learner_type
from sdi.inference.opponent_models import executed_table, noise_kernel
from sdi.inference.opponent_types import TableType
from sdi.training.experiment import make_env
from sdi.training.rollout import play

REPO = Path(__file__).resolve().parents[1]
BINS = 10
_CONFIG: dict = {}
_CACHE: dict = {}


class Probe(PlannerAgent):
    """A ``PlannerAgent`` that writes down what it thought, round by round."""

    def reset(self, batch_size: int) -> None:
        super().reset(batch_size)
        self.said: list[np.ndarray] = []  # p(opponent cooperates), before each round
        self.seen: list[np.ndarray] = []  # did it (executed)
        self.belief: list[np.ndarray] = []  # mean belief before each round
        self.intend: list[np.ndarray] = []  # our intended p(cooperate)

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        obs = np.asarray(obs)
        if self._last is not None:
            games = np.arange(len(obs))
            # the prediction made before the round we now see the outcome of
            self.said.append(
                self.planner.predictive(self._memory)[games, self._last, 0]
            )
            self.seen.append((obs - 1) % 2 == 0)
            self._memory = self.planner.update(self._memory, self._last, obs)
        self._last = obs.copy()
        self.belief.append(self.planner.belief(self._memory).mean(axis=0))
        policy = self.planner.policy(self._memory, obs)
        self.intend.append(policy[:, 0])
        draws = rng.random((len(policy), 1))
        return (draws > policy.cumsum(axis=1)[:, :-1]).sum(axis=1)


def best_reply(env: IteratedMatrixGame, table: np.ndarray) -> float:
    """The best payoff per round against a memory-1 table (module docstring)."""
    n = env.n_actions
    seen = env.observe(np.arange(env.n_states), 1)
    theirs = executed_table(env, table)[seen]  # [s, x1]
    kernel = noise_kernel(env)
    u0 = np.asarray(env.stage.payoffs[0], dtype=float)
    v = np.zeros(env.n_states)
    for _ in range(env.n_rounds):
        after = (u0 + v[1:].reshape(n, n))[None] * theirs[:, None, :]  # [s, x0, x1]
        v = (after.sum(axis=2) @ kernel.T).max(axis=1)
    return float(v[START] / env.n_rounds)


def true_type(assumed, game, name, spec, players):
    """The opponent as a type of the planner's model, with its care; None if it is not
    one type (a switcher, another planner)."""
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind in ("memory_one", "extortion"):
        return TableType(assumed, players[name].table), 0.0
    if kind == "bayesian_tom":
        tables = {k: players[k].table for k in spec["knows"]}
        noise = max(game.noise, spec["min_noise"])
        beliefs = SymmetricGameBeliefs(
            tables, game=game.stage, noise=noise, prior=spec["prior"]
        )
        return ReciprocatorType(assumed, beliefs), 1.0
    if kind == "q_learner":
        return QLearnerType(assumed, **spec), 0.0
    if kind == "learner":
        return learner_type(assumed, **spec), 0.0
    return None


def _setup(noise: float):
    if noise not in _CACHE:
        env = make_env(**_CONFIG["env"], noise=noise)
        players = {p.name: p for p in make_players(env, _CONFIG["players"])}
        _CACHE[noise] = (env, players)
    return _CACHE[noise]


def _start(config: dict) -> None:
    _CONFIG.update(config)


def _task(task: tuple) -> tuple:
    noise, seed, design, opponent = task
    env, players = _setup(noise)
    rng = np.random.default_rng(_seed(seed, noise, design, opponent))
    spec = _CONFIG["players"][opponent]
    out: dict = {}
    if design.startswith("oracle"):
        base = players[_CONFIG["oracle_of"]].make().planner
        found = true_type(base.env, env, opponent, spec, players)
        if found is None:
            return task, None
        kind, care = found
        depth = int(design[6:] or base.depth)
        planner = Planner(
            base.env,
            [kind],
            prior=np.ones(1),
            care=np.array([care]),
            alpha=base.alpha,
            depth=depth,
            if_returned=base.if_returned,
        )
        me = PlannerAgent(planner)
    else:
        me = players[design].make()
        if isinstance(me, PlannerAgent):
            me = Probe(me.planner)
    roll = play(env, [me, players[opponent].make()], _CONFIG["n_games"], rng)
    out["payoff"] = roll.rewards.mean(axis=(0, 1)).tolist()
    moves = (roll.obs[:, 1:, 0] - 1) // 2  # our executed moves, rounds 0 .. T - 2
    theirs = (roll.obs[:, 1:, 0] - 1) % 2
    out["we_cooperate"] = (moves == 0).mean(axis=0).tolist()
    out["they_cooperate"] = (theirs == 0).mean(axis=0).tolist()
    out["first"] = float((roll.actions[:, 0, 0] == 0).mean())  # intended, round 1
    # our intended move after each outcome of the round before: [outcome, (C, D)]
    before = roll.obs[:, 1:, 0] - 1  # 2 ours + theirs
    after = roll.actions[:, 1:, 0]
    out["answers"] = [
        [int(((before == s) & (after == a)).sum()) for a in range(2)] for s in range(4)
    ]
    if isinstance(me, Probe):
        said, seen = np.array(me.said), np.array(me.seen)  # [T - 1, B]
        p = np.where(seen, said, 1 - said)
        out["log_score"] = np.log(p).mean(axis=1).tolist()
        bins = np.minimum((said * BINS).astype(int), BINS - 1)
        out["bins"] = [
            [
                int((bins == b).sum()),
                float(said[bins == b].sum()),
                int(seen[bins == b].sum()),
            ]
            for b in range(BINS)
        ]
        out["belief"] = np.array(me.belief).tolist()
        out["intend"] = np.array(me.intend).mean(axis=1).tolist()
    if spec["kind"] in ("memory_one", "extortion"):
        out["best_reply"] = best_reply(env, players[opponent].table)
        # the truth's own log score: what a filter that knew the table would get
        e = executed_table(env, players[opponent].table)[
            env.observe(roll.obs[:, :-1, 0], 1)
        ]
        p = np.take_along_axis(e, theirs[..., None], axis=2)[..., 0]
        out["truth_log_score"] = float(np.log(np.maximum(p, 1e-12)).mean())
    return task, out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--design", action="append", default=[])
    parser.add_argument("--oracle-of", help="the design whose planner the oracle uses")
    parser.add_argument("--oracle-depth", type=int, action="append", default=[])
    parser.add_argument("--opponent", action="append")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--tag", default="probe")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config["oracle_of"] = args.oracle_of
    out = REPO / "outputs" / "study_probe" / args.config.stem
    out.mkdir(parents=True, exist_ok=True)
    if args.report:
        report(json.loads((out / f"{args.tag}.json").read_text()), config)
        return
    opponents = args.opponent or list(
        dict.fromkeys(o for g in config["groups"].values() for o in g)
    )
    designs = list(args.design)
    if args.oracle_of:
        designs += [f"oracle{d}" for d in args.oracle_depth] or ["oracle"]
    tasks = [
        (n, s, d, o)
        for n in config["noise"]
        for d in designs
        for s in config["seeds"]
        for o in opponents
    ]
    saved: dict = {}
    with Pool(args.jobs, initializer=_start, initargs=(config,)) as pool:
        for (noise, seed, design, opponent), result in pool.imap_unordered(
            _task, tasks
        ):
            if result is not None:
                saved.setdefault(f"{noise:g}", {}).setdefault(design, {}).setdefault(
                    opponent, {}
                )[str(seed)] = result
    (out / f"{args.tag}.json").write_text(json.dumps(saved) + "\n")
    print(f"saved {out / (args.tag + '.json')}")


def _mean(runs: dict, key: str) -> np.ndarray:
    return np.mean([np.asarray(r[key], dtype=float) for r in runs.values()], axis=0)


def report(saved: dict, config: dict) -> None:
    groups = config["groups"]
    for noise, designs in saved.items():
        print(f"\n=== action-error rate {noise} ===")
        names = [d for d in designs if not d.startswith("oracle")]
        oracles = [d for d in designs if d.startswith("oracle")]
        opponents = [o for g in groups.values() for o in g]
        pay = {
            d: {o: _mean(r, "payoff")[0] for o, r in designs[d].items()}
            for d in designs
        }
        # 1 and 2: best reply, oracle, designs
        head = "".join(f"{d[:10]:>11}" for d in ["best reply", *oracles, *names])
        print(f"payoff per round\n  {'':<14}{head}")
        first = designs[names[0]]
        fixed = [o for o in opponents if "best_reply" in next(iter(first[o].values()))]
        for o in opponents:
            best = _mean(first[o], "best_reply") if o in fixed else np.nan
            cells = [best] + [pay[d].get(o, np.nan) for d in [*oracles, *names]]
            print(f"  {o:<14}" + "".join(f"{v:11.3f}" for v in cells))
        print("  means:")
        for label, members in [
            ("memory-1 opponents", fixed),
            *[(g, m) for g, m in groups.items()],
        ]:
            best = (
                np.mean([_mean(first[o], "best_reply") for o in members])
                if all(o in fixed for o in members)
                else np.nan
            )
            cells = [best]
            for d in [*oracles, *names]:
                have = [pay[d][o] for o in members if o in pay[d]]
                cells.append(np.mean(have) if len(have) == len(members) else np.nan)
            print(f"  {label[:14]:<14}" + "".join(f"{v:11.3f}" for v in cells))
        # 3: the filter's predictions
        print(
            "filter: log score of the opponent's next move, nats per round (0 is certain and right; coin flip -0.693)"
        )
        print(f"  {'':<14}{'truth':>9}" + "".join(f"{d[:10]:>11}" for d in names))
        for label, members in groups.items():
            truth = [_mean(first[o], "truth_log_score") for o in members if o in fixed]
            cells = "".join(
                f"{np.mean([_mean(designs[d][o], 'log_score').mean() for o in members]):11.3f}"
                if all(
                    "log_score" in next(iter(designs[d][o].values())) for o in members
                )
                else f"{'':>11}"
                for d in names
            )
            t = f"{np.mean(truth):9.3f}" if len(truth) == len(members) else f"{'':>9}"
            print(f"  {label[:14]:<14}{t}{cells}")
        for d in names:
            runs = [r for o in opponents for r in designs[d][o].values() if "bins" in r]
            if not runs:
                continue
            bins = np.sum([r["bins"] for r in runs], axis=0)  # [bin, (n, said, seen)]
            n = np.maximum(bins[:, 0], 1)
            gap = np.abs(bins[:, 1] / n - bins[:, 2] / n)
            ece = float((bins[:, 0] * gap).sum() / bins[:, 0].sum())
            said = " ".join(f"{v:.2f}" for v in bins[:, 1] / n)
            seen = " ".join(f"{v:.2f}" for v in bins[:, 2] / n)
            print(
                f"  {d}: calibration error {ece:.3f}\n    it said cooperate {said}\n    it happened       {seen}"
            )
        # 4: how we play
        print(
            "how we play: first move, then how often we intend C after CC, CD, DC, DD (our move first)"
        )
        for d in names:
            print(f"  {d}")
            for label, members in groups.items():
                firsts = np.mean([_mean(designs[d][o], "first") for o in members])
                ans = np.sum([_mean(designs[d][o], "answers") for o in members], axis=0)
                table = ans[:, 0] / np.maximum(ans.sum(axis=1), 1)
                print(
                    f"    {label[:14]:<14} first {firsts:.2f}   "
                    + "  ".join(f"{v:.2f}" for v in table)
                )


if __name__ == "__main__":
    main()
