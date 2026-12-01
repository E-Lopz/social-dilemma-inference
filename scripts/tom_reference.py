# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "numpy<2",
#     "scipy",
#     "pandas",
#     "seaborn",
#     "matplotlib",
#     "joblib",
#     "tqdm",
#     "networkx",
#     "iteround",
#     "icecream",
#     "pyyaml",
# ]
# ///
"""Run the reference Bayesian ToM code (third_party/evolution) and save its numbers.

Step 0 of the reproduction of Kleiman-Weiner et al. (2025): before porting the agent
to `sdi/`, record what the authors' own code outputs, so the port has something to be
checked against.

The reference code needs old NumPy (`np.NaN`) and has its own dependencies, so this
script declares them inline and runs in its own environment, not the project's:

    uv run --script scripts/tom_reference.py --config configs/tom_reference.yaml --seed 0

Two kinds of numbers are saved, both produced by the reference agents and games:

- beliefs: the observer's posterior over the type of player A after short scripted
  histories. No randomness, so the port must match these to numerical precision.
- ipd: per-round payoffs of the reciprocator against each fixed strategy and against
  itself. Random (action errors), so the port is compared in distribution.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO / "third_party" / "evolution"


def load_upstream():
    """Import the reference modules with caching, plotting windows and threads off.

    `params.memoized = False` must be set before `utils` is imported, otherwise the
    reference code caches results in `~/evocache`, outside this repo.
    """
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(UPSTREAM))
    import params

    params.memoized = False
    params.n_jobs = 1
    params.disable_tqdm = True

    import agents
    import games
    import scenarios
    from experiment_utils import unordered

    return params, agents, games, scenarios, unordered


def play(params, games, player_types, cfg, seed, spy_on=None):
    """One repeated game between `player_types`.

    Returns each player's total payoff, the reference code's per-round record
    (actions, who decided, and every player's beliefs after the round) and, for the
    player in seat `spy_on`, the probability with which it intended to give each round.

    Same steps as `experiments.matchup` in the reference code, minus its cache, and
    with the seed passed in (theirs is the trial index). Given the same seed and the
    same player order, the payoffs are identical to theirs.
    """
    np.random.seed(seed)
    random.seed(seed)
    game = getattr(games, cfg["game"])(
        rounds=cfg["rounds"],
        cost=cfg["cost"],
        benefit=cfg["benefit"],
        tremble=cfg["tremble"],
    )
    genomes = [params.default_genome(agent_type=t) for t in player_types]
    players = np.array([g["type"](g, i) for i, g in enumerate(genomes)])
    p_give = []
    if spy_on is not None:
        # A player decides by calling its own `decide_likelihood` with no error
        # (`Agent.decide`), once per round. Wrap it to keep what it returns; this
        # draws no random numbers, so the game is unchanged.
        decide_likelihood = players[spy_on].decide_likelihood

        def recording(game, agent_ids, tremble):
            assert tremble == 0
            ps = decide_likelihood(game, agent_ids, tremble=tremble)
            p_give.append(float(ps[game.actions.index("give")]))
            return ps

        players[spy_on].decide_likelihood = recording
    fitness, _, record = game.play(players, players, tremble=cfg["tremble"])
    return fitness, record, p_give


def population(ag, cfg):
    """The fixed strategies of the config and a reciprocator that reasons about them."""
    fixed = {
        name: ag.ZDAgent(B=cfg["benefit"], C=cfg["cost"], chi=2, subtype_name=name)
        if name == "Extort2"
        else getattr(ag, name)
        for name in cfg["opponents"]
    }
    reciprocator = ag.WeAgent(
        prior=cfg["prior"], beta=cfg["beta"], agent_types=("self", *fixed.values())
    )
    return fixed, reciprocator


def run_ipd(params, ag, games, unordered, cfg, seed):
    fixed, reciprocator = population(ag, cfg)
    results = {}
    for name, opponent in {"self": reciprocator, **fixed}.items():
        # The reference code sorts the players by name before seating them, and the
        # seat decides which random draws a player gets. Seat them the same way, so a
        # seed here gives the same game as the same trial index there.
        seats = unordered((reciprocator, opponent))
        me = seats.index(reciprocator)
        totals = np.array(
            [
                play(params, games, seats, cfg, seed + trial)[0]  # payoffs only
                for trial in range(cfg["trials"])
            ]
        )
        per_round = totals[:, [me, 1 - me]] / cfg["rounds"]
        sem = per_round.std(axis=0, ddof=1) / np.sqrt(cfg["trials"])
        results[name] = {
            "reciprocator_mean": per_round[:, 0].mean(),
            "reciprocator_sem": sem[0],
            "opponent_mean": per_round[:, 1].mean(),
            "opponent_sem": sem[1],
        }
    return results


def run_traces(params, ag, games, unordered, cfg, seed, game):
    """Round-by-round beliefs and intentions of the reciprocator in a few IPD games.

    These are the exact target for the port: given the same executed actions, it must
    give the same beliefs and intend the same actions. Actions use our coding
    (0 = give = C, 1 = keep = D) and seat order; `beliefs[t][k]` is the belief about
    the player in seat `k` after round `t + 1`, over the types in `types` order, and
    `p_give[t]` the probability with which the reciprocator in `reciprocator_seat`
    intended to give in round `t + 1`.

    `game` is `direct` (simultaneous IPD) or `direct_seq` (sequential: each round the
    players decide one after the other, and a decision is seen before the next is
    made). `order[t]` lists the seats in the order they decided in round `t + 1`,
    which only matters in the sequential game.
    """
    cfg = {**cfg, **cfg["traces"], "game": game}
    fixed, reciprocator = population(ag, cfg)
    traces = []
    for name, opponent in {"self": reciprocator, **fixed}.items():
        seats = unordered((reciprocator, opponent))
        me = seats.index(reciprocator)
        for trial in range(cfg["trials"]):
            _, record, p_give = play(params, games, seats, cfg, seed + trial, spy_on=me)
            assert len(p_give) == cfg["rounds"]
            executed, beliefs, order = [], [], []
            for note in record[1:]:  # record[0] is the state before the first round
                actions = [None, None]
                for action, actors in zip(note["actions"], note["actors"], strict=True):
                    actions[int(actors[0])] = 0 if action == "give" else 1
                executed.append(actions)
                order.append([int(actors[0]) for actors in note["actors"]])
                beliefs.append([note["beliefs"][me][k].tolist() for k in (0, 1)])
                if name == "self":  # both reciprocators saw the same, so must agree
                    other = [note["beliefs"][1 - me][k] for k in (0, 1)]
                    assert np.array_equal(other, beliefs[-1])
            traces.append(
                {
                    "opponent": name,
                    "seed": seed + trial,
                    "reciprocator_seat": me,
                    "executed": executed,
                    "order": order,
                    "beliefs": beliefs,
                    "p_give": p_give,
                }
            )
    return {
        "game": {
            k: cfg[k] for k in ("game", "benefit", "cost", "tremble", "rounds", "prior")
        },
        "types": ["reciprocator", *fixed],
        # Memory-1 strategies as P(give) in round 1 and after (own, other's) last
        # actions CC, CD, DC, DD.
        "strategies": {
            name: {
                "first": float(agent.genome["initial"] == "give"),
                "p": list(agent.genome["p_vec"]),
            }
            for name, agent in fixed.items()
        },
        "traces": traces,
    }


def run_beliefs(params, ag, scenarios, cfg):
    game_params = {k: cfg[k] for k in ("tremble", "benefit", "cost")}
    tom = (
        "self",
        ag.AltruisticAgent(beta=cfg["beta"]),
        ag.SelfishAgent(beta=cfg["beta"]),
    )
    observer = ag.WeAgent(prior=cfg["prior"], beta=cfg["beta"], agent_types=tom)

    def fresh_observer():
        genome = params.default_genome(agent_type=observer, **observer.genome)
        return genome["type"](genome, "O"), genome["type"]

    def posterior(obs):
        """P(type of A | observations), by the reference `scenarios.scenarios`."""
        data = scenarios.scenarios(scenarios=[obs], observer=observer, trials=1)
        return {row["type"]: row["belief"] for _, row in data.iterrows()}

    out = {"scenarios": {"prior": posterior([])}, "forgive": {}}
    for s in cfg["scenarios"]:
        obs = scenarios.make_observations_from_scenario(
            [s["players"], s["actions"]], **game_params
        )
        out["scenarios"]["+".join(s["players"]) + ":" + s["actions"]] = posterior(obs)

    # Same loop as the reference `scenarios.forgive_plot`, which only plots.
    game = scenarios.BinaryDictator(**game_params)
    for history in cfg["forgive"]:
        watcher, reciprocal = fresh_observer()
        for letter in history:
            watcher.observe(
                [
                    {
                        "game": game,
                        "observer_ids": "ABO",
                        "participant_ids": "AB",
                        "action": "give" if letter == "C" else "keep",
                    },
                    {
                        "game": game,
                        "observer_ids": "ABO",
                        "participant_ids": "BA",
                        "action": "give",
                    },
                ]
            )
        out["forgive"][history or "prior"] = {
            "belief_A_reciprocal": watcher.belief_that("A", reciprocal),
            "p_B_gives_to_A": watcher.decide_likelihood(game, "BA", 0)[1],
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "tom_reference")
    parser.add_argument(
        "--traces-only",
        action="store_true",
        help="write the trace files only, skipping the slow payoff estimates",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    params, ag, games, scenarios, unordered = load_upstream()
    out = args.out / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    for game, name in (("direct", "traces.json"), ("direct_seq", "traces_seq.json")):
        traces = run_traces(params, ag, games, unordered, cfg, args.seed, game)
        (out / name).write_text(json.dumps(traces, default=float) + "\n")
        print(f"saved {out / name}")
    if args.traces_only:
        return

    results = {
        "config": cfg,
        "seed": args.seed,
        "beliefs": run_beliefs(params, ag, scenarios, cfg),
        "ipd_per_round_payoff": run_ipd(params, ag, games, unordered, cfg, args.seed),
    }
    path = out / "results.json"
    path.write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(json.dumps(results, indent=2, default=float))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
