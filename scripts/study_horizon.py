"""Exact check of the short horizon: what does planning 4 rounds ahead lose?

    uv run python scripts/study_horizon.py --config configs/study_ipd.yaml \
        --design Base --rounds 8 --noise 0.025

On a game short enough for the whole tree of histories, the full-game plan is the exact
soft-optimal policy of the planner's own model (``history_planner.plan`` with no depth
limit). We compare it with what the agent actually runs: a plan ``depth`` rounds ahead,
made again every round, with and without a ``tail``. Every policy is scored exactly, by
a forward pass over the same tree,

    P(h x) = P(h) sum_a pi(a | h) K(x0 | a) sum_k b_h(k) p(x1 | h, k),
    J(pi)  = sum_h P(h) sum_a pi(a | h) sum_{x0, x1, k} K b p r_k(x0, x1),

no sampling. J is in the planner's own objective (payoff plus care) and in own payoff.
All of it is inside the model: the opponent is drawn from the prior over the types.
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from sdi.envs import COOPERATE, IteratedMatrixGame
from sdi.evaluation.players import make_players
from sdi.inference.history_planner import grow_tree, plan
from sdi.inference.opponent_models import noise_kernel
from sdi.training.experiment import make_env


def score(env, tree, policy, care, if_returned) -> tuple[float, float, float]:
    """(objective, own payoff, how often we intend to cooperate) per round, exact."""
    n = env.n_actions
    kernel = noise_kernel(env)
    u0, u1 = env.stage.payoffs
    if if_returned:
        u1 = np.where(np.arange(n) == COOPERATE, u1, 0.0)
    reward = u0 + care[:, None, None] * u1
    reach = np.ones(1)
    goal = own = coop = 0.0
    for t, r in enumerate(tree):
        joint = r.belief[:, :, None] * r.said  # [h, k, x1]
        ours = policy[t] @ kernel  # [h, x0]
        goal += float(np.einsum("h,hx,hky,kxy->", reach, ours, joint, reward))
        own += float(np.einsum("h,hx,hky,xy->", reach, ours, joint, u0))
        coop += float(reach @ policy[t][:, COOPERATE])
        moves = joint.sum(axis=1)  # [h, x1]
        reach = (reach[:, None, None] * ours[:, :, None] * moves[:, None, :]).ravel()
    return goal / len(tree), own / len(tree), coop / len(tree)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--design", required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--noise", type=float, default=0.025)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env = make_env(**{**config["env"], "n_rounds": args.rounds}, noise=args.noise)
    player = {p.name: p for p in make_players(env, config["players"])}[args.design]
    planner = player.make().planner
    game: IteratedMatrixGame = planner.env
    prior = planner._log_prior
    tree = grow_tree(
        game,
        planner.types,
        prior[None],
        [k.start(1) for k in planner.types],
        np.array([0]),
        args.rounds,
        hazard=planner.hazard if planner.hazard_in_plan else 0.0,
        log_prior=prior,
    )
    kwargs = dict(
        alpha=planner.alpha, care=planner.care, if_returned=planner.if_returned
    )
    full, _ = plan(game, tree, **kwargs)
    best = score(game, tree, full, planner.care, planner.if_returned)
    print(
        f"{args.design}, {args.rounds} rounds, assumed error rate {game.noise:g}, "
        f"{len(planner.types)} types, {len(tree[-1].belief)} histories at the end"
    )
    print("plan                 objective   lost   own payoff   we cooperate")
    print(
        f"whole game            {best[0]:8.4f}      -   {best[1]:10.4f}   {best[2]:9.1%}"
    )
    for depth in range(1, args.rounds):
        for tail in (0, 2, 5, 10):
            policy, _ = plan(game, tree, depth=depth, tail=tail, **kwargs)
            got = score(game, tree, policy, planner.care, planner.if_returned)
            print(
                f"depth {depth}, tail {tail:<2}     {got[0]:8.4f} {best[0] - got[0]:6.4f}"
                f"   {got[1]:10.4f}   {got[2]:9.1%}"
            )


if __name__ == "__main__":
    main()
