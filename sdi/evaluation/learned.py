"""The learned planner (``sdi.agents.learned_planner``) in configs and tournaments."""

from collections.abc import Mapping
from pathlib import Path

from sdi.agents.learned_planner import LearnedPlannerAgent, load
from sdi.envs import Env, IteratedMatrixGame
from sdi.evaluation.tournament import Player
from sdi.inference.history_planner import Planner
from sdi.inference.type_world import TypeWorld
from sdi.training.experiment import make_env

REPO = Path(__file__).resolve().parents[2]


def model_planner(config: Mapping, noise: float) -> Planner:
    """The exact planner that a config names as its ``model``, for a game with action
    errors ``noise``."""
    from sdi.evaluation.players import make_players  # it imports this module

    env = make_env(**config["env"], noise=noise)
    players = {p.name: p for p in make_players(env, config["players"])}
    planner = getattr(players[config["model"]].make(), "planner", None)
    if not isinstance(planner, Planner):
        raise ValueError(f"{config['model']} is not a tree planner")
    return planner


def model_world(config: Mapping, noise: float) -> TypeWorld:
    """The sampler of that planner's model."""
    return TypeWorld(model_planner(config, noise))


def learned_planner_player(
    name: str,
    env: Env,
    others: Mapping[str, Player],
    *,
    run: str,
    min_noise: float,
    seed: int = 0,
    trained_at: float | None = None,
) -> Player:
    """A network trained by ``scripts/train_learned_planner.py``.

    Args:
        run: the variant's folder, relative to the repository, such as
            ``outputs/learned_planner/learned_ipd/base``.
        min_noise: it plays the network trained at the game's error rate, but at least
            this one, as the exact planners assume.
        seed: which training seed.
        trained_at: play the network trained at this rate instead, whatever the
            game's is (to test a wrong assumption about the errors).
    """
    if not isinstance(env, IteratedMatrixGame):
        raise ValueError("learned_planner players need an iterated matrix game")
    rate = max(env.noise, min_noise) if trained_at is None else trained_at
    path = REPO / run / f"noise{rate:g}" / f"seed{seed}" / "model.pt"

    def make() -> LearnedPlannerAgent:
        # Checked when it plays, so a config can list networks not trained yet.
        if not path.exists():
            raise ValueError(f"{name}: no trained network at {path}; train it first")
        network, settings = load(path)
        return LearnedPlannerAgent(network, settings["alpha"])

    return Player(
        name, make, note=f"learned filter and soft Q, trained at error {rate:g}"
    )


def exact_check(planner: Planner, network, alpha: float) -> list[dict]:
    """Compare a network with exact inference at every history of a short game.

    Exact before approximate: on a game with few rounds, ``history_tree`` and ``plan``
    give the exact belief and the exact soft-optimal policy at each of the A^(2t)
    histories before round t. The planner must have no hazard and plan the whole game.

    Returns:
        One entry per round: the number of histories, and for the filter the KL from
        the exact belief to the network's, for the policy the absolute difference in
        the probability of the first action. Each as the mean over histories weighted
        by how often the exact policy reaches them (``*_on_path``), the plain mean
        over all histories, and the largest (``*_max``). Most histories are never
        reached by the exact policy; the training games reach them only by exploring.
    """
    import numpy as np
    import torch

    from sdi.envs import START
    from sdi.inference.history_planner import history_tree, plan
    from sdi.inference.opponent_models import noise_kernel

    env = planner.env
    if planner.hazard or planner.depth < env.n_rounds:
        raise ValueError("the check needs a planner with no hazard, of the full depth")
    prior = planner.belief(planner.start(1))[0]
    tree = history_tree(env, planner.types, prior)
    policy, _ = plan(
        env, tree, alpha=alpha, care=planner.care, if_returned=planner.if_returned
    )
    n, kernel = env.n_actions, noise_kernel(env)
    joint = n * n
    reach = np.ones(1)
    rows = []
    for t, (node, exact) in enumerate(zip(tree, policy, strict=True)):
        h = np.arange(joint**t)
        digits = [(h // joint ** (t - 1 - i)) % joint for i in range(t)]
        states = np.stack([np.full(len(h), START), *(1 + d for d in digits)], axis=1)
        with torch.no_grad():
            log_belief, q, _ = network(torch.as_tensor(states))
        learned = (q[:, -1].double() / alpha).softmax(dim=-1).numpy()
        log_b = log_belief[:, -1].double().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(
                node.belief > 0, node.belief * (np.log(node.belief) - log_b), 0.0
            ).sum(axis=1)
        gap = np.abs(learned[:, 0] - exact[:, 0])
        rows.append(
            {
                "round": t,
                "histories": len(h),
                "belief_kl_on_path": float(reach @ kl),
                "belief_kl": float(kl.mean()),
                "belief_kl_max": float(kl.max()),
                "policy_gap_on_path": float(reach @ gap),
                "policy_gap": float(gap.mean()),
                "policy_gap_max": float(gap.max()),
            }
        )
        ours = exact @ kernel  # executed x0
        theirs = (node.belief[:, :, None] * node.said).sum(axis=1)
        reach = (reach[:, None, None] * ours[:, :, None] * theirs[:, None, :]).ravel()
    return rows
