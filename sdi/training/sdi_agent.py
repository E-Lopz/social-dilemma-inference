"""Training two sdi-agents together (``sdi/agents/sdi_agent.py``), and saving the run.

In each iteration, both learners learn from one batch: first their critics, then their
policies. Each one only uses what AdAlign's learners see, what both players did and their
payoffs, and nothing of the other learner. It has its own loop because a ``WeightsFn`` only
weights the action played, and this agent weights all of its actions, with a joint critic's
values.

Runs are saved in the same files as those of ``experiment.run``, so ``load_run`` loads
them and tournaments take them (``kind: trained``).

``train_exact_sdi`` is the ground truth: the same two learners, but with the exact
gradients of ``sdi/inference/learning_game.py``.
"""

import argparse
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import yaml
from torch import Tensor

from sdi.agents.networks import NETWORKS
from sdi.agents.policy_agent import PolicyAgent
from sdi.agents.sdi_agent import (
    JOINT_CRITICS,
    Episodes,
    SDIConfig,
    SDILearner,
    entropy_bonus,
)
from sdi.envs import Env, FiniteEnv
from sdi.inference.learning_game import LearningGame, Policy
from sdi.training.experiment import OUTPUTS, make_env
from sdi.training.loop import average_payoffs, critic_bias
from sdi.training.rollout import Rollout, play


class SDILog(NamedTuple):
    """What ``train_sdi`` reports every ``log_every`` iterations.

    Attributes:
        iteration: learning steps so far.
        payoffs: each player's average payoff per round, undiscounted, shape ``(2,)``.
        critic_bias: ``critic_bias[i, t]``, how far learner ``i``'s V1 is from its soft
            returns in round ``t``, on average (see ``loop.critic_bias``), shape
            ``(2, T)``.
        opponent_critic_bias: the same for its V2 and the other player's returns.
        alignment, negative_share: each learner's, from ``Diagnostics``, shape ``(2,)``.
    """

    iteration: int
    payoffs: np.ndarray
    critic_bias: np.ndarray
    opponent_critic_bias: np.ndarray
    alignment: np.ndarray
    negative_share: np.ndarray


def make_learners(
    env: FiniteEnv,
    networks: str,
    network: dict,
    config: SDIConfig,
    seed: int,
    device: str,
) -> list[SDILearner]:
    """Two learners with their own networks, initialised from ``seed``.

    As in ``experiment.make_players``, PyTorch's global random state is seeded here and
    restored afterwards. ``networks`` is their name in ``NETWORKS``, and ``network`` the
    settings. Their critics are the joint ones, so those of ``NETWORKS`` aren't used.
    """
    learners = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _ in range(2):
            built = NETWORKS[networks](env, **network)
            critic = JOINT_CRITICS[networks](env, **network)
            learners.append(
                SDILearner(built.policy, critic, built.encode, config, device)
            )
    return learners


def one_side(batch: Rollout, seat: int, learner: SDILearner) -> Episodes:
    """What ``learner`` learns from when it played ``seat``: what it chose and what the
    other player did, both payoffs, and only its own inputs and probabilities."""
    other = 1 - seat
    device = learner.device
    inputs = torch.as_tensor(learner.encode(batch.obs[:, :, seat]), device=device)
    moves = np.stack([batch.actions[..., seat], batch.executed[..., other]], axis=-1)
    return Episodes(
        inputs=inputs,
        actions=torch.as_tensor(moves, device=device),
        rewards=torch.as_tensor(
            batch.rewards[..., [seat, other]], dtype=torch.float32, device=device
        ),
        log_probs=learner.log_probs(inputs),
    )


def learning_step(learners: Sequence[SDILearner], batch: Rollout) -> None:
    """One iteration for both learners, in place. They use the same batch and nothing of
    each other, so their order doesn't matter."""
    for seat, learner in enumerate(learners):
        side = one_side(batch, seat, learner)
        for _ in range(learner.config.critic_updates):
            learner.update_critic(side)
        learner.update_actor(side, learner.action_values(side))


def train_sdi(
    env: Env,
    learners: Sequence[SDILearner],
    config: SDIConfig,
    rng: np.random.Generator,
) -> Iterator[SDILog]:
    """Train two learners against each other, in place.

    Every update uses a new batch of episodes. This is a generator: it only trains while
    you loop over it.

    Yields:
        An ``SDILog`` every ``log_every`` iterations and after the last one, from a batch
        played by the current policies. During training it is the batch that they then
        learn from, so the critics haven't seen it yet.
    """
    agents = [PolicyAgent(learner.policy, learner.encode) for learner in learners]

    def log(iteration: int, batch: Rollout) -> SDILog:
        own_bias, other_bias, alignment, negative = [], [], [], []
        for seat, learner in enumerate(learners):
            side = one_side(batch, seat, learner)
            result = learner.diagnose(side)
            bonus = entropy_bonus(side.log_probs, config.alpha)[..., 0]
            soft = side.rewards[..., 0] + bonus
            own_bias.append(critic_bias(result.values[..., 0], soft, config.gamma))
            other_bias.append(
                critic_bias(result.values[..., 1], side.rewards[..., 1], config.gamma)
            )
            alignment.append(result.alignment)
            negative.append(result.negative_share)
        return SDILog(
            iteration,
            average_payoffs(batch),
            np.stack(own_bias),
            np.stack(other_bias),
            np.array(alignment),
            np.array(negative),
        )

    for _ in range(config.critic_warmup):
        batch = play(env, agents, config.batch_size, rng)
        for seat, learner in enumerate(learners):
            learner.update_critic(one_side(batch, seat, learner))
    for iteration in range(config.iterations):
        batch = play(env, agents, config.batch_size, rng)
        if iteration % config.log_every == 0:
            yield log(iteration, batch)
        learning_step(learners, batch)
    yield log(config.iterations, play(env, agents, config.batch_size, rng))


def train_exact_sdi(
    games: Sequence[LearningGame],
    tables: Sequence[Tensor],
    objective: Callable[[LearningGame, Policy, Policy], Tensor],
    lr: float,
    iterations: int,
) -> None:
    """Train two memory-1 players with exact gradients, in place.

    In every iteration, each player takes one Adam step to increase its
    ``objective(game, ours, theirs)``, with the other player's policy held fixed. Both
    gradients come from the policies at the start of the iteration. Exact gradients need
    the other player's policy, so this only checks ``train_sdi``, which doesn't use it.

    Args:
        games: the learning game from each player's seat.
        tables: ``tables[i][obs, action]``, player ``i``'s logits, as in
            ``TabularPolicy``. They need gradients.
        objective: such as ``LearningGame.first_order``, with its ``beta`` filled in.
        lr: Adam learning rate.
        iterations: number of learning steps.
    """
    optimizer = torch.optim.Adam(tables, lr)
    for _ in range(iterations):
        for i, (game, table) in enumerate(zip(games, tables, strict=True)):
            theirs = game.memory_one(tables[1 - i].detach(), 1)
            value = objective(game, game.memory_one(table, 0), theirs)
            (table.grad,) = torch.autograd.grad(-value, table)
        optimizer.step()


def run_sdi(
    config: dict, networks: str, seed: int, out: Path, device: str = "cpu"
) -> None:
    """Train two sdi-agents from a config, print their progress and save the run.

    The config has the sections ``env``, ``network`` and ``train`` of
    ``sdi/training/experiment.py``, but ``train`` holds an ``SDIConfig``. Like
    ``experiment.run``, this turns on PyTorch's deterministic algorithms for the process.

    Saves the files of ``experiment.run`` in ``out``: ``config.yaml``, ``run.yaml``,
    ``metrics.npz``, ``final_play.npz``, ``policy0.pt`` and ``policy1.pt``.
    ``metrics.npz`` has every field of ``SDILog``, with one row per log entry.
    """
    if networks not in JOINT_CRITICS:
        raise ValueError(f"unknown networks {networks!r}; have {list(JOINT_CRITICS)}")
    torch.use_deterministic_algorithms(True, warn_only=True)
    env = make_env(**config["env"])
    train_config = SDIConfig(**config["train"])
    learners = make_learners(
        env, networks, config["network"], train_config, seed, device
    )
    rng = np.random.default_rng(seed)

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    record = {"networks": networks, "seed": seed}
    (out / "run.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    entries = []
    for entry in train_sdi(env, learners, train_config, rng):
        # For a quick look: the average size of each critic's bias over the rounds.
        bias = np.abs([entry.critic_bias, entry.opponent_critic_bias]).mean(axis=-1)
        print(
            f"iteration {entry.iteration:5d}: payoff per round "
            f"{np.round(entry.payoffs, 2)}, alignment {np.round(entry.alignment, 2)}, "
            f"critic bias {np.round(bias[0], 2)} own {np.round(bias[1], 2)} other, "
            f"negative share {np.round(entry.negative_share, 2)}",
            flush=True,
        )
        entries.append(entry)
    np.savez(
        out / "metrics.npz",
        iteration=[entry.iteration for entry in entries],
        payoffs=[entry.payoffs for entry in entries],
        critic_bias=[entry.critic_bias for entry in entries],
        opponent_critic_bias=[entry.opponent_critic_bias for entry in entries],
        alignment=[entry.alignment for entry in entries],
        negative_share=[entry.negative_share for entry in entries],
    )

    agents = [PolicyAgent(learner.policy, learner.encode) for learner in learners]
    final = play(env, agents, train_config.batch_size, rng)
    np.savez(
        out / "final_play.npz",
        obs=final.obs,
        actions=final.actions,
        rewards=final.rewards,
    )
    for i, learner in enumerate(learners):
        torch.save(learner.policy.state_dict(), out / f"policy{i}.pt")


def main(networks: str) -> None:
    """Command-line entry point for the scripts.

    Runs are saved in ``outputs/sdi_agent_<networks>/<config name>/seed<seed>/``. Running
    the same config and seed again overwrites that run.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    out = OUTPUTS / f"sdi_agent_{networks}" / args.config.stem / f"seed{args.seed}"
    run_sdi(config, networks, args.seed, out, args.device)
    print("saved to", out)
