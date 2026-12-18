"""Training loop for LOQA (Aghajohari et al., ICLR 2024, arXiv:2405.01035).

Follows the IPD self-play loop of LOQA's code (github.com/MiladInk/loqa @ ``32f50c9``,
``ipd.py`` lines 994-1104). Per iteration: play episodes of the agent against itself with
epsilon-greedy exploration in both seats, update the actor on seat 0's side, then update
the Q-critic on the same episodes, which also moves the target networks. There is no
replay buffer. Their loop runs up to 500,000 iterations (``for i in range(500000)``,
line 1019); the paper trains for 4,500 (Section 6.1), but its Figure 1 caption says
7,000. Our config defaults to 7,000; ``--iterations`` overrides it.
"""

import argparse
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import yaml

from sdi.agents.loqa import (
    EpsilonGreedy,
    LOQAConfig,
    LOQALearner,
    loqa_tabular_networks,
)
from sdi.agents.policy_agent import Agent, PolicyAgent
from sdi.envs import FiniteEnv
from sdi.training.experiment import OUTPUTS, make_env
from sdi.training.loop import average_payoffs
from sdi.training.rollout import Rollout, play


def play_with_last_obs(
    env: FiniteEnv, agents: Sequence[Agent], batch_size: int, rng: np.random.Generator
) -> tuple[Rollout, np.ndarray]:
    """``play``, plus what each player sees after the last round, shape ``(B, 2)``.

    LOQA's critic and policy are also evaluated on this extra observation (their
    "round 51"), because an episode's end is not terminal for them: the last round's
    target bootstraps from it. ``Rollout.obs`` only has what was seen before acting.
    """
    batch = play(env, agents, batch_size, rng)
    last_obs = np.stack([env.observe(env.state, i) for i in range(2)], axis=1)
    return batch, last_obs


def with_last(obs: np.ndarray, last_obs: np.ndarray, seat: int) -> np.ndarray:
    """One seat's observations with the last one appended: ``(B, T, 2)`` -> ``(B, T+1)``."""
    return np.concatenate([obs[:, :, seat], last_obs[:, seat, None]], axis=1)


def self_play_agents(
    learner: LOQALearner, epsilon: float, n_actions: int
) -> list[EpsilonGreedy]:
    """Two epsilon-greedy agents that both play the learner's policy.

    They are two objects because each remembers its own side of the episodes. LOQA
    explores in both seats (``ipd.py`` lines 339-345).
    """
    return [
        EpsilonGreedy(
            PolicyAgent(learner.policy, learner.policy_encode), epsilon, n_actions
        )
        for _ in range(2)
    ]


class LOQALog(NamedTuple):
    """One log entry. See ``train_loqa`` for what each field is."""

    iteration: int
    payoffs: np.ndarray
    actor_loss: float
    critic_loss: float


def iteration_rng(
    rng: np.random.Generator, episode_seed: int | None
) -> np.random.Generator:
    """The generator that plays one iteration's batch.

    With ``episode_seed`` it is a fresh generator from that seed, so every iteration
    sees the same uniform draws; without, it is ``rng`` itself (fresh noise each time).
    """
    return rng if episode_seed is None else np.random.default_rng(episode_seed)


def loqa_step(
    env: FiniteEnv,
    learner: LOQALearner,
    rng: np.random.Generator,
    episode_seed: int | None = None,
) -> tuple[Rollout, float, float]:
    """One LOQA iteration (``ipd.py`` lines 1056-1104).

    Plays ``batch_size`` episodes of self-play with epsilon, updates the actor on
    seat 0's side (seat 1 is the opponent, seen through the same networks), then the
    critic on seat 0's side, then the targets. Returns the batch and both losses. The
    batch is played with ``iteration_rng(rng, episode_seed)``.
    """
    config = learner.config
    agents = self_play_agents(learner, config.epsilon, env.n_actions)
    batch, last_obs = play_with_last_obs(
        env, agents, config.batch_size, iteration_rng(rng, episode_seed)
    )
    sides = [
        learner.side(
            with_last(batch.obs, last_obs, i),
            batch.actions[..., i],
            batch.rewards[..., i],
        )
        for i in range(2)
    ]
    actor_loss = learner.update_actor(sides[0], sides[1])
    critic_loss = learner.update_critic(sides[0])
    learner.update_targets()
    return batch, actor_loss, critic_loss


def train_loqa(
    env: FiniteEnv,
    learner: LOQALearner,
    iterations: int,
    rng: np.random.Generator,
    same_noise_every_iteration: bool = False,
) -> Iterator[LOQALog]:
    """Run ``iterations`` LOQA steps and yield a ``LOQALog`` now and then.

    Every ``config.log_every`` iterations it yields ``LOQALog(i, ...)`` for the step
    that starts after ``i`` learning steps. Its payoffs are the average per round of
    that step's own training batch (played with epsilon, as in their logs, and
    played by the policy from before the step), and its losses are that step's.
    Last, it yields ``iteration=iterations`` with the payoffs of a fresh batch, played
    with epsilon by the final policy, and NaN losses.

    The logged payoffs come from batches played WITH epsilon (0.2 in the config), unlike
    the naive and AdAlign runs, which have no epsilon. So LOQA's curves are not
    comparable with theirs and can never reach -1 (full cooperation) in the IPD. The
    epsilon-free payoffs of the final policy are saved by ``run_loqa`` (``final_payoffs``).

    ``same_noise_every_iteration`` copies their IPD loop, which reuses one random key
    for every iteration: ``state['rng']`` is only set at ``ipd.py`` lines 918 and 920,
    never inside the loop, so ``gen_episodes(rng=rscope(state['rng'], 'episode0'))``
    (line 1059) gets the same key each time. The epsilon coin flips, the random actions
    (lines 339-345) and the policy sampling (line 289) all reuse the same noise, and a
    slot's action only changes when the policy crosses a fixed threshold. The Coin Game
    loop (``coin_train.py`` line 237) does split its key every iteration, so this is
    likely an oversight. If on, one seed is drawn from ``rng`` at the start and every
    iteration's batch is played with a fresh generator from it. The final and
    logging batches always use ``rng``. Set it to ``False`` for fresh noise each time.
    """
    episode_seed = int(rng.integers(2**63)) if same_noise_every_iteration else None
    for i in range(iterations):
        batch, actor_loss, critic_loss = loqa_step(env, learner, rng, episode_seed)
        if i % learner.config.log_every == 0:
            yield LOQALog(i, average_payoffs(batch), actor_loss, critic_loss)
    agents = self_play_agents(learner, learner.config.epsilon, env.n_actions)
    final = play(env, agents, learner.config.batch_size, rng)
    yield LOQALog(iterations, average_payoffs(final), float("nan"), float("nan"))


def final_play(
    env: FiniteEnv, learner: LOQALearner, batch_size: int, rng: np.random.Generator
) -> Rollout:
    """One batch of the policy against itself with no epsilon, to show what it does."""
    agents = [PolicyAgent(learner.policy, learner.policy_encode) for _ in range(2)]
    return play(env, agents, batch_size, rng)


def policy_summary(env: FiniteEnv, learner: LOQALearner) -> str | None:
    """P(first action) after each observation, for tabular policies, else ``None``.

    A summary of what their logs print (``ipd.py`` lines 1155-1175: the full policy
    plus Q and V for both players). In the IPD the first
    action is to cooperate, so it tells whether the policy learned tit for tat.
    """
    table = getattr(learner.policy, "table", None)
    if table is None:
        return None
    probs = torch.softmax(table.detach(), dim=-1)[:, 0].cpu().numpy()
    stage = getattr(env, "stage", None)
    if stage is not None and len(probs) == 1 + stage.n_actions**2:
        names = stage.action_names
        labels = ["START", *(f"{a}{b}" for a in names for b in names)]
    else:
        labels = [str(k) for k in range(len(probs))]
    return " ".join(f"{label}={p:.3f}" for label, p in zip(labels, probs, strict=True))


def run_loqa(
    config: dict,
    seed: int,
    iterations: int | None,
    out: Path,
    device: str = "cpu",
    make_networks: Callable = loqa_tabular_networks,
) -> None:
    """Train LOQA in self-play, print its progress and save the run in ``out``.

    Turns on PyTorch's deterministic algorithms, like ``experiment.run``. The initial
    weights come from ``seed`` without touching PyTorch's global random state.
    ``iterations`` of None takes ``config["train"]["iterations"]``.
    ``config`` may have a ``loop`` section with ``same_noise_every_iteration`` (see
    ``train_loqa``). A ``run`` section in ``config`` is ignored: it is overwritten with
    the real seed and iterations.

    Saves:
        - ``config.yaml``: the config, plus ``run: {seed, iterations}`` so that the
          folder alone says how to reproduce the run.
        - ``metrics.npz``: ``iteration`` ``(L,)``, ``payoffs`` ``(L, 2)`` (average per
          round, see ``train_loqa``), ``actor_loss`` and ``critic_loss`` ``(L,)``, and
          the scalars ``seed`` and ``iterations``, and ``final_payoffs`` ``(2,)``, the
          average payoff per round of ``final_play`` (no epsilon, unlike ``payoffs``).
        - ``final_play.npz``: ``obs``, ``actions``, ``rewards`` of one batch of the
          final policy against itself, without epsilon, so that ``cooperation_table``
          shows the policy itself. It is drawn from the same ``rng`` as training, after
          the final log batch.
        - ``policy.pt`` and ``critic.pt``: the final ``state_dict``s.
    """
    torch.use_deterministic_algorithms(True, warn_only=True)
    env = make_env(**config["env"])
    train = dict(config["train"])
    config_iterations = train.pop("iterations", None)
    if iterations is None:
        iterations = config_iterations
    if iterations is None:
        raise ValueError("give iterations, in config['train'] or as an argument")
    train_config = LOQAConfig(**train)
    loop = config.get("loop", {})
    config = {k: v for k, v in config.items() if k != "run"}
    config["run"] = {"seed": seed, "iterations": iterations}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        networks = make_networks(env, **config["network"])
    learner = LOQALearner(*networks, train_config, device)
    rng = np.random.default_rng(seed)

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    logs = []
    for log in train_loqa(env, learner, iterations, rng, **loop):
        print(
            f"iteration {log.iteration:6d}: payoff per round {np.round(log.payoffs, 2)}"
            f" actor loss {log.actor_loss:.4f} critic loss {log.critic_loss:.4f}",
            flush=True,
        )
        summary = policy_summary(env, learner)
        if summary:
            print("    P(first action):", summary, flush=True)
        logs.append(log)
    final = final_play(env, learner, train_config.batch_size, rng)
    np.savez(
        out / "metrics.npz",
        iteration=[x.iteration for x in logs],
        payoffs=np.stack([x.payoffs for x in logs]),
        actor_loss=[x.actor_loss for x in logs],
        critic_loss=[x.critic_loss for x in logs],
        seed=seed,
        iterations=iterations,
        final_payoffs=average_payoffs(final),
    )
    np.savez(
        out / "final_play.npz",
        obs=final.obs,
        actions=final.actions,
        rewards=final.rewards,
    )
    torch.save(learner.policy.state_dict(), out / "policy.pt")
    torch.save(learner.critic.state_dict(), out / "critic.pt")


def main(name: str, make_networks: Callable = loqa_tabular_networks) -> None:
    """Command-line entry point for the LOQA scripts.

    Runs are saved in ``outputs/<name>/<config name>/seed<seed>/``. ``--iterations``
    overrides ``train.iterations`` in the config.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--iterations", type=int, default=None, help="default: train.iterations"
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    out = OUTPUTS / name / args.config.stem / f"seed{args.seed}"
    run_loqa(config, args.seed, args.iterations, out, args.device, make_networks)
    print("saved to", out)
