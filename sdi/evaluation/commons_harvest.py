"""Scores agents on Commons Harvest as AdAlign's paper does, and shows how they play.

Every episode is one of two kinds:

- A test scenario of Melting Pot, ``commons_harvest__open_0`` or ``_1``: five copies of our
  agent (the focal players) meet two bots that it has never seen. Both bots harvest all that
  they can, and those in ``_0`` also zap. We play with AdAlign's function
  ``evaluate_agents_on_scenario``, so our scores can stand next to the paper's. There, an
  agent always takes its most likely move.
- ``self_play``: seven copies of our agent, which sample their moves as in training.

Three things about their function matter for the scores. It stops after 1005 rounds, while
the game may go on. It drops the reward of every 15th round. And if a game ends early, it
counts 1 for every round that is missing from the last 15, for every player. ``return`` is
what their function gives, as in the paper, and ``return_played`` leaves the missing rounds
out.

A seed fixes our own sampling, but not the episode: Melting Pot gives different starting
positions even for one seed. So repeat an evaluation with many episodes, not with one seed.

Nothing here imports AdAlign's code until an episode starts. It needs that code's
dependencies, as training does (``sdi/training/commons_harvest.py``).
"""

import os
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from sdi.training.commons_harvest import (
    ZAP,
    apples_on_map,
    equality,
    fix_crashes,
    forward_by_network,
)

SCENARIOS = ("commons_harvest__open_0", "commons_harvest__open_1")
SELF_PLAY = "self_play"
ROUNDS_OUT = 4  # how long a zapped player is out of the game


def describe(obs, actions, rewards, worlds, played) -> dict:
    """What happened in one episode.

    Args:
        obs: what our players saw, ``(N, T, H, W, 3)``. All black while a player is out.
        actions: their moves, ``(N, T)``.
        rewards: ``(N, T)``.
        worlds: the whole map every 15 rounds, ``(T / 15, H, W, 3)``.
        played: which rounds were played, ``(T,)``.
    """
    returns = (rewards * played).sum(dim=1)
    n_rounds = int(played.sum())
    out = (obs == 0).flatten(2).all(dim=-1) & played
    times = torch.arange(rewards.shape[1])
    # The mean round in which a player eats, as in Perolat et al. (2017): late if the apples
    # last, and early if they are gone soon.
    ate = rewards.clamp(min=0) * played
    sustainability = (ate * times).sum() / ate.sum() if ate.sum() > 0 else torch.nan
    return {
        "return": rewards.sum(dim=1).mean().item(),
        "return_played": returns.mean().item(),
        "returns": returns.tolist(),
        "equality": equality(returns).item(),
        "sustainability": float(sustainability),
        "zaps": ((actions == ZAP) & played).sum().item() / len(returns),
        "times_zapped": out.sum().item() / ROUNDS_OUT / len(returns),
        "rounds": n_rounds,
        "apples": apples_on_map(worlds).tolist(),
    }


@cache
def their_code(adalign: str, overrides: tuple[str, ...]):
    """AdAlign's modules and its settings. One process needs them only once."""
    sys.path.insert(0, adalign)
    os.chdir(adalign)  # it reads data/ from there
    torch.set_num_threads(1)
    import evaluation
    import train
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    fix_crashes()
    train.call_models_forward = forward_by_network
    with initialize_config_dir(f"{adalign}/configs", version_base="1.3"):
        config = compose("meltingpot_new", overrides=list(overrides))
    return train, evaluation, config


@cache
def load_agent(adalign: str, overrides: tuple[str, ...], checkpoint: str):
    train, _, config = their_code(adalign, overrides)
    agent = train.instantiate_agent(config)
    agent.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return agent


@torch.no_grad()
def play(
    adalign: str, overrides: tuple[str, ...], checkpoint: str, kind: str, seed: int
):
    """One episode of ``kind``, described by ``describe``."""
    train, evaluation, config = their_code(adalign, overrides)
    agent = load_agent(adalign, overrides, checkpoint)
    train.seed_all(seed)
    length, rounds = config.max_cxt_len, config.env.max_env_steps
    if kind == SELF_PLAY:
        from torchrl.envs import SerialEnv

        env = SerialEnv(1, lambda: train.MeltingpotEnv("commons_harvest__open"))
        state, pieces, worlds = env.reset(), [], []
        for _ in range(rounds // length):
            worlds.append(state["RGB"][0])
            players = [agent] * config.env.num_agents
            piece, state = train._gen_sim(state, env, 1, length, players, config)
            pieces.append(piece.data)
        env.close()
        data = {
            key: torch.cat([piece[key] for piece in pieces], dim=1)
            for key in ("obs", "rewards")
        }
        actions = torch.cat([piece["actions"][:, 1:] for piece in pieces], dim=1)
        played = torch.ones(actions.shape[1], dtype=torch.bool)
        return describe(
            data["obs"], actions, data["rewards"], torch.stack(worlds), played
        )

    info = evaluation.evaluate_agents_on_scenario(
        [agent] * 5,
        kind,
        num_frames=-1,
        cxt_len=length,
        return_trajectories=True,
        return_k_trajectories=1,
        run_until_done=True,
        max_env_steps=rounds,
    )[kind]
    data = info["trajectories"][0].data
    # They fill the rounds after the end of a game with ones, in the pictures too.
    played = ~(data["full_maps"][0] == 1).flatten(1).all(dim=-1)
    actions = data["actions"][:, 1 : data["rewards"].shape[1] + 1]
    worlds = data["full_maps"][0, ::length][played[::length]]
    result = describe(data["obs"], actions, data["rewards"], worlds, played)
    assert np.isclose(result["return"], info["avg_return"].item())
    return result


def play_many(
    adalign: Path,
    overrides: Sequence[str],
    jobs: Iterable[tuple[str, str, int]],
    workers: int,
) -> list[dict]:
    """Play ``(checkpoint, kind, seed)`` for every job, ``workers`` at a time, on the CPU."""
    jobs = list(jobs)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = [
            pool.submit(play, str(adalign), tuple(overrides), checkpoint, kind, seed)
            for checkpoint, kind, seed in jobs
        ]
        return [
            {"checkpoint": checkpoint, "kind": kind, "seed": seed} | future.result()
            for (checkpoint, kind, seed), future in zip(jobs, futures, strict=True)
        ]


def normalised(value: float, kind: str, baselines) -> dict[str, float]:
    """A focal return on two scales, both with 0 for an agent that moves at random.

    Args:
        value: the mean return of a focal player.
        kind: the scenario.
        baselines: the scenario's published results, from AdAlign's copy in
            ``data/melting_pot_2_scenario_results.feather``.

    Returns:
        ``paper``: as AdAlign's code computes it, where 1 is the best published run of any
        baseline. ``exploiter``: as the caption of the paper's Figure 4 says, where 1 is a
        selfish agent (``exploiter`` in the file).
    """
    rows = baselines[baselines["scenario"] == kind]
    scores = rows["focal_per_capita_return"]
    low, high = scores.min(), scores.max()
    exploiter = scores[rows["mapla"] == "exploiter"].item()
    return {
        "paper": (value - low) / (high - low),
        "exploiter": (value - low) / (exploiter - low),
    }
