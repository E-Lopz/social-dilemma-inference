"""How often players cooperate in the two-action matrix games."""

from pathlib import Path

import numpy as np
import yaml

from sdi.envs import IteratedMatrixGame
from sdi.training.experiment import make_env


def cooperation_rates(
    obs: np.ndarray, actions: np.ndarray, n_obs: int
) -> tuple[np.ndarray, np.ndarray]:
    """How often each player cooperated (action 0) after each observation.

    This is what Figure 1(b) of Duque et al. (2024, arXiv:2406.14662v3) shows. A rate
    is noisy if its observation was rarely seen, so the counts are returned too.

    Args:
        obs: what each player saw before acting, shape ``(B, T, 2)``.
        actions: what each player chose, shape ``(B, T, 2)``.
        n_obs: number of observations.

    Returns:
        The rates, NaN where a player never saw the observation, and how many times
        each player saw each observation. Both have shape ``(2, n_obs)``.
    """
    rates = np.full((2, n_obs), np.nan)
    counts = np.zeros((2, n_obs), dtype=int)
    for i in range(2):
        seen = obs[..., i].ravel()
        cooperated = actions[..., i].ravel() == 0
        counts[i] = np.bincount(seen, minlength=n_obs)
        times = np.bincount(seen, weights=cooperated, minlength=n_obs)
        np.divide(times, counts[i], out=rates[i], where=counts[i] > 0)
    return rates, counts


def cooperation_table(run: Path) -> str:
    """Describe the cooperation rates of a saved run's final policies.

    Args:
        run: a folder that ``sdi.training.experiment.run`` saved.

    Raises:
        ValueError: if the run's game is not a two-action matrix game, where action 0
            cooperates.
    """
    config = yaml.safe_load((run / "config.yaml").read_text())
    env = make_env(**config["env"])
    if not isinstance(env, IteratedMatrixGame) or env.n_actions != 2:
        raise ValueError(f"{config['env']['game']} is not a two-action matrix game")

    with np.load(run / "final_play.npz") as final:
        rates, counts = cooperation_rates(final["obs"], final["actions"], env.n_states)
    names = env.stage.action_names
    columns = ["START", *(f"{own}/{other}" for own in names for other in names)]
    lines = [
        f"How often each player chose {names[0]}, after (own/other) last actions:",
        " " * 10 + "".join(f"{column:>11}" for column in columns),
    ]
    for i in range(2):
        lines.append(f"player {i}: " + "".join(f"{rate:11.2f}" for rate in rates[i]))
        lines.append("   times: " + "".join(f"{count:11d}" for count in counts[i]))
    return "\n".join(lines)
