"""Cooperation rates, and the table that describes a saved run."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sdi.agents.actor_critic import naive_weights
from sdi.agents.networks import tabular_networks
from sdi.evaluation.cooperation import cooperation_rates, cooperation_table
from sdi.training.experiment import run

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture(autouse=True)
def restore_deterministic_setting():
    """``run`` changes PyTorch's setting for the whole process."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_rates_and_counts_for_each_player():
    obs = np.array([[[0, 0], [1, 2]], [[0, 0], [1, 2]]])
    actions = np.array([[[0, 1], [0, 1]], [[1, 1], [0, 0]]])
    rates, counts = cooperation_rates(obs, actions, n_obs=3)
    np.testing.assert_array_equal(rates, [[0.5, 1.0, np.nan], [0.0, np.nan, 0.5]])
    np.testing.assert_array_equal(counts, [[2, 2, 0], [2, 0, 2]])


def save_tiny_run(out, env=None):
    config = yaml.safe_load((CONFIGS / "naive_tabular_ipd.yaml").read_text())
    config["env"] = env or config["env"]
    config["train"] |= {"batch_size": 8, "iterations": 1, "critic_warmup": 0}
    run(config, tabular_networks, naive_weights, seed=0, out=out)


def test_table_describes_the_saved_final_play(tmp_path):
    save_tiny_run(tmp_path)
    lines = cooperation_table(tmp_path).splitlines()
    assert lines[1].split() == ["START", "C/C", "C/D", "D/C", "D/D"]
    with np.load(tmp_path / "final_play.npz") as final:
        rates, counts = cooperation_rates(final["obs"], final["actions"], n_obs=5)
    for i in range(2):
        shown = lines[2 + 2 * i].removeprefix(f"player {i}:").split()
        assert shown == [f"{rate:.2f}" for rate in rates[i]]
        times = lines[3 + 2 * i].removeprefix("   times:").split()
        assert times == [str(count) for count in counts[i]]
    assert counts.sum() == 2 * 8 * 16  # both players, 8 episodes, 16 rounds


def test_other_games_raise_an_error(tmp_path):
    coin = {"game": "coin_game", "height": 2, "width": 2, "n_rounds": 2, "penalty": 2.0}
    save_tiny_run(tmp_path, env=coin)
    with pytest.raises(ValueError, match="coin_game"):
        cooperation_table(tmp_path)
