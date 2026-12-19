"""The override mapping for the authors' Melting Pot code. Needs no Melting Pot."""

import pytest
import yaml

from sdi.evaluation.meltingpot_adalign import scenario_order, summarise, write_table
from sdi.training.meltingpot_adalign import (
    BASE_CONFIG,
    SUBMODULE,
    latest_checkpoint,
    load_config,
    run_dirs,
    train_overrides,
)


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def dirs(tmp_path):
    return run_dirs("t", 3, root=tmp_path)


def test_paper_settings_are_applied(cfg, dirs):
    ov = train_overrides(cfg, "adalign", 3, dirs)
    assert "training.batch_size=512" in ov  # paper Table 4
    assert "training.total_steps=34000" in ov  # paper Sec. 5.4
    assert "training.actor_loss_mode=integrated_aa" in ov
    assert "seed=3" in ov and "wandb=disabled" in ov


def test_modes(cfg, dirs):
    assert "training.actor_loss_mode=naive" in train_overrides(cfg, "ppo", 0, dirs)
    ppo_sr = train_overrides(cfg, "ppo_sr", 0, dirs)
    assert "training.actor_loss_mode=naive" in ppo_sr
    assert "sum_rewards=true" in ppo_sr  # a lowercase bool, as Hydra reads it
    with pytest.raises(ValueError):
        train_overrides(cfg, "nope", 0, dirs)


def test_extra_overrides_come_last_and_device(cfg, dirs):
    ov = train_overrides(cfg, "adalign", 0, dirs, "cpu", ["training.total_steps=2"])
    assert ov[-1] == "training.total_steps=2"
    assert "device=cpu" in ov


def test_every_output_dir_is_under_the_run_folder(cfg, dirs, tmp_path):
    ov = train_overrides(cfg, "adalign", 3, dirs)
    arg_dirs = [o.split("=", 1)[1] for o in ov if "_dir_arg=" in o]
    assert len(arg_dirs) == 5
    base = str(tmp_path / "outputs" / "adalign_mp" / "t" / "seed3")
    assert all(d.startswith(base) for d in arg_dirs)


@pytest.mark.skipif(not (SUBMODULE / "configs").exists(), reason="submodule missing")
def test_override_keys_exist_in_their_yaml(cfg, dirs):
    """A typo in our yaml would otherwise only fail on the GX10."""
    theirs = yaml.safe_load((SUBMODULE / "configs" / f"{BASE_CONFIG}.yaml").read_text())
    for override in train_overrides(cfg, "ppo_sr", 0, dirs):
        node = theirs
        for part in override.split("=", 1)[0].split("."):
            assert part in node, override
            node = node[part]


def test_latest_checkpoint(tmp_path):
    for run, step in (("old", 500), ("new", 0), ("new", 100), ("new", 20)):
        d = tmp_path / run / f"step_{step}"
        d.mkdir(parents=True)
        (d / "agent.pt").write_bytes(b"")
    import os

    os.utime(tmp_path / "old", ns=(1, 1))  # "old" is the older run
    assert latest_checkpoint(tmp_path) == tmp_path / "new" / "step_100" / "agent.pt"
    with pytest.raises(FileNotFoundError):
        latest_checkpoint(tmp_path / "empty")


def test_scenario_order_is_numeric():
    names = ["a__open_10", "a__open_2", "a__open_0"]
    assert scenario_order(names) == ["a__open_0", "a__open_2", "a__open_10"]


def test_summarise_and_table(tmp_path):
    assert summarise([1.0, 3.0]) == {"n": 2, "mean_return": 2.0, "std_return": 2**0.5}
    rows = [
        {
            "scenario": "s_0",
            "n_focal": 5,
            "repeats": 2,
            "mean_return": 2.0,
            "std_return": 1.0,
            "normalized": 0.5,
        }
    ]
    path = write_table(rows, tmp_path)
    assert path.read_text().splitlines()[1].startswith("s_0,5,2,2.0")
    assert (
        "Mean normalized return over 1 scenarios: 0.5000"
        in (tmp_path / "normalized_scores.md").read_text()
    )
