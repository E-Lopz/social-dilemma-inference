"""The override mapping for the authors' Melting Pot code. Needs no Melting Pot."""

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from sdi.evaluation.meltingpot_adalign import (
    load_agent_state,
    normalize_exploiter,
    resolve_checkpoint,
    scenario_order,
    score_scales,
    seed_summary,
    summarise,
    write_summary,
    write_table,
)
from sdi.training import meltingpot_adalign as mp
from sdi.training.meltingpot_adalign import (
    BASE_CONFIG,
    SUBMODULE,
    latest_checkpoint,
    load_config,
    run_dirs,
    train_overrides,
)

needs_submodule = pytest.mark.skipif(
    not (SUBMODULE / "configs").exists(), reason="submodule missing"
)


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def dirs(tmp_path):
    return run_dirs("t", "adalign", 3, root=tmp_path)


def value(overrides, key):
    """The last value given for ``key`` (the one Hydra keeps)."""
    found = [o.split("=", 1)[1] for o in overrides if o.split("=", 1)[0] == key]
    return found[-1] if found else None


def test_paper_settings_are_applied(cfg, dirs):
    ov = train_overrides(cfg, "adalign", 3, dirs)
    assert value(ov, "training.total_steps") == "34001"  # last checkpoint: step 34000
    assert (
        value(ov, "training.batch_size") is None
    )  # their 128; Table 4's 512 is unused
    assert value(ov, "training.actor_loss_mode") == "integrated_aa"
    assert value(ov, "seed") == "3" and value(ov, "wandb") == "disabled"


def test_paper_profile(cfg, dirs):
    ov = train_overrides(cfg, "adalign", 0, dirs)
    assert value(ov, "use_ss_loss") == "false"
    assert value(ov, "optimizer_ss.lr") == "0"
    assert value(ov, "agent_rb_size") == "200" and value(ov, "rb_size") == "840"
    assert value(ov, "training.aa_weight") is None  # the paper's 1.0 is their yaml's
    assert value(ov, "training.kl_threshold") is None
    assert (
        value(train_overrides(cfg, "ppo", 0, dirs), "training.kl_threshold") == "0.01"
    )
    ppo_sr = train_overrides(cfg, "ppo_sr", 0, dirs)
    assert value(ppo_sr, "training.kl_threshold") is None  # 0.05, as their yaml


def test_repo_profile_keeps_their_final_yaml(cfg, dirs):
    ov = train_overrides(cfg, "adalign", 0, dirs, profile="repo")
    assert value(ov, "use_ss_loss") is None and value(ov, "rb_size") is None
    assert value(ov, "training.total_steps") == "34001"
    with pytest.raises(ValueError):
        train_overrides(cfg, "adalign", 0, dirs, profile="nope")


def test_modes(cfg, dirs):
    assert (
        value(train_overrides(cfg, "ppo", 0, dirs), "training.actor_loss_mode")
        == "naive"
    )
    ppo_sr = train_overrides(cfg, "ppo_sr", 0, dirs)
    assert value(ppo_sr, "training.actor_loss_mode") == "naive"
    assert value(ppo_sr, "sum_rewards") == "true"  # a lowercase bool, as Hydra reads it
    with pytest.raises(ValueError):
        train_overrides(cfg, "nope", 0, dirs)


def test_extra_overrides_come_last_and_device(cfg, dirs):
    ov = train_overrides(cfg, "adalign", 0, dirs, "cpu", ["training.total_steps=2"])
    assert ov[-1] == "training.total_steps=2"
    assert value(ov, "device") == "cpu"


def test_every_output_dir_is_under_the_run_folder(cfg, dirs, tmp_path):
    ov = train_overrides(cfg, "adalign", 3, dirs)
    arg_dirs = [o.split("=", 1)[1] for o in ov if "_dir_arg=" in o]
    assert len(arg_dirs) == 5
    base = str(tmp_path / "outputs" / "adalign_mp" / "t" / "adalign" / "seed3")
    assert all(d.startswith(base) for d in arg_dirs)  # the mode is in the path


@needs_submodule
def test_override_keys_exist_in_their_yaml(cfg, dirs):
    """A typo in our yaml would otherwise only fail on the GX10."""
    theirs = yaml.safe_load((SUBMODULE / "configs" / f"{BASE_CONFIG}.yaml").read_text())
    for profile in cfg["profiles"]:
        for mode in cfg["modes"]:
            for override in train_overrides(cfg, mode, 0, dirs, profile=profile):
                node = theirs
                for part in override.split("=", 1)[0].split("."):
                    assert part in node, override
                    node = node[part]


@needs_submodule
def test_paper_values_match_their_yaml_plus_our_overrides(cfg, dirs):
    """The values the yaml comment says are already in their yaml (paper Table 4, App. B.4)."""
    theirs = yaml.safe_load((SUBMODULE / "configs" / f"{BASE_CONFIG}.yaml").read_text())
    ov = train_overrides(cfg, "adalign", 0, dirs)

    def get(key):
        v = value(ov, key)
        if v is not None:
            return yaml.safe_load(v)
        node = theirs
        for part in key.split("."):
            node = node[part]
        return node

    assert get("optimizer_actor.lr") == get("optimizer_critic.lr") == 1e-5
    assert get("training.entropy_beta") == 0.1
    assert get("training.aa_weight") == 1.0
    assert get("training.clip_grad_norm") == 10
    assert get("training.gamma") == 0.99
    assert get("training.clip_range") == 0.1
    assert get("training.updates_per_batch") == 2
    assert get("training.normalize_advantages") is True
    assert get("training.proximal") is True
    assert get("encoder.num_layers") == 3
    assert (
        theirs["encoder"]["d_model"]
        == "${hidden_size}"
        == theirs["encoder"]["dim_feedforward"]
    )
    assert get("hidden_size") == 192
    assert get("max_seq_len") == 1000 and get("max_cxt_len") == 15
    assert get("env.batch") == 6 and get("env.num_agents") == 7
    assert get("training.num_on_policy_agents") == 5
    assert get("self_play") is True
    assert get("agent_rb_mode") == "uniform-from-history"
    # the paper profile
    assert get("use_ss_loss") is False and get("optimizer_ss.lr") == 0
    assert get("agent_rb_size") == 200 and get("rb_size") == 840
    # 34001 steps with a save every 100 steps: the last checkpoint is step 34000
    assert get("training.total_steps") == 34001 and get("training.save_every") == 100
    assert (get("training.total_steps") - 1) % get("training.save_every") == 0


def test_latest_checkpoint(tmp_path):
    for step in (0, 100, 20):
        d = tmp_path / "abc" / f"step_{step}"
        d.mkdir(parents=True)
        (d / "agent.pt").write_bytes(b"")
    assert latest_checkpoint(tmp_path) == tmp_path / "abc" / "step_100" / "agent.pt"
    with pytest.raises(FileNotFoundError):
        latest_checkpoint(tmp_path / "empty")


def test_several_runs_raise_unless_a_run_is_named(tmp_path):
    for run in ("aaa", "bbb"):
        d = tmp_path / run / "step_0"
        d.mkdir(parents=True)
        (d / "agent.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="2 runs"):
        latest_checkpoint(tmp_path)
    assert latest_checkpoint(tmp_path, run_id="bbb").parent.parent.name == "bbb"
    with pytest.raises(FileNotFoundError):
        latest_checkpoint(tmp_path, run_id="zzz")


def test_run_train_builds_the_command_and_writes_launch_json(
    cfg, tmp_path, monkeypatch
):
    calls = []

    def fake_call(cmd, cwd, env):
        calls.append((cmd, cwd, env))
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    code = mp.run_train(
        "ppo", 7, tag="x", device="cpu", extra=["env.batch=1"], root=tmp_path
    )
    assert code == 0
    cmd, cwd, env = calls[0]
    assert cwd == SUBMODULE and cmd[2] == "train.py"
    assert f"--config-name={BASE_CONFIG}" in cmd
    assert "training.actor_loss_mode=naive" in cmd and cmd[-1] == "env.batch=1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and env["WANDB_MODE"] == "disabled"
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(mp.PATCHES)
    assert (mp.PATCHES / "sitecustomize.py").is_file()
    base = tmp_path / "outputs" / "adalign_mp" / "x" / "ppo" / "seed7"
    launch = json.loads((base / "launch.json").read_text())
    assert launch["mode"] == "ppo" and launch["profile"] == "paper"
    assert launch["seed"] == 7 and "env.batch=1" in launch["overrides"]
    assert mp.read_launch(base)["mode"] == "ppo"


def test_scenario_order_is_numeric():
    names = ["a__open_10", "a__open_2", "a__open_0"]
    assert scenario_order(names) == ["a__open_0", "a__open_2", "a__open_10"]


def test_scales_and_both_normalizations():
    # commons_harvest__open_0 in the feather: the max is not the exploiter's row
    rows = [
        ("random", 1.8),
        ("exploiter", 10.6),
        ("acb", 10.3),
        ("acb_prosocial", 11.6),
    ]
    s = score_scales(rows)
    assert (s["min"], s["max"], s["random"], s["exploiter"]) == (1.8, 11.6, 1.8, 10.6)
    assert normalize_exploiter(10.6, s) == 1.0 and normalize_exploiter(1.8, s) == 0.0


def test_seed_summary():
    sm = seed_summary({42: 0.2, 43: 0.6, 44: 0.4})
    assert sm["best_seed"] == 43 and sm["best"] == 0.6 and sm["n"] == 3
    assert sm["mean"] == pytest.approx(0.4)
    assert sm["se"] == pytest.approx(0.2 / 3**0.5)
    assert seed_summary({1: 0.5})["se"] == 0.0


def test_summarise_and_tables(tmp_path):
    assert summarise([1.0, 3.0]) == {"n": 2, "mean_return": 2.0, "std_return": 2**0.5}
    rows = [
        {
            "scenario": "s_0",
            "n_focal": 5,
            "repeats": 2,
            "mean_return": 2.0,
            "std_return": 1.0,
            "normalized_their": 0.5,
            "normalized_exploiter": 0.75,
        }
    ]
    meta = {"mode": "ppo", "seed": 1, "step": 34000, "checkpoint": "/x/agent.pt"}
    path = write_table(rows, tmp_path, meta)
    header, line = path.read_text().splitlines()[:2]
    assert header.endswith("mode,seed,step,checkpoint")
    assert line.endswith("ppo,1,34000,/x/agent.pt")
    md = (tmp_path / "normalized_scores.md").read_text()
    assert (
        "- step: 34000" in md and "Mean normalized_their over 1 scenarios: 0.5000" in md
    )
    per_seed = {
        1: {"step": 34000, "normalized_their": 0.2, "normalized_exploiter": 0.3},
        2: {"step": 34000, "normalized_their": 0.4, "normalized_exploiter": 0.5},
    }
    out = write_summary("ppo", per_seed, tmp_path)
    assert out["normalized_their"]["best_seed"] == 2
    assert "optimistic" in (tmp_path / "summary.md").read_text()


# The CLI --------------------------------------------------------------------------


def load_cli():
    path = mp.ROOT / "scripts" / "adalign_meltingpot.py"
    spec = importlib.util.spec_from_file_location("adalign_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_rejects_eval_options_for_train():
    cli = load_cli()
    with pytest.raises(SystemExit):
        cli.main(["train", "--seed", "0", "--checkpoint", "x.pt"])
    with pytest.raises(SystemExit):
        cli.main(["train", "--seed", "0", "--repeats", "3"])
    with pytest.raises(SystemExit):
        cli.main(["train"])  # the seed is required
    with pytest.raises(SystemExit):
        cli.main(["select", "--seed", "0"])


def test_cli_scenarios_do_not_swallow_overrides(monkeypatch):
    cli = load_cli()
    seen = {}
    monkeypatch.setattr(cli, "run_train", lambda *a, **k: seen.update(extra=a[4]) or 0)
    cli.main(["train", "--seed", "1", "training.total_steps=5"])
    assert seen["extra"] == ["training.total_steps=5"]


# Evaluation helpers ---------------------------------------------------------------


def test_relative_checkpoint_is_resolved_against_the_caller(tmp_path, monkeypatch):
    """evaluate() chdirs into the submodule, so the path is made absolute first."""
    (tmp_path / "x").mkdir()
    monkeypatch.chdir(tmp_path)
    got = resolve_checkpoint(Path("x/agent.pt"), tmp_path / "none")
    assert got == (tmp_path / "x" / "agent.pt").resolve() and got.is_absolute()


def test_both_state_dict_layouts_load():
    torch = pytest.importorskip("torch")

    class Agent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = torch.nn.Linear(2, 2)
            self.critic = torch.nn.Linear(2, 1)

    src = Agent()
    for state in (src.state_dict(), {"actor_state_dict": src.actor.state_dict()}):
        dst = Agent()
        load_agent_state(dst, state)
        assert torch.equal(dst.actor.weight, src.actor.weight)
    # train.py's layout also carries the critic
    dst = Agent()
    load_agent_state(dst, src.state_dict())
    assert torch.equal(dst.critic.weight, src.critic.weight)


def test_train_env_keeps_an_existing_pythonpath():
    env = mp.train_env({"PYTHONPATH": "/x"})
    assert env["PYTHONPATH"] == os.pathsep.join([str(mp.PATCHES), "/x"])
    assert mp.train_env({})["PYTHONPATH"] == str(mp.PATCHES)


def test_reset_keys_patch_aliases_the_public_property(monkeypatch):
    """The patch restores torchrl <= 0.6's ``env._reset_keys`` (see sitecustomize.py)."""

    class EnvBase:  # stands in for torchrl >= 0.7, which has no _reset_keys
        @property
        def reset_keys(self):
            return ["_reset", ("agents", "_reset")]

    common = types.ModuleType("torchrl.envs.common")
    common.EnvBase = EnvBase
    for name, mod in {
        "torchrl": types.ModuleType("torchrl"),
        "torchrl.envs": types.ModuleType("torchrl.envs"),
        "torchrl.envs.common": common,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location(
        "adalign_sitecustomize", mp.PATCHES / "sitecustomize.py"
    )
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert EnvBase()._reset_keys[0] == "_reset"
