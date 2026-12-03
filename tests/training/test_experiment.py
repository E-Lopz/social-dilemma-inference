"""Running experiments from configs."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sdi.agents.actor_critic import TrainConfig, naive_weights
from sdi.agents.networks import NETWORKS, gru_networks
from sdi.envs import START, CoinGame, IteratedMatrixGame
from sdi.training import experiment
from sdi.training.rollout import play

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
TINY = {"batch_size": 8, "iterations": 3, "critic_warmup": 1, "log_every": 2}


@pytest.fixture(autouse=True)
def deterministic_setting_off():
    """Start each test with PyTorch's deterministic setting off, then restore it.

    ``run`` turns it on for the whole process.
    """
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def load(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def tiny(config):
    """The same experiment, small enough for a test."""
    config = copy.deepcopy(config)
    config["train"].update(TINY)
    if "self_play" in config:
        config["self_play"]["n_opponents"] = 4
    return config


@pytest.mark.parametrize(
    "path", sorted(CONFIGS.glob("naive_*.yaml")), ids=lambda path: path.stem
)
def test_configs_run_and_save(path, tmp_path):
    network = path.stem.split("_")[1]  # <algorithm>_<network>_<game>
    config = tiny(yaml.safe_load(path.read_text()))
    experiment.run(config, network, naive_weights, seed=0, out=tmp_path)

    assert yaml.safe_load((tmp_path / "config.yaml").read_text()) == config
    record = yaml.safe_load((tmp_path / "run.yaml").read_text())
    assert record == {"networks": network, "seed": 0}
    with np.load(tmp_path / "metrics.npz") as metrics:
        assert metrics["iteration"].tolist() == [0, 2, 3]
        assert metrics["payoffs"].shape == (3, 2)
        assert metrics["critic_bias"].shape == (3, 2, config["env"]["n_rounds"])
    with np.load(tmp_path / "final_play.npz") as final:
        shape = (TINY["batch_size"], config["env"]["n_rounds"], 2)
        assert {name: final[name].shape for name in final} == dict.fromkeys(
            ("obs", "actions", "rewards"), shape
        )
        obs, actions = final["obs"], final["actions"]
    if config["env"]["game"] != "coin_game":
        # Without noise, each observation after START is the previous joint action,
        # from the player's own side.
        assert np.all(obs[:, 0] == START)
        own, other = actions[:, :-1], actions[:, :-1, ::-1]
        np.testing.assert_array_equal(obs[:, 1:], 1 + 2 * own + other)
    # Each player has its own policy, but in self-play there is only one.
    saved = [torch.load(path) for path in sorted(tmp_path.glob("policy*.pt"))]
    assert len(saved) == (1 if "self_play" in config else 2)
    if len(saved) == 2:
        first, second = saved
        assert any(not torch.equal(first[name], second[name]) for name in first)


def test_runs_use_the_given_weights(tmp_path):
    calls = []

    def recorder(own, other, gamma):
        calls.append(gamma)
        return naive_weights(own, other, gamma)

    config = tiny(load("naive_tabular_ipd"))
    experiment.run(config, "tabular", recorder, seed=0, out=tmp_path)
    assert calls == [config["train"]["gamma"]] * 2 * TINY["iterations"]


@pytest.mark.parametrize("name", ["naive_rnn_ipd", "naive_rnn_ipd_self_play"])
def test_final_play_has_one_agent_per_seat_with_its_final_policy(
    name, tmp_path, monkeypatch
):
    matches = []

    def spy(env, agents, batch_size, rng):
        matches.append(agents)
        return play(env, agents, batch_size, rng)

    monkeypatch.setattr(experiment, "play", spy)
    config = tiny(load(name))
    experiment.run(config, "rnn", naive_weights, seed=0, out=tmp_path)
    (seats,) = matches
    assert seats[0] is not seats[1]  # each agent remembers its own side
    saved = [torch.load(path) for path in sorted(tmp_path.glob("policy*.pt"))]
    if "self_play" in config:  # the one policy plays both seats
        saved = saved * 2
    for agent, weights in zip(seats, saved, strict=True):
        for key, value in agent.policy.state_dict().items():
            assert torch.equal(value, weights[key])


@pytest.mark.parametrize(
    "name", ["naive_tabular_ipd", "naive_rnn_ipd", "naive_rnn_ipd_self_play"]
)
def test_load_run_gives_the_final_policies(name, tmp_path, monkeypatch):
    matches = []

    def spy(env, agents, batch_size, rng):
        matches.append(agents)
        return play(env, agents, batch_size, rng)

    monkeypatch.setattr(experiment, "play", spy)
    config = tiny(load(name))
    experiment.run(config, name.split("_")[1], naive_weights, seed=0, out=tmp_path)
    (seats,) = matches

    torch_state = torch.random.get_rng_state()
    loaded = experiment.load_run(tmp_path)
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert loaded.config == config
    assert (loaded.networks, loaded.seed) == (name.split("_")[1], 0)
    assert loaded.env.n_rounds == config["env"]["n_rounds"]
    assert len(loaded.policies) == (1 if "self_play" in config else 2)
    # Each seat's final agent and the loaded policy give the same logits for the
    # episodes of the final play. In self-play, both seats played the one policy.
    with np.load(tmp_path / "final_play.npz") as final:
        obs = final["obs"]
    for seat, agent in enumerate(seats):
        policy = loaded.policies[min(seat, len(loaded.policies) - 1)]
        expected, _ = agent.policy(torch.as_tensor(agent.encode(obs[:, :, seat])))
        actual, _ = policy(torch.as_tensor(loaded.encode(obs[:, :, seat])))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_runs_need_known_networks(tmp_path):
    config = tiny(load("naive_tabular_ipd"))
    with pytest.raises(ValueError, match="unknown networks 'mlp'"):
        experiment.run(config, "mlp", naive_weights, seed=0, out=tmp_path)
    assert not tmp_path.joinpath("run.yaml").exists()


@pytest.mark.parametrize("name", ["naive_tabular_ipd", "naive_rnn_ipd_self_play"])
def test_weights_settings_come_from_the_config(name, tmp_path):
    config = tiny(load(name))
    networks = name.split("_")[1]
    scales = []

    def scaled(own, other, gamma, scale):
        scales.append(scale)
        return scale * naive_weights(own, other, gamma)

    config["weights"] = {"scale": 0.5}
    experiment.run(config, networks, scaled, seed=0, out=tmp_path)
    n_players = 1 if "self_play" in config else 2
    assert scales == [0.5] * n_players * TINY["iterations"]

    config["weights"] = {"not_a_setting": 1}
    with pytest.raises(TypeError, match="not_a_setting"):
        experiment.run(config, networks, scaled, seed=0, out=tmp_path)


@pytest.mark.parametrize("network", NETWORKS)
def test_runs_are_reproducible(network, tmp_path):
    config = tiny(load(f"naive_{network}_ipd"))

    def payoffs(seed, name):
        out = tmp_path / name
        experiment.run(config, network, naive_weights, seed, out)
        with np.load(out / "metrics.npz") as metrics:
            return metrics["payoffs"]

    first = payoffs(0, "first")
    torch.manual_seed(123)  # global random state must not matter
    np.random.seed(123)
    np.testing.assert_array_equal(first, payoffs(0, "again"))
    assert not np.array_equal(first, payoffs(1, "other"))


def test_runs_use_deterministic_algorithms_and_warn_if_there_are_none(tmp_path):
    config = tiny(load("naive_tabular_ipd"))
    experiment.run(config, "tabular", naive_weights, seed=0, out=tmp_path)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()


def test_tabular_runs_repeat_exactly_at_the_real_batch_size(tmp_path):
    """Batches this big are split between CPU threads, which can change the results."""
    config = load("naive_tabular_ipd")
    config["train"] |= {"iterations": 40, "critic_warmup": 20}

    def final_weights(name):
        out = tmp_path / name
        experiment.run(config, "tabular", naive_weights, seed=0, out=out)
        return [torch.load(out / f"policy{i}.pt")["table"] for i in range(2)]

    first, second = final_weights("first"), final_weights("second")
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


@pytest.mark.parametrize(
    ("networks", "network"),
    [("tabular", {"init_std": 0.0}), ("rnn", {"hidden_size": 8})],
    ids=["tabular", "rnn"],
)
@pytest.mark.parametrize("self_play", [False, True], ids=["two-players", "self-play"])
def test_coin_game_runs(networks, network, self_play, tmp_path):
    config = tiny(load("naive_rnn_ipd_self_play"))
    config["env"] = {
        "game": "coin_game",
        "height": 2,
        "width": 2,
        "n_rounds": 4,
        "penalty": 2.0,
    }
    config["network"] = network
    if not self_play:
        del config["self_play"]
    experiment.run(config, networks, naive_weights, seed=0, out=tmp_path)
    assert (tmp_path / "policy1.pt").exists() == (not self_play)


def test_make_env_builds_every_game():
    payoffs = {"R": 4.0, "S": -1.0, "T": 2.5, "P": 1.0}  # valid for the Stag Hunt
    stag_hunt = experiment.make_env("stag_hunt", payoffs=payoffs, n_rounds=3, noise=0.1)
    assert isinstance(stag_hunt, IteratedMatrixGame)
    assert (stag_hunt.n_rounds, stag_hunt.noise) == (3, 0.1)
    assert stag_hunt.stage.action_names[0] == "Stag"
    coin = experiment.make_env("coin_game", height=2, width=3, n_rounds=5, penalty=2.0)
    assert isinstance(coin, CoinGame)
    assert (coin.height, coin.width, coin.n_rounds) == (2, 3, 5)


def test_players_have_their_own_weights_set_only_by_the_seed():
    config = load("naive_rnn_ipd")
    env = experiment.make_env(**config["env"])
    train_config = TrainConfig(**config["train"])

    def initial_weights(seed):
        before = torch.get_rng_state()
        players = experiment.make_players(
            env, gru_networks, config["network"], train_config, seed, "cpu", 2
        )
        assert torch.equal(before, torch.get_rng_state())  # global state is untouched
        return [player.policy.state_dict()["head.weight"] for player in players]

    first, second = initial_weights(0)
    assert not torch.equal(first, second)
    torch.manual_seed(123)  # must not matter
    assert torch.equal(first, initial_weights(0)[0])
    assert not torch.equal(first, initial_weights(1)[0])


def test_command_line(tmp_path, monkeypatch, capsys):
    config_path = tmp_path / "my_config.yaml"
    config_path.write_text(yaml.safe_dump(tiny(load("naive_tabular_ipd"))))
    monkeypatch.setattr(experiment, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(
        "sys.argv", ["train.py", "--config", str(config_path), "--seed", "7"]
    )
    experiment.main("naive", "tabular")
    out = tmp_path / "outputs" / "naive_tabular" / "my_config" / "seed7"
    assert (out / "metrics.npz").exists()
    assert yaml.safe_load((out / "run.yaml").read_text())["networks"] == "tabular"
    assert f"saved to {out}" in capsys.readouterr().out


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("network", NETWORKS)
def test_runs_on_an_apple_gpu(network, tmp_path):
    config = tiny(load(f"naive_{network}_ipd"))
    # PyTorch has no deterministic version of some of these operations on Apple GPUs.
    with pytest.warns(UserWarning, match="does not have a deterministic"):
        experiment.run(config, network, naive_weights, 0, tmp_path, device="mps")
    state = torch.load(tmp_path / "policy0.pt", map_location="cpu")
    assert all(torch.isfinite(value).all() for value in state.values())
