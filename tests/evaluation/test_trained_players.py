"""Entering agents that ``sdi.training`` trained in a tournament (``kind: trained``)."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sdi.agents import TFT
from sdi.agents.actor_critic import naive_weights
from sdi.agents.networks import gru_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.evaluation import players
from sdi.evaluation.players import make_players
from sdi.evaluation.tournament import fixed_player, tournament
from sdi.training import experiment

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
# The tournament's game, shorter, so that the runs are quick.
GAME = {"game": "prisoners_dilemma", "payoffs": {"R": 2, "S": -1, "T": 3, "P": 0}}
N_ROUNDS = 5


def train(out, name, **env):
    """A tiny run of ``configs/<name>.yaml`` on ``GAME``, saved in ``out``."""
    config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    config["env"] = {**GAME, "n_rounds": N_ROUNDS, "noise": 0.0, **env}
    config["train"].update(batch_size=8, iterations=2, critic_warmup=1, log_every=1)
    if "self_play" in config:
        config["self_play"]["n_opponents"] = 4
        config["network"]["hidden_size"] = 8
    network = name.split("_")[1]  # <algorithm>_<network>_<game>
    experiment.run(config, network, naive_weights, seed=0, out=out)
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    return {
        "tabular": train(folder / "tabular", "naive_tabular_donation_game"),
        "gru": train(folder / "gru", "naive_rnn_donation_game_self_play"),
        "with errors": train(
            folder / "with_errors", "naive_tabular_donation_game", noise=0.05
        ),
    }


def tournament_game(noise=0.0, **changes):
    settings = {**GAME, "n_rounds": N_ROUNDS, **changes}
    return experiment.make_env(**settings, noise=noise)


def enter(env, run, **settings):
    """The player that ``kind: trained`` builds for the run."""
    config = {"Trained": {"kind": "trained", "run": str(run), **settings}}
    (player,) = make_players(env, config)
    return player


@pytest.mark.parametrize("policy", [0, 1])
def test_tabular_runs_enter_as_their_exact_tables(runs, policy):
    env = tournament_game(noise=0.1)
    player = enter(env, runs["tabular"], policy=policy)
    logits = torch.load(runs["tabular"] / f"policy{policy}.pt")["table"]
    np.testing.assert_allclose(player.table, logits.double().softmax(dim=-1).numpy())
    assert player.note == f"trained without action errors, in {runs['tabular']}"

    # Its matches against fixed players are exact.
    result = tournament(env, [player, fixed_player("TFT", TFT)], seed=0, n_games=2)
    assert result.exact.all()
    expected = env.expected_returns(player.table, TFT)[0] / env.n_rounds
    assert result.payoffs[0, 1] == pytest.approx(expected)


def test_gru_runs_enter_as_their_policy(runs):
    env = tournament_game()
    player = enter(env, runs["gru"])
    assert player.table is None  # sampled, not exact
    agents = [player.make(), player.make()]
    assert all(isinstance(agent, PolicyAgent) for agent in agents)
    assert agents[0] is not agents[1]  # one per seat, each with its own memory

    saved = gru_networks(env, hidden_size=8).policy
    saved.load_state_dict(torch.load(runs["gru"] / "policy0.pt"))
    episodes = torch.as_tensor(
        env.encode(np.random.default_rng(0).integers(5, size=(3, 4)))
    )
    with torch.no_grad():
        torch.testing.assert_close(agents[0].policy(episodes)[0], saved(episodes)[0])

    result = tournament(env, [player, fixed_player("TFT", TFT)], seed=0, n_games=4)
    assert not result.exact[0].any()  # its matches are sampled
    assert np.isfinite(result.payoffs).all()


def test_runs_must_have_trained_on_the_same_game(runs):
    for changes in (
        {"n_rounds": N_ROUNDS + 1},
        {"payoffs": {**GAME["payoffs"], "T": 4}},
    ):
        with pytest.raises(ValueError, match="another game"):
            enter(tournament_game(**changes), runs["tabular"])
    # Only the action errors may differ, and the note says which ones it trained with.
    player = enter(tournament_game(noise=0.0), runs["with errors"])
    assert player.note.startswith("trained with action-error rate 0.05, in ")


def test_runs_must_be_finished_and_have_the_policy(runs, tmp_path):
    env = tournament_game()
    with pytest.raises(ValueError, match="Train it first"):
        enter(env, tmp_path)
    with pytest.raises(ValueError, match="policies 0 to 1, not 2"):
        enter(env, runs["tabular"], policy=2)
    with pytest.raises(ValueError, match="policies 0 to 0, not 1"):
        enter(env, runs["gru"], policy=1)  # self-play saves one policy


def test_runs_are_found_from_the_repository(runs, monkeypatch, tmp_path):
    monkeypatch.setattr(players, "REPO", runs["tabular"].parent)
    monkeypatch.chdir(tmp_path)  # not from the current directory
    player = enter(tournament_game(), Path("tabular"))
    assert player.note == "trained without action errors, in tabular"
