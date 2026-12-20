"""Training two sdi-agents (``sdi/training/sdi_agent.py``), and using their saved runs.

The exact gradients of ``train_exact_sdi`` are the ground truth for training on samples.
They are checked in turn against ``train_exact``, which lists every episode instead.
"""

import copy
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sdi.agents import TFT
from sdi.agents.networks import tabular_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.agents.sdi_agent import PARTS, SDIConfig
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.players import make_players
from sdi.evaluation.tournament import fixed_player, tournament
from sdi.inference.learning_game import LearningGame
from sdi.training.exact import ExactConfig, train_exact
from sdi.training.experiment import load_run
from sdi.training.rollout import Rollout, play
from sdi.training.sdi_agent import (
    learning_step,
    make_learners,
    one_side,
    run_sdi,
    train_exact_sdi,
    train_sdi,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
# The tournament's donation game, in which cooperating costs 1 and gives the other 3.
DONATION = prisoners_dilemma(R=2, S=-1, T=3, P=0)
# The logits of two uniform memory-1 policies.
UNIFORM = torch.zeros(2, 5, 2, dtype=torch.float64)
# For short games.
CONFIG = SDIConfig(
    gamma=0.9,
    alpha=0.05,
    beta=0.7,
    parts=PARTS,
    critic_lambda=0.9,
    actor_lr=0.05,
    critic_lr=0.2,
    critic_updates=10,
    batch_size=1024,
    iterations=80,
    critic_warmup=50,
    log_every=1000,
)


@pytest.fixture(autouse=True)
def restore_deterministic_setting():
    """``run_sdi`` turns PyTorch's deterministic algorithms on for the whole process."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def cooperation(logits):
    """P(C | START, CC, CD, DC, DD) for each player, from their tables of logits."""
    return torch.stack([table.detach().double() for table in logits]).softmax(-1)[
        ..., 0
    ]


def sampled_cooperation(env, config):
    """``cooperation`` after training on samples from uniform policies, and the last log
    entry."""
    learners = make_learners(env, "tabular", {"init_std": 0.0}, config, 0, "cpu")
    (_, end) = train_sdi(env, learners, config, np.random.default_rng(0))
    return cooperation([learner.policy.table for learner in learners]), end


def exact_cooperation(env, config, start=UNIFORM):
    """``cooperation`` after training with exact gradients instead of samples."""
    games = [LearningGame(env, seat, config.gamma, config.alpha) for seat in range(2)]
    tables = [table.clone().requires_grad_() for table in start]
    beta = config.beta if config.parts else 0.0
    objective = partial(LearningGame.first_order, beta=beta)
    train_exact_sdi(games, tables, objective, config.actor_lr, config.iterations)
    return cooperation(tables)


# --- training ---------------------------------------------------------------------------


def test_exact_training_matches_listing_every_episode():
    """Without shaping or entropy, against the exact trainer of AdAlign's naive learners,
    from the same random policies."""
    env = IteratedMatrixGame(DONATION, n_rounds=3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        players = [tabular_networks(env, init_std=1.0) for _ in range(2)]
    start = torch.stack([player.policy.table.detach().double() for player in players])
    config = replace(CONFIG, alpha=0.0, parts=(), iterations=20)
    ours = exact_cooperation(env, config, start)

    listed = ExactConfig(gamma=0.9, beta=0.0, lr=0.05, iterations=20, log_every=20)
    list(train_exact(env, players, listed))
    theirs = cooperation([player.policy.table for player in players])
    torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=0)
    assert (ours - start.softmax(-1)[..., 0]).abs().max() > 0.1  # they did learn


@pytest.mark.parametrize("parts", [(), PARTS], ids=["naive", "sdi-agent"])
def test_sampled_training_follows_the_exact_gradients(parts):
    """Six rounds of the donation game, from uniform policies. Naive learners defect.
    sdi-agents cooperate with each other, and defect against a player that defects."""
    env = IteratedMatrixGame(DONATION, n_rounds=6)
    config = replace(CONFIG, parts=parts)
    sampled, end = sampled_cooperation(env, config)
    exact = exact_cooperation(env, config)
    torch.testing.assert_close(sampled, exact, atol=0.05, rtol=0)
    start, both_cooperated, exploited, _, both_defected = exact.T
    if parts:
        assert (torch.stack([start, both_cooperated]) > 0.95).all()
        assert (torch.stack([exploited, both_defected]) < 0.05).all()
        assert (end.payoffs > 1.9).all()  # 2 is full cooperation
        # Its critics know both players' returns, and it knows that shaping helps it.
        assert np.abs([end.critic_bias, end.opponent_critic_bias]).mean() < 0.1
        assert (end.alignment > 0).all()
    else:
        assert (exact < 0.2).all()
        assert (end.payoffs < 0.1).all()  # 0 is full defection


def test_sampled_training_follows_the_exact_gradients_with_errors():
    """With 20% action errors it matters which of the opponent's moves we read. These
    learners see what it did, and learn to cooperate. With the same settings, learners
    that were told what it meant to do would learn to defect."""
    env = IteratedMatrixGame(DONATION, n_rounds=6, noise=0.2)
    config = replace(CONFIG, beta=0.3, iterations=120)
    sampled, _ = sampled_cooperation(env, config)
    exact = exact_cooperation(env, config)
    torch.testing.assert_close(sampled, exact, atol=0.05, rtol=0)
    assert (exact[:, :2] > 0.95).all()  # at START and after CC


def random_learners(env, seed):
    """Two learners with different policies."""
    return make_learners(env, "tabular", {"init_std": 1.0}, CONFIG, seed, "cpu")


def play_batch(env, learners):
    agents = [PolicyAgent(learner.policy, learner.encode) for learner in learners]
    return play(env, agents, 64, np.random.default_rng(0))


def test_each_learner_sees_the_batch_from_its_own_side():
    env = IteratedMatrixGame(DONATION, n_rounds=4, noise=0.3)
    learners = random_learners(env, seed=0)
    batch = play_batch(env, learners)
    for seat, learner in enumerate(learners):
        side = one_side(batch, seat, learner)
        seen = batch.obs[..., seat]
        np.testing.assert_array_equal(side.inputs, seen)
        chosen, theirs = side.actions.unbind(dim=-1)
        np.testing.assert_array_equal(chosen, batch.actions[..., seat])
        # An observation after START is 1 + 2 * (own action) + (other's action).
        np.testing.assert_array_equal(theirs[:, :-1], (seen[:, 1:] - 1) % 2)
        np.testing.assert_array_equal(theirs, batch.executed[..., 1 - seat])
        for ours, player in enumerate([seat, 1 - seat]):
            np.testing.assert_allclose(
                side.rewards[..., ours], batch.rewards[..., player]
            )
        expected = learner.policy.table[torch.as_tensor(seen)].log_softmax(-1)
        torch.testing.assert_close(side.log_probs, expected.detach())


def test_what_the_other_player_meant_to_do_stays_private():
    """Player 0 learns the same whatever player 1 chose, as long as it did the same."""
    env = IteratedMatrixGame(DONATION, n_rounds=4, noise=0.3)
    learners, same = random_learners(env, seed=0), random_learners(env, seed=0)
    batch = play_batch(env, learners)
    choices = batch.actions.copy()
    choices[..., 1] = 1 - choices[..., 1]
    learning_step(learners, batch)
    learning_step(same, replace(batch, actions=choices))
    assert torch.equal(learners[0].policy.table, same[0].policy.table)
    assert torch.equal(learners[0].critic.pairs, same[0].critic.pairs)
    # Player 1 knows its own choices and learns from them.
    assert not torch.equal(learners[1].policy.table, same[1].policy.table)


def test_learners_learn_nothing_from_each_other():
    """Only from the batch: next to a stranger, player 0 learns the same from it. So
    nobody tells it the other player's probabilities or values."""
    env = IteratedMatrixGame(DONATION, n_rounds=4)
    partners, strangers = random_learners(env, seed=0), random_learners(env, seed=0)
    strangers[1] = random_learners(env, seed=1)[1]
    batch = play_batch(env, partners)
    before = partners[0].policy.table.detach().clone()
    for learners in (partners, strangers):
        learning_step(learners, batch)
    ours, same = partners[0], strangers[0]
    assert torch.equal(ours.policy.table, same.policy.table)
    assert torch.equal(ours.critic.pairs, same.critic.pairs)
    assert not torch.equal(ours.policy.table, before)
    assert not torch.equal(partners[1].policy.table, strangers[1].policy.table)


def test_swapping_the_seats_swaps_the_results():
    env = IteratedMatrixGame(DONATION, n_rounds=4, noise=0.3)
    first, second = random_learners(env, seed=0), random_learners(env, seed=0)[::-1]
    batch = play_batch(env, first)
    learning_step(first, batch)
    mirrored = {name: x[..., ::-1].copy() for name, x in vars(batch).items()}
    learning_step(second, Rollout(**mirrored))
    for a, b in zip(first, second[::-1], strict=True):
        assert torch.equal(a.policy.table, b.policy.table)
        assert torch.equal(a.critic.pairs, b.critic.pairs)
        assert torch.equal(a.critic.means, b.critic.means)


# --- runs -------------------------------------------------------------------------------


def tiny(networks="tabular", **env):
    """The tournament's run, small enough for a test."""
    path = CONFIGS / "sdi_agent_tabular_donation_game.yaml"
    config = copy.deepcopy(yaml.safe_load(path.read_text()))
    config["env"].update({"n_rounds": 5} | env)
    config["train"].update(batch_size=8, iterations=3, critic_warmup=1, log_every=2)
    if networks == "rnn":
        config["network"] = {"hidden_size": 8}
    return config


@pytest.mark.parametrize("networks", ["tabular", "rnn"])
def test_runs_are_saved_and_load_again(networks, tmp_path):
    config = tiny(networks)
    run_sdi(config, networks, seed=3, out=tmp_path)
    loaded = load_run(tmp_path)
    assert loaded.config == config
    assert (loaded.networks, loaded.seed) == (networks, 3)
    assert len(loaded.policies) == 2
    with np.load(tmp_path / "metrics.npz") as metrics:
        assert metrics["iteration"].tolist() == [0, 2, 3]
        for name in ("payoffs", "alignment", "negative_share"):
            assert metrics[name].shape == (3, 2)
        for name in ("critic_bias", "opponent_critic_bias"):
            assert metrics[name].shape == (3, 2, 5)
    with np.load(tmp_path / "final_play.npz") as final:
        assert {final[name].shape for name in final} == {(8, 5, 2)}
        assert set(final) == {"obs", "actions", "rewards"}


def test_runs_depend_only_on_the_config_and_the_seed(tmp_path):
    def weights(seed, name):
        run_sdi(tiny(), "tabular", seed=seed, out=tmp_path / name)
        return torch.load(tmp_path / name / "policy0.pt")["table"]

    first = weights(0, "first")
    torch.manual_seed(123)  # the global random state has no effect
    assert torch.equal(first, weights(0, "again"))
    assert not torch.equal(first, weights(1, "other seed"))


def test_unknown_networks_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="lstm"):
        run_sdi(tiny(), "lstm", seed=0, out=tmp_path)


def test_runs_enter_tournaments_as_their_exact_tables(tmp_path):
    config = tiny()
    run_sdi(config, "tabular", seed=0, out=tmp_path)
    env = IteratedMatrixGame(DONATION, n_rounds=5)
    entry = {"sdi-agent": {"kind": "trained", "run": str(tmp_path)}}
    (player,) = make_players(env, entry)
    table = torch.load(tmp_path / "policy0.pt")["table"].double().softmax(-1).numpy()
    np.testing.assert_allclose(player.table, table)
    result = tournament(env, [player, fixed_player("TFT", TFT)], seed=0, n_games=2)
    assert result.exact.all()
    expected = env.expected_returns(table, TFT)[0] / 5
    assert result.payoffs[0, 1] == pytest.approx(expected)
