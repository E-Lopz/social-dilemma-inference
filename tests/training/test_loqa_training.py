"""LOQA's training loop: the extra last observation, one step, logging and saved runs."""

import copy

import numpy as np
import pytest
import torch
import yaml

from sdi.agents.fixed import ALLC, FixedAgent
from sdi.agents.loqa import (
    EpsilonGreedy,
    LOQAConfig,
    LOQALearner,
    loqa_tabular_networks,
)
from sdi.agents.policy_agent import PolicyAgent
from sdi.evaluation.cooperation import cooperation_table
from sdi.training.experiment import make_env
from sdi.training.loqa import (
    final_play,
    iteration_rng,
    loqa_step,
    play_with_last_obs,
    run_loqa,
    self_play_agents,
    train_loqa,
    with_last,
)
from sdi.training.rollout import play

# Arbitrary valid payoffs, not from any paper.
CONFIG = {
    "env": {
        "game": "prisoners_dilemma",
        "payoffs": {"R": 3.0, "S": -2.0, "T": 5.0, "P": 0.5},
        "n_rounds": 4,
        "noise": 0.0,
    },
    "network": {"init_std": 0.5, "critic_hidden_sizes": [8]},
    "train": {
        "gamma": 0.9,
        "dice_discount": 0.9,
        "softmax_temp": 1.0,
        "opponent_weight": 1.0,
        "epsilon": 0.2,
        "actor_lr": 0.01,
        "critic_lr": 0.01,
        "target_ema": 0.9,
        "entropy_coef": 0.0,
        "max_grad_norm": None,
        "batch_size": 64,
        "log_every": 2,
        "copy_their_bug": True,
    },
}


@pytest.fixture(autouse=True)
def deterministic_setting_off():
    """Start each test with PyTorch's deterministic setting off, then restore it."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def make_learner(seed=0, init_std=None):
    env = make_env(**copy.deepcopy(CONFIG["env"]))
    network = dict(CONFIG["network"])
    if init_std is not None:
        network["init_std"] = init_std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        networks = loqa_tabular_networks(env, **network)
    return env, LOQALearner(*networks, LOQAConfig(**CONFIG["train"]))


def params(module):
    return [p.detach().clone() for p in module.parameters()]


def test_play_with_last_obs_matches_last_actions():
    env = make_env(**copy.deepcopy(CONFIG["env"]))
    agents = [FixedAgent(ALLC), FixedAgent(ALLC)]
    # Random agents: uniform policies through EpsilonGreedy(epsilon=1).
    agents = [EpsilonGreedy(a, 1.0, 2) for a in agents]
    batch, last_obs = play_with_last_obs(env, agents, 50, np.random.default_rng(0))
    a0, a1 = batch.actions[:, -1, 0], batch.actions[:, -1, 1]
    assert last_obs.shape == (50, 2)
    np.testing.assert_array_equal(last_obs[:, 0], 1 + a0 * 2 + a1)
    np.testing.assert_array_equal(last_obs[:, 1], 1 + a1 * 2 + a0)
    assert len(set(last_obs[:, 0])) > 1


def test_with_last_appends_one_seats_last_observation():
    obs = np.arange(24).reshape(3, 4, 2)
    last = np.array([[100, 200], [101, 201], [102, 202]])
    out = with_last(obs, last, 1)
    assert out.shape == (3, 5)
    np.testing.assert_array_equal(out[:, :4], obs[:, :, 1])
    np.testing.assert_array_equal(out[:, 4], last[:, 1])


def test_self_play_agents_are_two_objects_with_one_policy():
    _, learner = make_learner()
    agents = self_play_agents(learner, 0.2, 2)
    assert agents[0] is not agents[1]
    assert agents[0].agent is not agents[1].agent
    assert all(a.epsilon == 0.2 for a in agents)
    # Both play the live policy, not the target.
    assert all(a.agent.policy is learner.policy for a in agents)
    assert all(a.agent.policy is not learner.target_policy for a in agents)


def test_loqa_step_updates_policy_critic_and_targets():
    env, learner = make_learner()
    policy, critic = params(learner.policy), params(learner.critic)
    target_policy = params(learner.target_policy)
    target_critic = params(learner.target_critic)
    batch, actor_loss, critic_loss = loqa_step(env, learner, np.random.default_rng(0))

    assert batch.rewards.shape == (64, 4, 2)
    assert np.isfinite(actor_loss) and np.isfinite(critic_loss)
    for before, module in [(policy, learner.policy), (critic, learner.critic)]:
        assert any(
            not torch.equal(b, p)
            for b, p in zip(before, module.parameters(), strict=True)
        )
    # Targets moved, by (1 - ema) of the way from the old target to the new weights.
    ema = learner.config.target_ema
    for old_t, t, w in zip(
        target_policy + target_critic,
        list(learner.target_policy.parameters())
        + list(learner.target_critic.parameters()),
        list(learner.policy.parameters()) + list(learner.critic.parameters()),
        strict=True,
    ):
        torch.testing.assert_close(t, ema * old_t + (1 - ema) * w.detach())
    assert any(
        not torch.equal(a, b)
        for a, b in zip(target_policy, learner.target_policy.parameters(), strict=True)
    )


def test_train_loqa_yields_every_log_every_and_a_final_log():
    env, learner = make_learner()
    logs = list(train_loqa(env, learner, 5, np.random.default_rng(0)))
    assert [log.iteration for log in logs] == [0, 2, 4, 5]
    assert all(log.payoffs.shape == (2,) for log in logs)
    assert np.isfinite(logs[0].actor_loss) and np.isnan(logs[-1].critic_loss)


def run_logs(seed, iterations=3):
    env, learner = make_learner(seed)
    logs = list(train_loqa(env, learner, iterations, np.random.default_rng(seed)))
    return logs, params(learner.policy)


def test_same_seed_is_identical_and_other_seed_differs():
    logs_a, policy_a = run_logs(1)
    logs_b, policy_b = run_logs(1)
    logs_c, policy_c = run_logs(2)
    for x, y in zip(policy_a, policy_b, strict=True):
        assert torch.equal(x, y)
    for x, y in zip(logs_a, logs_b, strict=True):
        np.testing.assert_equal(x, y)  # NaN-safe, every field
    assert any(not torch.equal(x, y) for x, y in zip(policy_a, policy_c, strict=True))


def test_run_loqa_takes_iterations_from_config_unless_given(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["train"]["iterations"] = 2
    run_loqa(config, seed=0, iterations=None, out=tmp_path / "default")
    run_loqa(config, seed=0, iterations=4, out=tmp_path / "override")
    for name, expected in [("default", 2), ("override", 4)]:
        with np.load(tmp_path / name / "metrics.npz") as metrics:
            assert int(metrics["iterations"]) == expected
            assert metrics["iteration"][-1] == expected
    with pytest.raises(ValueError, match="iterations"):
        run_loqa(CONFIG, seed=0, iterations=None, out=tmp_path / "none")


def test_the_ipd_config_defaults_to_the_papers_figure_1_length():
    config = yaml.safe_load(open("configs/loqa_tabular_ipd.yaml", encoding="utf-8"))
    assert config["train"]["iterations"] == 7000


def test_run_loqa_saves_everything(tmp_path):
    run_loqa(CONFIG, seed=0, iterations=4, out=tmp_path)
    for name in [
        "config.yaml",
        "metrics.npz",
        "final_play.npz",
        "policy.pt",
        "critic.pt",
    ]:
        assert (tmp_path / name).exists()
    with np.load(tmp_path / "metrics.npz") as metrics:
        np.testing.assert_array_equal(metrics["iteration"], [0, 2, 4])
        assert metrics["payoffs"].shape == (3, 2)
        assert metrics["actor_loss"].shape == (3,)
        assert metrics["critic_loss"].shape == (3,)
        assert int(metrics["seed"]) == 0 and int(metrics["iterations"]) == 4
    with np.load(tmp_path / "final_play.npz") as final:
        assert final["obs"].shape == (64, 4, 2)
    assert isinstance(cooperation_table(tmp_path), str)


def test_final_play_has_no_epsilon():
    env, learner = make_learner()
    with torch.no_grad():
        learner.policy.table[:, 0] = 30.0  # always cooperate
    rng = np.random.default_rng(0)
    batch = final_play(env, learner, 64, rng)
    assert (batch.actions == 0).all()
    noisy = [
        EpsilonGreedy(PolicyAgent(learner.policy, learner.policy_encode), 0.5, 2)
        for _ in range(2)
    ]
    assert (play(env, noisy, 64, rng).actions != 0).any()


def all_params(learner):
    return [
        params(m)
        for m in (
            learner.policy,
            learner.critic,
            learner.target_policy,
            learner.target_critic,
        )
    ]


def test_loqa_step_replays_by_hand():
    env, a = make_learner(5)
    _, b = make_learner(5)
    loqa_step(env, a, np.random.default_rng(3))

    agents = self_play_agents(b, b.config.epsilon, env.n_actions)
    batch, last_obs = play_with_last_obs(
        env, agents, b.config.batch_size, np.random.default_rng(3)
    )
    side0, side1 = (
        b.side(
            with_last(batch.obs, last_obs, i),
            batch.actions[..., i],
            batch.rewards[..., i],
        )
        for i in range(2)
    )
    b.update_actor(side0, side1)
    b.update_critic(side0)
    b.update_targets()
    for pa, pb in zip(all_params(a), all_params(b), strict=True):
        for x, y in zip(pa, pb, strict=True):
            assert torch.equal(x, y)


def test_training_batches_use_epsilon_in_both_seats():
    env, learner = make_learner()
    with torch.no_grad():
        learner.policy.table[:, 0] = 60.0  # cooperate with probability 1
    batch, _, _ = loqa_step(env, learner, np.random.default_rng(0))
    n = batch.actions.shape[0] * batch.actions.shape[1]
    eps = learner.config.epsilon
    # A random action is a defection half of the time: rate eps / 2.
    p = eps / 2
    sigma = np.sqrt(p * (1 - p) / n)
    for seat in range(2):
        rate = batch.actions[..., seat].mean()
        assert abs(rate - p) < 5 * sigma, (seat, rate)


def test_same_noise_every_iteration_repeats_batches_only_when_on():
    env, learner = make_learner()

    def batches(seed_for_iterations):
        main = np.random.default_rng(0)
        agents = self_play_agents(learner, 0.5, env.n_actions)
        return [
            play_with_last_obs(
                env, agents, 64, iteration_rng(main, seed_for_iterations)
            )
            for _ in range(2)
        ]

    (b0, l0), (b1, l1) = batches(123)
    np.testing.assert_array_equal(b0.actions, b1.actions)
    np.testing.assert_array_equal(l0, l1)
    (b0, _), (b1, _) = batches(None)
    assert (b0.actions != b1.actions).any()


def test_train_loqa_same_noise_flag():
    """With almost no learning, logged batches repeat when on and differ when off."""

    def run(flag):
        env = make_env(**copy.deepcopy(CONFIG["env"]))
        tiny = {
            **CONFIG["train"],
            "actor_lr": 1e-12,
            "critic_lr": 1e-12,
            "log_every": 1,
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            networks = loqa_tabular_networks(env, **CONFIG["network"])
        learner = LOQALearner(*networks, LOQAConfig(**tiny))
        logs = train_loqa(env, learner, 3, np.random.default_rng(0), flag)
        return [log.payoffs for log in list(logs)[:3]]

    on, off = run(True), run(False)
    np.testing.assert_array_equal(on[0], on[1])
    np.testing.assert_array_equal(on[1], on[2])
    assert not np.array_equal(off[0], off[1])


def test_run_loqa_is_reproducible_and_saves_the_run(tmp_path):
    def run(name, seed):
        out = tmp_path / name
        config = {**CONFIG, "run": {"seed": 99, "iterations": 99}}  # ignored
        run_loqa(config, seed=seed, iterations=3, out=out)
        return out

    a, b, c = run("a", 1), run("b", 1), run("c", 2)
    with np.load(a / "metrics.npz") as x, np.load(b / "metrics.npz") as y:
        assert set(x.files) == set(y.files) and "final_payoffs" in x.files
        assert x["final_payoffs"].shape == (2,)
        for k in x.files:
            np.testing.assert_array_equal(x[k], y[k])
    for name in ["policy.pt", "critic.pt"]:
        sa, sb = torch.load(a / name), torch.load(b / name)
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
    sa, sc = torch.load(a / "policy.pt"), torch.load(c / "policy.pt")
    assert any(not torch.equal(sa[k], sc[k]) for k in sa)
    with np.load(a / "metrics.npz") as x, np.load(c / "metrics.npz") as z:
        assert not np.array_equal(x["payoffs"], z["payoffs"])
    saved = yaml.safe_load((a / "config.yaml").read_text())
    assert saved["run"] == {"seed": 1, "iterations": 3}
    assert isinstance(cooperation_table(a), str)
