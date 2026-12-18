"""Training a learner against a partner that never changes."""

import copy
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from sdi.agents.actor_critic import TrainConfig, naive_weights
from sdi.agents.adalign import adalign_weights
from sdi.agents.fixed import ALLD, TFT, FixedAgent
from sdi.agents.networks import gru_networks, tabular_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.training import experiment
from sdi.training.against_agent import train_against
from sdi.training.loop import train

# Arbitrary valid payoffs, not from any paper.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
SMALL = TrainConfig(
    gamma=0.9,
    gae_lambda=0.5,
    actor_lr=0.01,
    critic_lr=0.02,
    entropy_coef=0.1,
    target_ema=0.9,
    critic_loss="mse",
    critic_updates=2,
    batch_size=32,
    iterations=5,
    critic_warmup=2,
    log_every=2,
)
BUILDERS = {
    "tabular": partial(tabular_networks, init_std=1.0),
    "gru": partial(gru_networks, hidden_size=8),
}
WEIGHTS = {
    "naive": naive_weights,
    "adalign": partial(adalign_weights, beta=0.5, weighting="eq8"),
}


def make_players(env, build, config=SMALL, seed=0):
    return experiment.make_players(env, build, {}, config, seed, "cpu", 2)


def parameters(player):
    return [*player.policy.parameters(), *player.critic.parameters()]


@pytest.mark.parametrize("weights_fn", WEIGHTS.values(), ids=WEIGHTS)
@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_same_as_loop_train_when_the_partner_is_a_frozen_learner(build, weights_fn):
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    frozen = replace(SMALL, actor_lr=0.0)
    learner, p1 = make_players(env, build)
    # Same networks, but the partner's policy never moves.
    p1.config = frozen
    p1.actor_optimizer = torch.optim.Adam(p1.policy.parameters(), 0.0)
    ref_learner, ref_p1 = copy.deepcopy(learner), copy.deepcopy(p1)
    p1_before = copy.deepcopy(p1.policy.state_dict())

    ref_logs = list(
        train(env, [ref_learner, ref_p1], SMALL, np.random.default_rng(3), weights_fn)
    )
    logs = list(
        train_against(
            env,
            learner,
            PolicyAgent(p1.policy, p1.encode),
            SMALL,
            np.random.default_rng(3),
            weights_fn,
            partner_critic=p1,
        )
    )
    for ours, theirs in zip(parameters(learner), parameters(ref_learner), strict=True):
        assert torch.equal(ours, theirs)
    for ours, theirs in zip(parameters(p1), parameters(ref_p1), strict=True):
        assert torch.equal(ours, theirs)
    for name, value in p1.policy.state_dict().items():
        assert torch.equal(value, p1_before[name])
    assert len(logs) == len(ref_logs)
    for entry, ref in zip(logs, ref_logs, strict=True):
        assert entry.iteration == ref.iteration
        np.testing.assert_array_equal(entry.payoffs, ref.payoffs)
        np.testing.assert_array_equal(entry.critic_bias, ref.critic_bias)


def test_seeded_runs_repeat_exactly():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)

    def run(seed):
        learner = make_players(env, BUILDERS["tabular"], seed=seed)[0]
        logs = list(
            train_against(
                env, learner, FixedAgent(TFT), SMALL, np.random.default_rng(seed)
            )
        )
        return learner, logs

    (a, logs_a), (b, logs_b) = run(0), run(0)
    for x, y in zip(parameters(a), parameters(b), strict=True):
        assert torch.equal(x, y)
    for x, y in zip(logs_a, logs_b, strict=True):
        np.testing.assert_array_equal(x.payoffs, y.payoffs)
    assert not np.array_equal(logs_a[-1].payoffs, run(1)[1][-1].payoffs)


def test_naive_learner_defects_against_alld():
    env = IteratedMatrixGame(prisoners_dilemma(R=2, S=-1, T=3, P=0), n_rounds=3)
    config = TrainConfig(
        gamma=0.9,
        gae_lambda=0.0,
        actor_lr=0.1,
        critic_lr=0.2,
        entropy_coef=0.0,
        target_ema=0.0,
        critic_loss="mse",
        critic_updates=1,
        batch_size=256,
        iterations=300,
        critic_warmup=20,
        log_every=300,
    )
    learner = make_players(env, partial(tabular_networks, init_std=0.0), config)[0]
    list(
        train_against(env, learner, FixedAgent(ALLD), config, np.random.default_rng(0))
    )
    # The observations START, CD and DD are 0, 2 and 4 (START, CC, CD, DC, DD = 0..4).
    with torch.no_grad():
        logits, _ = learner.policy(torch.tensor([[0, 2, 4]]))
    p_coop = torch.softmax(logits, dim=-1)[0, :, 0]
    assert (p_coop < 0.2).all(), p_coop


def test_partner_and_partner_critic_policy_are_unchanged():
    env = IteratedMatrixGame(PD, n_rounds=3)
    learner, p1 = make_players(env, BUILDERS["tabular"])
    table = np.array(TFT)
    partner = FixedAgent(table)
    policy_before = copy.deepcopy(p1.policy.state_dict())
    critic_before = copy.deepcopy(p1.critic.state_dict())
    list(
        train_against(
            env,
            learner,
            partner,
            SMALL,
            np.random.default_rng(0),
            partner_critic=p1,
        )
    )
    np.testing.assert_array_equal(partner.table, table)
    for name, value in p1.policy.state_dict().items():
        assert torch.equal(value, policy_before[name])
    # The partner's critic does learn.
    assert any(
        not torch.equal(value, critic_before[name])
        for name, value in p1.critic.state_dict().items()
    )


def test_adalign_differs_from_naive_with_a_partner_critic():
    env = IteratedMatrixGame(PD, n_rounds=3)

    def final(weights_fn):
        learner, p1 = make_players(env, BUILDERS["tabular"])
        list(
            train_against(
                env,
                learner,
                FixedAgent(TFT),
                SMALL,
                np.random.default_rng(0),
                weights_fn,
                partner_critic=p1,
            )
        )
        return learner.policy.parameters()

    naive, adalign = final(naive_weights), final(WEIGHTS["adalign"])
    assert any(not torch.equal(x, y) for x, y in zip(naive, adalign, strict=True))


def test_adalign_without_a_partner_critic_is_naive():
    env = IteratedMatrixGame(PD, n_rounds=3)

    def final(weights_fn):
        learner = make_players(env, BUILDERS["tabular"])[0]
        list(
            train_against(
                env,
                learner,
                FixedAgent(TFT),
                SMALL,
                np.random.default_rng(0),
                weights_fn,
            )
        )
        return list(learner.policy.parameters())

    for x, y in zip(final(naive_weights), final(WEIGHTS["adalign"]), strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize("with_critic", [True, False])
def test_log_entries_have_the_documented_shapes(with_critic):
    env = IteratedMatrixGame(PD, n_rounds=4)
    learner, p1 = make_players(env, BUILDERS["tabular"])
    logs = list(
        train_against(
            env,
            learner,
            FixedAgent(TFT),
            SMALL,
            np.random.default_rng(0),
            partner_critic=p1 if with_critic else None,
        )
    )
    assert [entry.iteration for entry in logs] == [0, 2, 4, 5]
    for entry in logs:
        assert entry.payoffs.shape == (2,)
        assert entry.critic_bias.shape == (2, 4)
        assert np.isfinite(entry.critic_bias[0]).all()
        assert np.isnan(entry.critic_bias[1]).all() != with_critic
