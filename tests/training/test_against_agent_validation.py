"""Independent checks of ``train_against``, written by a validator.

Ground truth here does not come from the code under test: exact values come from a
backward recursion on the env's transition and reward tables, the best response from
enumerating memory-1 tables with ``expected_returns``, and the seat-1 view from the
partner's own record of its moves.
"""

import copy
import itertools
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from sdi.agents.actor_critic import TrainConfig, naive_weights
from sdi.agents.adalign import adalign_weights
from sdi.agents.bayesian_tom import BayesianReciprocator, ReciprocatorBeliefs
from sdi.agents.fixed import ALLC, ALLD, TFT, FixedAgent, memory_one
from sdi.agents.networks import gru_networks, tabular_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.training import experiment
from sdi.training.against_agent import train_against
from sdi.training.loop import train

# Arbitrary valid payoffs, not from any paper. DONATION is the donation game with
# benefit 3 and cost 1.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
DONATION = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
SMALL = TrainConfig(
    gamma=0.9,
    gae_lambda=0.5,
    actor_lr=0.01,
    critic_lr=0.02,
    entropy_coef=0.1,
    target_ema=0.9,
    critic_loss="mse",
    critic_updates=2,
    batch_size=16,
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


def player(env, build, config, seed=0, index=0):
    """Seat ``index`` of ``make_players`` with ``config``: same networks for a seed."""
    return experiment.make_players(env, build, {}, config, seed, "cpu", 2)[index]


def all_tensors(p):
    return [
        *p.policy.state_dict().values(),
        *p.critic.state_dict().values(),
        *p.target_critic.state_dict().values(),
    ]


class RecordingAgent:
    """A memory-1 agent that records every ``reset`` and ``act`` call."""

    def __init__(self, table):
        self.inner = FixedAgent(table)
        self.resets = []
        self.episodes = []  # per reset: list of (obs, actions) per round

    def reset(self, batch_size):
        self.inner.reset(batch_size)
        self.resets.append(batch_size)
        self.episodes.append([])

    def act(self, obs, rng):
        actions = self.inner.act(obs, rng)
        self.episodes[-1].append((np.array(obs), np.array(actions)))
        return actions


# --- exact equivalence when the two players' configs differ ---------------------------


@pytest.mark.parametrize("weights_fn", WEIGHTS.values(), ids=WEIGHTS)
@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_same_as_loop_train_with_different_configs_per_player(build, weights_fn):
    """Each player's own gamma, lambda, critic_updates and learning rates must be
    used, and the ``config`` argument only for the schedule. The shipped
    equivalence test gives both players the same config, so it cannot tell whose
    gamma or critic_updates is used."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    schedule = replace(SMALL, critic_updates=5, gamma=0.5, gae_lambda=0.0)
    learner_config = replace(SMALL, critic_updates=1, gamma=0.95, gae_lambda=0.3)
    partner_config = replace(
        SMALL,
        actor_lr=0.0,
        critic_updates=3,
        gamma=0.7,
        gae_lambda=0.8,
        critic_lr=0.05,
        target_ema=0.5,
        critic_loss="huber",
    )
    learner = player(env, build, learner_config, index=0)
    p1 = player(env, build, partner_config, index=1)
    ref_learner, ref_p1 = copy.deepcopy(learner), copy.deepcopy(p1)

    ref_logs = list(
        train(
            env, [ref_learner, ref_p1], schedule, np.random.default_rng(7), weights_fn
        )
    )
    logs = list(
        train_against(
            env,
            learner,
            PolicyAgent(p1.policy, p1.encode),
            schedule,
            np.random.default_rng(7),
            weights_fn,
            partner_critic=p1,
        )
    )
    for ours, theirs in zip(
        all_tensors(learner), all_tensors(ref_learner), strict=True
    ):
        assert torch.equal(ours, theirs)
    for ours, theirs in zip(all_tensors(p1), all_tensors(ref_p1), strict=True):
        assert torch.equal(ours, theirs)
    assert [e.iteration for e in logs] == [e.iteration for e in ref_logs]
    for entry, ref in zip(logs, ref_logs, strict=True):
        np.testing.assert_array_equal(entry.payoffs, ref.payoffs)
        np.testing.assert_array_equal(entry.critic_bias, ref.critic_bias)


def test_adam_at_lr_zero_leaves_the_policy_exactly_unchanged():
    """The shipped equivalence test freezes p1 by an Adam step at lr 0 inside
    ``loop.train``. Check that this is exactly no change, even with large gradients."""
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    config = replace(SMALL, actor_lr=0.0, entropy_coef=5.0)
    p = player(env, BUILDERS["gru"], config)
    before = copy.deepcopy(p.policy.state_dict())
    inputs = torch.as_tensor(env.encode(np.zeros((8, 3), dtype=int)))
    actions = torch.ones(8, 3, dtype=torch.long)
    for _ in range(5):
        p.update_actor(inputs, actions, 1e6 * torch.ones(8, 3))
    for name, value in p.policy.state_dict().items():
        assert torch.equal(value, before[name])


# --- the partner: seat, resets, batch sizes, untouched ---------------------------------


@pytest.mark.parametrize("with_critic", [True, False])
def test_partner_plays_seat_one_and_is_reset_every_batch(with_critic):
    env = IteratedMatrixGame(PD, n_rounds=4)  # no noise: executed = intended
    config = replace(SMALL, batch_size=7, iterations=4, critic_warmup=3, log_every=3)
    learner, p1 = (player(env, BUILDERS["tabular"], config, index=i) for i in (0, 1))
    partner = RecordingAgent(memory_one(0.5, 0.7, 0.2, 0.6, 0.4))
    list(
        train_against(
            env,
            learner,
            partner,
            config,
            np.random.default_rng(0),
            partner_critic=p1 if with_critic else None,
        )
    )
    # warm-up batches + training batches + the final log's batch
    assert partner.resets == [7] * (3 + 4 + 1)
    for rounds in partner.episodes:
        assert len(rounds) == 4
        assert all(obs.shape == (7,) and a.shape == (7,) for obs, a in rounds)
        assert (rounds[0][0] == START).all()
        # Seat 1's own view: its own previous move is the first half of the joint.
        for (_, prev_actions), (obs, _) in itertools.pairwise(rounds):
            assert (obs != START).all()
            np.testing.assert_array_equal((obs - 1) // 2, prev_actions)


def test_partner_critic_actor_gets_no_gradient_and_no_optimizer_step():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    learner = player(env, BUILDERS["gru"], SMALL, index=0)
    p1 = player(env, BUILDERS["gru"], SMALL, index=1)  # actor_lr > 0: would move
    before = copy.deepcopy(p1.policy.state_dict())
    list(
        train_against(
            env,
            learner,
            FixedAgent(TFT),
            SMALL,
            np.random.default_rng(0),
            WEIGHTS["adalign"],
            partner_critic=p1,
        )
    )
    for name, value in p1.policy.state_dict().items():
        assert torch.equal(value, before[name])
    assert all(p.grad is None for p in p1.policy.parameters())
    assert len(p1.actor_optimizer.state) == 0


def test_nothing_happens_until_the_generator_is_iterated():
    env = IteratedMatrixGame(PD, n_rounds=3)
    learner = player(env, BUILDERS["tabular"], SMALL)
    before = [t.clone() for t in all_tensors(learner)]
    rng = np.random.default_rng(0)
    state = copy.deepcopy(rng.bit_generator.state)
    train_against(env, learner, FixedAgent(TFT), SMALL, rng)
    assert all(
        torch.equal(a, b) for a, b in zip(before, all_tensors(learner), strict=True)
    )
    assert rng.bit_generator.state == state


def test_stateful_bayesian_partner_with_noise():
    """A Bayesian reciprocator raises if it is not reset between batches (START
    mid-game), and its belief arrays take the batch size from ``reset``."""
    env = IteratedMatrixGame(DONATION, n_rounds=5, noise=0.05)
    beliefs = ReciprocatorBeliefs(
        {"allc": ALLC, "alld": ALLD}, benefit=3.0, cost=1.0, noise=0.05, prior=0.5
    )
    partner = BayesianReciprocator(beliefs)
    config = replace(SMALL, batch_size=11, iterations=6)
    learner = player(env, BUILDERS["gru"], config, index=0)
    p1 = player(env, BUILDERS["gru"], config, index=1)
    logs = list(
        train_against(
            env,
            learner,
            partner,
            config,
            np.random.default_rng(1),
            WEIGHTS["adalign"],
            partner_critic=p1,
        )
    )
    assert [e.iteration for e in logs] == [0, 2, 4, 6]
    assert beliefs.beliefs.shape[0] == 11
    for entry in logs:
        assert np.isfinite(entry.payoffs).all()
        assert np.isfinite(entry.critic_bias).all()


# --- log schedule edge cases -----------------------------------------------------------


@pytest.mark.parametrize(
    ("iterations", "log_every", "expected"),
    [
        (0, 1, [0]),
        (1, 1, [0, 1]),
        (3, 1, [0, 1, 2, 3]),
        (4, 4, [0, 4]),
        (4, 10, [0, 4]),
        (6, 3, [0, 3, 6]),
        (7, 3, [0, 3, 6, 7]),
    ],
)
def test_log_schedule(iterations, log_every, expected):
    env = IteratedMatrixGame(PD, n_rounds=2)
    config = replace(SMALL, iterations=iterations, log_every=log_every, critic_warmup=0)
    learner = player(env, BUILDERS["tabular"], config)
    logs = list(
        train_against(env, learner, FixedAgent(TFT), config, np.random.default_rng(0))
    )
    assert [e.iteration for e in logs] == expected


# --- critics converge to exact values; a naive learner finds the best response ---------


def exact_values(env, pi0, pi1, gamma):
    """V[t, s, i]: player i's expected discounted return from round t in global state
    s, for two memory-1 tables, by backward recursion on the env's tables:

        V_t(s) = Σ_{a0,a1,s'} π0(a0|o0(s)) π1(a1|o1(s)) P[s,a0,a1,s'] (r + γ V_{t+1}(s'))
    """
    states = np.arange(env.n_states)
    o0, o1 = env.observe(states, 0), env.observe(states, 1)
    joint = pi0[o0][:, :, None] * pi1[o1][:, None, :]  # [s, a0, a1]
    values = np.zeros((env.n_rounds + 1, env.n_states, 2))
    for t in reversed(range(env.n_rounds)):
        target = env.rewards + gamma * values[t + 1][None, None, None]
        values[t] = np.einsum("sab,sabn,sabni->si", joint, env.transitions, target)
    return values[:-1]


def test_both_critics_approach_exact_values_against_a_fixed_partner():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    config = TrainConfig(
        gamma=0.8,
        gae_lambda=1.0,
        actor_lr=0.0,  # the learner stays uniform, so the values stay fixed
        critic_lr=0.05,
        entropy_coef=0.0,
        target_ema=0.0,
        critic_loss="mse",
        critic_updates=1,
        batch_size=512,
        iterations=400,
        critic_warmup=50,
        log_every=10,
    )
    build = partial(tabular_networks, init_std=0.0)
    learner, p1 = (player(env, build, config, index=i) for i in (0, 1))
    table = memory_one(0.6, 0.9, 0.2, 0.7, 0.3)
    logs = list(
        train_against(
            env,
            learner,
            FixedAgent(table),
            config,
            np.random.default_rng(0),
            partner_critic=p1,
        )
    )
    exact = exact_values(env, np.full((5, 2), 0.5), np.asarray(table), config.gamma)
    states = np.arange(env.n_states)
    for side, critic in ((0, learner.critic), (1, p1.critic)):
        obs = env.observe(states, side)
        learned = critic.table.detach().numpy()[:, obs]  # [t, global state]
        # Round 0 is always START; later rounds never are.
        np.testing.assert_allclose(learned[0, START], exact[0, START, side], atol=0.15)
        np.testing.assert_allclose(learned[1:, 1:], exact[1:, 1:, side], atol=0.15)
    # One batch's bias is noisy (about 0.15 standard error); average 20 of them.
    bias = np.mean([entry.critic_bias for entry in logs[-20:]], axis=0)
    assert np.abs(bias).max() < 0.1, bias


def test_naive_learner_finds_the_best_memory_one_response_to_tft():
    """Donation game, 3 rounds, gamma 0.9: against TFT the best memory-1 table
    cooperates at START and after CC. Compare the learner's exact return with the
    best of all deterministic memory-1 tables."""
    env = IteratedMatrixGame(DONATION, n_rounds=3)
    config = TrainConfig(
        gamma=0.9,
        gae_lambda=1.0,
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
    learner = player(env, partial(tabular_networks, init_std=0.0), config)
    list(train_against(env, learner, FixedAgent(TFT), config, np.random.default_rng(0)))
    with torch.no_grad():
        pi = torch.softmax(learner.policy.table, dim=-1).double().numpy()
    best = max(
        env.expected_returns(memory_one(*p), TFT, config.gamma)[0]
        for p in itertools.product([0.0, 1.0], repeat=5)
    )
    ours = env.expected_returns(pi, TFT, config.gamma)[0]
    assert best == pytest.approx(2 + 2 * 0.9 + 2 * 0.81)  # always cooperate
    assert ours > best - 0.1, (ours, best, pi)
    assert pi[START, 0] > 0.9 and pi[1, 0] > 0.9, pi
