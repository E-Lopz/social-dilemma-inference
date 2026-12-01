"""LOQA (``sdi/agents/loqa.py``)."""

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sdi.agents.loqa import (
    EpsilonGreedy,
    LOQAConfig,
    LOQALearner,
    QCritic,
    actor_loss,
    critic_loss,
    critic_targets,
    discounted_returns,
    loqa_tabular_networks,
    magic_box,
    opponent_q_estimates,
    state_values,
    td0_advantages,
)
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.training.rollout import play

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "loqa_tabular_ipd.yaml"

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)


def ipd_config() -> LOQAConfig:
    train = yaml.safe_load(CONFIG.read_text())["train"]
    train.pop("iterations")  # a loop setting, read by run_loqa
    return LOQAConfig(**train)


def test_ipd_config_loads_with_their_values():
    config = ipd_config()
    assert config.gamma == 0.96
    assert config.actor_lr == 0.001
    assert config.critic_lr == 0.01
    assert config.epsilon == 0.2
    assert config.max_grad_norm is None
    assert config.copy_their_bug is True


@pytest.mark.parametrize(
    "field, value",
    [
        ("gamma", 0.0),
        ("gamma", 1.5),
        ("dice_discount", -0.1),
        ("epsilon", 1.1),
        ("target_ema", 1.0),
        ("softmax_temp", 0.0),
        ("actor_lr", -0.001),
        ("critic_lr", 0.0),
        ("opponent_weight", -1.0),
        ("entropy_coef", -0.1),
        ("max_grad_norm", 0.0),
        ("batch_size", 0),
        ("log_every", 0),
    ],
)
def test_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError, match=field):
        replace(ipd_config(), **{field: value})


# --- small pieces -----------------------------------------------------------------------


def test_magic_box_has_value_one_and_the_gradient_of_its_input():
    x = torch.tensor([0.3, -1.2, 2.0], dtype=torch.float64, requires_grad=True)
    out = magic_box(x)
    assert torch.equal(out.detach(), torch.ones(3, dtype=torch.float64))
    weights = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    (grad,) = torch.autograd.grad((out * weights).sum(), x)
    assert torch.allclose(grad, weights)  # d magic_box(x) / dx = 1 at x = x.detach()


def test_discounted_returns_matches_their_example():
    rewards = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    expected = torch.tensor(
        [[1 + 0.6 * 2 + 0.36 * 3, 2 + 0.6 * 3, 3.0], [0.36, 0.6, 1.0]],
        dtype=torch.float64,
    )
    assert torch.allclose(discounted_returns(rewards, 0.6), expected)


def test_state_values_and_td0_advantages_on_hand_examples():
    logits = torch.log(torch.tensor([[[0.25, 0.75], [0.5, 0.5]]]))
    q = torch.tensor([[[2.0, 4.0], [1.0, 3.0]]])
    values = state_values(logits, q)
    assert torch.allclose(values, torch.tensor([[3.5, 2.0]]))

    rewards = torch.tensor([[1.0, 2.0]])
    values = torch.tensor([[0.5, 1.0, 2.0]])  # the last one is V after the last round
    adv = td0_advantages(rewards, values, 0.5)
    assert torch.allclose(adv, torch.tensor([[1 + 0.5 * 1 - 0.5, 2 + 0.5 * 2 - 1]]))


def random_opponent_inputs(seed, B=3, T=5):
    g = torch.Generator().manual_seed(seed)
    rewards = torch.randn(B, T, generator=g, dtype=torch.float64)
    logps = torch.log(torch.rand(B, T, generator=g, dtype=torch.float64) + 0.1)
    values = torch.randn(B, T + 1, generator=g, dtype=torch.float64)
    return rewards, logps, values


def test_opponent_q_estimates_value_and_jacobian():
    gamma, d = 0.9, 0.7
    rewards, logps, values = random_opponent_inputs(0)
    B, T = rewards.shape
    returns = discounted_returns(rewards, gamma)
    q = opponent_q_estimates(rewards, logps, values, gamma, d)
    assert torch.allclose(q, returns)  # value of q_t is G_t, and q_{T-1} = r_{T-1}
    assert torch.allclose(q[:, -1], rewards[:, -1])

    jac = torch.autograd.functional.jacobian(
        lambda x: opponent_q_estimates(rewards, x, values, gamma, d), logps
    )  # (B, T, B, T)
    expected = torch.zeros(B, T, B, T, dtype=torch.float64)
    for b in range(B):
        for t in range(T):
            for j in range(t + 1, T):
                gap = returns[b, j] - values[b, j]
                expected[b, t, b, j] = gamma * (gamma * d) ** (j - t - 1) * gap
    assert torch.allclose(jac, expected, atol=1e-10)


# --- actor loss -------------------------------------------------------------------------


def actor_case(seed, B=2, T=4, A=2):
    g = torch.Generator().manual_seed(seed)
    f64 = {"dtype": torch.float64, "generator": g}
    return {
        "logits": torch.randn(B, T, A, **f64),
        "actions": torch.randint(0, A, (B, T), generator=g),
        "rewards": torch.randn(B, T, **f64),
        "values": torch.randn(B, T + 1, **f64),
        "op_rewards": torch.randn(B, T, **f64),
        "op_actions": torch.randint(0, A, (B, T), generator=g),
        "op_q": torch.randn(B, T, A, **f64),
        "op_values": torch.randn(B, T + 1, **f64),
    }


def test_actor_loss_without_opponent_term_is_reinforce_with_td_advantage():
    config = replace(ipd_config(), opponent_weight=0.0, entropy_coef=0.0)
    case = actor_case(1)
    case["values"] = torch.full_like(case["values"], 0.7)  # constant, so no gradient
    logits = case["logits"].clone().requires_grad_(True)
    loss = actor_loss(**{**case, "logits": logits}, config=config)
    (grad,) = torch.autograd.grad(loss, logits)

    logits2 = case["logits"].clone().requires_grad_(True)
    logp_all = torch.log_softmax(logits2, -1)
    logps = logp_all.gather(-1, case["actions"][..., None])[..., 0]
    adv = case["rewards"] + config.gamma * 0.7 - 0.7
    (expected,) = torch.autograd.grad(-(logps * adv).mean(), logits2)
    assert torch.allclose(grad, expected)


def test_actor_loss_matches_an_independent_loop_implementation():
    config = replace(
        ipd_config(),
        gamma=0.9,
        dice_discount=0.6,
        softmax_temp=1.7,
        opponent_weight=0.8,
        entropy_coef=0.3,
    )
    case = actor_case(2)
    logits = case["logits"].clone().requires_grad_(True)
    loss = actor_loss(**{**case, "logits": logits}, config=config)
    (grad,) = torch.autograd.grad(loss, logits)

    # The same loss with loops. q_hat_t has value G_t and the gradient given in the
    # docstring of ``opponent_q_estimates``, built by hand with (logp - sg(logp)).
    g, d = config.gamma, config.dice_discount
    lg = case["logits"].clone().requires_grad_(True)
    B, T, A = lg.shape
    total = 0.0
    for b in range(B):
        logp = torch.log_softmax(lg[b], -1)
        G = [0.0] * (T + 1)
        for t in reversed(range(T)):
            G[t] = case["op_rewards"][b, t] + g * G[t + 1]
        for t in range(T):
            lp = logp[t, case["actions"][b, t]]
            adv = (
                case["rewards"][b, t]
                + g * case["values"][b, t + 1]
                - case["values"][b, t]
            )
            total = total - lp * adv / (B * T)
            ent = -(logp[t].exp() * logp[t]).sum()
            total = total - config.entropy_coef * ent / (B * T)
            if t < T - 1:
                q_hat = G[t]
                for j in range(t + 1, T):
                    gap = G[j] - case["op_values"][b, j]
                    lpj = logp[j, case["actions"][b, j]]
                    scale = g * (g * d) ** (j - t - 1)
                    q_hat = q_hat + scale * gap * (lpj - lpj.detach())
            else:
                q_hat = case["op_rewards"][b, t]
            act = int(case["op_actions"][b, t])
            row = [q_hat if a == act else case["op_q"][b, t, a] for a in range(A)]
            op_logp = torch.log_softmax(torch.stack(row) / config.softmax_temp, -1)[act]
            total = total - config.opponent_weight * op_logp * adv / (B * T)
    (expected,) = torch.autograd.grad(total, lg)
    assert torch.allclose(grad, expected, atol=1e-10)


# --- critic loss ------------------------------------------------------------------------


def critic_case():
    target_q = torch.tensor([[[0.0, 0.0], [1.0, 3.0], [2.0, 4.0]]])
    # Not uniform at the last state, so V_target(s_2) = 0.25 * 2 + 0.75 * 4 = 3.5 (a
    # plain mean of the Q-values would give 3).
    target_logits = torch.zeros(1, 3, 2)
    target_logits[0, 2] = torch.log(torch.tensor([0.25, 0.75]))
    actions = torch.tensor([[0, 1]])
    rewards = torch.tensor([[1.0, 2.0]])
    return actions, rewards, target_q, target_logits


def test_critic_targets_include_the_bootstrap_after_the_last_round():
    actions, rewards, target_q, target_logits = critic_case()
    y = critic_targets(actions, rewards, target_q, target_logits, 0.5)
    # y_0 = 1 + 0.5 Q(s_1, a_1 = 1) = 2.5,  y_1 = 2 + 0.5 V(s_2) = 2 + 0.5 * 3.5 = 3.75
    assert torch.allclose(y, torch.tensor([[2.5, 3.75]]))


def test_critic_loss_on_a_hand_example_in_both_huber_regions():
    actions, rewards, target_q, target_logits = critic_case()
    # targets (2.5, 3.75): errors -1.5 (linear part: 1.5 - 0.5 = 1.0), -0.3 (0.5 * 0.09)
    q = torch.tensor([[[1.0, 9.0], [9.0, 3.45]]])
    loss = critic_loss(q, actions, rewards, target_q, target_logits, 0.5)
    assert loss.item() == pytest.approx((1.0 + 0.045) / 2)
    # the other sign: errors +2.0 (1.5) and -0.3
    q = torch.tensor([[[4.5, 9.0], [9.0, 3.45]]])
    loss = critic_loss(q, actions, rewards, target_q, target_logits, 0.5)
    assert loss.item() == pytest.approx((1.5 + 0.045) / 2)


def mix(pi, epsilon):
    return (1 - epsilon) * pi + epsilon / pi.shape[-1]


def softmax_np(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def exact_q_values(env, mixed0, mixed1, gamma):
    """Infinite-horizon ``Q^0(s, a)`` when both seats play the stationary policies.

    V = rbar + gamma M V,    Q^0(s, a) = sum_b pi1(b | o1(s)) sum_s' P (r0 + gamma V(s')).
    """
    S = np.arange(env.n_states)
    o0, o1 = env.observe(S, 0), env.observe(S, 1)
    joint = mixed0[o0][:, :, None] * mixed1[o1][:, None, :]
    M = np.einsum("sab,sabt->st", joint, env.transitions)
    rbar = np.einsum("sab,sabt,sabt->s", joint, env.transitions, env.rewards[..., 0])
    V = np.linalg.solve(np.eye(env.n_states) - gamma * M, rbar)
    inner = env.transitions * (env.rewards[..., 0] + gamma * V)  # (s, a, b, s')
    return np.einsum("sb,sabt->sa", mixed1[o1], inner)


POLICY_SEED, POLICY_SCALE, N_EPISODES = 2, 3.0, 200_000


def tabular_policy(env, probs):
    """A ``TabularPolicy`` whose softmax is ``probs``, built without the global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        policy = loqa_tabular_networks(env, 0.0, [4])[0]
    policy.table.data = torch.log(torch.as_tensor(probs)).float()
    return policy


def test_critic_targets_are_unbiased_at_the_exact_infinite_horizon_values():
    """``E[y_t - Q(s_t, a_t)] = 0`` in every round, with Q the exact fixed point.

    Both players play epsilon-mixed stationary policies. We feed ``critic_targets`` the
    exact ``Q`` of those mixed policies and the mixed logits as ``target_logits``: that
    is the right fixed point for that input. (In training the target policy is the
    unmixed one, as in LOQA's code, so under epsilon > 0 the critic's fixed point is
    not exactly ``Q^mixed``. That follows from the choice not to correct for it.)

    Each round is tested on its own (6 rounds, z = 5, so a false alarm has probability
    about 3e-6 in total), so an error that only shows in one round is not averaged
    away. The policies are far from uniform, and in the PD ``Q(s, C)`` and ``Q(s, D)``
    differ a lot, so using ``a_t`` instead of ``a_{t+1}``, or the wrong policy in
    ``V(s_T)``, moves ``y_{T-1}`` or ``y_t`` by many standard errors.
    """
    gamma, eps, T = 0.9, 0.2, 6
    env = IteratedMatrixGame(PD, n_rounds=T)
    rng = np.random.default_rng(POLICY_SEED)
    pis = [
        softmax_np(POLICY_SCALE * rng.normal(size=(env.n_states, 2))) for _ in range(2)
    ]
    # The inner agents sample from the tables, the wrappers mix in epsilon.
    mixed = [mix(pi, eps) for pi in pis]
    q_exact = exact_q_values(env, mixed[0], mixed[1], gamma)

    agents = [
        EpsilonGreedy(PolicyAgent(tabular_policy(env, pi), lambda o: o), eps, 2)
        for pi in pis
    ]
    batch = play(env, agents, N_EPISODES, rng)
    last = env.observe(env.state, 0)[:, None]
    obs = np.concatenate([batch.obs[:, :, 0], last], axis=1)  # (B, T+1)

    target_q = torch.as_tensor(q_exact[obs])  # the critic returns the exact Q
    target_logits = torch.log(torch.as_tensor(mixed[0][obs]))  # and so does the policy
    actions = torch.as_tensor(batch.actions[:, :, 0])
    rewards = torch.as_tensor(batch.rewards[:, :, 0])
    y = critic_targets(actions, rewards, target_q, target_logits, gamma)
    q_taken = target_q[:, :T].gather(-1, actions[..., None])[..., 0]
    err = (y - q_taken).numpy()  # (B, T)
    z = np.abs(err.mean(0)) / (err.std(0) / np.sqrt(len(err)))
    assert np.all(z < 5), z


# --- the actor gradient against enumeration -----------------------------------------

SAMPLING_CONFIG = LOQAConfig(
    gamma=0.9,
    dice_discount=0.8,
    softmax_temp=1.3,
    opponent_weight=0.7,
    epsilon=0.2,
    actor_lr=0.01,
    critic_lr=0.01,
    target_ema=0.9,
    entropy_coef=0.1,
    max_grad_norm=None,
    batch_size=8,
    log_every=1,
    copy_their_bug=True,
)


def test_opponent_q_gradient_is_the_gradient_of_the_opponents_exact_return():
    """``E[grad q_0]`` equals the gradient of the opponent's exact expected return.

    Setting: IPD with 3 rounds, no noise, no epsilon, ``dice_discount = 1``, self-play
    with one tabular policy ``pi``. Seat 0 is the learner. For each of the 4^3 episodes
    we take ``q = opponent_q_estimates(...)`` with our log-probabilities
    ``log pi(a_t | o_t)`` read from the table (a leaf) and take ``grad_table q_0``.

    Why this is the exact gradient. ``q_0`` has value ``G_0^op`` and gradient
    ``gamma sum_{j>=1} gamma^(j-1) (G_j - V_j) grad logp_j``, with ``G_j`` the
    opponent's return from round j and ``V_j`` a baseline. By the score-function
    identity ``E[grad logp_j f] = grad E[f]`` (through our policy at round j) for ``f``
    that depends on round j's action. ``V_j`` is a function of what happened before
    round j, so it does not depend on ``a_j`` and drops out in expectation. What is
    left is ``grad E[sum_{t>=1} gamma^t r_t^op]`` through seat 0's policy only (``pi_1``
    is held fixed: the opponent is not differentiated). Round 0's reward depends on no
    row but START, and ``logp_0`` (the START row) never enters ``q_0``, so for the
    non-START rows

        E[grad q_0] = d/d(pi_0) env.expected_returns(pi_0, pi_1, gamma)[1],

    and the START row of ``E[grad q_0]`` is 0. The right side is computed by central
    finite differences on the logits, through the exact Markov chain (another code path).
    """
    gamma, T = 0.9, 3
    env = IteratedMatrixGame(PD, n_rounds=T, noise=0.0)
    n, S = env.n_actions, env.n_states
    g = torch.Generator().manual_seed(11)
    logits = torch.randn(S, n, generator=g, dtype=torch.float64)
    values = torch.randn(T + 1, S, generator=g, dtype=torch.float64)  # arbitrary V
    pi = torch.softmax(logits, -1).numpy()
    table = logits.clone().requires_grad_(True)

    expected = np.zeros((S, n))
    total_p = 0.0
    for joint in itertools.product(range(n * n), repeat=T):
        acts = np.array([divmod(j, n) for j in joint])  # (T, 2)
        states, p = [START], 1.0
        for t in range(T):
            for i in range(2):
                p *= pi[env.observe(states[-1], i), acts[t, i]]
            states.append(1 + acts[t, 0] * n + acts[t, 1])
        obs0 = torch.as_tensor(env.observe(np.array(states), 0))
        obs1 = torch.as_tensor(env.observe(np.array(states), 1))
        op_rewards = torch.tensor(
            [[env.rewards[states[t], 0, 0, states[t + 1], 1] for t in range(T)]],
            dtype=torch.float64,
        )
        op_values = values[torch.arange(T + 1), obs1][None]
        logp_all = torch.log_softmax(table[obs0[:T]], -1)
        logps = logp_all[torch.arange(T), torch.as_tensor(acts[:, 0])][None]
        q = opponent_q_estimates(op_rewards, logps, op_values, gamma, 1.0)
        (grad,) = torch.autograd.grad(q[0, 0], table)
        expected += p * grad.numpy()
        total_p += p
    assert total_p == pytest.approx(1.0)

    fd = np.zeros((S, n))
    h = 1e-5
    for s in range(S):
        for a in range(n):
            vals = []
            for sign in (1, -1):
                shifted = logits.numpy().copy()
                shifted[s, a] += sign * h
                pi0 = np.exp(shifted) / np.exp(shifted).sum(-1, keepdims=True)
                vals.append(env.expected_returns(pi0, pi, gamma)[1])
            fd[s, a] = (vals[0] - vals[1]) / (2 * h)
    np.testing.assert_allclose(expected[START], 0.0, atol=1e-12)
    assert np.abs(fd[1:]).max() > 0.05  # not vacuous
    np.testing.assert_allclose(expected[1:], fd[1:], atol=1e-7)


def make_learner(env, config, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        policy, critic, enc_p, enc_c = loqa_tabular_networks(env, 1.0, [8])
        return LOQALearner(policy, critic, enc_p, enc_c, config)


def flat_grad(learner):
    params = learner.actor_optimizer.param_groups[0]["params"]
    return torch.cat([p.grad.reshape(-1) for p in params]).double().numpy()


def enumerate_gradients(env, learner, epsilon, seat):
    """``(probabilities, gradients)`` of the actor loss over every possible episode."""
    n, T = env.n_actions, env.n_rounds
    with torch.no_grad():
        pi = torch.softmax(learner.policy.table, -1).numpy()
    mixed = mix(pi, epsilon)
    probs, grads = [], []
    for joint in itertools.product(range(n * n), repeat=T):
        acts = np.array([divmod(j, n) for j in joint])  # (T, 2) executed actions
        states, p = [START], 1.0
        for t in range(T):
            for i in range(2):
                p *= mixed[env.observe(states[-1], i), acts[t, i]]
            states.append(1 + acts[t, 0] * n + acts[t, 1])
        sides = []
        for i in range(2):
            obs = env.observe(np.array(states), i)[None]
            rew = np.array(
                [env.rewards[states[t], 0, 0, states[t + 1], i] for t in range(T)]
            )
            sides.append(learner.side(obs, acts[None, :, i], rew[None]))
        learner.actor_optimizer.zero_grad()
        learner.actor_loss_value(sides[seat], sides[1 - seat]).backward()
        probs.append(p)
        grads.append(flat_grad(learner))
    return np.array(probs), np.array(grads)


def sides_of(env, learner, batch):
    sides = []
    for i in range(2):
        last = env.observe(env.state, i)[:, None]
        obs = np.concatenate([batch.obs[:, :, i], last], axis=1)
        sides.append(learner.side(obs, batch.actions[:, :, i], batch.rewards[:, :, i]))
    return sides


@pytest.mark.parametrize("bug", [True, False])
@pytest.mark.parametrize("seat", [0, 1])
def test_sampling_pipeline_matches_enumerated_episode_gradients(bug, seat):
    """Checks the sampling pipeline, NOT the LOQA gradient itself.

    The per-episode gradients on both sides come from the same
    ``learner.actor_loss_value``, so this only validates what turns play into batches:
    ``EpsilonGreedy``, ``PolicyAgent``, ``play`` (episode probabilities, observations,
    rewards, the seat swap, the last observation). That the actor loss implements LOQA
    is checked by the independent tests (opponent Q against the opponent's exact
    return, the loss built by hand).
    """
    config = replace(SAMPLING_CONFIG, copy_their_bug=bug)
    env = IteratedMatrixGame(PD, n_rounds=3)
    learner = make_learner(env, config, seed=3)
    probs, grads = enumerate_gradients(env, learner, config.epsilon, seat)
    assert probs.sum() == pytest.approx(1.0)
    mean = probs @ grads
    std = np.sqrt(np.maximum(probs @ grads**2 - mean**2, 0.0))

    B = 100_000
    rng = np.random.default_rng(4)
    agents = [
        EpsilonGreedy(
            PolicyAgent(learner.policy, learner.policy_encode), config.epsilon, 2
        )
        for _ in range(2)
    ]
    sides = sides_of(env, learner, play(env, agents, B, rng))
    learner.actor_optimizer.zero_grad()
    learner.actor_loss_value(sides[seat], sides[1 - seat]).backward()
    sampled = flat_grad(learner)
    tolerance = 5 * std / np.sqrt(B) + 1e-6
    assert np.all(np.abs(sampled - mean) < tolerance)
    assert np.abs(mean).max() > 1e-3  # the check is not vacuous


# --- the learner ------------------------------------------------------------------------


def small_batch(env, learner, seed=0, B=16):
    rng = np.random.default_rng(seed)
    agents = [PolicyAgent(learner.policy, learner.policy_encode) for _ in range(2)]
    return sides_of(env, learner, play(env, agents, B, rng))


def snapshot(module):
    return [p.detach().clone() for p in module.parameters()]


def grads_or_zeros(loss, params):
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return [
        torch.zeros_like(p) if g is None else g
        for g, p in zip(grads, params, strict=True)
    ]


@pytest.mark.parametrize("bug", [True, False])
def test_actor_loss_value_wiring_against_a_loss_built_by_hand(bug):
    """The loss and its gradients, with the networks applied by hand.

    ``other`` is a different learner (other weights), so using ``self`` for the
    opponent's networks, ``side`` for ``op_side``, ``[:, 1:]`` for ``[:, :T]`` or a
    terminal ``V_T = 0`` all change the numbers.
    """
    env = IteratedMatrixGame(PD, n_rounds=4)
    config = replace(SAMPLING_CONFIG, copy_their_bug=bug)
    learner = make_learner(env, config, seed=0)
    other = make_learner(env, config, seed=5)
    side, op_side = small_batch(env, learner)
    T = side.actions.shape[1]

    # Our V on all T+1 observations (with gradient only if the bug is copied).
    logits_all = learner.policy.table[side.policy_inputs]
    q_all = learner.critic(side.critic_inputs)
    values = state_values(logits_all, q_all)
    if not bug:
        values = values.detach()
    with torch.no_grad():
        op_logits_all = other.policy.table[op_side.policy_inputs]
        op_q_all = other.critic(op_side.critic_inputs)
        op_values = state_values(op_logits_all, op_q_all)
    hand = actor_loss(
        logits_all[:, :T],
        side.actions,
        side.rewards,
        values,
        op_side.rewards,
        op_side.actions,
        op_q_all[:, :T],
        op_values,
        config,
    )
    params = [*learner.policy.parameters(), *learner.critic.parameters()]
    hand_grads = grads_or_zeros(hand, params)

    wired = learner.actor_loss_value(side, op_side, opponent=other)
    wired_grads = grads_or_zeros(wired, params)
    assert torch.allclose(wired, hand, rtol=1e-5, atol=1e-7)
    for gw, gh in zip(wired_grads, hand_grads, strict=True):
        assert torch.allclose(gw, gh, rtol=1e-4, atol=1e-7)
    assert wired_grads[0].abs().max() > 0  # the policy table gets a gradient
    critic_grad = max(g.abs().max() for g in wired_grads[1:])
    assert (critic_grad > 0) == bug
    # the opponent matters: with ``self`` in its place the loss differs
    assert not torch.allclose(learner.actor_loss_value(side, op_side), wired)


def test_update_critic_uses_target_networks_and_only_moves_the_critic():
    env = IteratedMatrixGame(PD, n_rounds=4)
    learner = make_learner(env, SAMPLING_CONFIG, seed=0)
    side, op_side = small_batch(env, learner)
    for _ in range(3):  # make the online networks differ from the targets
        learner.update_actor(side, op_side)
    T = side.actions.shape[1]
    gamma = learner.config.gamma

    with torch.no_grad():
        target_q = learner.target_critic(side.critic_inputs)
        target_logits = learner.target_policy.table[side.policy_inputs]
        online_q = learner.critic(side.critic_inputs)
        online_logits = learner.policy.table[side.policy_inputs]
        by_hand = critic_loss(
            online_q[:, :T], side.actions, side.rewards, target_q, target_logits, gamma
        )
        from_online = critic_loss(
            online_q[:, :T], side.actions, side.rewards, online_q, online_logits, gamma
        )
    assert abs(by_hand.item() - from_online.item()) > 1e-4  # the check can tell

    policy_before = snapshot(learner.policy)
    critic_before = snapshot(learner.critic)
    targets = [*learner.target_critic.parameters(), *learner.target_policy.parameters()]
    targets_before = [p.detach().clone() for p in targets]
    returned = learner.update_critic(side)
    assert returned == pytest.approx(by_hand.item(), rel=1e-5)
    for before, now in zip(policy_before, learner.policy.parameters(), strict=True):
        assert torch.equal(before, now)
    assert any(
        not torch.equal(b, c)
        for b, c in zip(critic_before, learner.critic.parameters(), strict=True)
    )
    for before, now in zip(targets_before, targets, strict=True):
        assert torch.equal(before, now)


def test_update_targets_is_an_ema_of_policy_and_critic():
    env = IteratedMatrixGame(PD, n_rounds=4)
    learner = make_learner(env, replace(SAMPLING_CONFIG, target_ema=0.8), seed=0)
    side, op_side = small_batch(env, learner)
    learner.update_actor(side, op_side)
    learner.update_critic(side)
    before = [snapshot(learner.target_policy), snapshot(learner.target_critic)]
    now = [snapshot(learner.policy), snapshot(learner.critic)]
    learner.update_targets()
    after = [snapshot(learner.target_policy), snapshot(learner.target_critic)]
    for b, n, a in zip(before, now, after, strict=True):
        for pb, pn, pa in zip(b, n, a, strict=True):
            assert torch.allclose(pa, 0.8 * pb + 0.2 * pn, atol=1e-6)
    assert not any(p.requires_grad for p in learner.target_critic.parameters())


@pytest.mark.parametrize("bug", [True, False])
def test_actor_update_moves_the_critic_only_when_copying_their_bug(bug):
    env = IteratedMatrixGame(PD, n_rounds=4)
    learner = make_learner(env, replace(SAMPLING_CONFIG, copy_their_bug=bug), seed=0)
    side, op_side = small_batch(env, learner)
    critic_before = snapshot(learner.critic)
    policy_before = snapshot(learner.policy)
    learner.update_actor(side, op_side)
    critic_moved = any(
        not torch.equal(a, b)
        for a, b in zip(critic_before, learner.critic.parameters(), strict=True)
    )
    assert critic_moved == bug
    assert not torch.equal(policy_before[0], learner.policy.table)


def test_update_actor_clips_the_global_gradient_norm():
    env = IteratedMatrixGame(PD, n_rounds=4)
    norms = {}
    for clip in (None, 0.05):
        learner = make_learner(
            env, replace(SAMPLING_CONFIG, max_grad_norm=clip), seed=0
        )
        side, op_side = small_batch(env, learner)
        learner.update_actor(side, op_side)  # the gradients stay after the step
        params = learner.actor_optimizer.param_groups[0]["params"]
        norms[clip] = torch.sqrt(sum((p.grad**2).sum() for p in params)).item()
    assert norms[None] > 0.05  # so the clipped norm below says something
    assert norms[0.05] == pytest.approx(0.05, rel=1e-4)


# --- epsilon-greedy and the critic network ----------------------------------------------


class Constant:
    def __init__(self, action):
        self.action = action

    def reset(self, batch_size):
        pass

    def act(self, obs, rng):
        return np.full(len(obs), self.action)


def test_epsilon_greedy_zero_returns_the_inner_actions():
    agent = EpsilonGreedy(Constant(1), 0.0, 3)
    actions = agent.act(np.zeros(1000, dtype=int), np.random.default_rng(0))
    assert np.all(actions == 1)


def test_epsilon_greedy_one_is_uniform():
    N = 30_000
    agent = EpsilonGreedy(Constant(0), 1.0, 3)
    actions = agent.act(np.zeros(N, dtype=int), np.random.default_rng(1))
    freq = np.bincount(actions, minlength=3) / N
    sigma = np.sqrt((1 / 3) * (2 / 3) / N)
    assert np.all(np.abs(freq - 1 / 3) < 5 * sigma)


def test_epsilon_greedy_can_pick_the_inner_action_by_chance():
    N = 40_000
    agent = EpsilonGreedy(Constant(0), 0.2, 2)
    actions = agent.act(np.zeros(N, dtype=int), np.random.default_rng(2))
    sigma = np.sqrt(0.1 * 0.9 / N)
    assert abs(actions.mean() - 0.1) < 5 * sigma  # P(other action) = eps / 2


def test_qcritic_shape_round_input_and_flax_init():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        critic = QCritic((5,), 2, [16, 16])
        wide = QCritic((2000,), 2, [16])
    obs = torch.zeros(3, 4, 5)
    obs[..., 2] = 1.0  # the same observation in every round
    out = critic(obs)
    assert out.shape == (3, 4, 2)
    assert not torch.allclose(out[:, 0], out[:, 3])  # the round number matters
    linears = [m for m in critic.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 3
    wide_linears = [m for m in wide.modules() if isinstance(m, torch.nn.Linear)]
    for linear in [*linears, *wide_linears]:
        pre_std = np.sqrt(1.0 / linear.in_features) / 0.87962566103423978
        assert torch.all(linear.bias == 0)
        assert linear.weight.abs().max() <= 2 * pre_std + 1e-7
    # A normal cut at +-2 std has std 0.8796 times the uncut one, so the weights have
    # std sqrt(1 / fan_in) (lecun normal). 32k weights: sampling noise about 0.4%.
    first = wide.net[0]
    assert first.in_features == 2001
    expected = np.sqrt(1.0 / first.in_features)
    assert first.weight.std().item() == pytest.approx(expected, rel=0.03)
