"""Autograder for the AdAlign assignment (README.md).

Run one part with, for example, ``uv run pytest notebooks/adalign_assignment -k part3``.

The checks use sources that do not share code with the assignment: small examples
worked out by hand, finite differences, the env's ``expected_returns``, and
``all_episodes``, which enumerates every episode of a short game with its probability.
Averages over all of them are exact, so those checks have no sampling noise.
"""

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from adalign_tabular import (
    AdAlignConfig,
    Rollout,
    alignment_weights,
    critic_values,
    exact_values,
    gae,
    learning_step,
    policy_gradient,
    rollout,
    softmax_policy,
    train,
    update_critic,
)

from sdi.envs import COOPERATE as C
from sdi.envs import DEFECT as D
from sdi.envs import (
    START,
    IteratedMatrixGame,
    MatrixGame,
    prisoners_dilemma,
    stag_hunt,
)

CONFIG = Path(__file__).with_name("adalign_tabular_ipd.yaml")

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
R, S, T, P = 3.0, -2.0, 5.0, 0.5
PD = prisoners_dilemma(R=R, S=S, T=T, P=P)
SH = stag_hunt(R=4.0, S=-1.0, T=2.5, P=1.0)

# States as each player sees them: (own last action, other's last action).
CC, CD, DC, DD = 1, 2, 3, 4

# Memory-1 policy tables pi[obs, action], for START, CC, CD, DC, DD.
ALLC = np.eye(2)[[C, C, C, C, C]]
ALLD = np.eye(2)[[D, D, D, D, D]]
TFT = np.eye(2)[[C, C, D, C, D]]


# --- helpers: independent ground truth --------------------------------------------------


def plain_softmax(theta):
    weights = np.exp(theta)
    return weights / weights.sum(axis=-1, keepdims=True)


def random_logits(seed):
    """Logits of two different players, shape (2, 5, 2)."""
    return np.random.default_rng(seed).normal(size=(2, 5, 2))


def returns_from(env, pis, gamma, t, rows):
    """Exact returns of rounds ``t, t+1, ...`` if player ``i`` starts with ``rows[i]``.

    The stage game does not depend on the state, so this is a shorter game from START,
    where each player's START row gives its action probabilities for round ``t``.
    """
    rest = IteratedMatrixGame(env.stage, env.n_rounds - t, env.noise)
    pi0, pi1 = pis[0].copy(), pis[1].copy()
    pi0[START], pi1[START] = rows
    return rest.expected_returns(pi0, pi1, gamma)


def true_values(env, pis, gamma):
    """``V[t, s, i]`` for t < T, from ``returns_from``."""
    states = range(env.n_states)
    return np.array(
        [
            [
                returns_from(
                    env, pis, gamma, t, [pis[i][env.observe(s, i)] for i in (0, 1)]
                )
                for s in states
            ]
            for t in range(env.n_rounds)
        ]
    )


def true_q_values(env, pis, gamma):
    """``Q[t, a0, a1, i]``, from ``returns_from``; the same for every state."""
    n = env.stage.n_actions
    one_hot = np.eye(n)
    return np.array(
        [
            [
                [
                    returns_from(env, pis, gamma, t, (one_hot[a0], one_hot[a1]))
                    for a1 in range(n)
                ]
                for a0 in range(n)
            ]
            for t in range(env.n_rounds)
        ]
    )


def all_episodes(env, pis):
    """Every episode of a game without noise: the batch, its states, its probabilities."""
    n, n_rounds = env.stage.n_actions, env.n_rounds
    actions = np.array(list(itertools.product(range(n), repeat=2 * n_rounds)))
    actions = actions.reshape(-1, n_rounds, 2)
    after = 1 + n * actions[..., 0] + actions[..., 1]  # the state after each round
    start = np.full((len(actions), 1), START)
    states = np.concatenate([start, after[:, :-1]], axis=1)
    obs = np.stack([env.observe(states, i) for i in (0, 1)], axis=-1)
    rewards = np.moveaxis(env.stage.payoffs[:, actions[..., 0], actions[..., 1]], 0, -1)
    probs = np.ones(len(actions))
    for i, pi in enumerate(pis):
        probs *= pi[obs[..., i], actions[..., i]].prod(axis=1)
    return Rollout(obs, actions, rewards), states, probs


def true_advantages(env, pis, gamma, batch, states):
    """Exact ``A[b, t, i]`` along a batch of episodes."""
    rounds = np.arange(env.n_rounds)
    q = true_q_values(env, pis, gamma)[
        rounds, batch.actions[..., 0], batch.actions[..., 1]
    ]
    return q - true_values(env, pis, gamma)[rounds, states]


def expected_gradient(theta, batch, probs, player, weights):
    """Exact expectation of ``policy_gradient`` over all episodes.

    ``policy_gradient`` averages over episodes, so scaling the weights by
    ``len(probs) * probs`` turns that average into the expectation.
    """
    return policy_gradient(
        theta,
        batch.obs[..., player],
        batch.actions[..., player],
        len(probs) * probs[:, None] * weights,
    )


def finite_differences(f, theta, eps=1e-5):
    """Gradient of ``f(theta)``, with the axes of ``theta`` first."""
    grads = []
    for index in np.ndindex(*theta.shape):
        step = np.zeros_like(theta)
        step[index] = eps
        grads.append((f(theta + step) - f(theta - step)) / (2 * eps))
    grads = np.array(grads)
    return grads.reshape(*theta.shape, *grads.shape[1:])


# --- part 1: playing the game -----------------------------------------------------------


def test_part1_softmax_rows_are_distributions_with_the_right_odds():
    theta = np.random.default_rng(0).normal(size=(2, 5, 3))
    pi = softmax_policy(theta)
    assert pi.shape == theta.shape
    assert np.all(pi > 0)
    np.testing.assert_allclose(pi.sum(axis=-1), 1.0)
    # The log-odds of two actions are the difference of their logits.
    np.testing.assert_allclose(
        np.log(pi[..., 0] / pi[..., 2]), theta[..., 0] - theta[..., 2]
    )


def test_part1_softmax_does_not_overflow():
    theta = np.array([[1000.0, 0.0], [-1000.0, 0.0], [1000.0, 1000.0]])
    with np.errstate(over="raise", invalid="raise"):
        pi = softmax_policy(theta)
    np.testing.assert_allclose(pi, [[1, 0], [0, 1], [0.5, 0.5]])


def test_part1_rollout_shapes():
    env = IteratedMatrixGame(PD, n_rounds=3)
    batch = rollout(env, ALLC, TFT, 4, np.random.default_rng(0))
    for array in (batch.obs, batch.actions, batch.rewards):
        assert array.shape == (4, 3, 2)
    assert np.issubdtype(batch.actions.dtype, np.integer)


@pytest.mark.parametrize(
    ("pis", "obs", "actions", "rewards"),
    [
        (
            (ALLD, TFT),
            [[START, START], [DC, CD], [DD, DD]],
            [[D, C], [D, D], [D, D]],
            [[T, S], [P, P], [P, P]],
        ),
        (
            (TFT, ALLD),
            [[START, START], [CD, DC], [DD, DD]],
            [[C, D], [D, D], [D, D]],
            [[S, T], [P, P], [P, P]],
        ),
    ],
    ids=["alld-tft", "tft-alld"],
)
def test_part1_each_player_acts_on_its_own_view(pis, obs, actions, rewards):
    env = IteratedMatrixGame(PD, n_rounds=3)
    batch = rollout(env, *pis, 2, np.random.default_rng(0))
    for b in range(2):  # the policies are deterministic, so every episode is the same
        np.testing.assert_array_equal(batch.obs[b], obs)
        np.testing.assert_array_equal(batch.actions[b], actions)
        np.testing.assert_array_equal(batch.rewards[b], rewards)


def test_part1_rollout_records_the_sampled_actions_not_the_executed_ones():
    env = IteratedMatrixGame(PD, n_rounds=2, noise=1.0)  # every action is flipped
    batch = rollout(env, ALLC, ALLC, 3, np.random.default_rng(0))
    assert np.all(batch.actions == C)
    assert np.all(batch.rewards == P)  # both executed D
    assert np.all(batch.obs[:, 1] == DD)


def test_part1_rng_is_the_only_source_of_randomness():
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.2)
    pi = np.full((5, 2), 0.5)

    def play(seed, global_seed):
        np.random.seed(global_seed)  # must not matter
        rng = np.random.default_rng(seed)
        return [rollout(env, pi, pi, 16, rng) for _ in range(2)]

    (first, second), (again, _), (other, _) = play(0, 1), play(0, 2), play(1, 1)
    np.testing.assert_array_equal(first.actions, again.actions)
    np.testing.assert_array_equal(first.rewards, again.rewards)
    assert not np.array_equal(first.actions, other.actions)
    # A second call keeps drawing from the same rng, so it plays new episodes, with
    # new noise: the executed actions are not a fixed function of the sampled ones.
    assert not np.array_equal(first.actions, second.actions)
    rng = np.random.default_rng(0)
    noisy, noisy_again = (rollout(env, ALLC, ALLC, 16, rng) for _ in range(2))
    assert not np.array_equal(noisy.rewards, noisy_again.rewards)


def test_part1_players_sample_independently():
    env = IteratedMatrixGame(PD, n_rounds=1)
    pi = np.full((5, 2), 0.5)
    batch = rollout(env, pi, pi, 10_000, np.random.default_rng(0))
    both_defect = batch.actions.prod(axis=-1).mean()
    assert abs(both_defect - 0.25) < 4 * np.sqrt(0.25 * 0.75 / 10_000)


def test_part1_rollout_works_with_three_actions():
    stage = MatrixGame(
        payoffs=np.arange(18.0).reshape(2, 3, 3), action_names=("A", "B", "C")
    )
    env = IteratedMatrixGame(stage, n_rounds=2)
    n, probs = 20_000, np.array([0.2, 0.3, 0.5])
    pi = np.tile(probs, (env.n_states, 1))
    batch = rollout(env, pi, pi[:, ::-1], n, np.random.default_rng(0))
    for i, expected in enumerate([probs, probs[::-1]]):
        rates = np.bincount(batch.actions[:, 1, i], minlength=3) / n
        assert np.all(np.abs(rates - expected) < 4 * np.sqrt(expected / n))


def test_part1_average_return_matches_the_exact_one():
    gamma, n = 0.9, 20_000
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.1)
    pi0, pi1 = plain_softmax(random_logits(0))
    batch = rollout(env, pi0, pi1, n, np.random.default_rng(1))
    returns = np.einsum("bti,t->bi", batch.rewards, gamma ** np.arange(8))
    stderr = returns.std(axis=0, ddof=1) / np.sqrt(n)
    error = np.abs(returns.mean(axis=0) - env.expected_returns(pi0, pi1, gamma))
    assert np.all(error < 4 * stderr)


# --- part 2: exact values ---------------------------------------------------------------


@pytest.mark.parametrize("stage", [PD, SH], ids=["pd", "stag-hunt"])
@pytest.mark.parametrize("noise", [0.0, 0.2])
@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_part2_start_value_is_the_expected_return(stage, noise, gamma):
    env = IteratedMatrixGame(stage, n_rounds=6, noise=noise)
    pi0, pi1 = plain_softmax(random_logits(0))
    V, Q = exact_values(env, pi0, pi1, gamma)
    assert V.shape == (7, 5, 2)
    assert Q.shape == (6, 5, 2, 2, 2)
    np.testing.assert_allclose(V[0, START], env.expected_returns(pi0, pi1, gamma))


@pytest.mark.parametrize("noise", [0.0, 0.2])
def test_part2_values_are_right_in_every_round_and_state(noise):
    gamma = 0.9
    env = IteratedMatrixGame(PD, n_rounds=4, noise=noise)
    pis = plain_softmax(random_logits(1))
    V, Q = exact_values(env, *pis, gamma)
    np.testing.assert_allclose(V[:-1], true_values(env, pis, gamma))
    np.testing.assert_array_equal(V[-1], 0.0)
    for s in range(env.n_states):
        np.testing.assert_allclose(Q[:, s], true_q_values(env, pis, gamma))


# --- part 3: policy gradient ------------------------------------------------------------


def test_part3_one_sample_by_hand():
    # A uniform policy, one sample: action 0 in observation 2, with weight 3.
    g = policy_gradient(
        np.zeros((5, 2)), np.array([[2]]), np.array([[0]]), np.array([[3.0]])
    )
    expected = np.zeros((5, 2))
    expected[2] = [1.5, -1.5]
    np.testing.assert_allclose(g, expected)


def test_part3_is_the_gradient_of_the_weighted_log_likelihood():
    rng = np.random.default_rng(0)
    batch_size, n_rounds, n_obs, n_actions = 7, 5, 6, 3
    theta = rng.normal(size=(n_obs, n_actions))
    obs = rng.integers(0, n_obs - 1, size=(batch_size, n_rounds))  # never the last
    actions = rng.integers(0, n_actions, size=(batch_size, n_rounds))
    weights = rng.normal(size=(batch_size, n_rounds))

    def objective(theta):
        log_pi = np.log(plain_softmax(theta))
        return (weights * log_pi[obs, actions]).sum() / batch_size

    g = policy_gradient(theta, obs, actions, weights)
    np.testing.assert_allclose(g, finite_differences(objective, theta), atol=1e-8)
    np.testing.assert_array_equal(g[-1], 0.0)  # never observed


@pytest.mark.parametrize("player", [0, 1])
@pytest.mark.parametrize("stage", [PD, SH], ids=["pd", "stag-hunt"])
def test_part3_exact_advantages_give_the_gradient_of_the_return(stage, player):
    """Eq. 3 against finite differences of the exact expected return."""
    gamma = 0.9
    env = IteratedMatrixGame(stage, n_rounds=4)
    theta = random_logits(2)
    pis = plain_softmax(theta)
    batch, states, probs = all_episodes(env, pis)
    adv = true_advantages(env, pis, gamma, batch, states)[..., player]
    weights = gamma ** np.arange(env.n_rounds) * adv

    def expected_return(own_theta):
        new = list(pis)
        new[player] = plain_softmax(own_theta)
        return env.expected_returns(*new, gamma)[player]

    np.testing.assert_allclose(
        expected_gradient(theta[player], batch, probs, player, weights),
        finite_differences(expected_return, theta[player]),
        atol=1e-7,
    )


# --- part 4: critics and advantage estimates --------------------------------------------


def test_part4_gae_by_hand():
    rewards = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    values = np.array([[0.5, 1.0, -1.0, 0.0], [0.0, 0.0, 0.0, 4.0]])
    expected = [[0.8125, -0.75, 3.0], [0.125, 0.5, 2.0]]
    np.testing.assert_allclose(gae(rewards, values, gamma=0.5, lam=0.5), expected)


def test_part4_gae_limits():
    rng = np.random.default_rng(0)
    gamma, n_rounds = 0.9, 5
    rewards = rng.normal(size=(3, n_rounds))
    values = rng.normal(size=(3, n_rounds + 1))
    inputs = rewards.copy(), values.copy()
    # lambda = 0: the one-step TD error.
    td_error = rewards + gamma * values[:, 1:] - values[:, :-1]
    np.testing.assert_allclose(gae(rewards, values, gamma, 0.0), td_error)
    # lambda = 1: the discounted return-to-go, with the last value as bootstrap, minus
    # the value.
    for t in range(n_rounds):
        discounts = gamma ** np.arange(n_rounds - t + 1)
        rest = np.concatenate([rewards[:, t:], values[:, -1:]], axis=1)
        advantage = rest @ discounts - values[:, t]
        np.testing.assert_allclose(gae(rewards, values, gamma, 1.0)[:, t], advantage)
    np.testing.assert_array_equal(rewards, inputs[0])
    np.testing.assert_array_equal(values, inputs[1])


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("player", [0, 1])
def test_part4_with_an_exact_critic_gae_is_unbiased(player, lam):
    """Q7: averaged over episodes, GAE equals A_t(s, a0, a1) for every lambda."""
    gamma = 0.9
    env = IteratedMatrixGame(PD, n_rounds=4)
    pis = plain_softmax(random_logits(3))
    batch, states, probs = all_episodes(env, pis)
    # The exact critic of this player, indexed by its own view of the state. ``observe``
    # is its own inverse, so it also maps that view back to the state.
    states_of_obs = env.observe(np.arange(env.n_states), player)
    critic = true_values(env, pis, gamma)[:, states_of_obs, player]
    values = critic_values(critic, batch.obs[..., player])
    estimates = gae(batch.rewards[..., player], values, gamma, lam)
    exact = true_advantages(env, pis, gamma, batch, states)[..., player]
    for t in range(env.n_rounds):
        keys = np.stack([states[:, t], *batch.actions[:, t].T], axis=1)
        for key in np.unique(keys, axis=0):
            group = (keys == key).all(axis=1)
            mean = np.average(estimates[group, t], weights=probs[group])
            np.testing.assert_allclose(mean, exact[group, t][0], atol=1e-10)


def test_part4_critic_moves_towards_the_mean_target():
    table = np.array([[0.0, 10.0, 20.0], [5.0, 5.0, 5.0]])  # T = 2, S = 3
    obs = np.array([[0, 1], [0, 1], [2, 1]])
    targets = np.array([[1.0, 6.0], [3.0, 9.0], [0.0, 0.0]])
    inputs = table.copy(), targets.copy()
    new = update_critic(table, obs, targets, lr=0.5)
    # Mean targets: 2 for (0, 0), 0 for (0, 2) and 5 for (1, 1). No other entry occurs.
    np.testing.assert_allclose(new, [[1.0, 10.0, 10.0], [5.0, 5.0, 5.0]])
    np.testing.assert_array_equal(table, inputs[0])
    np.testing.assert_array_equal(targets, inputs[1])


def test_part4_critic_learns_the_exact_values():
    """Repeated TD(0) steps on all episodes, one copy per probability, recover V."""
    gamma = 0.9
    env = IteratedMatrixGame(PD, n_rounds=3)
    pi = np.full((5, 2), 0.5)  # uniform, so every episode has the same probability
    batch, _, _ = all_episodes(env, (pi, pi))
    exact = true_values(env, (pi, pi), gamma)[..., 0]
    obs, rewards = batch.obs[..., 0], batch.rewards[..., 0]
    table = np.zeros((3, 5))
    for _ in range(env.n_rounds):  # lr = 1: one round becomes exact per step
        targets = rewards + gamma * critic_values(table, obs)[:, 1:]
        table = update_critic(table, obs, targets, lr=1.0)
    assert table[0, START] == pytest.approx(exact[0, START])
    np.testing.assert_allclose(table[1:, 1:], exact[1:, 1:])


# --- part 5: Advantage Alignment --------------------------------------------------------

WEIGHTINGS = ["eq8", "eq59", "derived"]


@pytest.mark.parametrize(
    ("weighting", "expected"),
    [("eq8", [0.0, -0.125, 0.3125]), ("eq59", [0.0, -0.5, 2.0])],
)
def test_part5_by_hand(weighting, expected):
    adv_self = np.array([[1.0, 2.0, -1.0], [0.0, 0.0, 7.0]])
    adv_opp = np.array([[1.0, -1.0, 2.0], [3.0, 3.0, 3.0]])
    w = alignment_weights(adv_self, adv_opp, gamma=0.5, weighting=weighting)
    np.testing.assert_allclose(w, [expected, [0.0, 0.0, 0.0]])


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_part5_round_t_uses_past_own_and_current_opponent_advantages(weighting):
    rng = np.random.default_rng(0)
    adv_self, adv_opp = rng.normal(size=(2, 4, 6))
    inputs = adv_self.copy(), adv_opp.copy()
    w = alignment_weights(adv_self, adv_opp, 0.9, weighting)
    assert w.shape == (4, 6)
    np.testing.assert_array_equal(w[:, 0], 0.0)  # there is no past in round 0
    for k in range(6):
        bumped = adv_self.copy()
        bumped[:, k] += 1.0
        changed = ~np.isclose(alignment_weights(bumped, adv_opp, 0.9, weighting), w)
        np.testing.assert_array_equal(changed.all(axis=0), np.arange(6) > k)
        np.testing.assert_array_equal(changed.any(axis=0), np.arange(6) > k)
        bumped = adv_opp.copy()
        bumped[:, k] += 1.0
        changed = ~np.isclose(alignment_weights(adv_self, bumped, 0.9, weighting), w)
        np.testing.assert_array_equal(
            changed.any(axis=0), (np.arange(6) == k) & (k > 0)
        )
    np.testing.assert_array_equal(adv_self, inputs[0])
    np.testing.assert_array_equal(adv_opp, inputs[1])


@pytest.mark.parametrize("weighting", WEIGHTINGS)
@pytest.mark.parametrize("past", [1.0, -1.0])
@pytest.mark.parametrize("current", [1.0, -1.0])
def test_part5_signs_match_figure_1a(past, current, weighting):
    adv_self, adv_opp = np.full((1, 4), past), np.full((1, 4), current)
    w = alignment_weights(adv_self, adv_opp, 0.9, weighting)
    np.testing.assert_array_equal(np.sign(w[0, 1:]), past * current)


@pytest.mark.parametrize("gamma", [0.9, 0.6])
@pytest.mark.parametrize("player", [0, 1])
def test_part5_derived_weights_give_the_shaping_gradient(player, gamma):
    """Q8: your weights against the definition (★) in the handout.

    The definition is computed from scratch: an exact average over all episodes of
    gamma^t A1_t ∇Q2_t(s_t, a_t, b_t), where ∇Q2 is a finite difference in the
    learner's logits, with the opponent's policy held fixed.
    """
    env = IteratedMatrixGame(PD, n_rounds=4)
    theta = random_logits(4)
    pis = plain_softmax(theta)
    batch, states, probs = all_episodes(env, pis)
    adv = true_advantages(env, pis, gamma, batch, states)
    adv_self, adv_opp = adv[..., player], adv[..., 1 - player]

    def opponent_q(own_theta):
        new = list(pis)
        new[player] = plain_softmax(own_theta)
        return true_q_values(env, new, gamma)[..., 1 - player]  # [t, a0, a1]

    grad_q = finite_differences(opponent_q, theta[player])  # [o, a, t, a0, a1]
    rounds = np.arange(env.n_rounds)
    a0, a1 = batch.actions[..., 0], batch.actions[..., 1]
    definition = np.einsum(
        "b,t,bt,oabt->oa", probs, gamma**rounds, adv_self, grad_q[..., rounds, a0, a1]
    )

    weights = alignment_weights(adv_self, adv_opp, gamma, "derived")
    np.testing.assert_allclose(
        expected_gradient(theta[player], batch, probs, player, weights),
        definition,
        atol=1e-7,
    )


def test_part5_rejects_unknown_weightings():
    with pytest.raises(ValueError):
        alignment_weights(np.ones((1, 2)), np.ones((1, 2)), 0.9, "eq10")  # ty: ignore[invalid-argument-type]


# --- part 6: the full algorithm ---------------------------------------------------------

STEP_CONFIG = AdAlignConfig(
    gamma=0.5,
    gae_lambda=0.5,
    beta=2.0,
    weighting="eq59",
    actor_lr=0.1,
    critic_lr=0.5,
    batch_size=2,
    iterations=1,
    critic_warmup=0,
    init_std=0.0,
    log_every=1,
)


def step_inputs():
    """Fixed inputs for ``learning_step``: T = 3 rounds, B = 2 episodes."""
    theta = np.array(
        [
            [[0.2, -0.1], [0.5, 0.0], [-0.3, 0.4], [0.1, 0.1], [0.0, -0.6]],
            [[-0.2, 0.3], [0.0, 0.2], [0.7, -0.5], [0.4, 0.0], [-0.1, 0.1]],
        ]
    )
    critics = np.array(
        [
            [
                [0.5, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, -0.5, 1.5, 0.2],
                [0.0, 0.4, -1.0, 0.8, 0.1],
            ],
            [
                [0.3, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.6, -0.2, 1.1, 0.4],
                [0.0, 0.9, -0.7, 0.5, 0.3],
            ],
        ]
    )
    actions = np.array([[[C, D], [D, C], [D, D]], [[C, C], [C, D], [D, C]]])
    obs = np.array(
        [[[START, START], [CD, DC], [DC, CD]], [[START, START], [CC, CC], [CD, DC]]]
    )
    rewards = np.moveaxis(PD.payoffs[:, actions[..., 0], actions[..., 1]], 0, -1)
    return theta, critics, Rollout(obs, actions, rewards)


# What ``learning_step`` should return for these inputs, computed once with plain
# Python loops over episodes and rounds, separately from any vectorized solution.
NEW_CRITICS = [
    [
        [0.5625, 0.0, 0.0, 0.0, 0.0],
        [0.0, -0.75, 2.45, 1.5, 0.2],
        [0.0, 0.4, 2.0, 0.65, 0.1],
    ],
    [
        [2.3625, 0.0, 0.0, 0.0, 0.0],
        [0.0, 2.925, -0.2, -0.625, 0.4],
        [0.0, 0.9, -0.1, -0.75, 0.3],
    ],
]
NEW_THETA_C = [  # the logits of action C, per player and observation
    [0.2331802, 0.562014, -0.3121116, 0.0788438, 0.0],
    [-0.161718, -0.0431526, 0.697046, 0.6490441, -0.1],
]


def test_part6_critics_take_a_td_step():
    theta, critics, batch = step_inputs()
    _, new_critics = learning_step(theta, critics, batch, STEP_CONFIG)
    np.testing.assert_allclose(new_critics, NEW_CRITICS, atol=1e-6)


def test_part6_actors_follow_the_adalign_weights():
    theta, critics, batch = step_inputs()
    new_theta, _ = learning_step(theta, critics, batch, STEP_CONFIG)
    np.testing.assert_allclose(new_theta[..., 0], NEW_THETA_C, atol=1e-6)
    # Each row's gradient sums to 0 (Q4), so the other logit moves the opposite way.
    np.testing.assert_allclose(new_theta.sum(axis=-1), theta.sum(axis=-1), atol=1e-12)


def test_part6_step_does_not_modify_its_inputs():
    theta, critics, batch = step_inputs()
    learning_step(theta, critics, batch, STEP_CONFIG)
    for used, fresh in zip((theta, critics), step_inputs()[:2], strict=True):
        np.testing.assert_array_equal(used, fresh)


def test_part6_swapping_the_players_swaps_the_result():
    theta, critics, batch = step_inputs()
    swapped = Rollout(
        batch.obs[..., ::-1], batch.actions[..., ::-1], batch.rewards[..., ::-1]
    )
    new = learning_step(theta, critics, batch, STEP_CONFIG)
    new_swapped = learning_step(theta[::-1], critics[::-1], swapped, STEP_CONFIG)
    for a, b in zip(new, new_swapped, strict=True):
        np.testing.assert_allclose(a, b[::-1])


def test_part6_without_alignment_the_opponents_rewards_do_not_matter():
    theta, critics, batch = step_inputs()
    rewards = batch.rewards.copy()
    rewards[..., 1] += np.arange(3)
    changed = replace(batch, rewards=rewards)
    for beta, matters in [(0.0, False), (2.0, True)]:
        config = replace(STEP_CONFIG, beta=beta)
        before, _ = learning_step(theta, critics, batch, config)
        after, _ = learning_step(theta, critics, changed, config)
        assert np.allclose(before[0], after[0]) != matters


def load_experiment():
    config = yaml.safe_load(CONFIG.read_text())
    game = config["env"]
    assert game["game"] == "prisoners_dilemma"
    stage = prisoners_dilemma(**game["payoffs"])
    env = IteratedMatrixGame(stage, n_rounds=game["n_rounds"], noise=game["noise"])
    return env, AdAlignConfig(**config["train"])


def test_part6_training_is_reproducible():
    env, config = load_experiment()
    config = replace(
        config, batch_size=16, iterations=5, critic_warmup=2, init_std=1.0, log_every=2
    )
    first, again, other = (train(env, config, seed) for seed in (0, 0, 1))
    np.testing.assert_array_equal(first.theta, again.theta)
    assert not np.allclose(first.theta, other.theta)
    np.testing.assert_array_equal(first.iterations, [0, 2, 4, 5])


def test_part6_naive_learners_defect_and_adalign_learns_to_cooperate():
    env, config = load_experiment()
    config = replace(config, batch_size=512)  # enough here, and faster
    payoffs = env.stage.payoffs[0]
    # Payoffs per round: halfway between mutual defection and mutual cooperation.
    halfway = (payoffs[C, C] + payoffs[D, D]) / 2
    naive = train(env, replace(config, beta=0.0), seed=0)
    assert np.all(naive.returns[-1] < halfway)
    adalign = train(env, config, seed=0)
    assert np.all(adalign.returns[-1] > halfway)
