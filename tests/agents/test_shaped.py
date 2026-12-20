"""The sampled signal, with every episode enumerated, against the exact gradient."""

import dataclasses
import itertools

import numpy as np
import pytest
import torch

from sdi.agents.shaped import PathValues, alignment, shaped_signal, switch_probabilities
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.inference.learning_game import (
    backward,
    learning_game,
    opponents,
    shaped_backup,
    softmax,
)
from sdi.training.shaped import ShapedConfig, train_shaped

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)


def game_and_policy(noise, memory, seed, eta=1.0):
    env = IteratedMatrixGame(PD, n_rounds=3, noise=noise)
    game = learning_game(env, memory=memory, gamma=0.9, alpha=0.2, eta=eta)
    rng = np.random.default_rng(seed)
    game = dataclasses.replace(
        game,
        rewards=rng.normal(size=game.rewards.shape),
        phi0=rng.normal(size=game.phi0.shape),
    )
    return game, softmax(rng.normal(size=game.phi0.shape))


def enumerated_gradient(game, pi, estimator):
    """The estimator's mean: every episode times its chance of being played."""
    (old, new), values = opponents(game, pi)
    linear = estimator == "linear"
    q1 = values[0 if linear else 1].q[..., 0]
    q = np.stack([q1, values[0].q[..., 1]], axis=-1)
    v = PathValues(pi, old, new, q, np.zeros_like(q1))
    # W, by its own recursion (the report's Eq. 49).
    cov, W, K = alignment(v), np.zeros(game.n_states + 1), game.kernel
    w = np.zeros_like(q1)
    for x in reversed(range(game.n_states)):
        w[x] = game.gamma * K @ W[game.next_state[x]] @ K.T
        W[x] = cov[x] + pi[x] @ w[x] @ old[x]

    T, n = len(game.rounds), game.n_actions
    episodes = np.array(list(itertools.product(range(n), repeat=2 * T))).reshape(
        -1, T, 2
    )
    xs = np.zeros((len(episodes), T), dtype=int)
    for t in range(T - 1):
        xs[:, t + 1] = game.next_state[xs[:, t], episodes[:, t, 0], episodes[:, t, 1]]
    e0, e1 = episodes[..., 0], episodes[..., 1]
    switch = switch_probabilities(T, estimator)
    own = (pi @ K)[xs, e0].prod(axis=1)
    p_old, p_new = (old @ K)[xs, e1], (new @ K)[xs, e1]
    theirs = sum(
        switch[j] * p_new[:, :j].prod(axis=1) * p_old[:, j:].prod(axis=1)
        for j in range(T + 1)
    )
    on_paths = PathValues(pi[xs], old[xs], new[xs], q[xs], w[xs])
    signal = shaped_signal(
        on_paths, e1, K, switch, alpha=game.alpha, eta=game.eta, estimator=estimator
    )
    weights = (own * theirs)[:, None] * game.gamma ** np.arange(T)
    gradient = np.zeros_like(pi)
    np.add.at(gradient, xs, weights[..., None] * pi[xs] * signal)
    return gradient


@pytest.mark.parametrize("estimator", ["ratio", "mixture"])
@pytest.mark.parametrize("noise", [0.0, 0.1])
@pytest.mark.parametrize("memory", ["full", "last", "last_count"])
def test_enumerated_episodes_give_the_exact_gradient(estimator, noise, memory):
    for seed in range(3):
        game, pi = game_and_policy(noise, memory, seed)
        exact = shaped_backup(game, pi).gradient(game, pi)
        ours = enumerated_gradient(game, pi, estimator)
        np.testing.assert_allclose(ours, exact, atol=1e-12)


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_linear_is_the_gradient_of_the_reports_first_order_objective(noise):
    """V1 + eta Align, differentiated by autograd from its definition (Eq. 40)."""
    game, pi = game_and_policy(noise, "full", 0)
    theta = torch.tensor(np.log(pi), requires_grad=True)
    p, K = theta.softmax(-1), torch.as_tensor(game.kernel)
    old = torch.as_tensor(game.phi0).softmax(-1)
    rewards = torch.as_tensor(game.rewards)
    v = [torch.zeros(3, dtype=torch.float64)] * (game.n_states + 1)
    for x in reversed(range(game.n_states)):
        after = torch.stack(
            [torch.stack([v[y] for y in r]) for r in game.next_state[x]]
        )
        q = game.gamma * after
        q = torch.cat([q[..., :2] + rewards[x], q[..., 2:]], dim=-1)
        q = torch.einsum("ae,bf,efi->abi", K, K, q)
        by_b = torch.einsum("a,abi->bi", p[x], q)
        mean = old[x] @ by_b
        cov = old[x] @ ((by_b[:, 0] - mean[0]) * (by_b[:, 1] - mean[1]))
        entropy = -(p[x] * p[x].log()).sum()
        v[x] = mean + torch.stack([game.alpha * entropy, 0 * cov, cov])
    (expected,) = torch.autograd.grad(v[0][0] + game.eta * v[0][2], theta)
    ours = enumerated_gradient(game, pi, "linear")
    np.testing.assert_allclose(ours, expected, atol=1e-12)


def test_first_order_error_shrinks_with_the_square_of_eta():
    errors = []
    for eta in (0.02, 0.01):
        game, pi = game_and_policy(0.0, "full", 1, eta=eta)
        exact = shaped_backup(game, pi).gradient(game, pi)
        errors.append(np.abs(enumerated_gradient(game, pi, "linear") - exact).max())
    assert errors[0] / errors[1] == pytest.approx(4, abs=0.2)


def test_backward_is_shared():
    """Both sides read their values from the same ``backward``."""
    game, pi = game_and_policy(0.0, "full", 0)
    policies, values = opponents(game, pi)
    np.testing.assert_array_equal(backward(game, pi, policies[1]).q, values[1].q)


@pytest.mark.parametrize("estimator", ["ratio", "mixture"])
def test_training_from_episodes_reaches_the_exact_optimum(estimator):
    env = IteratedMatrixGame(PD, n_rounds=4)
    game = learning_game(env, memory="full", gamma=0.9, alpha=0.2, eta=0.5)
    config = ShapedConfig(estimator, iterations=400, batch_size=512, lr=0.05)
    *_, (_, learner) = train_shaped(game, config, seed=0, log_every=1000)
    assert shaped_backup(game, learner.policy()).value > 5.361 - 0.03
