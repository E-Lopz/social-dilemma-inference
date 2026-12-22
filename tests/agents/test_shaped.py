"""The first-order signal, with every episode enumerated, against its definition."""

import dataclasses
import itertools

import numpy as np
import pytest
import torch

from sdi.agents.fixed import memory_one
from sdi.agents.shaped import PathValues, alignment, eq7_signal, shaped_signal
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.inference.learning_game import (
    backward,
    learning_game,
    opponents,
    shaped_backup,
    softmax,
    solve,
)
from sdi.training import shaped
from sdi.training.shaped import (
    OpponentModel,
    ShapedConfig,
    ShapedLearner,
    play_paths,
    train_shaped,
)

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


def enumerated_gradient(game, pi):
    """The estimator's mean: every episode times its chance of being played."""
    policies, values = opponents(game, pi)
    old, q = policies[0], values[0].q
    v = PathValues(pi, old, q, np.zeros_like(q[..., 0]))
    # W, by its own recursion (the report's Eq. 49).
    cov, W, K = alignment(v), np.zeros(game.n_states + 1), game.kernel
    w = np.zeros_like(v.w)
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
    own = (pi @ K)[xs, e0].prod(axis=1)
    theirs = (old @ K)[xs, e1].prod(axis=1)
    on_paths = PathValues(pi[xs], old[xs], q[xs], w[xs])
    signal = shaped_signal(on_paths, e1, K, alpha=game.alpha, eta=game.eta)
    weights = (own * theirs)[:, None] * game.gamma ** np.arange(T)
    gradient = np.zeros_like(pi)
    np.add.at(gradient, xs, weights[..., None] * pi[xs] * signal)
    return gradient


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_it_is_the_gradient_of_the_reports_first_order_objective(noise):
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
    ours = enumerated_gradient(game, pi)
    np.testing.assert_allclose(ours, expected, atol=1e-12)


def test_first_order_error_shrinks_with_the_square_of_eta():
    errors = []
    for eta in (0.02, 0.01):
        game, pi = game_and_policy(0.0, "full", 1, eta=eta)
        exact = shaped_backup(game, pi).gradient(game, pi)
        errors.append(np.abs(enumerated_gradient(game, pi) - exact).max())
    assert errors[0] / errors[1] == pytest.approx(4, abs=0.2)


def test_backward_is_shared():
    """Both sides read their values from the same ``backward``."""
    game, pi = game_and_policy(0.0, "full", 0)
    policies, values = opponents(game, pi)
    np.testing.assert_array_equal(backward(game, pi, policies[1]).q, values[1].q)


@pytest.mark.parametrize("opponent", ["estimated", "given"])
def test_training_from_episodes_gets_close_to_exact_for_a_slow_learner(opponent):
    """At eta 0.2 the first-order bias is small, and shaping is still worth something."""
    env = IteratedMatrixGame(PD, n_rounds=4)
    start = memory_one(0.7, 0.8, 0.3, 0.6, 0.2)
    game = learning_game(
        env, memory="full", gamma=0.9, alpha=0.2, eta=0.2, opponent=start
    )
    best = solve(game, seed=0, n_starts=1).value
    blind = solve(dataclasses.replace(game, weights=(1.0,)), seed=0, n_starts=1).pi
    config = ShapedConfig(400, batch_size=512, lr=0.05, opponent=opponent)
    *_, (_, learner) = train_shaped(game, config, seed=0, log_every=1000)
    value = shaped_backup(game, learner.policy()).value
    assert value > best - 0.03 > shaped_backup(game, blind).value


@pytest.mark.parametrize("change", [{"rho": 0.0}, {"weights": (0.5, 0.5)}])
def test_training_refuses_what_first_order_does_not_cover(change):
    game = dataclasses.replace(game_and_policy(0.0, "last", 0)[0], **change)
    with pytest.raises(ValueError, match="first order covers"):
        next(train_shaped(game, ShapedConfig(1, 8, 0.05), seed=0))


# --- the opponent's policy, estimated from its moves --------------------------------------


@pytest.mark.parametrize("noise", [0.0, 0.1])
@pytest.mark.parametrize("hidden", [0, 32])
def test_the_estimate_finds_the_policy_behind_the_moves(noise, hidden):
    """With action errors too: it wants the intended moves and sees the executed ones."""
    game, pi = game_and_policy(noise, "last", 0)
    config = ShapedConfig(1, 20_000, 0.05, hidden, critic_lr=0.01)
    model = ShapedLearner(game, config, seed=0).model
    old = softmax(game.phi0)
    paths = play_paths(
        game, pi.__getitem__, old.__getitem__, 20_000, np.random.default_rng(0),
    )  # fmt: skip
    model.observe(paths, updates=2000)
    often = model.counts.sum(axis=1) > 1000
    assert often.sum() >= 5
    states = np.flatnonzero(often)
    np.testing.assert_allclose(model(states), old[states], atol=0.05)


def test_the_estimate_is_uniform_where_nothing_was_seen():
    game, _ = game_and_policy(0.1, "full", 0)
    np.testing.assert_allclose(OpponentModel(game, None, 0.0)(np.arange(3)), 0.5)


@pytest.mark.parametrize("hidden", [0, 8])
def test_the_opponents_true_policy_is_only_played_against(hidden, monkeypatch):
    """Outside of the episodes its policy is nan here, so any other use would show."""
    game, _ = game_and_policy(0.0, "full", 0)
    learner = ShapedLearner(game, ShapedConfig(1, 64, 0.05, hidden), seed=0)
    truth = softmax(game.phi0)
    nothing = np.full_like(truth, np.nan)
    learner.game = dataclasses.replace(game, phi0=nothing)
    hidden_policy = learner._real = nothing.__getitem__

    def play(g, pi, theirs, batch, rng):
        assert theirs is hidden_policy
        return play_paths(g, pi, truth.__getitem__, batch, rng)

    monkeypatch.setattr(shaped, "play_paths", play)
    for _ in range(3):
        learner.step()
    assert np.isfinite(learner.policy()).all()
    assert np.abs(learner.policy() - 0.5).max() > 0.01


def test_eq7_signal_reduces_to_shaped_signal_at_eta_zero_and_trains():
    game, _ = game_and_policy(0.0, "full", 0)
    learner = ShapedLearner(game, ShapedConfig(10, 64, 0.05, terms="q2"), seed=0)
    paths = play_paths(game, learner._pi, learner._real, 32, np.random.default_rng(0))
    states, where = np.unique(paths.x[:, :-1], return_inverse=True)
    where = where.reshape(32, -1)
    v = learner._values(states)
    on_paths = PathValues(v.pi[where], v.old[where], v.q[where], v.w[where])
    np.testing.assert_allclose(
        eq7_signal(on_paths, paths.e[..., 1], game.kernel, alpha=game.alpha, eta=0.0),
        shaped_signal(
            on_paths, paths.e[..., 1], game.kernel, alpha=game.alpha, eta=0.0
        ),
    )
    for _ in range(5):
        learner.step()
    assert np.isfinite(learner.policy()).all()
    assert np.abs(learner.policy() - 0.5).max() > 0.01
