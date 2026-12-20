"""The exact backup against autograd on the definition, and against the old planner."""

import dataclasses

import numpy as np
import pytest
import torch

from sdi.agents.fixed import TFT
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.inference.history_planner import history_tree, plan
from sdi.inference.learning_game import (
    MEMORIES,
    episode_weights,
    learning_game,
    objective,
    opponents,
    reach,
    shaped_backup,
    softmax,
    solve,
)
from sdi.inference.opponent_types import TableType

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)


def small(memory="full", n_rounds=3, noise=0.0, **kwargs):
    settings = {"gamma": 0.9, "alpha": 0.2, "eta": 1.0} | kwargs
    env = IteratedMatrixGame(PD, n_rounds=n_rounds, noise=noise)
    return learning_game(env, memory=memory, **settings)


def randomised(game, seed):
    """The same states with random payoffs and a random opponent."""
    rng = np.random.default_rng(seed)
    return dataclasses.replace(
        game,
        rewards=rng.normal(size=game.rewards.shape),
        phi0=rng.normal(size=game.phi0.shape),
    )


def definition(game, theta):
    """L written straight from its definition, one state at a time, for autograd. It
    shares no code with the messages."""
    K = torch.as_tensor(game.kernel)
    rewards = torch.as_tensor(game.rewards.copy())
    pi, phi = theta.softmax(-1), torch.as_tensor(game.phi0)
    total = torch.zeros((), dtype=torch.float64)
    for c in game.weights:
        pi2 = phi.softmax(-1)
        v = [torch.zeros(2, dtype=torch.float64)] * (game.n_states + 1)
        q2 = [torch.zeros(game.n_actions)] * game.n_states
        for x in reversed(range(game.n_states)):
            nexts = torch.stack(
                [torch.stack([v[y] for y in r]) for r in game.next_state[x]]
            )
            q = torch.einsum("ae,bf,efi->abi", K, K, rewards[x] + game.gamma * nexts)
            entropy = -(pi[x] * pi[x].log()).sum()
            bonus = torch.stack([game.alpha * entropy, torch.zeros_like(entropy)])
            v[x] = torch.einsum("a,b,abi->i", pi[x], pi2[x], q) + bonus
            q2[x] = pi[x] @ q[..., 1]
        total = total + c * v[0][0]
        phi = game.rho * phi + game.eta * torch.stack(q2)
    return total


@pytest.mark.parametrize("memory", MEMORIES)
@pytest.mark.parametrize("rho", [1.0, 0.0, 0.6])
@pytest.mark.parametrize("weights", [(1.0,), (0.0, 1.0), (0.4, 0.3, 0.2, 0.1)])
def test_gradient_is_autograd_of_the_definition(memory, rho, weights):
    for seed in range(2):
        game = randomised(small(memory, noise=0.1, rho=rho, weights=weights), seed)
        logits = np.random.default_rng(seed).normal(size=game.phi0.shape)
        theta = torch.tensor(logits, requires_grad=True)
        value = definition(game, theta)
        (expected,) = torch.autograd.grad(value, theta)
        pi = softmax(logits)
        ours = shaped_backup(game, pi)
        assert ours.value == pytest.approx(value.item(), abs=1e-12)
        assert objective(game, pi) == pytest.approx(value.item(), abs=1e-12)
        np.testing.assert_allclose(ours.gradient(game, pi), expected, atol=1e-12)


def test_without_learning_it_is_the_old_planner():
    """K = 0 is the archived filter and planner, here with one known opponent."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.05)
    game = learning_game(
        env, memory="full", gamma=1.0, alpha=0.3, eta=1.0, weights=(1.0,), opponent=TFT,
        floor=1e-9,
    )  # fmt: skip
    tree = history_tree(env, [TableType(env, TFT)], np.ones(1))
    policy, _ = plan(env, tree, alpha=0.3, care=np.zeros(1))
    solution = solve(game, seed=0, n_starts=1)
    w = reach(game, solution.pi, opponents(game, solution.pi)[0][0])
    assert solution.converged
    for s, expected in zip(game.rounds, policy, strict=True):
        error = np.abs(solution.pi[s] - expected).max(axis=1)
        assert (w[s] * error).max() < 1e-5


@pytest.mark.parametrize(
    ("eta", "expected"), [(0.2, 4.949), (0.5, 5.361), (1.0, 6.060)]
)
def test_reproduces_the_reports_table_6(eta, expected):
    """Its optimum of exact J, 4 rounds, against a uniform learner."""
    solution = solve(small(n_rounds=4, eta=eta), seed=0, n_starts=2)
    assert solution.converged
    assert solution.value == pytest.approx(expected, abs=6e-4)


def test_the_solution_is_stationary():
    game = small(n_rounds=4)
    solution = solve(game, seed=0, n_starts=1)
    shaped = shaped_backup(game, solution.pi)
    often = shaped.n > 1e-3
    target = softmax(shaped.n_q[often] / shaped.n[often, None] / game.alpha)
    np.testing.assert_allclose(solution.pi[often], target, atol=1e-3)


def test_episode_weights_sum_to_one():
    assert sum(episode_weights(0.9, 5)) == pytest.approx(1.0)


# Optimal cooperation after their C in round two: (eta, gamma) -> first order, exact.
TABLE_5 = {
    (0.1, 1.0): (0.0, 0.0), (0.1, 0.9): (0.0, 0.0),
    (0.2, 1.0): (0.0, 0.0), (0.2, 0.9): (0.0, 0.0),
    (0.25, 1.0): (0.333, 0.333), (0.25, 0.9): (0.370, 0.370),
    (0.3, 1.0): (0.556, 0.545), (0.3, 0.9): (0.617, 0.605),
    (0.4, 1.0): (0.833, 0.766), (0.4, 0.9): (0.926, 0.851),
    (0.5, 1.0): (1.0, 0.861), (0.5, 0.9): (1.0, 0.957),
    (1.0, 1.0): (1.0, 0.891), (1.0, 0.9): (1.0, 0.990),
}  # fmt: skip


@pytest.mark.parametrize(("eta", "gamma"), TABLE_5)
def test_reproduces_the_reports_table_5(eta, gamma):
    """Two rounds, no entropy: defect first, cooperate with chance p after their C, defect
    after their D. The best p, on a grid, under V1 + eta Align and under the exact J."""
    game = dataclasses.replace(small(n_rounds=2, gamma=gamma, eta=eta), alpha=0.0)
    still = dataclasses.replace(game, weights=(1.0,))
    grid = np.linspace(0, 1, 1001)
    first, exact = [], []
    for p in grid:
        pi = np.tile([0.0, 1.0], (game.n_states, 1))
        pi[game.next_state[0, 1, 0]] = [p, 1 - p]
        policies, values = opponents(still, pi)
        q1, q2 = np.einsum("xa,xabi->ixb", pi, values[0].q)
        # Two moves at one half each: Cov = (difference in Q1) (difference in Q2) / 4.
        cov = (q1[:, 0] - q1[:, 1]) * (q2[:, 0] - q2[:, 1]) / 4
        align = reach(game, pi, policies[0]) @ cov
        first.append(values[0].v[0, 0] + eta * align)
        exact.append(objective(game, pi))
    best = grid[np.argmax(first)], grid[np.argmax(exact)]
    assert best == pytest.approx(TABLE_5[eta, gamma], abs=1.1e-3)


@pytest.mark.parametrize(("eta", "pays"), [(0.2015, False), (0.2025, True)])
def test_reciprocity_starts_to_pay_at_the_reports_threshold(eta, pays):
    """Its Eq. 59: the exact J rises at p = 0 once 9 eta sigma(eta) > 1, eta = 0.2019."""
    game = dataclasses.replace(small(n_rounds=2, eta=eta), alpha=0.0)
    pi = np.tile([0.0, 1.0], (game.n_states, 1))
    start = objective(game, pi)
    pi[game.next_state[0, 1, 0]] = [1e-4, 1 - 1e-4]
    assert (objective(game, pi) > start) == pays
