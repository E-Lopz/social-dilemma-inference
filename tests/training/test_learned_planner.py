"""The learned filter and planner: its targets, its sampler, and exact before approximate."""

import numpy as np
import torch

from sdi.agents import ALLC, ALLD
from sdi.agents.fixed import memory_one
from sdi.agents.learned_planner import LearnedPlannerAgent
from sdi.envs import IteratedMatrixGame, MatrixGame
from sdi.evaluation.learned import exact_check
from sdi.inference.history_planner import Planner
from sdi.inference.opponent_types import GrimType, TableType
from sdi.inference.type_world import TypeWorld
from sdi.training.learned_planner import (
    LearnedPlannerConfig,
    filter_error,
    q_targets,
    sample_games,
    soft_value,
    train,
)

PD = MatrixGame(
    payoffs=np.array([[[2.0, -1.0], [3.0, 0.0]], [[2.0, 3.0], [-1.0, 0.0]]]),
    action_names=("cooperate", "defect"),
)
TFT = memory_one(1, 1, 0, 1, 0)


def planner(n_rounds: int, hazard: float = 0.0) -> Planner:
    env = IteratedMatrixGame(PD, n_rounds, noise=0.05)
    types = [TableType(env, ALLC), TableType(env, ALLD), TableType(env, TFT)]
    types.append(GrimType(env))
    return Planner(
        env,
        types,
        prior=np.array([0.2, 0.3, 0.3, 0.2]),
        care=np.zeros(4),
        alpha=0.5,
        depth=n_rounds,
        hazard=hazard,
    )


def test_one_step_targets_are_the_sampled_soft_backup():
    rng = torch.Generator().manual_seed(0)
    q = torch.randn(5, 4, 2, generator=rng)
    actions = torch.randint(2, (5, 4), generator=rng)
    rewards = torch.randn(5, 4, generator=rng)
    explored = torch.zeros(5, 4, dtype=torch.bool)
    y = q_targets(q, actions, explored, rewards, alpha=0.3, gamma=0.9, lam=0.0)
    v = soft_value(q, 0.3)
    assert torch.allclose(y[:, :-1], rewards[:, :-1] + 0.9 * v[:, 1:])
    assert torch.allclose(y[:, -1], rewards[:, -1])


def test_lambda_one_is_the_soft_return_of_the_game():
    """With lambda 1, y_t = r_t + sum_{u > t} [r_u - alpha log(A pi(a_u | h_u))]."""
    rng = torch.Generator().manual_seed(1)
    q = torch.randn(3, 5, 2, generator=rng)
    actions = torch.randint(2, (3, 5), generator=rng)
    rewards = torch.randn(3, 5, generator=rng)
    explored = torch.zeros(3, 5, dtype=torch.bool)
    y = q_targets(q, actions, explored, rewards, alpha=0.3, gamma=1.0, lam=1.0)
    log_pi = (q / 0.3).log_softmax(-1).gather(-1, actions[..., None])[..., 0]
    bonus = rewards - 0.3 * (log_pi + np.log(2))
    for t in range(5):
        assert torch.allclose(y[:, t], rewards[:, t] + bonus[:, t + 1 :].sum(dim=1))


def test_an_exploring_move_cuts_the_trace():
    q = torch.zeros(1, 3, 2)
    q[0, 1] = torch.tensor([1.0, -1.0])
    actions = torch.tensor([[0, 1, 0]])
    rewards = torch.tensor([[0.0, 5.0, 7.0]])
    explored = torch.tensor([[False, True, False]])
    y = q_targets(q, actions, explored, rewards, alpha=0.3, gamma=1.0, lam=1.0)
    # Round 1's move was not the policy's, so round 0 trusts V(h_1), not what followed.
    assert torch.allclose(y[0, 0], soft_value(q, 0.3)[0, 1])


def test_the_world_samples_the_planners_model():
    """Types come from the prior, and the true type is as likely as the exact belief
    says: the belief is calibrated on the world's own games."""
    world = TypeWorld(planner(8))
    games = sample_games(
        world, None, 20000, np.random.default_rng(0), alpha=0.5, epsilon=0
    )
    kinds = games.kinds.numpy()
    share = np.bincount(kinds[:, 0], minlength=4) / len(kinds)
    assert np.allclose(share, world.prior, atol=0.015)
    exact = games.exact.numpy()[:, -1]  # before the last round
    for k in range(4):
        sure = exact[:, k] > 0.9
        assert sure.sum() > 100
        assert (kinds[sure, -1] == k).mean() > 0.9
    # Mean belief in each type = how often it is the true one (law of total probability).
    assert np.allclose(exact.mean(axis=0), share, atol=0.015)


def test_the_world_changes_types_with_the_hazard():
    world = TypeWorld(planner(30, hazard=0.1))
    games = sample_games(
        world, None, 4000, np.random.default_rng(1), alpha=0.5, epsilon=0
    )
    kinds = games.kinds.numpy()
    changed = (kinds[:, 1:] != kinds[:, :-1]).mean()
    # A change draws from the prior, which returns the same type with prob. sum p^2.
    assert abs(changed - 0.1 * (1 - (world.prior**2).sum())) < 0.01


def test_learned_matches_exact_on_a_short_game():
    """Exact before approximate: on a 3-round game the trained network's belief and
    policy are close to ``history_tree`` and ``plan`` at the histories play reaches."""
    exact = planner(3)
    config = LearnedPlannerConfig(
        alpha=0.5, epsilon=0.3, iterations=150, batch_size=512, updates=4, replay=2,
        hidden=32, lr=3e-3, target_every=20,
    )  # fmt: skip
    network, log = train(TypeWorld(exact), config, seed=0, log_every=50)
    assert log[-1]["filter_kl"] < log[0]["filter_kl"]
    rows = exact_check(exact, network, config.alpha)
    assert [r["histories"] for r in rows] == [1, 4, 16]
    for row in rows:
        assert row["belief_kl_on_path"] < 0.02
        assert row["policy_gap_on_path"] < 0.08


def test_the_agent_plays_like_the_network():
    exact = planner(4)
    config = LearnedPlannerConfig(iterations=2, batch_size=16, hidden=8)
    network, _ = train(TypeWorld(exact), config, seed=0)
    agent = LearnedPlannerAgent(network, alpha=0.1)
    agent.reset(5)
    states = np.zeros((5, 4), dtype=int)
    rng = np.random.default_rng(0)
    for t in range(4):
        moves = agent.act(states[:, t], rng)
        assert moves.shape == (5,) and set(moves) <= {0, 1}
        if t < 3:
            states[:, t + 1] = 1 + rng.integers(4, size=5)
    # One round at a time gives the same belief as the whole game at once.
    with torch.no_grad():
        log_belief, _, _ = network(torch.as_tensor(states))
    assert np.allclose(agent.log_belief, log_belief[:, -1].numpy(), atol=1e-5)


def test_filter_error_is_zero_for_the_exact_belief():
    world = TypeWorld(planner(5))
    games = sample_games(
        world, None, 50, np.random.default_rng(2), alpha=0.5, epsilon=0
    )
    same = type(games)(
        **{**games.__dict__, "log_belief": torch.log(games.exact.double())}
    )
    assert torch.allclose(filter_error(same), torch.zeros(50, 5, dtype=torch.double))
