"""The learned filter and planner: its targets, its sampler, and exact before approximate."""

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from sdi.agents import ALLC, ALLD
from sdi.agents.fixed import memory_one
from sdi.agents.learned_planner import LearnedPlannerAgent, flat_encoder
from sdi.envs import IteratedMatrixGame, MatrixGame
from sdi.evaluation.learned import exact_check
from sdi.inference.history_planner import Planner
from sdi.inference.opponent_types import GrimType, TableType
from sdi.inference.type_world import TypeWorld
from sdi.training.learned_planner import (
    LearnedPlannerConfig,
    filter_error,
    losses,
    move_error,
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


def test_sampled_targets_with_lambda_one_are_the_soft_return_of_the_game():
    """With lambda 1, y_t = r_t + sum_{u > t} [r_u - alpha log(A pi(a_u | h_u))]."""
    rng = torch.Generator().manual_seed(1)
    q = torch.randn(3, 5, 2, generator=rng)
    actions = torch.randint(2, (3, 5), generator=rng)
    rewards = torch.randn(3, 5, generator=rng)
    explored = torch.zeros(3, 5, dtype=torch.bool)
    y = q_targets(
        q, actions, explored, rewards, alpha=0.3, gamma=1.0, lam=1.0, targets="sampled"
    )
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
    y = q_targets(
        q, actions, explored, rewards, alpha=0.3, gamma=1.0, lam=1.0, targets="sampled"
    )
    # Round 1's move was not the policy's, so round 0 trusts V(h_1), not what followed.
    assert torch.allclose(y[0, 0], soft_value(q, 0.3)[0, 1])


def test_tree_targets_trust_the_game_as_far_as_the_policy_would_go_there():
    """The tree backup: a move the policy is sure of passes the whole sampled return
    on; a move it would not make passes nothing, and the target is r + V(h')."""
    q = torch.zeros(1, 3, 2)
    q[0, 1] = torch.tensor([5.0, -5.0])  # at alpha 0.3 the policy plays move 0
    rewards = torch.tensor([[1.0, 5.0, 7.0]])
    never = torch.zeros(1, 3, dtype=torch.bool)
    kw = dict(alpha=0.3, gamma=1.0, lam=1.0, targets="tree")
    sure = q_targets(q, torch.tensor([[0, 0, 0]]), never, rewards, **kw)
    off = q_targets(q, torch.tensor([[0, 1, 0]]), never, rewards, **kw)
    v = soft_value(q, 0.3)
    after = 5.0 + v[0, 2] + 0.5 * (7.0 - 0.0)  # round 2 is a coin flip: half trusted
    assert torch.allclose(sure[0, 1], after) and torch.allclose(off[0, 1], after)
    assert torch.allclose(sure[0, 0], 1.0 + v[0, 1] + (after - 5.0), atol=1e-5)
    assert torch.allclose(off[0, 0], 1.0 + v[0, 1], atol=1e-5)


def test_the_true_q_is_a_fixed_point_of_tree_targets_whatever_was_played():
    """If Q is already right, what the game then shows equals Q, so the correction is
    zero and the target is the plain backup r + V(h'), for every move that was played.
    No importance weights are needed for moves the policy would not make."""
    later = torch.tensor([2.0, -1.0])  # the reward of each last move: its true Q
    q = torch.zeros(1, 2, 2)
    q[0, 1] = later
    never = torch.zeros(1, 2, dtype=torch.bool)
    for move in (0, 1):
        rewards = torch.tensor([[1.0, later[move]]])
        y = q_targets(
            q, torch.tensor([[0, move]]), never, rewards, alpha=0.3, gamma=1.0, lam=1.0
        )
        assert torch.allclose(y[0, 0], 1.0 + soft_value(q, 0.3)[0, 1])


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
        assert row["policy_gap_on_path"] < 0.1


def test_the_agent_plays_like_the_network():
    exact = planner(4)
    config = LearnedPlannerConfig(iterations=2, batch_size=16, hidden=8)
    network, _ = train(TypeWorld(exact), config, seed=0)
    agent = LearnedPlannerAgent(network, 0.1, flat_encoder(exact.env))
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
        log_belief, _, _ = network(torch.as_tensor(exact.env.encode(states)))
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


def board_world(hazard: float = 0.0, noise: float = 0.1):
    from sdi.agents.bayesian_tom_coin import CoinGameReciprocator
    from sdi.agents.coin_baselines import always_cooperate, always_defect, tit_for_tat
    from sdi.envs import CoinGame
    from sdi.inference.board_world import (
        BoardWorld,
        GrimMember,
        ReciprocatorMember,
        TableMember,
    )

    game = CoinGame(3, 3, n_rounds=12, penalty=2, noise=noise)
    members = [
        TableMember(always_cooperate(game)),
        TableMember(always_defect(game)),
        TableMember(tit_for_tat(game)),
        GrimMember(game),
        ReciprocatorMember(CoinGameReciprocator(game, prior=0.5)),
    ]
    return BoardWorld(game, members, np.array([1, 1, 1, 1, 2.0]), hazard=hazard)


def test_the_board_worlds_exact_belief_is_calibrated():
    """As for the matrix games: the exact filter's mean belief in a type is how often
    that type is the true one, also with changes of partner."""
    for hazard in (0.0, 0.1):
        world = board_world(hazard)
        rng = np.random.default_rng(0)
        games = sample_games(world, None, 20000, rng, alpha=0.02, epsilon=0)
        kinds, exact = games.kinds.numpy()[:, -1], games.exact.numpy()[:, -1]
        share = np.bincount(kinds, minlength=5) / len(kinds)
        assert np.allclose(exact.mean(axis=0), share, atol=0.015)
        sure = exact.max(axis=1) > 0.9
        assert sure.sum() > 100
        assert (exact.argmax(axis=1)[sure] == kinds[sure]).mean() > 0.88


def test_the_board_world_encodes_the_board():
    world = board_world()
    state = world.reset(7, np.random.default_rng(0))
    assert world.encode(state).shape == (7, world.n_inputs) == (7, 27)
    _, reward, own = world.step(np.zeros(7, dtype=int))
    assert reward.shape == (7,) and np.array_equal(reward, own)


def test_a_network_trains_on_the_board():
    world = board_world()
    config = LearnedPlannerConfig(alpha=0.02, iterations=3, batch_size=32, hidden=16)
    network, log = train(world, config, seed=0, log_every=1)
    assert np.isfinite([row["filter_kl"] for row in log]).all()
    agent = LearnedPlannerAgent(network, 0.02, world.encode)
    agent.reset(4)
    moves = agent.act(
        world.reset(4, np.random.default_rng(1)), np.random.default_rng(2)
    )
    assert moves.shape == (4,) and moves.max() < 4


def test_the_egocentric_view_does_not_depend_on_where_we_stand():
    from sdi.envs import CoinGame
    from sdi.inference.board_world import egocentric

    game = CoinGame(3, 3, n_rounds=5, penalty=2)
    # Everything moved one cell right and one down: the view from our cell is the same.
    here = game.pack(0, 1, 5, 1, 0, 0)
    there = game.pack(4, 5, 6, 1, 0, 0)
    view = egocentric(game, np.array([here, there]))
    assert view.shape == (2, 27) and np.array_equal(view[0], view[1])
    assert view[0].sum() == 2 and view[0, 9:18].sum() == 0  # the coin is the other's


def test_the_value_loss_in_alphas_does_not_depend_on_the_payoffs_scale():
    """Payoffs and alpha ten times smaller are the same problem: same loss."""
    world = TypeWorld(planner(4))
    base = LearnedPlannerConfig(
        iterations=1, batch_size=16, hidden=8, alpha=0.5, value_unit="alpha"
    )
    network, _ = train(world, base, seed=0)
    games = sample_games(
        world, network, 64, np.random.default_rng(0), alpha=0.5, epsilon=0.1
    )
    small = copy.deepcopy(network)
    with torch.no_grad():
        small.q[-1].weight /= 10
        small.q[-1].bias /= 10
    less = type(games)(**{**games.__dict__, "goal": games.goal / 10})
    tenth = replace(base, alpha=0.05)
    _, _, one = losses(network, network, games, base)
    _, _, two = losses(small, small, less, tenth)
    _, _, plain = losses(small, small, less, replace(tenth, value_unit="payoff"))
    assert torch.allclose(one, two, rtol=1e-4)
    assert torch.allclose(plain, two * 0.05**2, rtol=1e-4)


def foreseeing_worlds():
    from pathlib import Path

    from sdi.envs import CoinGame
    from sdi.inference.shared_model import SharedModel

    path = Path(__file__).resolve().parents[2] / "configs" / "shared_model.yaml"
    coin = CoinGame(3, 3, n_rounds=12, penalty=2, noise=0.1)
    return [
        TypeWorld(planner(12, hazard=0.05)),
        SharedModel.load(path).world(coin),
        board_world(0.05),
    ]


@pytest.mark.parametrize("which", [0, 1, 2])
def test_the_exact_prediction_of_the_next_move_is_calibrated(which):
    """The move is drawn by the sampler from the hidden type, not from the prediction. So
    a move foreseen with probability p must come a share p of the time."""
    world = foreseeing_worlds()[which]
    games = sample_games(
        world, None, 8000, np.random.default_rng(0), alpha=0.1, epsilon=0
    )
    foreseen, theirs = games.foreseen.numpy(), games.theirs.numpy()
    assert np.allclose(foreseen.sum(axis=-1), 1, atol=1e-5)
    for x in range(world.env.n_actions):
        p, came = foreseen[..., x], theirs == x
        for low in (0.0, 0.2, 0.4, 0.6, 0.8):
            inside = (p >= low) & (p < low + 0.2001)
            if inside.sum() > 2000:
                assert abs(p[inside].mean() - came[inside].mean()) < 0.02


def test_the_move_output_learns_the_exact_prediction_without_the_label():
    """Exact before approximate: trained on seen moves only, it comes close to what Bayes'
    rule over the types predicts, and the belief output stays untrained."""
    world = TypeWorld(planner(6))
    config = LearnedPlannerConfig(
        alpha=0.5, epsilon=0.3, iterations=120, batch_size=512, updates=4, replay=2,
        hidden=32, lr=3e-3, target_every=20, filter_weight=0.0, move_weight=1.0,
    )  # fmt: skip
    network, log = train(world, config, seed=0, log_every=40)
    games = sample_games(
        world, network, 2000, np.random.default_rng(1), alpha=0.5, epsilon=0
    )
    assert move_error(network, games).mean() < 0.01
    assert log[-1]["filter_kl"] > 0.3


def test_a_network_with_the_move_output_survives_saving(tmp_path):
    from sdi.agents.learned_planner import load, save

    config = LearnedPlannerConfig(iterations=1, batch_size=8, hidden=8, move_weight=1.0)
    network, _ = train(TypeWorld(planner(3)), config, seed=0)
    save(network, tmp_path / "model.pt", alpha=0.1)
    again, _ = load(tmp_path / "model.pt")
    z = torch.randn(2, 3, 8)
    assert torch.equal(network.next_move(z), again.next_move(z))
