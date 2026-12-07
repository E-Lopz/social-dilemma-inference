"""Playing every possible episode. ``tests/agents/test_adalign.py`` tests the training."""

from functools import partial

import numpy as np
import pytest
import torch

from sdi.agents.networks import gru_networks, tabular_networks
from sdi.envs import START, IteratedMatrixGame, MatrixGame, prisoners_dilemma
from sdi.training.exact import MAX_EPISODES, episode_log_probs, every_episode

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
THREE_ACTIONS = MatrixGame(
    payoffs=np.arange(18.0).reshape(2, 3, 3), action_names=("A", "B", "C")
)


@pytest.mark.parametrize(
    ("stage", "n_rounds"), [(PD, 3), (THREE_ACTIONS, 2)], ids=["pd", "three-actions"]
)
def test_every_episode_is_played_once_in_order(stage, n_rounds):
    env = IteratedMatrixGame(stage, n_rounds=n_rounds)
    batch = every_episode(env)
    n, n_joint = env.n_actions, env.n_actions**2
    assert batch.actions.shape == (n_joint**n_rounds, n_rounds, 2)

    # Read as the digits of a number, round 0's joint action first, the joint actions
    # count from 0 up.
    joint = n * batch.actions[..., 0] + batch.actions[..., 1]
    place_values = n_joint ** np.arange(n_rounds)[::-1]
    np.testing.assert_array_equal(joint @ place_values, np.arange(n_joint**n_rounds))
    # So episodes that share their first t rounds are n_joint ** (T - t) neighbours.
    for t in range(1, n_rounds + 1):
        blocks = joint[:, :t].reshape(-1, n_joint ** (n_rounds - t), t)
        assert np.all(blocks == blocks[:, :1])


def test_every_episode_follows_the_games_rules():
    batch = every_episode(IteratedMatrixGame(PD, n_rounds=3))
    a0, a1 = batch.actions[..., 0], batch.actions[..., 1]
    np.testing.assert_array_equal(batch.rewards[..., 0], PD.payoffs[0, a0, a1])
    np.testing.assert_array_equal(batch.rewards[..., 1], PD.payoffs[1, a0, a1])
    assert np.all(batch.obs[:, 0] == START)
    own, other = batch.actions[:, :-1], batch.actions[:, :-1, ::-1]
    np.testing.assert_array_equal(batch.obs[:, 1:], 1 + 2 * own + other)


def test_games_with_noise_or_too_many_episodes_are_rejected():
    with pytest.raises(ValueError, match="noise"):
        every_episode(IteratedMatrixGame(PD, n_rounds=2, noise=0.1))
    assert 4**9 > MAX_EPISODES
    with pytest.raises(ValueError, match="too many"):
        every_episode(IteratedMatrixGame(PD, n_rounds=9))


@pytest.mark.parametrize(
    "build",
    [partial(tabular_networks, init_std=1.0), partial(gru_networks, hidden_size=8)],
    ids=["tabular", "gru"],
)
def test_log_probs_are_those_of_each_players_own_actions(build):
    env = IteratedMatrixGame(PD, n_rounds=3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        players = [build(env) for _ in range(2)]
    batch = every_episode(env)
    log_probs = episode_log_probs(players, batch)
    assert log_probs.shape == (64, 3, 2)
    assert log_probs.sum(dim=(1, 2)).exp().sum().item() == pytest.approx(1.0)

    for seat, player in enumerate(players):
        inputs = torch.as_tensor(player.encode(batch.obs[..., seat]))
        probs = player.policy(inputs)[0].softmax(dim=-1)
        actions = torch.as_tensor(batch.actions[..., seat])
        chosen = probs.gather(-1, actions[..., None])[..., 0]
        torch.testing.assert_close(log_probs[..., seat].exp(), chosen)
        # Only this player's own policy affects its log-probabilities.
        total = log_probs[..., seat].sum()
        for other, owner in enumerate(players):
            grads = torch.autograd.grad(
                total, list(owner.policy.parameters()), retain_graph=True
            )
            assert any(grad.any() for grad in grads) == (other == seat)
