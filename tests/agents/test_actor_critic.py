"""One player's learner, checked against brute force.

``every_episode`` plays every possible episode of a short game, so averages over it are
exact and have no sampling noise.
"""

import itertools
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from sdi.agents import actor_critic
from sdi.agents.actor_critic import (
    ActorCritic,
    TrainConfig,
    actor_loss,
    gae,
    naive_weights,
    td_loss,
)
from sdi.agents.networks import TabularCritic, gru_networks, tabular_networks
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.training.loop import one_side
from sdi.training.rollout import play

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
BUILDERS = {
    "tabular": partial(tabular_networks, init_std=1.0),
    "gru": partial(gru_networks, hidden_size=8),
}
SMALL = TrainConfig(
    gamma=0.9,
    gae_lambda=0.5,
    actor_lr=0.01,
    critic_lr=0.02,
    entropy_coef=0.1,
    target_ema=0.9,
    critic_loss="mse",
    critic_updates=1,
    batch_size=32,
    iterations=5,
    critic_warmup=2,
    log_every=2,
)


def make_players(env, build, config=SMALL, seed=0):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return [ActorCritic(build(env), config) for _ in range(2)]


class Scripted:
    """Plays given actions, ``actions[b, t]``."""

    def __init__(self, actions):
        self.actions = actions

    def reset(self, batch_size):
        self.t = -1

    def act(self, obs, rng):
        self.t += 1
        return self.actions[:, self.t]


class Tickets:
    """Plays a memory-1 policy whose probabilities are quarters, without sampling.

    It defects if the ticket ``tickets[b, t]``, one of 0 to 3, is at least
    ``cooperate_quarters[obs]``. A batch with every combination of tickets therefore
    contains each episode exactly as often as its probability says.
    """

    def __init__(self, cooperate_quarters, tickets):
        self.quarters = np.array(cooperate_quarters)
        self.tickets = tickets

    def reset(self, batch_size):
        self.t = -1

    def act(self, obs, rng):
        self.t += 1
        return (self.tickets[:, self.t] >= self.quarters[obs]).astype(int)


def every_combination(n_values, n_rounds):
    """All choices of one of ``n_values`` per player and round: ``(N, n_rounds, 2)``."""
    choices = itertools.product(range(n_values), repeat=2 * n_rounds)
    return np.array(list(choices)).reshape(-1, n_rounds, 2)


def play_all(env, agent, per_player):
    """Play one episode for every row of ``per_player``, shape ``(N, T, 2)``."""
    agents = [agent(i, per_player[..., i]) for i in range(2)]
    return play(env, agents, len(per_player), np.random.default_rng(0))


def every_episode(env):
    """Every possible episode of a noise-free game with two actions."""
    combinations = every_combination(2, env.n_rounds)
    return play_all(env, lambda i, actions: Scripted(actions), combinations)


def test_gae_by_hand():
    rewards = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    values = torch.tensor([[0.5, 1.0, -1.0, 0.0], [0.0, 0.0, 0.0, 4.0]])
    expected = torch.tensor([[0.8125, -0.75, 3.0], [0.125, 0.5, 2.0]])
    torch.testing.assert_close(gae(rewards, values, gamma=0.5, lam=0.5), expected)


@pytest.mark.parametrize("lam", [0.0, 0.3, 1.0])
def test_gae_matches_its_definition(lam):
    generator = torch.Generator().manual_seed(0)
    gamma, n_rounds = 0.9, 6
    rewards = torch.randn(4, n_rounds, generator=generator)
    values = torch.randn(4, n_rounds + 1, generator=generator)
    expected = torch.zeros_like(rewards)
    for t in range(n_rounds):
        for k in range(t, n_rounds):
            delta = rewards[:, k] + gamma * values[:, k + 1] - values[:, k]
            expected[:, t] += (gamma * lam) ** (k - t) * delta
    torch.testing.assert_close(gae(rewards, values, gamma, lam), expected)


def test_naive_weights_discount_the_players_own_advantages():
    own = torch.ones(2, 3)
    weights = naive_weights(own, torch.full((2, 3), torch.nan), gamma=0.5)
    assert weights.tolist() == [[1.0, 0.5, 0.25]] * 2


@pytest.mark.parametrize("player", [0, 1])
@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
def test_actor_loss_gives_the_exact_policy_gradient(build, player):
    """Over every episode, the weights gamma^t G_t give the gradient of the return.

    G_t is the discounted return from round t, so gamma^t G_t is the sum of
    gamma^k r_k over the rounds k >= t. The exact gradient comes from differentiating
    the sum over episodes of their probability times their return.
    """
    env = IteratedMatrixGame(PD, n_rounds=3)
    players = make_players(env, build)
    policies = [p.policy.double() for p in players]
    batch = every_episode(env)
    sides = [one_side(batch, i, p) for i, p in enumerate(players)]
    # Networks need float64 inputs here, but tables use whole numbers.
    inputs = [x.double() if x.is_floating_point() else x for x, _, _ in sides]
    discounted = 0.9 ** torch.arange(env.n_rounds) * sides[player].rewards.double()

    log_probs = [
        Categorical(logits=policy(x)[0]).log_prob(side.actions).sum(dim=1)
        for policy, x, side in zip(policies, inputs, sides, strict=True)
    ]
    probs = (log_probs[0] + log_probs[1]).exp()
    assert probs.sum().item() == pytest.approx(1.0)
    parameters = list(policies[player].parameters())
    expected_return = (probs * discounted.sum(dim=1)).sum()
    exact = torch.autograd.grad(expected_return, parameters)

    to_go = discounted.flip(1).cumsum(dim=1).flip(1)
    # actor_loss averages over episodes, so this turns its average into an expectation.
    weights = len(probs) * probs[:, None] * to_go
    logits, _ = policies[player](inputs[player])
    actions = sides[player].actions
    loss = actor_loss(logits, actions, weights.detach(), gamma=0.9, entropy_coef=0.0)
    estimate = torch.autograd.grad(loss, parameters)
    for ours, true in zip(estimate, exact, strict=True):
        torch.testing.assert_close(-ours, true)

    if build is BUILDERS["tabular"]:  # tie the brute force to the env's exact returns
        pis = [p.table.detach().softmax(dim=-1).numpy() for p in policies]
        expected = env.expected_returns(*pis, 0.9)[player]
        assert expected_return.item() == pytest.approx(expected)


def test_entropy_bonus_is_discounted_and_summed_over_rounds():
    logits = torch.zeros(2, 4, 3)  # uniform over 3 actions, for 4 rounds
    actions = torch.zeros(2, 4, dtype=torch.int64)
    loss = actor_loss(logits, actions, torch.zeros(2, 4), gamma=0.5, entropy_coef=0.1)
    assert loss.item() == pytest.approx(-0.1 * (1 + 0.5 + 0.25 + 0.125) * np.log(3))


def test_weights_are_not_differentiated():
    logits = torch.zeros(2, 5, 3, requires_grad=True)
    weights = torch.ones(2, 5, requires_grad=True)
    actions = torch.zeros(2, 5, dtype=torch.int64)
    actor_loss(logits, actions, weights, gamma=0.9, entropy_coef=0.1).backward()
    assert logits.grad is not None and weights.grad is None


@pytest.mark.parametrize("player", [0, 1])
@pytest.mark.parametrize("target_ema", [0.0, 0.9])
def test_critic_learns_the_exact_values(player, target_ema):
    """On a batch with every episode as often as its probability says."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    quarters = [[2, 1, 3, 2, 1], [1, 3, 2, 1, 2]]
    batch = play_all(
        env,
        lambda i, tickets: Tickets(quarters[i], tickets),
        every_combination(4, env.n_rounds),
    )
    config = replace(SMALL, critic_lr=0.03, target_ema=target_ema)
    learner = make_players(env, BUILDERS["tabular"], config)[player]
    obs, _, rewards = one_side(batch, player, learner)  # a table's inputs are its obs

    # The exact value of (t, o): the average discounted return from round t on.
    pis = [np.stack([np.array(q) / 4, 1 - np.array(q) / 4], axis=1) for q in quarters]
    to_go = torch.zeros(len(obs), env.n_rounds + 1)
    for t in reversed(range(env.n_rounds)):
        to_go[:, t] = rewards[:, t] + 0.9 * to_go[:, t + 1]
    expected = env.expected_returns(*pis, 0.9)[player]
    assert to_go[:, 0].mean().item() == pytest.approx(expected, rel=1e-5)

    for _ in range(1500):
        learner.update_critic(obs, rewards)
    table = learner.critic.table
    assert torch.all(table[0, START + 1 :] == 0)  # round 0 always sees START
    for t in range(env.n_rounds):
        for o in obs[:, t].unique():
            exact = to_go[obs[:, t] == o, t].mean().item()
            assert table[t, o].item() == pytest.approx(exact, abs=1e-2)


def test_no_value_is_expected_after_the_last_round():
    env = IteratedMatrixGame(PD, n_rounds=3)
    config = replace(SMALL, gae_lambda=0.0)
    learner = make_players(env, BUILDERS["tabular"], config)[0]
    learner.critic = TabularCritic(env.n_rounds, env.n_states)
    torch.nn.init.constant_(learner.critic.table, 10.0)
    rewards = torch.tensor([[1.0, 2.0, 3.0]])
    advantages = learner.advantages(torch.zeros(1, 3, dtype=torch.int64), rewards)
    expected = torch.tensor([[1 + 9 - 10.0, 2 + 9 - 10.0, 3 - 10.0]])
    torch.testing.assert_close(advantages, expected)


def test_td_loss_is_squared_error_or_huber():
    values = torch.zeros(1, 3)
    targets = torch.tensor([[0.5, -2.0, 3.0]])
    mse = (0.5**2 + 2.0**2 + 3.0**2) / 3
    huber = (0.5**2 / 2 + (2.0 - 0.5) + (3.0 - 0.5)) / 3  # quadratic up to 1
    assert td_loss(values, targets, "mse").item() == pytest.approx(mse)
    assert td_loss(values, targets, "huber").item() == pytest.approx(huber)
    with pytest.raises(ValueError, match="l1"):
        td_loss(values, targets, "l1")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("kind", ["mse", "huber"])
def test_critic_updates_use_the_configured_loss(kind, monkeypatch):
    env = IteratedMatrixGame(PD, n_rounds=3)
    player = make_players(env, BUILDERS["gru"], replace(SMALL, critic_loss=kind))[0]
    seen = []

    def spy(values, targets, loss):
        seen.append(loss)
        return td_loss(values, targets, loss)

    monkeypatch.setattr(actor_critic, "td_loss", spy)
    side = one_side(every_episode(env), 0, player)
    player.update_critic(side.inputs, side.rewards)
    assert seen == [kind]


def test_each_network_has_its_own_optimiser_and_learning_rate():
    env = IteratedMatrixGame(PD, n_rounds=3)
    player = make_players(env, BUILDERS["gru"])[0]
    for optimizer, network, lr in [
        (player.actor_optimizer, player.policy, SMALL.actor_lr),
        (player.critic_optimizer, player.critic, SMALL.critic_lr),
    ]:
        (group,) = optimizer.param_groups
        assert group["lr"] == lr
        assert [id(p) for p in group["params"]] == [id(p) for p in network.parameters()]


def test_critic_targets_come_from_the_target_critic():
    """With no rewards, a critic at 0 only moves if its targets come from elsewhere."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    player = make_players(env, BUILDERS["tabular"])[0]
    torch.nn.init.constant_(player.target_critic.table, 10.0)
    obs = torch.zeros(4, 3, dtype=torch.int64)
    player.update_critic(obs, rewards=torch.zeros(4, 3))
    table = player.critic.table[:, 0]
    assert torch.all(table[:2] > 0)  # towards 0.9 * 10
    assert table[2] == 0  # nothing comes after the last round


def test_target_critic_moves_slowly():
    env = IteratedMatrixGame(PD, n_rounds=3)
    learner = make_players(env, BUILDERS["gru"])[0]
    before = [p.clone() for p in learner.target_critic.parameters()]
    side = one_side(every_episode(env), 0, learner)
    learner.update_critic(side.inputs, side.rewards)
    for target, old, new in zip(
        learner.target_critic.parameters(),
        before,
        learner.critic.parameters(),
        strict=True,
    ):
        assert not torch.equal(old, new)
        torch.testing.assert_close(target, 0.9 * old + 0.1 * new)
