"""Tests for the sdi-agent (``sdi/agents/sdi_agent.py``).

The ground truth for its policy gradient is autograd through the exact objective of
``sdi/inference/learning_game.py``, which has tests of its own. The critics' true values
come from listing every episode of a short game, execution errors included, and averaging
over the ones that share a history. Each counts as much as its probability, so there is
no sampling noise. Equation numbers are those of ``docs/sdi_agent.md``.
"""

import itertools
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from sdi.agents.networks import gru_networks, tabular_networks
from sdi.agents.sdi_agent import (
    JOINT_CRITICS,
    PARTS,
    Episodes,
    JointValues,
    SDIConfig,
    SDILearner,
    TabularJointCritic,
    action_values,
    critic_targets,
    entropy_bonus,
    move_advantages,
    past_advantages,
    policy_loss,
)
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.learning_game import LearningGame

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
BUILDERS = {
    "tabular": partial(tabular_networks, init_std=1.0),
    "gru": partial(gru_networks, hidden_size=4),
}
BOTH_NETWORKS = pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS)
BOTH_SEATS = pytest.mark.parametrize("seat", [0, 1])
GAMMA = 0.9
CONFIG = SDIConfig(
    gamma=GAMMA,
    alpha=0.4,
    beta=0.7,
    parts=PARTS,
    critic_lambda=0.5,
    actor_lr=0.01,
    critic_lr=0.05,
    critic_updates=1,
    batch_size=64,
    iterations=1,
    critic_warmup=0,
    log_every=1,
)


# --- every episode of a short game ------------------------------------------------------


class Everything(NamedTuple):
    """Every episode of a short game from one seat's side, with its probability.

    Wherever an axis is over the players, we come first.
    """

    episodes: Episodes
    logits: torch.Tensor  # ours, which carry gradients
    log_probs: torch.Tensor  # [n, t, i, a]: both players', before any errors
    probs: np.ndarray  # [n]: of the episode, under both policies and the errors
    nodes: np.ndarray  # [n, t]: the number of the history before round t


def every_episode_with_errors(env):
    """Observations, chosen and executed actions and rewards by seat, the chance of the
    errors, and the number of each history, in the order of ``LearningGame``'s histories."""
    n_joint = env.n_actions**2
    kernel = env.transitions[START, :, :, 1:]
    rounds = np.argwhere(kernel > 0)  # (a0, a1, e) for every possible round
    paths = np.array(list(itertools.product(rounds, repeat=env.n_rounds)))
    a0, a1, executed = np.moveaxis(paths, -1, 0)
    states = np.column_stack([np.full(len(paths), START), 1 + executed[:, :-1]])
    nodes = np.zeros_like(states)
    for t in range(1, env.n_rounds):
        nodes[:, t] = nodes[:, t - 1] * n_joint + executed[:, t - 1]
    obs = np.stack([env.observe(states, player) for player in range(2)], axis=-1)
    rewards = np.moveaxis(env.stage.payoffs.reshape(2, n_joint)[:, executed], 0, -1)
    chance = kernel[a0, a1, executed].prod(axis=1)
    chosen = np.stack([a0, a1], axis=-1)
    did = np.stack(np.divmod(executed, env.n_actions), axis=-1)
    return obs, chosen, did, rewards, chance, nodes


def logits_of(player, obs):
    """The policy's logits for whole episodes, in float64."""
    inputs = torch.as_tensor(player.encode(obs))
    if inputs.is_floating_point():  # tables use whole numbers instead
        inputs = inputs.double()
    return player.policy(inputs)[0]


def make_players(env, build):
    """Two players with different policies, in float64."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        players = [build(env) for _ in range(2)]
    for player in players:
        player.policy.double()
    return players


def list_episodes(env, players, seat):
    """``Everything`` from ``seat``, when ``players`` play. We know what we chose, and see
    what the opponent did."""
    obs, chosen, did, rewards, chance, nodes = every_episode_with_errors(env)
    order = [seat, 1 - seat]
    logits = [logits_of(players[i], obs[..., i]) for i in order]
    log_probs = torch.stack([x.log_softmax(dim=-1) for x in logits], dim=2).detach()
    chosen = torch.as_tensor(chosen[..., order])
    played = log_probs.gather(-1, chosen[..., None]).sum(dim=(1, 2, 3)).exp()
    theirs = torch.as_tensor(did[..., 1 - seat])
    episodes = Episodes(
        inputs=torch.as_tensor(players[seat].encode(obs[..., seat])),
        actions=torch.stack([chosen[..., 0], theirs], dim=-1),
        rewards=torch.as_tensor(rewards[..., order]),
        log_probs=log_probs[:, :, 0],
    )
    return Everything(episodes, logits[0], log_probs, played.numpy() * chance, nodes)


def average_by_history(everything, x, t, with_actions):
    """E[x | h_t], or E[x | h_t, a_t, b_t], for every episode's own history and actions."""
    key = everything.nodes[:, t]
    if with_actions:
        a, b = everything.episodes.actions[:, t].numpy().T
        key = 100 * key + 10 * a + b
    group = np.unique(key, return_inverse=True)[1].ravel()
    weights = np.bincount(group, everything.probs)
    return (np.bincount(group, everything.probs * x) / weights)[group]


def true_critic(everything, alpha):
    """The exact ``JointValues`` at every visited history.

    Every value is an average of discounted sums over the episodes: of our payoffs and
    later entropies, of the opponent's payoffs, and of A1(h_k, b_k) A2(h_k, b_k).
    """
    episodes = everything.episodes
    n_episodes, n_rounds, n_actions = episodes.log_probs.shape
    probs = episodes.log_probs.exp().numpy()
    entropy = -(probs * np.log(probs)).sum(axis=-1)
    a, b = np.moveaxis(episodes.actions.numpy(), -1, 0)
    rewards = np.zeros((3, n_episodes, n_rounds))
    rewards[:2] = np.moveaxis(episodes.rewards.numpy(), -1, 0)
    rows = np.arange(n_episodes)
    played_advantages = np.zeros((2, n_episodes, n_rounds))
    pairs = np.zeros((3, n_episodes, n_rounds, n_actions, n_actions))
    means = np.zeros((3, n_episodes, n_rounds))
    for k in range(3):
        if k == 2:  # both advantages are known by now
            rewards[2] = played_advantages.prod(axis=0)
        future = np.zeros(n_episodes)
        for t in reversed(range(n_rounds)):
            returns = rewards[k, :, t] + future
            value = average_by_history(everything, returns, t, True)
            means[k, :, t] = average_by_history(everything, returns, t, False)
            # Every episode's history also occurs with the other pairs of actions.
            table = np.zeros((everything.nodes[:, t].max() + 1, n_actions, n_actions))
            table[everything.nodes[:, t], a[:, t], b[:, t]] = value
            pairs[k, :, t] = table[everything.nodes[:, t]]
            if k < 2:
                by_move = np.einsum("na,nab->nb", probs[:, t], pairs[k, :, t])
                played_advantages[k, :, t] = by_move[rows, b[:, t]] - means[k, :, t]
            future = GAMMA * (
                rewards[k, :, t] + future + (k == 0) * alpha * entropy[:, t]
            )
    return JointValues(
        pairs=torch.as_tensor(np.moveaxis(pairs, 0, 2)),
        means=torch.as_tensor(np.moveaxis(means, 0, 2)),
    )


def exact_gradients(env, players, seat, alpha):
    """The gradients of V1 and of the three parts of Align, by autograd (Eq. 46).

    Each part differentiates one factor of w(h) pi2(b | h) A1(h, b) A2(h, b) and holds
    the others fixed. The baselines of A1 and A2 don't matter.
    """
    game = LearningGame(env, seat, GAMMA, alpha, nodes="histories")
    obs, *_, nodes = every_episode_with_errors(env)
    policies = []
    for i in (seat, 1 - seat):
        log_probs = logits_of(players[i], obs[..., i]).log_softmax(dim=-1)
        rounds = []
        for t in range(env.n_rounds):
            first = np.unique(nodes[:, t], return_index=True)[1]  # one per history
            rounds.append(log_probs[first, t])
        policies.append(rounds)
    ours = policies[0]
    theirs = [game.with_errors(table.detach()) for table in policies[1]]
    visits, advantages = game.visits(ours, theirs), game.move_advantages(ours, theirs)
    totals = dict.fromkeys(PARTS, torch.zeros((), dtype=torch.float64))
    for w, their, a in zip(visits, theirs, advantages, strict=True):
        weighted = w[:, None] * their.exp()
        a1, a2 = a.unbind(dim=-1)
        fixed = weighted.detach()
        totals["q2"] = totals["q2"] + (fixed * a1.detach() * a2).sum()
        totals["q1"] = totals["q1"] + (fixed * a2.detach() * a1).sum()
        totals["w"] = totals["w"] + (weighted * (a1 * a2).detach()).sum()
    objectives = {"naive": game.value(ours, theirs), **totals}
    objectives["all"] = game.alignment(ours, theirs)
    parameters = list(players[seat].policy.parameters())
    return {
        name: parameters_to_vector(
            torch.autograd.grad(objective, parameters, retain_graph=True)
        )
        for name, objective in objectives.items()
    }


# --- the policy gradient ----------------------------------------------------------------


@BOTH_NETWORKS
@BOTH_SEATS
@pytest.mark.parametrize("alpha", [0.0, 0.4])
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_action_values_give_the_exact_gradient(build, seat, alpha, noise):
    """Theorem 3: with exact critics, the policy gradient is that of V1 + beta Align, for
    any policy, and each part of it is the gradient through its own factor. The learner
    only sees what the opponent did, not its probabilities or what it meant to do."""
    env = IteratedMatrixGame(PD, n_rounds=3, noise=noise)
    players = make_players(env, build)
    everything = list_episodes(env, players, seat)
    critic = true_critic(everything, alpha)
    exact = exact_gradients(env, players, seat, alpha)
    torch.testing.assert_close(sum(exact[part] for part in PARTS), exact["all"])
    parameters = list(players[seat].policy.parameters())

    beta = 0.7
    subsets = [(), *((part,) for part in PARTS), ("q2", "q1"), PARTS]
    for parts in subsets:
        values = action_values(critic, everything.episodes, alpha, beta, parts)
        # policy_loss averages over episodes, so this makes its average an expectation.
        probs = torch.as_tensor(everything.probs)
        loss = policy_loss(
            everything.logits, len(probs) * probs[:, None, None] * values, GAMMA
        )
        ours = torch.autograd.grad(-loss, parameters, retain_graph=True)
        expected = exact["naive"] + beta * sum(exact[part] for part in parts)
        torch.testing.assert_close(parameters_to_vector(ours), expected)
        assert expected.abs().max() > 0.01


@BOTH_SEATS
@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_critic_values_are_consistent(seat, noise):
    """The critic's values and ``move_advantages`` against the exact learning game, which
    knows both policies."""
    alpha = 0.4
    env = IteratedMatrixGame(PD, n_rounds=3, noise=noise)
    players = make_players(env, BUILDERS["tabular"])
    everything = list_episodes(env, players, seat)
    episodes = everything.episodes
    critic = true_critic(everything, alpha)
    game = LearningGame(env, seat, GAMMA, alpha, nodes="histories")
    policies = []
    for i in range(2):
        tables = []
        for t in range(3):
            first = np.unique(everything.nodes[:, t], return_index=True)[1]
            table = everything.log_probs[first, t, i]
            tables.append(table if i == 0 else game.with_errors(table))
        policies.append(tables)
    exact, advantages = game.values(*policies), game.move_advantages(*policies)
    values = critic.means + entropy_bonus(episodes.log_probs, alpha)
    ours = move_advantages(critic, episodes)
    for t in range(3):
        node, b = everything.nodes[:, t], episodes.actions[:, t, 1]
        torch.testing.assert_close(
            critic.pairs[:, t, :2].movedim(1, -1), exact.q[t][node]
        )
        torch.testing.assert_close(values[:, t, :2], exact.v[t][node])
        torch.testing.assert_close(ours[:, t], advantages[t][node, b])
    # At the start, W is Align.
    torch.testing.assert_close(
        values[:, 0, 2], game.alignment(*policies).expand(len(values))
    )


def test_past_advantages_by_hand():
    """With Q^i(a, b) = x_i if b = 0 and -x_i if b = 1, and 0 on average, every move of
    the opponent has the advantage x_i or -x_i. g in round t sums those before t."""
    x = torch.tensor([2.0, -1.0, 0.0])
    critic = JointValues(
        pairs=(x[:, None, None] * torch.tensor([1.0, -1.0])).expand(1, 4, 3, 2, 2),
        means=torch.zeros(1, 4, 3),
    )
    episodes = Episodes(
        inputs=torch.zeros(1, 4),
        actions=torch.tensor([[[0, 0], [1, 0], [1, 1], [0, 1]]]),
        rewards=torch.zeros(1, 4, 2),
        log_probs=torch.full((1, 4, 2), 0.5).log(),
    )
    expected = [[[0.0, 0.0], [2.0, -1.0], [4.0, -2.0], [2.0, -1.0]]]
    torch.testing.assert_close(
        past_advantages(move_advantages(critic, episodes)), torch.tensor(expected)
    )


# --- the critics ------------------------------------------------------------------------


@pytest.mark.parametrize("lam", [0.0, 0.6, 1.0])
@pytest.mark.parametrize("seat", [0, 1])
def test_critic_targets_average_to_the_true_values(lam, seat):
    """With exact critics and any lambda, E[y_t | h_t, a_t, b_t] = Q(h_t, a_t, b_t), and
    E[y_t | h_t] is its average over both players' actions."""
    alpha = 0.4
    env = IteratedMatrixGame(PD, n_rounds=2, noise=0.1)
    everything = list_episodes(env, make_players(env, BUILDERS["gru"]), seat)
    critic = true_critic(everything, alpha)
    targets = critic_targets(critic, everything.episodes, GAMMA, alpha, lam).numpy()
    rows = np.arange(len(targets))
    for t in range(2):
        a, b = everything.episodes.actions[:, t].numpy().T
        for k in range(3):
            by_pair = average_by_history(everything, targets[:, t, k], t, True)
            np.testing.assert_allclose(by_pair, critic.pairs[rows, t, k, a, b])
            mean = average_by_history(everything, targets[:, t, k], t, False)
            np.testing.assert_allclose(mean, critic.means[:, t, k])


def test_critic_targets_with_lambda_one_are_the_returns():
    """Our soft returns leave out the entropy of the round itself."""
    generator = torch.Generator().manual_seed(0)
    episodes = Episodes(
        inputs=torch.zeros(1, 3),
        actions=torch.tensor([[[0, 1], [1, 0], [1, 1]]]),
        rewards=torch.tensor([[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]]),
        log_probs=torch.full((1, 3, 2), 0.5).log(),
    )
    critic = JointValues(
        pairs=torch.randn(1, 3, 3, 2, 2, generator=generator),
        means=torch.randn(1, 3, 3, generator=generator),
    )
    y = critic_targets(critic, episodes, gamma=0.5, alpha=2.0, lam=1.0)
    bonus = 2.0 * np.log(2)
    ours = [1 + 0.5 * (2 + bonus) + 0.25 * (3 + bonus), 2 + 0.5 * (3 + bonus), 3.0]
    torch.testing.assert_close(y[0, :, 0], torch.tensor(ours, dtype=torch.float32))
    torch.testing.assert_close(y[0, :, 1], torch.tensor([8.0, 8.0, 6.0]))


def make_learner(env, policy, **changes):
    """A learner with a tabular critic and ``CONFIG``, with changes."""
    critic = TabularJointCritic(env.n_rounds, env.n_states, env.n_actions)
    config = replace(CONFIG, **changes)
    return SDILearner(policy.policy, critic, policy.encode, config)


def uniform_episodes(env):
    """Every episode between uniform policies. They are equally likely, so one copy of
    each is a batch without sampling noise."""
    players = [tabular_networks(env, init_std=0.0) for _ in range(2)]
    everything = list_episodes(env, players, seat=0)
    floats = {
        name: getattr(everything.episodes, name).float()
        for name in ("rewards", "log_probs")
    }
    return players, everything, everything.episodes._replace(**floats)


@pytest.mark.parametrize("critic_lambda", [0.0, 0.8])
def test_critics_learn_the_true_values(critic_lambda):
    env = IteratedMatrixGame(PD, n_rounds=3)
    players, everything, episodes = uniform_episodes(env)
    learner = make_learner(env, players[0], critic_lambda=critic_lambda)
    for _ in range(1500):
        learner.update_critic(episodes)
    learned = learner.critic(episodes.inputs)
    expected = true_critic(everything, learner.config.alpha)
    for ours, exact in zip(learned, expected, strict=True):
        torch.testing.assert_close(ours.detach(), exact.float(), atol=0.02, rtol=0)


def test_diagnostics_match_the_exact_game():
    env = IteratedMatrixGame(PD, n_rounds=3)
    players, everything, episodes = uniform_episodes(env)
    learner = make_learner(env, players[0], beta=0.5)
    alpha = learner.config.alpha
    exact = true_critic(everything, alpha)
    n = len(episodes.inputs)
    with torch.no_grad():  # the exact critic, as tables
        rounds = torch.arange(3).expand(n, 3)
        learner.critic.pairs[rounds, episodes.inputs] = exact.pairs.float()
        learner.critic.means[rounds, episodes.inputs] = exact.means.float()
    result = learner.diagnose(episodes)
    game = LearningGame(env, 0, GAMMA, alpha)
    uniform = [game.memory_one(torch.zeros(5, 2), player) for player in range(2)]
    start = game.values(*uniform).v[0][0]
    torch.testing.assert_close(
        result.values[:, 0], start.float().expand(n, 2), atol=1e-5, rtol=0
    )
    assert result.alignment == pytest.approx(game.alignment(*uniform).item(), rel=1e-5)

    # Against a uniform policy, cooperating costs the opponent 2.25, so A2 is -1.125 for C
    # and 1.125 for D. Then 1 + g2 / 2 is negative only after two C's, in round 2.
    share = 0.9**2 / 4 / (1 + 0.9 + 0.9**2)
    assert result.negative_share == pytest.approx(share)


# --- the learner and its networks -------------------------------------------------------


def test_the_actor_climbs_the_exact_objective():
    """One small step with exact critics raises V1 + beta Align."""
    env = IteratedMatrixGame(PD, n_rounds=3)
    players, everything, episodes = uniform_episodes(env)
    learner = make_learner(env, players[0], actor_lr=1e-3)
    config = learner.config
    critic = JointValues(*(x.float() for x in true_critic(everything, config.alpha)))
    game = LearningGame(env, 0, GAMMA, config.alpha)
    opponent = game.memory_one(torch.zeros(5, 2), 1)

    def objective():
        ours = game.memory_one(learner.policy.table.detach(), 0)
        return game.first_order(ours, opponent, config.beta).item()

    before = objective()
    values = action_values(critic, episodes, config.alpha, config.beta, config.parts)
    learner.update_actor(episodes, values)
    assert objective() > before


@pytest.mark.parametrize(
    ("networks", "settings"),
    [("tabular", {"init_std": 1.0}), ("rnn", {"hidden_size": 8})],
)
def test_joint_critics_see_the_round(networks, settings):
    env = IteratedMatrixGame(PD, n_rounds=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        critic = JOINT_CRITICS[networks](env, **settings)
    if networks == "tabular":  # it starts at 0 everywhere
        generator = torch.Generator().manual_seed(0)
        for table in (critic.pairs, critic.means):
            assert not table.any()
            torch.nn.init.normal_(table, generator=generator)
        inputs = torch.tensor([[2, 2, 2, 2]])
    else:
        inputs = torch.as_tensor(env.encode(np.array([[2, 2, 2, 2]])))
    values = critic(inputs)
    assert (values.pairs.shape, values.means.shape) == ((1, 4, 3, 2, 2), (1, 4, 3))
    for value in values:
        assert not torch.isclose(value[0, 1], value[0, 2]).any()


def test_configs_that_make_no_sense_are_rejected():
    env = IteratedMatrixGame(PD, n_rounds=2)
    policy = tabular_networks(env, init_std=0.0)
    with pytest.raises(ValueError, match="q3"):
        make_learner(env, policy, parts=["q2", "q3"])
    with pytest.raises(ValueError, match="negative"):
        make_learner(env, policy, beta=-0.1)
