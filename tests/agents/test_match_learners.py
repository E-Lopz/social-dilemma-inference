"""Agents that learn during a match: their updates against hand calculations and exact
gradients, and what they learn against exact best responses."""

import itertools

import numpy as np
import pytest

from sdi.agents import ALLC, ALLD, GRIM, TFT, FixedAgent, memory_one
from sdi.agents.match_learners import QLearner, Reinforce
from sdi.agents.policy_agent import MatchLearner
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.training.rollout import play

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
MIXED = memory_one(0.3, 0.5, 0.8, 0.1, 0.4)


def q_learner(**changes):
    settings = dict(gamma=0.8, lr=0.5, epsilon=0.0, epsilon_decay=1.0, min_epsilon=0.0)
    return QLearner(5, 2, **(settings | changes))


def reinforce(**changes):
    return Reinforce(5, 2, **(dict(gamma=0.8, lr=0.1, baseline_lr=0.3) | changes))


def softmax(logits):
    weights = np.exp(logits)
    return weights / weights.sum(axis=-1, keepdims=True)


def column(*values):
    return np.array(values)


def test_q_learning_updates_match_a_hand_calculation():
    agent = q_learner()
    # Two learners, each with its own game of two rounds, played twice.
    for _ in range(2):
        agent.reset(2)
        agent.learn(column(0, 0), column(1, 0), column(2.0, 1.0), column(3, 4), False)
        agent.learn(column(3, 4), column(0, 1), column(4.0, -2.0), column(1, 2), True)

    expected = np.zeros((2, 5, 2))
    # Learner 0: the last round has no next value, so Q(3, 0) goes 0 -> 2 -> 3. In the
    # first round Q(0, 1) goes 0 -> 1, and then towards 2 + 0.8 * 2 = 3.6: 1 -> 2.3.
    expected[0, 3, 0], expected[0, 0, 1] = 3.0, 2.3
    # Learner 1: Q(4, 1) goes 0 -> -1 -> -1.5, but the best value after observation 4 is
    # still the other action's 0. So Q(0, 0) goes 0 -> 0.5 -> 0.75.
    expected[1, 4, 1], expected[1, 0, 0] = -1.5, 0.75
    assert agent.values == pytest.approx(expected)


def test_q_learner_explores_less_after_every_game_down_to_the_minimum():
    agent = q_learner(epsilon=1.0, epsilon_decay=0.5, min_epsilon=0.2)
    env = IteratedMatrixGame(PD, n_rounds=3)
    seen = [agent.epsilon]
    for _ in range(4):
        play(env, [agent, FixedAgent(TFT)], 2, np.random.default_rng(0))
        seen.append(agent.epsilon)
    assert seen == [1.0, 0.5, 0.25, 0.2, 0.2]


def test_q_learner_plays_the_best_action_and_explores_with_probability_epsilon():
    rng, n = np.random.default_rng(0), 40_000
    obs = np.repeat([0, 1], n // 2)
    agent = q_learner(epsilon=0.3)
    agent.reset(n)
    agent.values[:, 1] = [-2.0, -1.0]  # negative, so 0 must not count as the best
    actions = agent.act(obs, rng)
    # Observation 0 is a tie, so both actions are as likely. After observation 1,
    # action 1 is the best, and a random move picks it half of the time.
    for o, expected in ((0, 0.5), (1, 0.7 + 0.15)):
        sem = np.sqrt(expected * (1 - expected) / (n / 2))
        assert actions[obs == o].mean() == pytest.approx(expected, abs=4 * sem)


def test_reinforce_steps_along_the_exact_gradient_on_average():
    """Over all games, weighted by their probability, the mean step of the policy is
    ``lr`` times the gradient of the exact discounted return, whatever the baseline."""
    gamma, lr, n_rounds = 0.8, 0.1, 3
    env = IteratedMatrixGame(PD, n_rounds=n_rounds)
    rng = np.random.default_rng(0)
    logits, baseline = rng.normal(size=(5, 2)), rng.normal(size=5)

    # One learner for every possible game: all the actions of both players.
    games = np.array(list(itertools.product(range(2), repeat=2 * n_rounds)))
    actions = games.reshape(-1, n_rounds, 2)
    agent = reinforce(gamma=gamma, lr=lr)
    agent.reset(len(games))
    agent.logits[:], agent.baseline[:] = logits, baseline
    policy, probability = softmax(logits), np.ones(len(games))
    obs = env.reset(seed=0, batch_size=len(games))
    for t in range(n_rounds):
        mine, theirs = actions[:, t].T
        next_obs, rewards, done, _ = env.step(actions[:, t])
        agent.learn(obs[:, 0], mine, rewards[:, 0], next_obs[:, 0], done)
        probability *= policy[obs[:, 0], mine] * MIXED[obs[:, 1], theirs]
        obs = next_obs
    assert probability.sum() == pytest.approx(1.0)
    mean_step = np.einsum("g,goa->oa", probability, agent.logits - logits)

    gradient, h = np.zeros((5, 2)), 1e-5
    for index in np.ndindex(5, 2):
        bump = np.zeros((5, 2))
        bump[index] = h
        up, down = (
            env.expected_returns(softmax(logits + sign * bump), MIXED, gamma)[0]
            for sign in (1, -1)
        )
        gradient[index] = (up - down) / (2 * h)
    assert np.abs(gradient).max() > 0.1
    assert mean_step == pytest.approx(lr * gradient, abs=1e-8)


def test_reinforce_moves_its_baseline_towards_the_returns():
    agent = reinforce(gamma=0.8, baseline_lr=0.5)
    agent.reset(1)
    agent.learn(column(0), column(1), column(2.0), column(3), False)
    agent.learn(column(3), column(0), column(4.0), column(3), False)
    agent.learn(column(3), column(0), column(1.0), column(1), True)
    # The returns are 1, 4 + 0.8 * 1 = 4.8 and 2 + 0.8 * 4.8 = 5.84, from the last round
    # to the first. Observation 3 came twice: 0 -> 0.5 -> 2.65.
    assert agent.baseline[0] == pytest.approx([2.92, 0, 0, 2.65, 0])


def best_return(env, opponent, gamma):
    """The best deterministic memory-1 policy's, by trying all 32."""
    tables = (
        np.eye(2)[list(actions)] for actions in itertools.product((0, 1), repeat=5)
    )
    return max(env.expected_returns(table, opponent, gamma)[0] for table in tables)


@pytest.mark.parametrize("opponent", [ALLC, ALLD, TFT, GRIM])
@pytest.mark.parametrize(
    "make",
    [
        lambda: q_learner(gamma=0.9, lr=0.1, epsilon=1.0, epsilon_decay=0.99),
        # With a higher learning rate, some learners settle on a worse policy too early.
        lambda: reinforce(gamma=0.9, lr=0.03, baseline_lr=0.1),
    ],
    ids=["q_learning", "reinforce"],
)
def test_learners_learn_the_best_response_to_a_fixed_strategy(make, opponent):
    env, n_learners = IteratedMatrixGame(PD, n_rounds=12), 40
    rng = np.random.default_rng(0)
    agents = [make(), FixedAgent(opponent)]
    assert isinstance(agents[0], MatchLearner)
    discounts = 0.9 ** np.arange(env.n_rounds)
    returns = []
    for _ in range(600):
        rewards = play(env, agents, n_learners, rng).rewards[..., 0]
        returns.append((rewards @ discounts).mean())
    best = best_return(env, opponent, 0.9)
    first, last = np.mean(returns[:20]), np.mean(returns[-100:])
    # Most of the way from where they started to the exact best response.
    assert last > first + 0.9 * (best - first)


@pytest.mark.parametrize("make", [q_learner, reinforce])
def test_learners_keep_what_they_learned_and_dont_share_it(make):
    env = IteratedMatrixGame(PD, n_rounds=3)
    agent = make()
    play(env, [agent, FixedAgent(MIXED)], 2, np.random.default_rng(0))
    table = agent.values if isinstance(agent, QLearner) else agent.logits
    before = table.copy()
    assert before[0].any()
    agent.reset(2)
    assert np.array_equal(table, before)
    # Only learner 1 gets a payoff, so learner 0 has nothing new to learn.
    other = make()
    other.reset(2)
    other.learn(column(0, 0), column(1, 1), column(0.0, 3.0), column(3, 3), True)
    table = other.values if isinstance(other, QLearner) else other.logits
    assert not table[0].any()
    assert table[1].any()
    with pytest.raises(ValueError, match="2 learners"):
        agent.reset(3)
