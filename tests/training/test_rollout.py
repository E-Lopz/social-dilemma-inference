"""Playing episodes with policy networks, checked against exact returns."""

import numpy as np
import pytest
import torch

from sdi.agents.networks import TabularPolicy, gru_networks
from sdi.agents.policy_agent import PolicyAgent
from sdi.envs import COOPERATE as C
from sdi.envs import DEFECT as D
from sdi.envs import (
    START,
    CoinGame,
    IteratedMatrixGame,
    MatrixGame,
    prisoners_dilemma,
)
from sdi.training.rollout import play

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
R, S, T, P = 3.0, -2.0, 5.0, 0.5
PD = prisoners_dilemma(R=R, S=S, T=T, P=P)

# States as each player sees them: (own last action, other's last action).
CC, CD, DC, DD = 1, 2, 3, 4


def agent(probs):
    """An agent that plays the policy table ``probs[obs, action]``."""
    policy = TabularPolicy(*np.shape(probs), init_std=0.0)
    policy.table.data = torch.as_tensor(probs).log()  # -inf for probability 0
    return PolicyAgent(policy, encode=lambda obs: obs)


def deterministic(actions):
    return agent(np.eye(2)[actions])


ALLC = [C, C, C, C, C]
ALLD = [D, D, D, D, D]
TFT = [C, C, D, C, D]


@pytest.mark.parametrize(
    ("tables", "obs", "actions", "rewards"),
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
def test_each_player_acts_on_its_own_view(tables, obs, actions, rewards):
    env = IteratedMatrixGame(PD, n_rounds=3)
    agents = [deterministic(table) for table in tables]
    batch = play(env, agents, 2, np.random.default_rng(0))
    for b in range(2):  # the policies are deterministic, so every episode is the same
        assert batch.obs[b].tolist() == obs
        assert batch.actions[b].tolist() == actions
        assert batch.rewards[b].tolist() == rewards


class Recorder:
    """Plays a table, and keeps what it is given to learn from."""

    def __init__(self, table):
        self.agent, self.rounds = deterministic(table), []

    def reset(self, batch_size):
        self.agent.reset(batch_size)

    def act(self, obs, rng):
        return self.agent.act(obs, rng)

    def learn(self, obs, actions, rewards, next_obs, done):
        row = [x[0].item() for x in (obs, actions, rewards, next_obs)]
        self.rounds.append((*row, done))


def test_agents_that_learn_see_every_round_from_their_own_side():
    env = IteratedMatrixGame(PD, n_rounds=3)
    learners = [Recorder(ALLD), Recorder(TFT)]
    play(env, learners, 2, np.random.default_rng(0))
    # (before, own action, own payoff, after, whether the episode is over)
    assert learners[0].rounds == [
        (START, D, T, DC, False),
        (DC, D, P, DD, False),
        (DD, D, P, DD, True),
    ]
    assert learners[1].rounds == [
        (START, C, S, CD, False),
        (CD, D, P, DD, False),
        (DD, D, P, DD, True),
    ]


def test_rollouts_have_an_entry_for_each_episode_round_and_player():
    env = IteratedMatrixGame(PD, n_rounds=3)
    batch = play(
        env, [deterministic(ALLC), deterministic(TFT)], 4, np.random.default_rng(0)
    )
    for array in (batch.obs, batch.actions, batch.executed, batch.rewards):
        assert array.shape == (4, 3, 2)
    assert batch.obs.dtype == batch.actions.dtype == batch.executed.dtype == np.int64
    assert batch.rewards.dtype == np.float64


def test_rollouts_tell_chosen_actions_from_executed_ones():
    env = IteratedMatrixGame(PD, n_rounds=2, noise=1.0)  # every action is flipped
    batch = play(
        env, [deterministic(ALLC), deterministic(ALLC)], 3, np.random.default_rng(0)
    )
    assert np.all(batch.actions == C)
    assert np.all(batch.executed == D)
    assert np.all(batch.rewards == P)  # both executed D
    assert np.all(batch.obs[:, 1] == DD)


def test_payoffs_and_observations_follow_the_executed_actions():
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.3)
    agents = [agent(np.full((5, 2), 0.5)) for _ in range(2)]
    batch = play(env, agents, 64, np.random.default_rng(0))
    assert (batch.executed != batch.actions).mean() == pytest.approx(0.3, abs=0.05)
    for i in range(2):
        own, other = batch.executed[..., i], batch.executed[..., 1 - i]
        np.testing.assert_array_equal(batch.rewards[..., i], PD.payoffs[0][own, other])
        # Every observation after START is last round's (own action, other's action).
        np.testing.assert_array_equal(
            batch.obs[:, 1:, i], (1 + 2 * own + other)[:, :-1]
        )


@pytest.mark.parametrize("game", ["ipd", "coin-game"])
def test_the_numpy_rng_is_the_only_source_of_randomness(game):
    if game == "ipd":
        env = IteratedMatrixGame(PD, n_rounds=8, noise=0.2)
    else:
        env = CoinGame(2, 2, n_rounds=8, penalty=2.0, noise=0.2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        networks = [gru_networks(env, hidden_size=8) for _ in range(2)]
    agents = [PolicyAgent(player.policy, player.encode) for player in networks]

    def play_twice(seed, torch_seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch_seed)  # must not matter, and must not be used
            before = torch.get_rng_state()
            rng = np.random.default_rng(seed)
            batches = [play(env, agents, 16, rng) for _ in range(2)]
            assert torch.equal(before, torch.get_rng_state())
        return batches

    (first, second), (again, _) = play_twice(0, 1), play_twice(0, 2)
    other, _ = play_twice(1, 1)
    np.testing.assert_array_equal(first.actions, again.actions)
    np.testing.assert_array_equal(first.rewards, again.rewards)
    assert not np.array_equal(first.actions, other.actions)
    assert not np.array_equal(first.actions, second.actions)  # the rng moves on


def test_each_rollout_gets_new_noise():
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.2)
    agents = [deterministic(ALLC), deterministic(ALLC)]  # only the noise is random
    rng = np.random.default_rng(0)
    first, second = (play(env, agents, 16, rng) for _ in range(2))
    assert not np.array_equal(first.rewards, second.rewards)


def test_players_sample_independently_with_the_right_probabilities():
    stage = MatrixGame(
        payoffs=np.arange(18.0).reshape(2, 3, 3), action_names=("A", "B", "C")
    )
    env = IteratedMatrixGame(stage, n_rounds=1)
    n, probs = 40_000, np.array([0.2, 0.3, 0.5])
    agents = [agent(np.tile(p, (env.n_states, 1))) for p in (probs, probs[::-1])]
    batch = play(env, agents, n, np.random.default_rng(0))
    joint = batch.actions[:, 0, 0] * 3 + batch.actions[:, 0, 1]
    rates = np.bincount(joint, minlength=9) / n
    expected = np.outer(probs, probs[::-1]).ravel()
    assert np.all(np.abs(rates - expected) < 4 * np.sqrt(expected / n))


def test_average_return_matches_the_exact_one():
    gamma, n = 0.9, 20_000
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.1)
    pis = np.random.default_rng(0).dirichlet(np.ones(2), size=(2, 5))
    batch = play(env, [agent(pi) for pi in pis], n, np.random.default_rng(1))
    returns = np.einsum("bti,t->bi", batch.rewards, gamma ** np.arange(8))
    stderr = returns.std(axis=0, ddof=1) / np.sqrt(n)
    error = np.abs(returns.mean(axis=0) - env.expected_returns(*pis, gamma))
    assert np.all(error < 4 * stderr)
