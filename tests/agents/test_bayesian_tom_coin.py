"""Tests for the Bayesian Reciprocator on the Coin Game, our extension.

There is no reference for this agent, so the tests check that each piece does what
its assumptions say: the rule that picks its policy, the belief update against Bayes'
rule written out, and its behaviour against what the model should do.
"""

import numpy as np
import pytest

from sdi.agents import FixedAgent
from sdi.agents.bayesian_tom import execution_likelihood
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator
from sdi.agents.coin_baselines import always_cooperate, always_defect
from sdi.envs import CoinGame
from sdi.training.rollout import play

LEFT, RIGHT, UP, DOWN = range(4)
ME, OTHER = 0, 1  # coin owners and players, from the agent's side
DEFECTOR = 2  # index of always_defect among the agent's types
PRIOR, NOISE, PENALTY = 0.5, 0.05, 3.0

# Cells of the 3 x 3 board:   0 1 2
#                             3 4 5
#                             6 7 8


def fresh_rng(seed=0):
    """A generator for one call to ``act``; most policies here are deterministic."""
    return np.random.default_rng(seed)


def board(n_rounds=50, noise=NOISE):
    return CoinGame(3, 3, n_rounds=n_rounds, penalty=PENALTY, noise=noise)


def agent(game=None):
    return CoinGameReciprocator(game or board(), prior=PRIOR)


def step_from(state, actions):
    """Play one error-free step from a chosen state; returns the new global state."""
    env = board(noise=0.0)
    env.reset(seed=0, batch_size=1)
    env.state = np.array([state])
    env.step(np.array([actions]))
    return env.state


# --- the rule -------------------------------------------------------------------------


def test_switching_rule():
    """Always Cooperate above a belief of 1 / penalty, Always Defect below, an even
    mix exactly at it (the paper's tie rule)."""
    game = CoinGame(3, 3, n_rounds=5, penalty=2.0, noise=NOISE)  # threshold 1 / 2
    a = CoinGameReciprocator(game, prior=PRIOR)
    obs = np.arange(0, game.n_states, 97)
    cooperate, defect = always_cooperate(game)[obs], always_defect(game)[obs]
    for weight, want in [
        (0.2, defect),
        (0.49, defect),
        (0.5, (cooperate + defect) / 2),
        (0.51, cooperate),
        (1.0, cooperate),
    ]:
        np.testing.assert_allclose(
            a.reciprocator_policy(obs, np.full(len(obs), weight)), want
        )
    assert a.type_names == ("reciprocator", "always_cooperate", "always_defect")


def test_it_takes_the_other_coin_only_when_it_distrusts():
    a = agent()  # penalty 3: threshold 1 / 3
    # I am on 0, the other on 8, their coin next to me on 1.
    theirs = np.array([a.game.pack(0, 8, 1, OTHER, 0, 0)])
    takes = [
        a.reciprocator_policy(theirs, np.array([w]))[0, RIGHT]
        for w in (0.0, 0.2, 0.5, 1.0)
    ]
    assert takes == [1.0, 1.0, 0.0, 0.0]
    # Its own coin it takes whatever it believes.
    mine = np.array([a.game.pack(0, 8, 1, ME, 0, 0)])
    for w in (0.0, 1.0):
        assert a.reciprocator_policy(mine, np.array([w]))[0, RIGHT] == 1.0


# --- the belief update ----------------------------------------------------------------


def test_prior():
    a = agent()
    a.reset(3)
    np.testing.assert_allclose(a.beliefs, np.tile([0.5, 0.25, 0.25], (3, 2, 1)))


def test_one_step_by_hand():
    """The other steps onto my coin: Bayes' rule with the three types' tables."""
    game = board()
    a = agent(game)
    a.reset(1)
    # I am on 0 and move down; the other is on 8 and moves left onto my coin on 7.
    before = game.pack(0, 8, 7, ME, 0, 0)
    a.observe(np.array([before]))
    a.observe(step_from(before, [DOWN, LEFT]))

    their_view = game.observe(before, 1)
    cooperate, defect = always_cooperate(game), always_defect(game)
    assert defect[their_view, LEFT] == 1.0
    assert cooperate[their_view, LEFT] == 0.0
    # A reciprocator in their seat believes I am one with the prior 0.5 > 1 / 3, so it
    # would have played Always Cooperate.
    likelihood = np.array(
        [
            execution_likelihood(table[their_view], NOISE)[LEFT]
            for table in (cooperate, cooperate, defect)
        ]
    )
    posterior = np.array([0.5, 0.25, 0.25]) * likelihood
    np.testing.assert_allclose(a.beliefs[0, OTHER], posterior / posterior.sum())
    assert a.beliefs[0, OTHER, DEFECTOR] > 0.9
    # And from now on it plays Always Defect itself.
    np.testing.assert_allclose(a.policy()[0], defect[a._last_obs[0]])


def test_it_updates_with_the_noise_it_assumes():
    """The assumed error rate defaults to the game's; given its own, the update uses
    that one, so the agent can play a game without errors."""
    assert agent().noise == NOISE
    assumed = 0.2
    game = board(noise=0.0)
    a = CoinGameReciprocator(game, prior=PRIOR, noise=assumed)
    assert a.noise == assumed
    a.reset(1)
    # As in the test above: the other steps onto my coin.
    before = game.pack(0, 8, 7, ME, 0, 0)
    a.observe(np.array([before]))
    a.observe(step_from(before, [DOWN, LEFT]))

    their_view = game.observe(before, 1)
    cooperate, defect = always_cooperate(game), always_defect(game)
    likelihood = np.array(
        [
            execution_likelihood(table[their_view], assumed)[LEFT]
            for table in (cooperate, cooperate, defect)
        ]
    )
    posterior = np.array([0.5, 0.25, 0.25]) * likelihood
    np.testing.assert_allclose(a.beliefs[0, OTHER], posterior / posterior.sum())
    # A larger assumed rate excuses the move more: the belief moves less.
    assert a.beliefs[0, OTHER, DEFECTOR] < 0.9


def test_two_agents_share_one_belief_state():
    """Each agent sees the game from its own side; they still agree on who is what."""
    game = board(n_rounds=40)
    agents = [agent(game), agent(game)]
    obs = game.reset(seed=1, batch_size=32)
    for a in agents:
        a.reset(32)
    rngs = [np.random.default_rng(seat) for seat in (0, 1)]
    for _ in range(game.n_rounds):
        actions = np.stack([agents[k].act(obs[:, k], rngs[k]) for k in (0, 1)], axis=1)
        np.testing.assert_allclose(
            agents[0].beliefs, agents[1].beliefs[:, ::-1], rtol=1e-9
        )
        obs, _, _, _ = game.step(actions)
    assert not np.allclose(agents[0].beliefs, 0.5)


def test_moves_are_read_from_the_positions():
    game = board()
    a = agent(game)
    rng = np.random.default_rng(0)
    obs = game.reset(seed=0, batch_size=200)
    for _ in range(5):
        actions = rng.integers(0, 4, size=(200, 2))
        new_obs, _, _, info = game.step(actions)
        for seat in (0, 1):
            moves = a._executed_moves(obs[:, seat], new_obs[:, seat])
            np.testing.assert_array_equal(moves[:, 0], info["executed"][:, seat])
            np.testing.assert_array_equal(moves[:, 1], info["executed"][:, 1 - seat])
        obs = new_obs


# --- behaviour in the game ------------------------------------------------------------


def test_agent_in_the_game():
    """It cooperates with itself, with a cooperator and with a retaliator, without
    taking advantage of them, and a defector gains nothing from it."""
    game = board()
    cooperate, defect = always_cooperate(game), always_defect(game)
    my_last_taker = game.unpack(np.arange(game.n_states))[4]
    retaliator = np.where((my_last_taker == 2)[:, None], defect, cooperate)

    def per_step(first, second):
        returns = play(
            game, [first, second], 400, np.random.default_rng(0)
        ).rewards.sum(axis=1)
        return returns.mean(axis=0) / game.n_rounds

    best = game.expected_returns(cooperate, cooperate)[0] / game.n_rounds
    assert per_step(agent(game), agent(game)).min() > best - 0.03
    assert per_step(agent(game), FixedAgent(cooperate)).min() > best - 0.05
    # The retaliator is not one of the agent's types, and it still cooperates with it.
    assert per_step(agent(game), FixedAgent(retaliator)).min() > best - 0.05

    robbed = per_step(FixedAgent(cooperate), FixedAgent(defect))
    defended = per_step(agent(game), FixedAgent(defect))
    # Against a defector it loses less than a cooperator does, and the defector gains
    # nothing.
    assert defended[0] > robbed[0] + 0.1
    assert defended[1] < 0.0


# --- validation -----------------------------------------------------------------------


def test_rejects_what_it_does_not_cover():
    with pytest.raises(ValueError):  # moves cannot be read on a 2-wide board
        CoinGameReciprocator(
            CoinGame(2, 3, n_rounds=5, penalty=PENALTY, noise=NOISE), prior=PRIOR
        )
    with pytest.raises(ValueError):  # no errors: unexpected moves are impossible
        CoinGameReciprocator(board(noise=0.0), prior=PRIOR)
    for noise in (0.0, -0.1, 1.0):  # its own noise must be positive too
        with pytest.raises(ValueError, match="noise"):
            CoinGameReciprocator(board(), prior=PRIOR, noise=noise)
    with pytest.raises(ValueError):
        CoinGameReciprocator(board(), prior=1.0)

    a = agent()
    with pytest.raises(RuntimeError):
        a.act(np.array([0]), fresh_rng())
    a.reset(1)
    with pytest.raises(ValueError):
        a.reset(0)
    game = a.game
    a.act(np.array([game.pack(0, 8, 4, ME, 0, 0)]), fresh_rng())
    with pytest.raises(ValueError):  # the positions jumped two cells
        a.act(np.array([game.pack(8, 0, 4, ME, 0, 0)]), fresh_rng())
