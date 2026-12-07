"""Tests for the Bayesian Reciprocator on the Coin Game, our extension.

There is no reference for this agent, so the tests check that each piece does what
its assumptions say: the rule that picks its policy, the belief update against Bayes'
rule written out, and its behaviour against what the model should do.
"""

import numpy as np
import pytest

from sdi.agents import FixedAgent
from sdi.agents.bayesian_tom import execution_likelihood
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator, behaviour_payoffs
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


def believe(a, weight, n=1):
    """Give the agent, in ``n`` games, the belief ``weight`` that each player is a
    reciprocator, the rest split evenly between the two fixed types."""
    a.reset(n)
    beliefs = np.array([weight, (1 - weight) / 2, (1 - weight) / 2])
    a._log_lik[:] = np.log(beliefs) - a._log_prior


def step_from(state, actions):
    """Play one error-free step from a chosen state; returns the new global state."""
    env = board(noise=0.0)
    env.reset(seed=0, batch_size=1)
    env.state = np.array([state])
    env.step(np.array([actions]))
    return env.state


# --- the table ------------------------------------------------------------------------


def test_behaviour_payoffs_are_the_exact_returns():
    """The table is the per-step return of each behaviour against each, from either
    seat, and the Coin Game between the two is a Prisoner's Dilemma."""
    game = board(n_rounds=10)
    cooperate, defect = always_cooperate(game), always_defect(game)
    (r, s), (t, p) = behaviour_payoffs(game)
    both = {(0, 0): r, (0, 1): s, (1, 0): t, (1, 1): p}
    for (own, other), want in both.items():
        pis = [(cooperate, defect)[own], (cooperate, defect)[other]]
        got = game.expected_returns(*pis)[0] / game.n_rounds
        np.testing.assert_allclose(got, want, rtol=1e-12)
        got = game.expected_returns(*pis[::-1])[1] / game.n_rounds  # the other seat
        np.testing.assert_allclose(got, want, rtol=1e-12)
    assert t > r > p > s
    assert 2 * r > t + s


def test_behaviour_payoffs_match_played_games():
    game = board(n_rounds=10)
    cooperate, defect = always_cooperate(game), always_defect(game)
    (_, s), (t, _) = behaviour_payoffs(game)
    n = 4000
    per_step = (
        play(
            game,
            [FixedAgent(defect), FixedAgent(cooperate)],
            n,
            np.random.default_rng(0),
        ).rewards.sum(axis=1)
        / game.n_rounds
    )
    sem = per_step.std(axis=0, ddof=1) / np.sqrt(n)
    assert np.all(np.abs(per_step.mean(axis=0) - [t, s]) < 4 * sem)


# --- the rule -------------------------------------------------------------------------


def test_on_a_donation_table_the_rule_is_the_papers_threshold():
    """With the table of a donation game (benefit 2, cost 1) the agent plays Always
    Cooperate above a belief of cost / benefit, Always Defect below, and an even mix
    exactly at it (the paper's tie rule), whatever it thinks the partner will do."""
    game = CoinGame(3, 3, n_rounds=5, penalty=2.0, noise=NOISE)
    donation = np.array([[1.0, -1.0], [2.0, 0.0]])  # R, S, T, P = b - c, -c, b, 0
    a = CoinGameReciprocator(game, prior=PRIOR, payoffs=donation)
    obs = np.arange(0, game.n_states, 97)
    cooperate, defect = always_cooperate(game)[obs], always_defect(game)[obs]
    for weight, q in [(0.2, 0.0), (0.49, 0.0), (0.5, 0.5), (0.51, 1.0), (0.99, 1.0)]:
        believe(a, weight, n=len(obs))
        np.testing.assert_array_equal(a.equilibrium(), q)
        np.testing.assert_allclose(
            a._type_policies(0, obs)[:, 0], q * cooperate + (1 - q) * defect
        )
    assert a.type_names == ("reciprocator", "always_cooperate", "always_defect")


@pytest.mark.parametrize("penalty", [2.0, 3.0])
def test_on_the_games_table_the_rule_is_a_threshold_near_one_over_penalty(penalty):
    """Always Cooperate when the belief is above both of the table's thresholds, the
    one against a cooperating partner and the one against a defecting one, Always
    Defect below both; and 1 / penalty lies within 0.03 of the first."""
    game = CoinGame(3, 3, n_rounds=50, penalty=penalty, noise=NOISE)
    (r, s), (t, p) = behaviour_payoffs(game)
    if_cooperates, if_defects = (t - r) / (r - s), (p - s) / (t - p)
    assert if_defects < if_cooperates
    assert abs(if_cooperates - 1 / penalty) < 0.03
    a = CoinGameReciprocator(game, prior=PRIOR)
    for weight, q in [(if_defects - 0.02, 0.0), (if_cooperates + 0.02, 1.0)]:
        believe(a, weight)
        np.testing.assert_array_equal(a.equilibrium(), [[q, q]])


def test_it_opens_by_cooperating_at_both_penalties():
    """The prior 0.5 is above the threshold at penalty 3 and, narrowly, at penalty 2,
    where 1 / penalty would be a tie."""
    for penalty in (2.0, 3.0):
        game = CoinGame(3, 3, n_rounds=50, penalty=penalty, noise=NOISE)
        a = CoinGameReciprocator(game, prior=PRIOR)
        a.reset(1)
        np.testing.assert_array_equal(a.equilibrium(), [[1.0, 1.0]])


def test_it_takes_the_other_coin_only_when_it_distrusts():
    a = agent()  # penalty 3: threshold about 1 / 3
    # I am on 0, the other on 8, their coin next to me on 1.
    theirs = np.array([a.game.pack(0, 8, 1, OTHER, 0, 0)])
    mine = np.array([a.game.pack(0, 8, 1, ME, 0, 0)])
    takes = []
    for weight in (0.01, 0.1, 0.5, 0.99):
        believe(a, weight)
        takes.append(a._type_policies(0, theirs)[0, 0, RIGHT])
        # Its own coin it takes whatever it believes.
        assert a._type_policies(0, mine)[0, 0, RIGHT] == 1.0
    assert takes == [1.0, 1.0, 0.0, 0.0]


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
    # A reciprocator in their seat believes I am one with the prior 0.5, above the
    # threshold of about 1 / 3, so it would have played Always Cooperate.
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
    game = board()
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
    with pytest.raises(ValueError, match="payoffs"):
        CoinGameReciprocator(board(), prior=PRIOR, payoffs=np.zeros((2, 3)))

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
