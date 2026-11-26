"""Tests for the Coin Game.

Exact before approximate: the exact returns are checked against a brute-force sum over
every trajectory, built from the rules without the game's tables, and the simulator is
checked against the exact returns.
"""

import itertools

import numpy as np
import pytest

from sdi.envs import CoinGame
from sdi.envs.coin_game import NOBODY

LEFT, RIGHT, UP, DOWN = range(4)
BY_0, BY_1 = 1, 2  # last-taker values: taken by player 0, by player 1
PENALTY = 2.5  # arbitrary valid penalty, not from any paper


def random_policy(rng, game):
    return rng.dirichlet(np.ones(4), size=game.n_states)


def sample_actions(rng, pi, obs):
    """One move per row of ``obs``, drawn from ``pi[obs]``."""
    cdf = np.cumsum(pi[obs], axis=-1)
    return (rng.random(obs.shape)[..., None] < cdf).argmax(axis=-1)


def play_episodes(game, pi0, pi1, batch_size, seed):
    """Simulate whole episodes; return each episode's total payoffs, shape (batch_size, 2)."""
    env_rng, policy_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    )
    obs = game.reset(seed=env_rng, batch_size=batch_size)
    totals = np.zeros((batch_size, 2))
    done = False
    while not done:
        actions = np.stack(
            [
                sample_actions(policy_rng, pi0, obs[:, 0]),
                sample_actions(policy_rng, pi1, obs[:, 1]),
            ],
            axis=1,
        )
        obs, rewards, done, _ = game.step(actions)
        totals += rewards
    return totals


def set_state(game, pos0, pos1, coin, owner, taker0=NOBODY, taker1=NOBODY):
    game.reset(seed=0, batch_size=1)
    game.state = np.atleast_1d(game.pack(pos0, pos1, coin, owner, taker0, taker1))


# --- brute force, from the rules alone ------------------------------------------------


def rules_step(height, width, penalty, parts, e0, e1):
    """Every outcome of one step: a list of (probability, next parts, rewards)."""
    pos0, pos1, coin, owner, *last = parts
    steps = {LEFT: (0, -1), RIGHT: (0, 1), UP: (-1, 0), DOWN: (1, 0)}

    def move(cell, action):
        row, col = divmod(cell, width)
        dr, dc = steps[action]
        return (row + dr) % height * width + (col + dc) % width

    pos0, pos1 = move(pos0, e0), move(pos1, e1)
    took = [pos0 == coin, pos1 == coin]
    rewards = np.array(took, dtype=float)
    if took[1 - owner]:  # the other player took the owner's coin
        rewards[owner] -= penalty
    if not any(took):
        return [(1.0, (pos0, pos1, coin, owner, *last), rewards)]
    # LOQA's update order: the owner first, then the other player, who wins a tie.
    for player in (owner, 1 - owner):
        if took[player]:
            last[owner] = 1 + player
    free = [c for c in range(height * width) if c not in (pos0, pos1)]
    return [(1 / len(free), (pos0, pos1, c, 1 - owner, *last), rewards) for c in free]


def swapped(parts):
    """The parts as player 1 sees them."""
    pos0, pos1, coin, owner, taker0, taker1 = parts
    other_side = {NOBODY: NOBODY, BY_0: BY_1, BY_1: BY_0}
    return pos1, pos0, coin, 1 - owner, other_side[taker1], other_side[taker0]


def brute_force_returns(game, pi0, pi1, gamma):
    H, W, n = game.height, game.width, game.n_cells
    K = np.full((4, 4), game.noise / 3) + (1 - 4 * game.noise / 3) * np.eye(4)

    def value(parts, t):
        if t == game.n_rounds:
            return np.zeros(2)
        q0 = pi0[game.pack(*parts)] @ K  # executed-move distributions
        q1 = pi1[game.pack(*swapped(parts))] @ K
        total = np.zeros(2)
        for e0, e1 in itertools.product(range(4), repeat=2):
            for prob, nxt, rewards in rules_step(H, W, game.penalty, parts, e0, e1):
                total += q0[e0] * q1[e1] * prob * (rewards + gamma * value(nxt, t + 1))
        return total

    total = np.zeros(2)
    for pos0, pos1, owner in itertools.product(range(n), range(n), range(2)):
        free = [c for c in range(n) if c not in (pos0, pos1)]
        for coin in free:
            p = 1 / (n * n * 2 * len(free))
            total += p * value((pos0, pos1, coin, owner, NOBODY, NOBODY), 0)
    return total


# --- rules ----------------------------------------------------------------------------

# On a 3 x 3 grid: player 0 at cell 0, player 1 at cell 2, the coin between them at 1.
# Player 0 reaches it with RIGHT, player 1 with LEFT; the other moves go elsewhere.


@pytest.mark.parametrize(
    ("owner", "moves", "rewards", "last_takers"),
    [
        (0, (RIGHT, RIGHT), [1, 0], (BY_0, NOBODY)),  # player 0 takes its own coin
        (0, (LEFT, LEFT), [-PENALTY, 1], (BY_1, NOBODY)),  # player 1 takes 0's coin
        (1, (RIGHT, RIGHT), [1, -PENALTY], (NOBODY, BY_0)),  # player 0 takes 1's coin
        (0, (RIGHT, LEFT), [1 - PENALTY, 1], (BY_1, NOBODY)),  # both: the robber counts
        (0, (DOWN, DOWN), [0, 0], (NOBODY, NOBODY)),  # nobody takes it
    ],
    ids=["own", "robbed", "rob", "both", "none"],
)
def test_pickup_rewards_and_last_takers(owner, moves, rewards, last_takers):
    game = CoinGame(3, 3, n_rounds=2, penalty=PENALTY)
    set_state(game, pos0=0, pos1=2, coin=1, owner=owner)
    obs, r, _, info = game.step(np.array([moves]))
    np.testing.assert_array_equal(r[0], rewards)
    # Player 0's observation is the global state.
    pos0, pos1, coin, new_owner, *takers = game.unpack(obs[0, 0])
    assert tuple(takers) == last_takers
    if not info["takers"].any():
        assert (coin, new_owner) == (1, owner)
    else:
        assert new_owner == 1 - owner  # the next coin belongs to the other player
        assert coin not in (pos0, pos1)
        assert info["coin_owner"][0] == owner


def test_a_robbery_is_remembered_until_that_colour_is_taken_again():
    # Player 1 robbed player 0's last coin; now player 1 takes its own coin.
    game = CoinGame(3, 3, n_rounds=2, penalty=PENALTY)
    set_state(game, pos0=0, pos1=2, coin=1, owner=1, taker0=BY_1)
    obs, *_ = game.step(np.array([[DOWN, LEFT]]))
    assert game.unpack(obs[0, 0])[4:] == (BY_1, BY_1)


def test_new_coin_is_uniform_over_free_cells():
    batch_size = 70_000
    game = CoinGame(3, 3, n_rounds=1, penalty=PENALTY)
    game.reset(seed=0, batch_size=batch_size)
    game.state = np.full(batch_size, game.pack(0, 2, 1, 0, NOBODY, NOBODY))
    game.step(np.tile([RIGHT, DOWN], (batch_size, 1)))  # player 0 to 1, player 1 to 5
    coin = game.unpack(game.state)[2]
    counts = np.bincount(coin, minlength=9)
    assert counts[1] == counts[5] == 0
    expected = batch_size / 7
    assert np.all(
        np.abs(counts[[0, 2, 3, 4, 6, 7, 8]] - expected) < 5 * np.sqrt(expected)
    )


# --- tables ---------------------------------------------------------------------------


def test_tables_are_symmetric_between_seats():
    game = CoinGame(2, 3, n_rounds=1, penalty=PENALTY, noise=0.1)
    t, swap = game.tables, game._swap
    np.testing.assert_array_equal(swap[swap], np.arange(game.n_states))
    np.testing.assert_allclose(t.initial[swap], t.initial)
    # Swapping seats swaps the moves, the rewards and the next state.
    np.testing.assert_allclose(t.rewards[swap].swapaxes(1, 2), t.rewards[..., ::-1])
    np.testing.assert_array_equal(
        t.next_states[swap].swapaxes(1, 2), swap[t.next_states]
    )
    np.testing.assert_allclose(t.next_probs[swap].swapaxes(1, 2), t.next_probs)


def test_simulator_steps_agree_with_the_tables():
    game = CoinGame(3, 3, n_rounds=20, penalty=PENALTY)
    rng = np.random.default_rng(0)
    state = game.reset(seed=1, batch_size=500)[:, 0]  # player 0 sees the global state
    for _ in range(20):
        actions = rng.integers(0, 4, size=(500, 2))
        obs, rewards, _, _ = game.step(actions)
        a0, a1 = actions[:, 0], actions[:, 1]
        np.testing.assert_array_equal(rewards, game.tables.rewards[state, a0, a1])
        reached = game.tables.next_states[state, a0, a1] == obs[:, :1]
        assert np.all((reached * game.tables.next_probs[state, a0, a1]).sum(-1) > 0)
        state = obs[:, 0]


# --- exact returns --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("height", "width", "n_rounds", "noise", "gamma"),
    [(3, 3, 1, 0.0, 1.0), (2, 3, 2, 0.0, 1.0), (2, 3, 2, 0.2, 0.9)],
    ids=["3x3-1-round", "2x3-2-rounds", "2x3-noise-discount"],
)
def test_expected_returns_match_brute_force(height, width, n_rounds, noise, gamma):
    game = CoinGame(height, width, n_rounds=n_rounds, penalty=PENALTY, noise=noise)
    rng = np.random.default_rng(0)
    pi0, pi1 = random_policy(rng, game), random_policy(rng, game)
    np.testing.assert_allclose(
        game.expected_returns(pi0, pi1, gamma=gamma),
        brute_force_returns(game, pi0, pi1, gamma),
    )


# --- simulator ------------------------------------------------------------------------


def test_simulator_matches_exact_returns():
    game = CoinGame(3, 3, n_rounds=8, penalty=PENALTY, noise=0.1)
    rng = np.random.default_rng(2)
    pi0, pi1 = random_policy(rng, game), random_policy(rng, game)
    totals = play_episodes(game, pi0, pi1, batch_size=20_000, seed=3)
    stderr = totals.std(axis=0, ddof=1) / np.sqrt(len(totals))
    error = np.abs(totals.mean(axis=0) - game.expected_returns(pi0, pi1))
    assert np.all(error < 4 * stderr)


def test_same_seed_gives_the_same_rollout():
    game = CoinGame(3, 3, n_rounds=5, penalty=PENALTY, noise=0.3)
    actions = np.zeros((100, 2), dtype=int)

    def states(seed):
        game.reset(seed=seed, batch_size=100)
        return np.stack([game.step(actions)[0] for _ in range(5)])

    np.testing.assert_array_equal(states(0), states(0))
    assert not np.array_equal(states(0), states(1))


def test_encode_marks_each_channel_from_the_observers_side():
    game = CoinGame(3, 3, n_rounds=1, penalty=PENALTY)
    state = game.pack(0, 4, 8, 1, NOBODY, BY_0)  # the coin at 8 belongs to player 1
    grid = game.encode(np.array([state]))[0].reshape(4, 9)
    np.testing.assert_array_equal(grid.argmax(axis=1), [0, 4, 0, 8])
    np.testing.assert_array_equal(grid.sum(axis=1), [1, 1, 0, 1])  # no coin of player 0
    # Player 1 sees the same grid with the channels swapped.
    seen = game.encode(game.observe(state, 1))
    np.testing.assert_array_equal(seen, game.encode(state)[[1, 0, 3, 2]])
    assert grid.dtype == np.float32  # what network weights expect


def test_simulating_does_not_build_the_tables():
    # 5 x 5 tables would take GBs; the simulator only needs the rules.
    game = CoinGame(5, 5, n_rounds=2, penalty=PENALTY)
    game.reset(seed=0, batch_size=4)
    game.step(np.zeros((4, 2), dtype=int))
    assert "tables" not in vars(game)


def test_episode_ends_after_n_rounds():
    game = CoinGame(3, 3, n_rounds=3, penalty=PENALTY)
    game.reset(seed=0)
    actions = np.zeros((1, 2), dtype=int)
    assert [game.step(actions)[2] for _ in range(3)] == [False, False, True]
    with pytest.raises(RuntimeError):
        game.step(actions)


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        CoinGame(1, 3, n_rounds=2, penalty=2)  # up and down would be "stay"
    with pytest.raises(ValueError):
        CoinGame(3, 3, n_rounds=0, penalty=2)
    with pytest.raises(ValueError):
        CoinGame(3, 3, n_rounds=2, penalty=1)  # taking the other's coin costs nothing
    with pytest.raises(ValueError):
        CoinGame(3, 3, n_rounds=2, penalty=2, noise=1.5)
    game = CoinGame(3, 3, n_rounds=2, penalty=PENALTY)
    with pytest.raises(RuntimeError):
        game.step(np.zeros((1, 2), dtype=int))  # before reset
    game.reset(seed=0, batch_size=3)
    with pytest.raises(ValueError):
        game.step(np.zeros((2, 2), dtype=int))  # wrong batch size
    with pytest.raises(ValueError):
        game.step(np.full((3, 2), 4))  # there is no move 4
