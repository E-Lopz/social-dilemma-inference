"""Tests for the iterated matrix game.

Exact before approximate: the exact returns are checked against a brute-force sum
over every history, and the simulator is checked against the exact returns.
"""

import itertools

import numpy as np
import pytest

from sdi.envs import COOPERATE as C
from sdi.envs import DEFECT as D
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma, stag_hunt

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
R, S, T, P = 3.0, -2.0, 5.0, 0.5
PD = prisoners_dilemma(R=R, S=S, T=T, P=P)
# Arbitrary valid Stag Hunt payoffs (R > T > P > S), also not from any paper.
SH_R, SH_S, SH_T, SH_P = 4.0, -1.0, 2.5, 1.0
SH = stag_hunt(R=SH_R, S=SH_S, T=SH_T, P=SH_P)

# States as each player sees them: (own last action, other's last action).
CC, CD, DC, DD = 1, 2, 3, 4


def memory_one(start, cc, cd, dc, dd):
    """Deterministic memory-1 policy table pi[obs, action], from the action in each state."""
    return np.eye(2)[[start, cc, cd, dc, dd]]


ALLC = memory_one(C, C, C, C, C)
ALLD = memory_one(D, D, D, D, D)
TFT = memory_one(C, C, D, C, D)  # copy the other player's last action
WSLS = memory_one(C, C, D, D, C)  # keep the action after R or T, switch after S or P


def random_policy(rng):
    return rng.dirichlet(np.ones(2), size=5)


def play_episodes(game, pi0, pi1, batch_size, seed):
    """Simulate whole episodes; return each episode's total payoffs, shape (batch_size, 2)."""
    env_rng, policy_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    )
    obs = game.reset(seed=env_rng, batch_size=batch_size)
    totals = np.zeros((batch_size, 2))
    done = False
    while not done:
        # Two actions: each player defects with probability pi[obs, D].
        p_defect = np.stack([pi0[obs[:, 0], D], pi1[obs[:, 1], D]], axis=1)
        actions = (policy_rng.random((batch_size, 2)) < p_defect).astype(int)
        obs, rewards, done, _ = game.step(actions)
        totals += rewards
    return totals


def brute_force_returns(stage, pi0, pi1, n_rounds, noise, gamma):
    """Expected returns as a sum over every history of executed joint actions.

    Built from the definitions (policies, action errors, payoffs) without the game's
    tables, so that it checks them.
    """
    n = stage.n_actions
    joint_actions = list(itertools.product(range(n), repeat=2))

    def slip(e, a):  # probability of executing e when a is intended
        return 1 - noise if e == a else noise / (n - 1)

    total = np.zeros(2)
    for history in itertools.product(joint_actions, repeat=n_rounds):
        prob, ret = 1.0, np.zeros(2)
        obs0 = obs1 = START
        for t, (e0, e1) in enumerate(history):
            p = 0.0
            for a0, a1 in joint_actions:
                p += pi0[obs0, a0] * pi1[obs1, a1] * slip(e0, a0) * slip(e1, a1)
            prob *= p
            ret += gamma**t * stage.payoffs[:, e0, e1]
            obs0, obs1 = 1 + n * e0 + e1, 1 + n * e1 + e0  # (own, other) for each
        total += prob * ret
    return total


# --- tables -------------------------------------------------------------------------


def test_states_and_tables_have_the_expected_shapes():
    game = IteratedMatrixGame(PD, n_rounds=1)
    assert game.n_states == 5
    assert game.n_actions == 2
    assert game.transitions.shape == (5, 2, 2, 5)
    assert game.rewards.shape == (5, 2, 2, 5, 2)


@pytest.mark.parametrize("noise", [0.0, 0.25])
def test_transitions_are_probability_distributions(noise):
    probs = IteratedMatrixGame(PD, n_rounds=1, noise=noise).transitions
    assert np.all(probs >= 0)
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0)
    assert np.all(probs[..., START] == 0)  # START is never re-entered


def test_without_noise_the_next_state_records_the_joint_action():
    probs = IteratedMatrixGame(PD, n_rounds=1).transitions
    for s, a0, a1 in itertools.product(range(5), range(2), range(2)):
        expected = np.zeros(5)
        expected[1 + 2 * a0 + a1] = 1.0
        np.testing.assert_array_equal(probs[s, a0, a1], expected)


def test_rewards_pay_the_executed_actions():
    rewards = IteratedMatrixGame(PD, n_rounds=1, noise=0.25).rewards
    # Both intend C. If both slip to D they get P each, not R; if only player 1
    # slips, S and T.
    np.testing.assert_array_equal(rewards[START, C, C, DD], [P, P])
    np.testing.assert_array_equal(rewards[START, C, C, CD], [S, T])
    for e0, e1 in itertools.product(range(2), range(2)):
        assert np.all(rewards[:, :, :, 1 + 2 * e0 + e1] == PD.payoffs[:, e0, e1])


def test_player_one_sees_the_roles_swapped():
    game = IteratedMatrixGame(PD, n_rounds=1)
    states = np.array([START, CC, CD, DC, DD])
    np.testing.assert_array_equal(game.observe(states, 0), states)
    np.testing.assert_array_equal(game.observe(states, 1), [START, CC, DC, CD, DD])


# --- exact returns ------------------------------------------------------------------

N = 6  # rounds; even, so WSLS against ALLD alternates evenly


@pytest.mark.parametrize(
    ("pi0", "pi1", "expected"),
    [
        (TFT, TFT, [N * R, N * R]),
        (ALLC, ALLD, [N * S, N * T]),
        (TFT, ALLD, [S + (N - 1) * P, T + (N - 1) * P]),
        (WSLS, ALLD, [N / 2 * (S + P), N / 2 * (T + P)]),  # WSLS alternates C, D
    ],
    ids=["tft-tft", "allc-alld", "tft-alld", "wsls-alld"],
)
def test_known_matchups(pi0, pi1, expected):
    game = IteratedMatrixGame(PD, n_rounds=N)
    np.testing.assert_allclose(game.expected_returns(pi0, pi1), expected)
    simulated = play_episodes(game, pi0, pi1, batch_size=1, seed=0)[0]
    np.testing.assert_allclose(simulated, expected)


@pytest.mark.parametrize(
    ("pi0", "pi1", "expected"),
    [
        (TFT, TFT, [N * SH_R, N * SH_R]),
        (ALLC, ALLD, [N * SH_S, N * SH_T]),  # ALLC always hunts stag, ALLD hare
        (TFT, ALLD, [SH_S + (N - 1) * SH_P, SH_T + (N - 1) * SH_P]),
    ],
    ids=["tft-tft", "allc-alld", "tft-alld"],
)
def test_known_matchups_stag_hunt(pi0, pi1, expected):
    # Action 0 is Stag, so ALLC, ALLD and TFT here mean always stag, always hare
    # and copy the other's last action.
    game = IteratedMatrixGame(SH, n_rounds=N)
    np.testing.assert_allclose(game.expected_returns(pi0, pi1), expected)
    simulated = play_episodes(game, pi0, pi1, batch_size=1, seed=0)[0]
    np.testing.assert_allclose(simulated, expected)


@pytest.mark.parametrize("stage", [PD, SH], ids=["pd", "stag-hunt"])
@pytest.mark.parametrize("noise", [0.0, 0.2])
@pytest.mark.parametrize("n_rounds", [1, 2, 5])
@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_expected_returns_match_brute_force(stage, noise, n_rounds, gamma):
    rng = np.random.default_rng(0)
    pi0, pi1 = random_policy(rng), random_policy(rng)
    game = IteratedMatrixGame(stage, n_rounds=n_rounds, noise=noise)
    np.testing.assert_allclose(
        game.expected_returns(pi0, pi1, gamma=gamma),
        brute_force_returns(stage, pi0, pi1, n_rounds, noise, gamma),
    )


def test_swapping_seats_swaps_the_returns():
    rng = np.random.default_rng(1)
    pi0, pi1 = random_policy(rng), random_policy(rng)
    game = IteratedMatrixGame(PD, n_rounds=7, noise=0.1)
    np.testing.assert_allclose(
        game.expected_returns(pi1, pi0), game.expected_returns(pi0, pi1)[::-1]
    )


# --- simulator ----------------------------------------------------------------------


def test_simulator_matches_exact_returns():
    rng = np.random.default_rng(2)
    pi0, pi1 = random_policy(rng), random_policy(rng)
    game = IteratedMatrixGame(PD, n_rounds=8, noise=0.1)
    totals = play_episodes(game, pi0, pi1, batch_size=20_000, seed=3)
    stderr = totals.std(axis=0, ddof=1) / np.sqrt(len(totals))
    error = np.abs(totals.mean(axis=0) - game.expected_returns(pi0, pi1))
    assert np.all(error < 4 * stderr)


def test_noise_changes_actions_at_the_given_rate():
    noise, batch_size = 0.1, 100_000
    game = IteratedMatrixGame(PD, n_rounds=1, noise=noise)
    game.reset(seed=0, batch_size=batch_size)
    *_, info = game.step(np.zeros((batch_size, 2), dtype=int))  # all intend C
    rate = info["executed"].mean()  # fraction that came out as D
    assert abs(rate - noise) < 4 * np.sqrt(noise * (1 - noise) / (2 * batch_size))


def test_same_seed_gives_the_same_rollout():
    game = IteratedMatrixGame(PD, n_rounds=5, noise=0.3)
    actions = np.zeros((100, 2), dtype=int)

    def executed_actions(seed):
        game.reset(seed=seed, batch_size=100)
        return np.stack([game.step(actions)[3]["executed"] for _ in range(5)])

    np.testing.assert_array_equal(executed_actions(0), executed_actions(0))
    assert not np.array_equal(executed_actions(0), executed_actions(1))


def test_step_reports_each_players_view_and_payoff():
    game = IteratedMatrixGame(PD, n_rounds=3)
    obs = game.reset(seed=0, batch_size=2)
    np.testing.assert_array_equal(obs, [[START, START], [START, START]])
    obs, rewards, done, info = game.step(np.array([[C, D], [D, D]]))
    np.testing.assert_array_equal(obs, [[CD, DC], [DD, DD]])
    np.testing.assert_array_equal(rewards, [[S, T], [P, P]])
    np.testing.assert_array_equal(info["executed"], [[C, D], [D, D]])
    assert not done


def test_episode_ends_after_n_rounds():
    game = IteratedMatrixGame(PD, n_rounds=3)
    game.reset(seed=0)
    actions = np.zeros((1, 2), dtype=int)
    assert [game.step(actions)[2] for _ in range(3)] == [False, False, True]
    with pytest.raises(RuntimeError):
        game.step(actions)


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        IteratedMatrixGame(PD, n_rounds=0)
    with pytest.raises(ValueError):
        IteratedMatrixGame(PD, n_rounds=1, noise=1.5)
    game = IteratedMatrixGame(PD, n_rounds=2)
    with pytest.raises(RuntimeError):
        game.step(np.zeros((1, 2), dtype=int))  # before reset
    game.reset(seed=0, batch_size=3)
    with pytest.raises(ValueError):
        game.step(np.zeros((2, 2), dtype=int))  # wrong batch size
    with pytest.raises(ValueError):
        game.step(np.full((3, 2), 2))  # there is no action 2
    with pytest.raises(ValueError):
        game.expected_returns(np.ones((5, 2)), ALLC)  # rows do not sum to 1
