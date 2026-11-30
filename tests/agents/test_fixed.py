"""Tests for the fixed memory-1 strategies.

Exact before approximate: the named tables are checked against their definitions,
known matchups against hand-derived exact returns, and the simulator against the
exact returns of the iterated game.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from sdi.agents import (
    ALLC,
    ALLD,
    FORGIVER,
    GRIM,
    RANDOM,
    TFT,
    WSLS,
    FixedAgent,
    extortion,
    gtft,
    memory_one,
)
from sdi.envs import IteratedMatrixGame, prisoners_dilemma, stag_hunt

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped index
# changes the result.
R, S, T, P = 3.0, -2.0, 5.0, 0.5
PD = prisoners_dilemma(R=R, S=S, T=T, P=P)
# Arbitrary valid Stag Hunt payoffs (R > T > P > S), also not from any paper.
SH = stag_hunt(R=4.0, S=-1.0, T=2.5, P=1.0)

N = 6  # rounds in the known-matchup tests (even, so WSLS alternates cleanly)
ALL_OBS = np.arange(5)  # START, CC, CD, DC, DD

NAMED = [
    pytest.param(ALLC, id="allc"),
    pytest.param(ALLD, id="alld"),
    pytest.param(TFT, id="tft"),
    pytest.param(WSLS, id="wsls"),
    pytest.param(GRIM, id="grim"),
    pytest.param(RANDOM, id="random"),
    pytest.param(gtft(0.3), id="gtft"),
    pytest.param(FORGIVER, id="forgiver"),
    pytest.param(extortion(R, S, T, P, 2.0), id="extortion"),
]


@pytest.mark.parametrize("table", NAMED)
def test_named_tables_are_valid_policies(table):
    assert table.shape == (5, 2)
    assert (table >= 0).all()
    assert_allclose(table.sum(axis=1), 1.0)
    assert not table.flags.writeable


# P(cooperate) in [START, CC, CD, DC, DD].
@pytest.mark.parametrize(
    ("table", "p_cooperate"),
    [
        pytest.param(ALLC, [1, 1, 1, 1, 1], id="allc"),
        pytest.param(ALLD, [0, 0, 0, 0, 0], id="alld"),
        pytest.param(TFT, [1, 1, 0, 1, 0], id="tft"),  # copy the other's last action
        pytest.param(WSLS, [1, 1, 0, 0, 1], id="wsls"),  # switch after S or P
        pytest.param(GRIM, [1, 1, 0, 0, 0], id="grim"),  # never forgive a defection
        pytest.param(RANDOM, [0.5] * 5, id="random"),
        pytest.param(gtft(0.3), [1, 1, 0.3, 1, 0.3], id="gtft"),
        pytest.param(FORGIVER, [1, 1, 0, 1, 1], id="forgiver"),  # TFT, but forgives DD
    ],
)
def test_named_tables_match_definitions(table, p_cooperate):
    assert_allclose(table[:, 0], p_cooperate)


@pytest.mark.parametrize("p", [-0.1, 1.1])
def test_memory_one_rejects_invalid_probability(p):
    with pytest.raises(ValueError):
        memory_one(1, 1, p, 1, 0)


def test_gtft_limits_and_validation():
    assert_array_equal(gtft(0), TFT)
    assert_array_equal(gtft(1), ALLC)
    for q in (-0.1, 1.1):
        with pytest.raises(ValueError):
            gtft(q)


# Known matchups, exact returns, no noise, PD, N rounds. Player 0 is the first name.
@pytest.mark.parametrize(
    ("pi0", "pi1", "expected"),
    [
        # TFT cooperates once (sucker), then both defect: DD from round 2 on.
        pytest.param(TFT, ALLD, [S + (N - 1) * P, T + (N - 1) * P], id="tft-alld"),
        # Both cooperate forever.
        pytest.param(GRIM, TFT, [N * R, N * R], id="grim-tft"),
        # GRIM also defects from round 2 on, same as TFT.
        pytest.param(GRIM, ALLD, [S + (N - 1) * P, T + (N - 1) * P], id="grim-alld"),
        # WSLS vs ALLD: C (S), then CD makes it switch to D (P), then DD makes it
        # switch back to C (S), ... so it alternates; N even gives N/2 of each.
        pytest.param(WSLS, ALLD, [N / 2 * (S + P), N / 2 * (T + P)], id="wsls-alld"),
        pytest.param(ALLC, ALLD, [N * S, N * T], id="allc-alld"),
    ],
)
def test_known_matchups(pi0, pi1, expected):
    game = IteratedMatrixGame(PD, n_rounds=N)
    assert_allclose(game.expected_returns(pi0, pi1, gamma=1.0), expected)


@pytest.mark.parametrize(
    ("table", "actions"),
    [
        pytest.param(TFT, [0, 0, 1, 0, 1], id="tft"),
        pytest.param(WSLS, [0, 0, 1, 1, 0], id="wsls"),
        pytest.param(GRIM, [0, 0, 1, 1, 1], id="grim"),
        pytest.param(ALLC, [0] * 5, id="allc"),
        pytest.param(ALLD, [1] * 5, id="alld"),
    ],
)
def test_act_deterministic(table, actions):
    out = FixedAgent(table).act(ALL_OBS, np.random.default_rng(0))
    assert out.shape == (5,)
    assert_array_equal(out, actions)


def test_act_same_seed_same_actions():
    agent = FixedAgent(RANDOM)
    obs = np.tile(ALL_OBS, 100)
    a = agent.act(obs, np.random.default_rng(7))
    b = agent.act(obs, np.random.default_rng(7))
    c = agent.act(obs, np.random.default_rng(8))
    assert_array_equal(a, b)
    assert (a != c).any()  # an agent that ignored rng would fail here


class StubRng:
    """Stands in for a Generator: `random(n)` returns fixed uniforms."""

    def __init__(self, u):
        self.u = np.asarray(u, dtype=float)

    def random(self, n):
        assert n == len(self.u)
        return self.u


# Inverse CDF: action = number of cumulative-sum thresholds (all but the last) <= u.
@pytest.mark.parametrize(
    ("row", "u", "expected"),
    [
        pytest.param([0, 1], [0.0, 0.5, 0.999], [1, 1, 1], id="always-1"),
        pytest.param([1, 0], [0.0, 0.5, 0.999], [0, 0, 0], id="always-0"),
        # Zero-probability middle action is never returned.
        pytest.param([0.5, 0, 0.5], [0.0, 0.25, 0.5, 0.999], [0, 0, 2, 2], id="gap"),
        pytest.param(
            [0.2, 0.3, 0.5], [0.1, 0.2, 0.49, 0.5, 0.99], [0, 1, 1, 2, 2], id="three"
        ),
    ],
)
def test_act_inverse_cdf(row, u, expected):
    agent = FixedAgent(np.array([row], dtype=float))
    out = agent.act(np.zeros(len(u), dtype=int), StubRng(u))
    assert_array_equal(out, expected)


def test_act_frequencies():
    # Binomial std at B = 100_000 is about 0.0016, so 0.01 is over 6 sigma.
    B = 100_000
    rng = np.random.default_rng(1)
    defect = FixedAgent(RANDOM).act(np.full(B, 3), rng)
    assert_allclose(defect.mean(), 0.5, atol=0.01)
    acts = FixedAgent(gtft(0.3)).act(np.full(B, 2), rng)  # obs CD
    assert_allclose(1 - acts.mean(), 0.3, atol=0.01)  # action 1 = defect


def test_act_three_action_frequencies():
    B = 100_000
    acts = FixedAgent(np.array([[0.2, 0.3, 0.5]])).act(
        np.zeros(B, dtype=int), np.random.default_rng(2)
    )
    assert_allclose(np.bincount(acts, minlength=3) / B, [0.2, 0.3, 0.5], atol=0.01)


def test_rows_are_renormalised():
    agent = FixedAgent(np.array([[0.999995, 0.0]]))  # within allclose of a valid row
    assert_allclose(agent.table, [[1.0, 0.0]], atol=1e-12)
    acts = agent.act(np.zeros(10_000, dtype=int), np.random.default_rng(0))
    assert (acts == 0).all()


def test_fixed_agent_rejects_bad_tables():
    for bad in (
        np.array([1.0, 0.0]),  # 1-D
        np.array([[1.5, -0.5], [0.5, 0.5]]),  # negative entry
        np.array([[0.5, 0.4], [0.5, 0.5]]),  # row sums to 0.9
    ):
        with pytest.raises(ValueError):
            FixedAgent(bad)


def test_act_rejects_bad_obs():
    agent = FixedAgent(TFT)
    rng = np.random.default_rng(0)
    for bad in (np.array([0, 5]), np.array([-1, 0]), np.array([0.0, 1.0])):
        with pytest.raises(ValueError):
            agent.act(bad, rng)


def test_reset_validation():
    agent = FixedAgent(TFT)
    assert agent.reset(3) is None
    with pytest.raises(ValueError):
        agent.reset(0)


def test_table_is_read_only_copy():
    src = np.array(TFT)
    agent = FixedAgent(src)
    src[0] = [0.0, 1.0]  # mutating the source must not leak in
    assert_array_equal(agent.table, TFT)
    with pytest.raises(ValueError):
        agent.table[0, 0] = 0.0


def play_episodes(game, agent0, agent1, batch_size, seed):
    """Simulate whole episodes; return each episode's total payoffs, shape (batch_size, 2)."""
    env_seed, rng0, rng1 = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )
    obs = game.reset(seed=env_seed, batch_size=batch_size)
    agent0.reset(batch_size)
    agent1.reset(batch_size)
    totals = np.zeros((batch_size, 2))
    done = False
    while not done:
        actions = np.stack(
            [agent0.act(obs[:, 0], rng0), agent1.act(obs[:, 1], rng1)], axis=1
        )
        obs, rewards, done, _ = game.step(actions)
        totals += rewards
    return totals


@pytest.mark.parametrize(
    ("stage", "pair"),
    [
        pytest.param(stage, pair, id=f"{sid}-{pid}")
        for sid, stage in [("pd", PD), ("sh", SH)]
        for pid, pair in [
            ("tft-wsls", (TFT, WSLS)),
            ("gtft-grim", (gtft(0.3), GRIM)),
            ("random-tft", (RANDOM, TFT)),
        ]
    ],
)
def test_simulator_matches_exact(stage, pair):
    game = IteratedMatrixGame(stage, n_rounds=5, noise=0.1)
    pi0, pi1 = pair
    totals = play_episodes(game, FixedAgent(pi0), FixedAgent(pi1), 50_000, seed=3)
    exact = game.expected_returns(pi0, pi1, gamma=1.0)
    # 5 standard errors, estimated from the samples (per-episode std is up to about 7).
    # Real bugs (wrong table, seat or noise) shift the mean by more than 0.2.
    atol = 5 * totals.std(axis=0) / np.sqrt(len(totals))
    assert np.all(np.abs(totals.mean(axis=0) - exact) <= atol)


def test_seat_check_tft_as_player_one():
    game = IteratedMatrixGame(PD, n_rounds=N)
    totals = play_episodes(game, FixedAgent(ALLD), FixedAgent(TFT), 1, seed=0)
    assert_array_equal(totals[0], [T + (N - 1) * P, S + (N - 1) * P])


@pytest.mark.parametrize("chi", [1.0, 2.0, 5.0])
def test_extortion_defects_first_and_after_dd(chi):
    table = extortion(R, S, T, P, chi)
    assert_allclose(table[[0, 4], 0], [0.0, 0.0])


@pytest.mark.parametrize(
    ("payoffs", "chi"),
    [
        pytest.param((R, S, T, P), 0.5, id="chi-below-1"),
        pytest.param((T, S, R, P), 2.0, id="t-r-swapped"),  # not T > R
        pytest.param((R, S, T, S), 2.0, id="p-equals-s"),  # not P > S
    ],
)
def test_extortion_rejects_bad_arguments(payoffs, chi):
    with pytest.raises(ValueError, match="chi" if chi < 1 else None):
        extortion(*payoffs, chi)


# Arbitrary valid PDs, not from any paper: the file's constants, and a donation game
# (benefit 3, cost 1: R = b - c, S = -c, T = b, P = 0).
PAYOFFS = [
    pytest.param((R, S, T, P), id="pd"),
    pytest.param((2.0, -1.0, 3.0, 0.0), id="donation"),
    # Arbitrary PD with T + S < 2P, where the old phi bound gave p_dc > 1.
    pytest.param((3.0, -10.0, 4.0, 2.0), id="steep-sucker"),
]
N_LONG = 2000  # rounds; the relation is a long-run average
TOL = 0.01


def memory_one_opponents():
    rng = np.random.default_rng(0)
    # p in [0.1, 0.9] so the joint chain mixes.
    random_ones = [
        pytest.param(memory_one(*rng.uniform(0.1, 0.9, size=5)), id=f"random{i}")
        for i in range(4)
    ]
    return [
        pytest.param(ALLC, id="allc"),
        pytest.param(TFT, id="tft"),
        *random_ones,
    ]


def relation_gap(payoffs, chi, strategy, opp):
    """|(s_x - P) - chi (s_y - P)| for per-round average payoffs, no noise, in units of T - S."""
    game = IteratedMatrixGame(prisoners_dilemma(*payoffs), n_rounds=N_LONG)
    s_x, s_y = game.expected_returns(strategy, opp, gamma=1.0) / N_LONG
    p = payoffs[3]
    return abs((s_x - p) - chi * (s_y - p)) / (payoffs[2] - payoffs[1])


# Press & Dyson (2012): an extortioner enforces s_X - P = chi (s_Y - P) against ANY
# opponent. Checked from the definition. The finite horizon and the fixed first move
# add an O(1/N) error; MEASURED worst case is 0.0026 (relative to T - S) at N = 2000, so 0.01 is a
# few times above it, yet a non-extortioner misses by 0.3 or more (next test).
@pytest.mark.parametrize("payoffs", PAYOFFS)
@pytest.mark.parametrize("chi", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("opp", memory_one_opponents())
def test_extortion_enforces_its_linear_relation(payoffs, chi, opp):
    ext = extortion(*payoffs, chi)
    assert relation_gap(payoffs, chi, ext, opp) < TOL


@pytest.mark.parametrize("strategy", [TFT, RANDOM], ids=["tft", "random"])
def test_relation_check_fails_for_non_extortioner(strategy):
    # Against ALLC, TFT gets R and ALLC R, so the gap is (chi - 1)(R - P) = 2.5, i.e. 0.33 of T - S, for
    # the file's PD at chi = 2; RANDOM is also far off. The check has teeth.
    assert relation_gap((R, S, T, P), 2.0, strategy, ALLC) > 10 * TOL


def test_extortion_against_alld():
    # Both end up defecting, so both average P (up to the first round).
    ext = extortion(R, S, T, P, 2.0)
    s_x, s_y = (
        IteratedMatrixGame(PD, n_rounds=N_LONG).expected_returns(ext, ALLD, gamma=1.0)
        / N_LONG
    )
    assert_allclose([s_x, s_y], P, atol=0.01)


DONATION = (2.0, -1.0, 3.0, 0.0)  # arbitrary donation game, b = 3, c = 1
STEEP = (3.0, -10.0, 4.0, 2.0)  # arbitrary PD with T + S < 2P


@pytest.mark.parametrize("chi", [1.0, 2.0, 3.0])
def test_extortion_valid_where_old_bound_failed(chi):
    table = extortion(*STEEP, chi)
    assert (table >= 0).all()
    assert_allclose(table.sum(axis=1), 1.0)


# At phi = phi_max / 2 the binding probability is exactly 1/2: p_cd when
# T - P >= P - S, p_dc otherwise. This pins the midpoint choice.
@pytest.mark.parametrize("chi", [1.0, 2.0, 3.0, 7.0])
@pytest.mark.parametrize("payoffs", [(R, S, T, P), DONATION])
def test_extortion_midpoint_cd_is_half(payoffs, chi):
    assert_allclose(extortion(*payoffs, chi)[2, 0], 0.5)


def test_extortion_midpoint_dc_is_half_when_sucker_is_steep():
    assert_allclose(extortion(*STEEP, 3.0)[3, 0], 0.5)


def test_extortion_hand_computed_table():
    # Donation game, chi = 2: P - S = 1, T - P = 3, so phi_max = 1 / (1 + 2 * 3) = 1/7
    # and phi = 1/14. Then p_cc = 1 - phi * 1 * 2 / 1 = 6/7, p_cd = 1 - phi * (1 + 6)
    # = 1/2, p_dc = phi * (2 + 3) = 5/14.
    table = extortion(*DONATION, 2.0)
    assert_allclose(table[:, 0], [0, 6 / 7, 1 / 2, 5 / 14, 0])
