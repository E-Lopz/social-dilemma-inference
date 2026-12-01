"""The Bayesian Reciprocator beyond the simultaneous IPD.

Two different kinds of test, because the two extensions stand on different ground:

- Sequential IPD: a game of the paper. Checked against beliefs and intentions exported
  from the reference code (``tests/agents/data/tom_reference_traces_seq.json``, written
  by ``scripts/tom_reference.py``).
- Other symmetric games (Stag Hunt, any Prisoner's Dilemma): our extension. There is
  no reference, so the tests check that it reduces to the reproduced agent in the
  donation game, and that what it computes is what its assumptions say, by redoing
  the computation with plain loops.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from sdi.agents import FixedAgent, memory_one
from sdi.agents.bayesian_tom import (
    RECIPROCATOR,
    BayesianReciprocator,
    ReciprocatorBeliefs,
    SymmetricGameBeliefs,
)
from sdi.envs import COOPERATE as C
from sdi.envs import DEFECT as D
from sdi.envs import IteratedMatrixGame, MatrixGame, prisoners_dilemma, stag_hunt
from sdi.training.rollout import play

SEQ = json.loads(
    (Path(__file__).parent / "data" / "tom_reference_traces_seq.json").read_text()
)

STRATEGIES = {
    "allc": memory_one(1, 1, 1, 1, 1),
    "alld": memory_one(0, 0, 0, 0, 0),
    "tft": memory_one(1, 1, 0, 1, 0),
    "wsls": memory_one(1, 1, 0, 0, 1),
    "noisy": memory_one(0.6, 0.9, 0.2, 0.7, 0.1),
}
NOISE, PRIOR = 0.1, 0.5

# Arbitrary valid payoffs, not from any paper.
DONATION = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)  # benefit 3, cost 1
STAG_HUNT = stag_hunt(R=4.0, S=0.0, T=3.0, P=2.0)
OTHER_PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)  # not a donation game
GAMES = {"donation": DONATION, "stag_hunt": STAG_HUNT, "other_pd": OTHER_PD}


def general(game, strategies=STRATEGIES, noise=NOISE, prior=PRIOR):
    return SymmetricGameBeliefs(strategies, game=game, noise=noise, prior=prior)


def random_histories(beliefs, rng, batch=32, rounds=12):
    """Bring a batch of games to assorted belief states."""
    beliefs.reset(batch_size=batch)
    for _ in range(rounds):
        beliefs.update(rng.integers(0, 2, size=(batch, 2)))


# --- sequential IPD, against the reference code -------------------------------------


@pytest.mark.parametrize(
    "trace", SEQ["traces"], ids=lambda t: f"{t['opponent']}-seed{t['seed']}"
)
def test_sequential_traces_match_reference(trace):
    """One decision at a time: same beliefs after each round, and the reciprocator
    intends the same action at each of its turns, first or second mover."""
    game = SEQ["game"]
    assert game["game"] == "direct_seq"
    strategies = {
        name: memory_one(s["first"], *s["p"]) for name, s in SEQ["strategies"].items()
    }
    beliefs = ReciprocatorBeliefs(
        strategies,
        benefit=game["benefit"],
        cost=game["cost"],
        noise=game["tremble"],
        prior=game["prior"],
    )
    beliefs.reset()
    me = trace["reciprocator_seat"]
    for executed, order, want, p_give in zip(
        trace["executed"],
        trace["order"],
        trace["beliefs"],
        trace["p_give"],
        strict=True,
    ):
        for decider in order:
            if decider == me:
                assert beliefs.reciprocator_policy(me)[0, C] == p_give
            beliefs.update_one(decider, np.array([executed[decider]]))
        np.testing.assert_allclose(beliefs.beliefs[0], want, rtol=1e-9, atol=1e-300)


def test_sequential_traces_cover_both_orders():
    firsts = {(t["reciprocator_seat"], t["order"][0][0]) for t in SEQ["traces"]}
    assert {me == first for me, first in firsts} == {True, False}
    assert 0.2 < np.mean([t["p_give"] for t in SEQ["traces"]]) < 0.8


def test_sequential_differs_from_simultaneous():
    """The second mover is judged knowing the first mover's action."""
    args = {"benefit": 3.0, "cost": 1.0, "noise": NOISE, "prior": PRIOR}
    together, in_turn = (ReciprocatorBeliefs(STRATEGIES, **args) for _ in range(2))
    together.reset()
    in_turn.reset()
    together.update(np.array([[D, D]]))
    in_turn.update_one(0, np.array([D]))
    in_turn.update_one(1, np.array([D]))
    # Keeping after the other kept is what a reciprocator would do; keeping at the
    # same time as the other is not.
    assert (
        in_turn.beliefs[0, 1, RECIPROCATOR] > 2 * together.beliefs[0, 1, RECIPROCATOR]
    )


# --- other symmetric games: reduces to the reproduced agent ------------------------


def test_donation_game_gives_the_reproduced_agent():
    """In the donation game the general class and the paper's give the same beliefs
    and the same intentions, on random histories."""
    rng = np.random.default_rng(0)
    paper = ReciprocatorBeliefs(
        STRATEGIES, benefit=3.0, cost=1.0, noise=NOISE, prior=PRIOR
    )
    ours = general(DONATION)
    paper.reset(batch_size=64)
    ours.reset(batch_size=64)
    kept = 0
    for _ in range(30):
        for k in (0, 1):
            np.testing.assert_array_equal(
                ours.reciprocator_policy(k), paper.reciprocator_policy(k)
            )
        kept += (paper.reciprocator_policy(0)[:, D] == 1).sum()
        executed = rng.integers(0, 2, size=(64, 2))
        paper.update(executed)
        ours.update(executed)
        np.testing.assert_allclose(ours.beliefs, paper.beliefs, rtol=1e-9)
    assert kept > 100  # the histories reach both sides of the threshold


def test_donation_game_tie_randomises_like_the_paper():
    # benefit * prior == cost exactly: giving and keeping are worth the same.
    tie = prisoners_dilemma(R=1.0, S=-1.0, T=2.0, P=0.0)  # benefit 2, cost 1
    beliefs = general(tie, strategies={"alld": STRATEGIES["alld"]})
    beliefs.reset()
    np.testing.assert_array_equal(beliefs.reciprocator_equilibrium(), [[0.5, 0.5]])


# --- other symmetric games: the computation is what the assumptions say -----------


def slow_expected_utility(beliefs, own, game_index, k, a, q_other):
    """EU_k(a | q_o) of the class docstring, with loops instead of einsum."""
    o = 1 - k
    b = beliefs.beliefs[game_index]
    w = b[o, RECIPROCATOR]
    state = int(beliefs.state[game_index])
    obs_o = state if o == 0 else [0, 1, 3, 2, 4][state]
    p_intends_c = w * q_other + sum(
        b[o, 1 + m] * pi[obs_o, C] for m, pi in enumerate(STRATEGIES.values())
    )
    e = beliefs.noise
    p_other = [
        (1 - e) * p_intends_c + e * (1 - p_intends_c),
        (1 - e) * (1 - p_intends_c) + e * p_intends_c,
    ]
    total = 0.0
    for e_k, e_o in itertools.product((C, D), repeat=2):
        p_own = 1 - e if e_k == a else e
        utility = own[e_k, e_o] + w * own[e_o, e_k]
        total += p_own * p_other[e_o] * utility
    return total


@pytest.mark.parametrize("name", GAMES)
def test_expected_utilities_match_slow_computation(name):
    game = GAMES[name]
    beliefs = general(game)
    random_histories(beliefs, np.random.default_rng(1), batch=8)
    eu = beliefs.expected_utilities()
    for g, k, a, q_o in itertools.product(range(8), (0, 1), (C, D), (0, 1)):
        want = slow_expected_utility(beliefs, game.payoffs[0], g, k, a, q_o)
        assert eu[k, a, q_o, g] == pytest.approx(want, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("name", GAMES)
def test_equilibrium_is_a_best_response_for_both(name):
    """Neither reciprocator can gain by changing what it intends, and a pure
    equilibrium is the one with the largest joint utility among the pure ones."""
    game = GAMES[name]
    own = game.payoffs[0]
    beliefs = general(game)
    random_histories(beliefs, np.random.default_rng(2), batch=200)
    q = beliefs.reciprocator_equilibrium()
    assert ((q >= 0) & (q <= 1)).all()

    def eu(g, k, a, q_other):  # linear in the other's q
        return (1 - q_other) * slow_expected_utility(
            beliefs, own, g, k, a, 0
        ) + q_other * slow_expected_utility(beliefs, own, g, k, a, 1)

    pure = 0
    for g in range(len(q)):
        for k in (0, 1):
            gain = eu(g, k, C, q[g, 1 - k]) - eu(g, k, D, q[g, 1 - k])
            if q[g, k] == 1:
                assert gain >= -1e-9
            elif q[g, k] == 0:
                assert gain <= 1e-9
            else:
                assert abs(gain) < 1e-9
        if set(q[g]) <= {0.0, 1.0}:
            pure += 1
            chosen = eu(g, 0, 1 - int(q[g, 0]), q[g, 1]) + eu(
                g, 1, 1 - int(q[g, 1]), q[g, 0]
            )
            for q0, q1 in itertools.product((0, 1), repeat=2):
                stable = all(
                    (eu(g, k, C, qo) - eu(g, k, D, qo)) * (1 if qk else -1) >= 0
                    for k, qk, qo in ((0, q0, q1), (1, q1, q0))
                )
                if stable:
                    assert chosen >= eu(g, 0, 1 - q0, q1) + eu(g, 1, 1 - q1, q0) - 1e-9
    assert pure > len(q) / 2


@pytest.mark.parametrize("name", GAMES)
def test_seats_are_symmetric(name):
    """Swapping the players swaps beliefs and intentions, so two agents that each
    see themselves as player 0 agree on the equilibrium."""
    rng = np.random.default_rng(3)
    one, two = general(GAMES[name]), general(GAMES[name])
    one.reset(batch_size=32)
    two.reset(batch_size=32)
    for _ in range(20):
        np.testing.assert_allclose(
            one.reciprocator_equilibrium(),
            two.reciprocator_equilibrium()[:, ::-1],
            atol=1e-9,
        )
        executed = rng.integers(0, 2, size=(32, 2))
        one.update(executed)
        two.update(executed[:, ::-1])
        np.testing.assert_allclose(one.beliefs, two.beliefs[:, ::-1], rtol=1e-9)


def test_no_pure_equilibrium_gives_the_mixed_one():
    """A game where each wants to do the opposite of the other (hawk-dove), from a
    symmetric start: the two asymmetric equilibria tie, so both mix equally."""
    hawk_dove = MatrixGame(
        payoffs=np.array([[[2.0, 1.0], [6.0, 0.0]], [[2.0, 6.0], [1.0, 0.0]]]),
        action_names=("dove", "hawk"),
    )
    beliefs = general(
        hawk_dove, strategies={"allc": STRATEGIES["allc"]}, noise=0.02, prior=0.9
    )
    beliefs.reset()
    q = beliefs.reciprocator_equilibrium()[0]
    assert q[0] == pytest.approx(q[1])
    assert 0 < q[0] < 1


# --- Stag Hunt behaviour -----------------------------------------------------------


def stag_hunt_agent():
    return BayesianReciprocator(general(STAG_HUNT, noise=0.05))


def test_two_reciprocators_hunt_stag():
    """Both (Stag, Stag) and (Hare, Hare) are equilibria; they pick the better one."""
    game = IteratedMatrixGame(STAG_HUNT, n_rounds=20, noise=0.0)
    returns = play(
        game, [stag_hunt_agent(), stag_hunt_agent()], 8, np.random.default_rng(0)
    ).rewards.sum(axis=1)
    np.testing.assert_array_equal(returns, 20 * 4.0)


def test_reciprocator_hunts_hare_with_a_hare_hunter():
    """Against a player that always hunts hare, hunting stag alone only loses, so
    after the first rounds it hunts hare too."""
    game = IteratedMatrixGame(STAG_HUNT, n_rounds=20, noise=0.0)
    hare = FixedAgent(STRATEGIES["alld"])
    returns = play(
        game, [stag_hunt_agent(), hare], 8, np.random.default_rng(0)
    ).rewards.sum(axis=1)
    # At most two rounds of hunting stag alone (payoff 0 instead of 2).
    assert (returns[:, 0] >= 20 * 2.0 - 2 * 2.0).all()
    assert (returns[:, 0] < 20 * 2.0).all()  # it did try stag at first


# --- validation -----------------------------------------------------------------------


def test_rejects_games_it_does_not_cover():
    asymmetric = MatrixGame(
        payoffs=np.array([[[3.0, 0.0], [5.0, 1.0]], [[3.0, 4.0], [0.0, 1.0]]]),
        action_names=("C", "D"),
    )
    with pytest.raises(ValueError):
        general(asymmetric)
    three = MatrixGame(payoffs=np.zeros((2, 3, 3)), action_names=("a", "b", "c"))
    with pytest.raises(ValueError):
        general(three)
    with pytest.raises(ValueError):
        general(STAG_HUNT, noise=0.5)
