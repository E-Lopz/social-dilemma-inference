"""Tests for the Bayesian Reciprocator: its belief update and the agent that plays.

Exact before approximate, in two steps: the update is checked against Bayes' rule
done by hand on one round, and against beliefs exported from the paper's reference
code (``third_party/evolution``), round by round, on games it played. The agent is
checked against what the reference reciprocator intended in those same games.

The reference numbers in ``tests/agents/data`` are copies of the files written by

    uv run --script scripts/tom_reference.py --config configs/tom_reference.yaml --seed 0

(``outputs/tom_reference/seed0/results.json`` and ``traces.json``).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from sdi.agents import FixedAgent, memory_one
from sdi.agents.bayesian_tom import (
    RECIPROCATOR,
    BayesianReciprocator,
    ReciprocatorBeliefs,
    execution_likelihood,
)
from sdi.envs import COOPERATE as C
from sdi.envs import DEFECT as D
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.training.rollout import play


def fresh_rng(seed=0):
    """A generator for one call to ``act``; most policies here are deterministic."""
    return np.random.default_rng(seed)


DATA = Path(__file__).parent / "data"
RESULTS = json.loads((DATA / "tom_reference_results.json").read_text())
TRACES = json.loads((DATA / "tom_reference_traces.json").read_text())

ALLC = memory_one(1, 1, 1, 1, 1)
ALLD = memory_one(0, 0, 0, 0, 0)
TFT = memory_one(1, 1, 0, 1, 0)


def fig1_beliefs():
    """The paper's Fig. 1 setting: reciprocator, Altruistic or Selfish.

    Altruistic always intends to give and Selfish to keep, so in this game they are
    AllC and AllD.
    """
    cfg = RESULTS["config"]
    return ReciprocatorBeliefs(
        {"altruistic": ALLC, "selfish": ALLD},
        benefit=cfg["benefit"],
        cost=cfg["cost"],
        noise=cfg["tremble"],
        prior=cfg["prior"],
    )


def trace_beliefs():
    game = TRACES["game"]
    strategies = {
        name: memory_one(s["first"], *s["p"])
        for name, s in TRACES["strategies"].items()
    }
    beliefs = ReciprocatorBeliefs(
        strategies,
        benefit=game["benefit"],
        cost=game["cost"],
        noise=game["tremble"],
        prior=game["prior"],
    )
    assert list(beliefs.type_names) == TRACES["types"]
    return beliefs


# --- pieces ---------------------------------------------------------------------------


def test_execution_likelihood_is_the_noise_of_the_game():
    # An error picks one of the n - 1 other actions, as in IteratedMatrixGame.
    pi = np.array([0.7, 0.2, 0.1])
    out = execution_likelihood(pi, noise=0.3)
    np.testing.assert_allclose(
        out, 0.7 * pi + 0.15 * np.array([0.3, 0.8, 0.9]), rtol=1e-12
    )
    assert np.isclose(out.sum(), 1.0)
    np.testing.assert_allclose(
        execution_likelihood(np.array([1.0, 0.0]), 0.025), [0.975, 0.025]
    )


def test_prior():
    beliefs = fig1_beliefs()
    beliefs.reset(batch_size=3)
    np.testing.assert_allclose(beliefs.beliefs, np.tile([0.5, 0.25, 0.25], (3, 2, 1)))


def test_one_round_by_hand():
    """Bayes' rule on one round, written out.

    At the prior a reciprocator gives (-1 + 3 * 0.5 > 0), like AllC. Player 0 gives
    and player 1 keeps, so with error rate e:

        player 0: likelihoods (1 - e, 1 - e, e) for (reciprocator, AllC, AllD)
        player 1: likelihoods (e, e, 1 - e)
    """
    e = RESULTS["config"]["tremble"]
    beliefs = fig1_beliefs()
    beliefs.reset()
    beliefs.update(np.array([[C, D]]))
    prior = np.array([0.5, 0.25, 0.25])
    gave = prior * [1 - e, 1 - e, e]
    kept = prior * [e, e, 1 - e]
    np.testing.assert_allclose(beliefs.beliefs[0, 0], gave / gave.sum(), rtol=1e-12)
    np.testing.assert_allclose(beliefs.beliefs[0, 1], kept / kept.sum(), rtol=1e-12)


def test_reciprocator_policy_threshold():
    """Give iff the belief that the other is a reciprocator is above cost / benefit."""
    beliefs = fig1_beliefs()  # cost / benefit = 1 / 3
    beliefs.reset(batch_size=2)
    np.testing.assert_array_equal(beliefs.reciprocator_policy(0), [[1, 0], [1, 0]])
    # Game 0: player 1 keeps, and the belief about it falls to 0.048. Game 1: it gives.
    beliefs.update(np.array([[C, D], [C, C]]))
    np.testing.assert_array_equal(beliefs.reciprocator_policy(0), [[0, 1], [1, 0]])
    # Player 0 gave in both games, so a reciprocator in seat 1 still gives to it.
    np.testing.assert_array_equal(beliefs.reciprocator_policy(1), [[1, 0], [1, 0]])


def test_indifferent_reciprocator_randomises():
    # benefit * prior == cost exactly, so U(give) == U(keep).
    beliefs = ReciprocatorBeliefs(
        {"alld": ALLD}, benefit=2.0, cost=1.0, noise=0.1, prior=0.5
    )
    beliefs.reset()
    np.testing.assert_array_equal(beliefs.reciprocator_policy(0), [[0.5, 0.5]])


# --- against the reference code -----------------------------------------------------


@pytest.mark.parametrize("history", RESULTS["beliefs"]["forgive"])
def test_forgiveness_scenarios_match_reference(history):
    """`forgive_plot` of the reference code: each round B gives and A gives or keeps."""
    want = RESULTS["beliefs"]["forgive"][history]
    beliefs = fig1_beliefs()
    beliefs.reset()
    a, b = 0, 1
    for letter in "" if history == "prior" else history:
        beliefs.update(np.array([[C if letter == "C" else D, C]]))
    np.testing.assert_allclose(
        beliefs.beliefs[0, a, RECIPROCATOR], want["belief_A_reciprocal"], rtol=1e-12
    )
    # What a reciprocator B then does towards A.
    np.testing.assert_allclose(
        beliefs.reciprocator_policy(b)[0, C], want["p_B_gives_to_A"], rtol=1e-12
    )


@pytest.mark.parametrize(
    "trace", TRACES["traces"], ids=lambda t: f"{t['opponent']}-seed{t['seed']}"
)
def test_belief_traces_match_reference(trace):
    """Same executed actions in, same beliefs out, after every round of a game.

    The games were played by the reference reciprocator against each strategy and
    against itself, with action errors, so they cover punishment and recovery.
    """
    beliefs = trace_beliefs()
    beliefs.reset()
    for executed, want in zip(trace["executed"], trace["beliefs"], strict=True):
        beliefs.update(np.array([executed]))
        np.testing.assert_allclose(beliefs.beliefs[0], want, rtol=1e-9, atol=1e-300)


def test_traces_have_errors_and_both_seats():
    """The traces are only a real test if they leave the all-cooperate path."""
    executed = np.array([t["executed"] for t in TRACES["traces"]])
    assert (executed == D).mean() > 0.1
    assert {t["reciprocator_seat"] for t in TRACES["traces"]} == {0, 1}


def test_batch_matches_one_game_at_a_time():
    """All reference games as one batch give the same beliefs as one by one."""
    executed = np.array([t["executed"] for t in TRACES["traces"]])  # [game, t, player]
    want = np.array([t["beliefs"] for t in TRACES["traces"]])
    beliefs = trace_beliefs()
    beliefs.reset(batch_size=len(executed))
    for t in range(executed.shape[1]):
        beliefs.update(executed[:, t])
        np.testing.assert_allclose(beliefs.beliefs, want[:, t], rtol=1e-9, atol=1e-300)


# --- properties -----------------------------------------------------------------------


def test_beliefs_are_distributions_and_seats_are_symmetric():
    """Swapping the two players' actions swaps their beliefs: no seat is special."""
    rng = np.random.default_rng(0)
    executed = rng.integers(0, 2, size=(30, 16, 2))  # [t, game, player]
    one, two = trace_beliefs(), trace_beliefs()
    one.reset(batch_size=16)
    two.reset(batch_size=16)
    for step in executed:
        one.update(step)
        two.update(step[:, ::-1])
        np.testing.assert_allclose(one.beliefs.sum(axis=-1), 1.0)
        np.testing.assert_allclose(one.beliefs, two.beliefs[:, ::-1], rtol=1e-12)


def test_long_game_does_not_underflow():
    """After many rounds the unnormalised posterior is below float range."""
    beliefs = ReciprocatorBeliefs(
        {"allc": ALLC, "tft": TFT}, benefit=3.0, cost=1.0, noise=0.01, prior=0.5
    )
    beliefs.reset()
    for _ in range(2000):
        beliefs.update(np.array([[D, D]]))
    assert np.isfinite(beliefs.beliefs).all()
    np.testing.assert_allclose(beliefs.beliefs.sum(axis=-1), 1.0)


# --- validation -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"noise": 0.0},  # an unexpected action would have probability zero
        {"noise": 1.0},
        {"prior": 0.0},
        {"prior": 1.0},
        {"benefit": 1.0, "cost": 1.0},  # no gain from cooperating
        {"cost": 0.0},
    ],
)
def test_rejects_invalid_parameters(kwargs):
    args = {"benefit": 3.0, "cost": 1.0, "noise": 0.1, "prior": 0.5} | kwargs
    with pytest.raises(ValueError):
        ReciprocatorBeliefs({"allc": ALLC}, **args)


def test_rejects_invalid_strategies_and_actions():
    args = {"benefit": 3.0, "cost": 1.0, "noise": 0.1, "prior": 0.5}
    with pytest.raises(ValueError):
        ReciprocatorBeliefs({}, **args)
    with pytest.raises(ValueError):
        ReciprocatorBeliefs({"bad": np.ones((5, 2))}, **args)
    with pytest.raises(ValueError):
        ReciprocatorBeliefs({"bad": np.full((4, 2), 0.5)}, **args)

    beliefs = ReciprocatorBeliefs({"allc": ALLC}, **args)
    with pytest.raises(RuntimeError):
        beliefs.update(np.array([[C, C]]))
    beliefs.reset(batch_size=2)
    with pytest.raises(ValueError):
        beliefs.update(np.array([[C, C]]))  # one game, batch of two
    with pytest.raises(ValueError):
        beliefs.update(np.array([[C, 2], [C, C]]))


# --- the agent ------------------------------------------------------------------------


def trace_agent():
    game = TRACES["game"]
    strategies = {
        name: memory_one(s["first"], *s["p"])
        for name, s in TRACES["strategies"].items()
    }
    return BayesianReciprocator(
        ReciprocatorBeliefs(
            strategies,
            benefit=game["benefit"],
            cost=game["cost"],
            noise=game["tremble"],
            prior=game["prior"],
        )
    )


def donation_game(n_rounds, noise):
    """The IPD of the reference traces: R, S, T, P = b - c, -c, b, 0."""
    b, c = TRACES["game"]["benefit"], TRACES["game"]["cost"]
    return IteratedMatrixGame(
        prisoners_dilemma(R=b - c, S=-c, T=b, P=0), n_rounds=n_rounds, noise=noise
    )


@pytest.mark.parametrize(
    "trace", TRACES["traces"], ids=lambda t: f"{t['opponent']}-seed{t['seed']}"
)
def test_agent_intends_what_the_reference_intended(trace):
    """Shown the same games from its own seat, the agent intends the same actions."""
    me = trace["reciprocator_seat"]
    agent = trace_agent()
    agent.reset(1)
    obs = START
    for executed, p_give in zip(trace["executed"], trace["p_give"], strict=True):
        action = agent.act(np.array([obs]), fresh_rng())
        assert agent.policy()[0, C] == p_give
        assert p_give in (0.0, 1.0) and action[0] == (C if p_give == 1.0 else D)
        obs = 1 + executed[me] * 2 + executed[1 - me]


def test_traces_have_both_intentions():
    intended = np.array([t["p_give"] for t in TRACES["traces"]])
    assert 0.2 < intended.mean() < 0.8


def test_agents_in_the_env_share_one_belief_state():
    """Two agents playing in the env, one per seat, hold the same beliefs as a
    filter fed the executed actions directly: each sees the game from its own side
    and they still agree on who is what."""
    game = donation_game(n_rounds=30, noise=0.1)
    agents = [trace_agent(), trace_agent()]
    outside = trace_beliefs()
    batch = 64
    obs = game.reset(seed=1, batch_size=batch)
    for agent in agents:
        agent.reset(batch)
    outside.reset(batch_size=batch)
    rngs = [np.random.default_rng(seat) for seat in (0, 1)]
    kept = 0
    for _ in range(game.n_rounds):
        actions = np.stack([agents[k].act(obs[:, k], rngs[k]) for k in (0, 1)], axis=1)
        np.testing.assert_allclose(
            agents[0].beliefs.beliefs, outside.beliefs, rtol=1e-12
        )
        np.testing.assert_allclose(
            agents[1].beliefs.beliefs, outside.beliefs[:, ::-1], rtol=1e-12
        )
        for k in (0, 1):
            np.testing.assert_array_equal(
                outside.reciprocator_policy(k)[np.arange(batch), actions[:, k]], 1.0
            )
        kept += (actions == D).sum()
        obs, _, _, info = game.step(actions)
        outside.update(info["executed"])
    assert kept > 0  # errors made someone withhold, so both branches ran


def test_two_reciprocators_cooperate_without_errors():
    game = donation_game(n_rounds=10, noise=0.0)
    agents = [trace_agent(), trace_agent()]
    obs = game.reset(seed=0, batch_size=4)
    for agent in agents:
        agent.reset(4)
    rngs = [np.random.default_rng(seat) for seat in (0, 1)]
    done = False
    while not done:
        actions = np.stack([agents[k].act(obs[:, k], rngs[k]) for k in (0, 1)], axis=1)
        obs, rewards, done, _ = game.step(actions)
        np.testing.assert_array_equal(actions, C)
        np.testing.assert_array_equal(rewards, 2.0)  # R = benefit - cost


def test_agent_stops_giving_to_a_defector():
    """It opens by giving, and one unanswered gift is enough to stop."""
    agent = trace_agent()
    agent.reset(1)
    assert agent.act(np.array([START]), fresh_rng())[0] == C
    cd = 1 + C * 2 + D  # I gave, the other kept
    dd = 1 + D * 2 + D
    assert agent.act(np.array([cd]), fresh_rng())[0] == D
    for _ in range(5):
        assert agent.act(np.array([dd]), fresh_rng())[0] == D


def test_indifferent_agent_follows_its_rng():
    agent = BayesianReciprocator(
        ReciprocatorBeliefs({"alld": ALLD}, benefit=2.0, cost=1.0, noise=0.1, prior=0.5)
    )
    start = np.full(2000, START)
    agent.reset(2000)
    first = agent.act(start, fresh_rng(3))
    assert 0.45 < (first == C).mean() < 0.55
    agent.reset(2000)
    np.testing.assert_array_equal(agent.act(start, fresh_rng(3)), first)
    agent.reset(2000)
    assert (agent.act(start, fresh_rng(4)) != first).any()


def test_agent_rejects_misuse():
    agent = trace_agent()
    with pytest.raises(RuntimeError):
        agent.act(np.array([START]), fresh_rng())  # before reset
    agent.reset(2)
    with pytest.raises(ValueError):
        agent.act(np.array([START, 1]), fresh_rng())  # games in different rounds
    agent.act(np.array([START, START]), fresh_rng())
    agent.act(np.array([1, 1]), fresh_rng())
    with pytest.raises(RuntimeError):
        agent.act(np.array([START, START]), fresh_rng())  # a new game without reset


# --- the whole loop: payoffs on our env against the reference run -------------------


def test_payoffs_match_reference():
    """Our agent, opponents and env against the reference code's, on its IPD.

    Per-round payoffs of the reciprocator and of its opponent, for itself and each of
    the paper's strategies. The two runs use different random numbers, so means are
    compared with their standard errors: z = difference / its standard error.
    """
    cfg = RESULTS["config"]
    b, c, noise, rounds = cfg["benefit"], cfg["cost"], cfg["tremble"], cfg["rounds"]
    game = IteratedMatrixGame(
        prisoners_dilemma(R=b - c, S=-c, T=b, P=0), n_rounds=rounds, noise=noise
    )
    strategies = {
        name: memory_one(s["first"], *s["p"])
        for name, s in TRACES["strategies"].items()
    }
    assert list(strategies) == cfg["opponents"]

    def reciprocator():
        return BayesianReciprocator(
            ReciprocatorBeliefs(
                strategies, benefit=b, cost=c, noise=noise, prior=cfg["prior"]
            )
        )

    n = 4000
    opponents = {"self": reciprocator()} | {
        name: FixedAgent(pi) for name, pi in strategies.items()
    }
    for seed, (name, opponent) in enumerate(opponents.items()):
        per_round = play(
            game, [reciprocator(), opponent], n, np.random.default_rng(seed)
        ).rewards.sum(axis=1)
        per_round /= rounds
        sem = per_round.std(axis=0, ddof=1) / np.sqrt(n)
        want = RESULTS["ipd_per_round_payoff"][name]
        for k, who in enumerate(("reciprocator", "opponent")):
            z = (per_round[:, k].mean() - want[f"{who}_mean"]) / np.hypot(
                sem[k], want[f"{who}_sem"]
            )
            assert abs(z) < 4, f"{who} payoff against {name}: z = {z:.2f}"
