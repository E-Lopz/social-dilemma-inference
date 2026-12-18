"""The history planner on the Coin Game (sdi/agents/coin_planner.py), and the pieces it
adds: the coin reciprocator as a type and updates from evidence about moves."""

import numpy as np
import pytest

from sdi.agents import ALLC, ALLD, FixedAgent
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator, behaviour_payoffs
from sdi.agents.coin_baselines import always_defect, uniform_random
from sdi.agents.coin_planner import CoinPlannerAgent, read_behaviours
from sdi.agents.tom_type import CoinReciprocatorType
from sdi.envs import START, CoinGame, IteratedMatrixGame, MatrixGame
from sdi.evaluation.players import make_players
from sdi.inference.history_planner import Planner
from sdi.inference.opponent_types import StrangerType, TableType
from sdi.training.rollout import play

NOISE = 0.025


def board(noise=0.0, n_rounds=20):
    return CoinGame(3, 3, n_rounds=n_rounds, penalty=2, noise=noise)


def behaviour_game(game, noise=NOISE):
    a = behaviour_payoffs(game)
    stage = MatrixGame(payoffs=np.stack([a, a.T]), action_names=("C", "D"))
    return IteratedMatrixGame(stage, game.n_rounds, noise), a


def planner(game, alpha=0.02, depth=2, prior=0.5):
    env, a = behaviour_game(game)
    types = [CoinReciprocatorType(env, a, prior), TableType(env, ALLC)]
    types.append(TableType(env, ALLD))
    return Planner(
        env,
        types,
        prior=np.array([prior, (1 - prior) / 2, (1 - prior) / 2]),
        care=np.array([1.0, 0.0, 0.0]),
        alpha=alpha,
        depth=depth,
    )


def test_the_type_keeps_the_same_evidence_as_the_tom_agent():
    """Seen from either seat, the type's memory is the agent's own, and it predicts the
    agent's behaviour, step by step, in games against a random mover."""
    game = board(noise=0.1)
    env, a = behaviour_game(game)
    kind = CoinReciprocatorType(env, a, prior=0.5)
    tom = CoinGameReciprocator(game, prior=0.5, noise=NOISE)
    reader = CoinPlannerAgent(game, planner(game), noise=NOISE)
    other = FixedAgent(uniform_random(game))
    rng = np.random.default_rng(0)
    obs = game.reset(seed=rng, batch_size=64)
    tom.reset(64)
    other.reset(64)
    memory, last = kind.start(64), None
    for _ in range(game.n_rounds):
        ours = obs[:, 1]  # we sit in seat 1, the ToM agent in seat 0
        if last is not None:
            memory = kind.update_soft(memory, None, None, reader.evidence(last, ours))
        last = ours
        actions = np.stack([tom.act(obs[:, 0], rng), other.act(ours, rng)], axis=1)
        # The agent's evidence about (itself, us) is ours about (us, itself).
        assert np.allclose(memory, tom._log_lik[:, ::-1])
        q = np.stack([kind._intends(memory)[:, 1, 0, 0], tom.equilibrium()[:, 0]])
        assert np.array_equal(q[0], q[1])
        obs = game.step(actions)[0]


def test_evidence_says_nothing_when_the_coin_is_ones_own():
    game = board()
    agent = CoinPlannerAgent(game, planner(game), noise=NOISE)
    rng = np.random.default_rng(1)
    obs = game.reset(seed=rng, batch_size=200)
    after = game.step(rng.integers(0, 4, size=(200, 2)))[0]
    evidence = agent.evidence(obs[:, 0], after[:, 0])
    owner = game.unpack(obs[:, 0])[3]  # 0: mine, from seat 0's side
    # Each player's behaviours differ only when the coin is its partner's.
    mine, theirs = evidence[owner == 0], evidence[owner == 1]
    assert np.allclose(mine[:, 0, 0], mine[:, 0, 1])
    assert np.allclose(theirs[:, 1, 0], theirs[:, 1, 1])
    assert not np.allclose(theirs[:, 0, 0], theirs[:, 0, 1])


def test_soft_filter_is_bayes_rule():
    game = board()
    p = planner(game)
    memory = p.start(3)
    state = np.full(3, START)
    evidence = np.array([[[1, 1], [0.9, 0.1]], [[1, 1], [0.2, 0.6]], [[1, 1], [1, 1]]])
    new = p.update_soft(memory, state, np.full(3, 1), evidence)
    memories = p._split(memory)[2]
    said = np.stack(
        [k.predict(m, state) for k, m in zip(p.types, memories, strict=True)], axis=1
    )
    said = np.einsum("gkx,gx->gk", said, evidence[:, 1])
    prior = np.array([0.5, 0.25, 0.25])
    expected = prior * said / (prior * said).sum(axis=1, keepdims=True)
    assert np.allclose(p.belief(new), expected)
    assert np.allclose(p.belief(new)[2], prior)  # no evidence, no change


def test_stranger_counts_only_clear_evidence():
    env, _ = behaviour_game(board())
    kind = StrangerType(env)
    memory = kind.start(3)
    evidence = np.array([[[1, 1], [0.9, 0.1]], [[1, 1], [0.4, 0.6]], [[1, 1], [1, 1]]])
    memory = kind.update_soft(memory, np.full(3, START), np.full(3, 1), evidence)
    assert memory.reshape(3, 2).tolist() == [[1, 0], [0, 0], [0, 0]]


def test_it_learns_to_keep_its_coins_from_always_defect():
    game = board(n_rounds=30)
    me = CoinPlannerAgent(game, planner(game), noise=NOISE)
    rollout = play(
        game, [me, FixedAgent(always_defect(game))], 100, np.random.default_rng(0)
    )
    assert me.planner.belief(me._memory)[:, 2].mean() > 0.99
    late, early = rollout.rewards[:, 20:, 0].mean(), rollout.rewards[:, :5, 0].mean()
    assert late > early


@pytest.mark.parametrize("seat", [0, 1])
def test_it_cooperates_with_the_tom_agent_in_either_seat(seat):
    game = board(n_rounds=30)
    agents = [
        CoinPlannerAgent(game, planner(game), noise=NOISE),
        CoinGameReciprocator(game, prior=0.5, noise=NOISE),
    ]
    if seat:
        agents.reverse()
    rollout = play(game, agents, 100, np.random.default_rng(0))
    assert np.allclose(rollout.rewards.mean(axis=(0, 1)), [0.35, 0.35], atol=0.05)


def test_coin_planner_player_is_built_from_the_config():
    game = board()
    planner_settings = {
        "kind": "history_planner",
        "prior": 0.5,
        "min_noise": NOISE,
        "alpha": 0.02,
        "care": 1,
        "depth": 2,
    }
    config = {
        "Plain": planner_settings,
        "Robust": {
            **planner_settings,
            "partner_priors": [0.5, 0.2],
            "stranger": 0.1,
            "if_returned": True,
        },
    }
    players = {p.name: p for p in make_players(game, config)}
    plain, robust = players["Plain"].make(), players["Robust"].make()
    assert isinstance(plain, CoinPlannerAgent)
    assert plain.noise == NOISE and plain.planner.env.noise == NOISE
    assert robust.planner.belief(robust.planner.start(1))[0] == pytest.approx(
        [0.225, 0.225, 0.225, 0.225, 0.1]
    )
    with pytest.raises(ValueError, match="no knows"):
        make_players(game, {"Bad": {**planner_settings, "knows": ["AllC"]}})


def test_reading_a_recorded_game_matches_the_agent():
    game = board(noise=0.05)
    agent = CoinPlannerAgent(game, planner(game), noise=NOISE)
    rollout = play(
        game,
        [FixedAgent(uniform_random(game)), FixedAgent(always_defect(game))],
        4,
        np.random.default_rng(0),
    )
    obs = rollout.obs[:, :, 0]
    states, evidence = read_behaviours(game, NOISE, obs)
    for t in range(obs.shape[1] - 1):
        assert np.allclose(evidence[:, t], agent.evidence(obs[:, t], obs[:, t + 1]))
    assert np.all(states[:, 0] == START)


def test_em_learns_the_coin_prior_from_recorded_games():
    game = board(n_rounds=30)
    config = {
        "Always Cooperate": {"kind": "coin_baseline", "strategy": "always_cooperate"},
        "Always Defect": {"kind": "coin_baseline", "strategy": "always_defect"},
        "Me": {
            "kind": "history_planner",
            "prior": 0.5,
            "min_noise": NOISE,
            "alpha": 0.02,
            "care": 1,
            "depth": 2,
            "stranger": 0.01,
            "learn_from": ["Always Cooperate", "Always Defect"],
            "n_games": 20,
        },
    }
    me = make_players(game, config)[-1].make()
    prior = me.planner.belief(me.planner.start(1))[0]  # [ToM, AllC, AllD, stranger]
    assert prior[1] > 0.35 and prior[2] > 0.35 and prior[0] < 0.15
