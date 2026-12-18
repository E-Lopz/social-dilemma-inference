"""Max-ent opponent types and their EM prior (``sdi/inference/maxent_types.py``)."""

import numpy as np

from sdi.agents import FixedAgent
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.players import make_players
from sdi.inference.history_planner import Planner
from sdi.inference.maxent_types import (
    MaxEntType,
    em_prior,
    game_log_likelihoods,
    grid,
)
from sdi.training.rollout import play

PD = prisoners_dilemma(R=2, S=-1, T=3, P=0)
CC, CD, DC, DD = 1, 2, 3, 4  # our move first
SURE = np.exp(3) / (1 + np.exp(3))


def _coop(kind, state, memory=None):
    memory = kind.start(1) if memory is None else memory
    return kind.intended(memory, np.array([state]))[0, 0]


def test_the_corners_are_the_classic_strategies():
    env = IteratedMatrixGame(PD, n_rounds=5)
    tft = MaxEntType(env, [0, 3, 0, 0])
    assert np.isclose(_coop(tft, START), 0.5)
    assert np.isclose(_coop(tft, CC), SURE) and np.isclose(_coop(tft, DC), 1 - SURE)
    alld = MaxEntType(env, [-3, 0, 0, 0])
    assert np.isclose(_coop(alld, CC), 1 - SURE)
    wsls = MaxEntType(env, [0, 0, 3, 0])
    # its payoff after CC is 2 (stay: C), after CD 3 (stay: D), after DC -1 (shift: D),
    # after DD 0 (shift: C)
    want = [SURE, 1 - SURE, 1 - SURE, SURE]
    assert np.allclose([_coop(wsls, s) for s in (CC, CD, DC, DD)], want)


def test_reputation_counts_our_moves_with_forgetting():
    env = IteratedMatrixGame(PD, n_rounds=5)
    rep = MaxEntType(env, [0, 0, 0, 3], forget=0.9)
    m = rep.update(rep.start(1), np.array([START]), np.array([CC]))
    m = rep.update(m, np.array([CC]), np.array([DC]))  # then we defect
    assert np.allclose(m, [[0.9, 1.9]])
    mu = 1.9 / 3.9
    want = np.exp(3 * (2 * mu - 1)) / (1 + np.exp(3 * (2 * mu - 1)))
    assert np.isclose(_coop(rep, DC, m), want)


def test_game_likelihoods_agree_with_the_filter():
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.05)
    types = grid(env, [-2, 2])
    rollout = play(
        env,
        [FixedAgent(np.full((5, 2), 0.5)), FixedAgent(np.array([[0.3, 0.7]] * 5))],
        3,
        np.random.default_rng(0),
    )
    states = rollout.obs[:, :, 0]
    log_lik = game_log_likelihoods(types, states)
    planner = Planner(
        env,
        types,
        prior=np.full(len(types), 1 / len(types)),
        care=np.zeros(len(types)),
        alpha=0.1,
        depth=1,
    )
    memory = planner.start(3)
    for t in range(states.shape[1] - 1):
        memory = planner.update(memory, states[:, t], states[:, t + 1])
    want = np.exp(log_lik - log_lik.max(axis=1, keepdims=True))
    assert np.allclose(planner.belief(memory), want / want.sum(axis=1, keepdims=True))


def test_em_recovers_a_planted_mix_and_never_lowers_the_likelihood():
    env = IteratedMatrixGame(PD, n_rounds=30, noise=0.025)
    types = grid(env, [-3, 0, 3])
    tft = next(k for k, t in enumerate(types) if list(t.weights) == [0, 3, 0, 0])
    alld = next(k for k, t in enumerate(types) if list(t.weights) == [-3, 0, 0, 0])
    rng = np.random.default_rng(0)
    random = np.full((5, 2), 0.5)
    states = []
    for k, n in ((tft, 140), (alld, 60)):
        ours = types[k].intended(types[k].start(5), np.arange(5))  # from our side
        table = np.empty_like(ours)
        table[env.observe(np.arange(5), 1)] = ours  # from its own side
        states.append(
            play(env, [FixedAgent(random), FixedAgent(table)], n, rng).obs[:, :, 0]
        )
    w, history = em_prior(game_log_likelihoods(types, np.concatenate(states)))
    assert np.all(np.diff(history) >= -1e-9)
    # Against a random partner mu stays near 1/2, so the reputation weight can't be told
    # apart: count each corner with any reputation weight.
    weights = np.array([t.weights for t in types])

    def mass(k):
        return w[(weights[:, :3] == weights[k, :3]).all(axis=1)].sum()

    assert abs(mass(tft) - 0.7) < 0.05 and abs(mass(alld) - 0.3) < 0.05


def test_the_player_learns_its_prior_from_listed_players():
    env = IteratedMatrixGame(PD, n_rounds=10, noise=0.0)
    config = {
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
        "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
        "Me": {
            "kind": "maxent_planner",
            "values": [-3, 3],
            "min_noise": 0.025,
            "alpha": 0.1,
            "depth": 2,
            "learn_from": ["TFT", "AllD"],
            "n_games": 10,
        },
    }
    me = make_players(env, config)[-1]
    rollout = play(
        env,
        [me.make(), FixedAgent(np.array([[0, 1]] * 5))],
        20,
        np.random.default_rng(0),
    )
    assert (rollout.actions[:, 3:, 0] == 1).mean() > 0.8  # it defects against AllD


def test_map_em_keeps_unseen_types_at_their_pseudo_count_share():
    # two games, both explained by type 0 only; type 2 is never possible
    log_lik = np.log(np.array([[1.0, 1e-9, 1e-300], [1.0, 1e-9, 1e-300]]))
    w, history = em_prior(log_lik, pseudo_count=1.0)
    assert np.allclose(w, [(2 + 1) / 5, 1 / 5, 1 / 5], atol=1e-6)
    assert np.all(np.diff(history) >= -1e-9)
