"""The planner's newer options: hazard inside the plan, a prior learned by EM, and
max-ent catch-all types."""

import numpy as np

from sdi.agents import ALLD, TFT
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.players import make_players
from sdi.inference.forward_filter import filter_step
from sdi.inference.history_planner import grow_tree
from sdi.inference.opponent_types import TableType

PD = prisoners_dilemma(R=2, S=-1, T=3, P=0)
FIELD = {
    "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
    "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
}
PLANNER = {
    "kind": "history_planner",
    "prior": 0.5,
    "min_noise": 0.025,
    "knows": ["TFT", "AllD"],
    "alpha": 0.1,
    "care": 1,
    "depth": 2,
}


def test_the_tree_mixes_its_beliefs_with_the_prior():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.05)
    types = [TableType(env, TFT), TableType(env, ALLD)]
    log_prior = np.log([0.5, 0.5])
    log_belief = np.log([[0.9, 0.1]])
    memories = [k.start(1) for k in types]
    tree = grow_tree(
        env,
        types,
        log_belief,
        memories,
        np.array([START]),
        2,
        hazard=0.1,
        log_prior=log_prior,
    )
    said = tree[0].said  # [game, type, x]
    for nxt in range(1, 5):
        bayes = np.exp(filter_step(log_belief, said[:, :, (nxt - 1) % 2]))
        want = 0.9 * bayes + 0.1 * 0.5
        assert np.allclose(tree[1].belief[nxt - 1], want[0])


def test_em_learns_the_prior_over_our_types():
    env = IteratedMatrixGame(PD, n_rounds=20, noise=0.0)
    me = {**PLANNER, "learn_from": ["TFT", "AllD"], "n_games": 30}
    player = make_players(env, {**FIELD, "Me": me})[-1]
    planner = player.make().planner
    prior = np.exp(planner._log_prior)  # [ToM, TFT, AllD]
    assert prior[0] < 0.05
    assert abs(prior[1] - 0.5) < 0.1 and abs(prior[2] - 0.5) < 0.1


def test_catch_all_adds_max_ent_types_with_their_share():
    env = IteratedMatrixGame(PD, n_rounds=20, noise=0.0)
    me = {**PLANNER, "catch_all": [-3, 3], "catch_all_mass": 0.1}
    planner = make_players(env, {**FIELD, "Me": me})[-1].make().planner
    prior = np.exp(planner._log_prior)
    assert len(planner.types) == 3 + 16
    assert np.isclose(prior[3:].sum(), 0.1) and np.isclose(prior[0], 0.45)


def test_unknown_table_learns_each_row_and_forgets():
    from sdi.inference.opponent_types import UnknownTableType

    env = IteratedMatrixGame(PD, n_rounds=5)
    kind = UnknownTableType(env, forget=0.5)
    m = kind.start(1)
    cc, dc = np.array([1]), np.array([3])  # our move first
    m = kind.update(m, cc, np.array([1]))  # after CC it cooperated
    m = kind.update(m, cc, np.array([1]))
    # counts after CC: C = 0.5 * 1 + 1 = 1.5; rows never seen stay at the prior
    assert np.allclose(kind.predict(m, cc), [[(1.5 + 0.5) / (1.5 + 1), 0.5 / 2.5]])
    assert np.allclose(kind.predict(m, dc), [[0.5, 0.5]])


def test_unknown_table_option_adds_the_type():
    env = IteratedMatrixGame(PD, n_rounds=20, noise=0.0)
    me = {**PLANNER, "unknown_table": 0.1, "hazard": 0.02}
    planner = make_players(env, {**FIELD, "Me": me})[-1].make().planner
    prior = np.exp(planner._log_prior)
    assert type(planner.types[-1]).__name__ == "UnknownTableType"
    assert np.isclose(prior[-1], 0.1) and planner.types[-1].forget == 0.98
