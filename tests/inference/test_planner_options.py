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


def test_tail_counts_the_last_planned_round_more_and_never_past_the_end():
    from sdi.inference.history_planner import history_tree, plan

    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.05)
    types = [TableType(env, TFT), TableType(env, ALLD)]
    tree = history_tree(env, types, np.array([0.5, 0.5]))
    kwargs = {"alpha": 0.1, "care": np.zeros(2)}
    plain, _ = plan(env, tree, depth=2, **kwargs)
    tailed, _ = plan(env, tree, depth=2, tail=5, **kwargs)
    # in round 0 the plan ends at round 1, with 2 rounds left after it: weight 1 + 2
    assert not np.allclose(plain[0], tailed[0])
    # from round 2 on the plan reaches the game's end, so the tail changes nothing
    assert np.allclose(plain[2], tailed[2]) and np.allclose(plain[3], tailed[3])
    # and a tail of 2 is the same as any larger one in this game
    capped, _ = plan(env, tree, depth=2, tail=2, **kwargs)
    assert np.allclose(capped[0], tailed[0])


def test_the_planner_replans_with_the_tail_as_the_whole_tree_does():
    from sdi.inference.history_planner import Planner, history_tree, plan

    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.05)
    types = [TableType(env, TFT), TableType(env, ALLD)]
    prior, care = np.array([0.5, 0.5]), np.zeros(2)
    tree = history_tree(env, types, prior)
    whole, _ = plan(env, tree, alpha=0.1, care=care, depth=2, tail=3)
    planner = Planner(env, types, prior=prior, care=care, alpha=0.1, depth=2, tail=3)
    memory = planner.start(1)
    assert np.allclose(planner.policy(memory, np.array([START])), whole[0])
    memory = planner.update(memory, np.array([START]), np.array([1]))  # CC, history 0
    assert np.allclose(planner.policy(memory, np.array([1])), whole[1][:1])


def test_centred_pseudo_counts_pull_the_prior_to_the_hand_set_one():
    from sdi.inference.maxent_types import em_prior

    log_lik = np.log(np.array([[1.0, 1e-9, 1e-9]] * 4))  # four games, all of type 0
    centre = np.array([0.2, 0.7, 0.1])
    w, history = em_prior(log_lik, pseudo_count=2.0, centre=centre)
    # c K p0 = 6 pseudo-games shared as the centre says, next to the 4 real ones
    assert np.allclose(w, (np.array([4.0, 0, 0]) + 6 * centre) / 10, atol=1e-6)
    assert np.all(np.diff(history) >= -1e-9)
    far, _ = em_prior(log_lik, pseudo_count=1e6, centre=centre)
    assert np.allclose(far, centre, atol=1e-4)


def test_grim_option_adds_the_type_with_its_share():
    env = IteratedMatrixGame(PD, n_rounds=20, noise=0.0)
    planner = make_players(env, {**FIELD, "Me": {**PLANNER, "grim": 0.2}})[-1].make()
    prior = np.exp(planner.planner._log_prior)
    assert type(planner.planner.types[-1]).__name__ == "GrimType"
    assert np.isclose(prior[-1], 0.2) and np.isclose(prior.sum(), 1.0)


def test_flat_option_makes_every_type_equally_likely():
    env = IteratedMatrixGame(PD, n_rounds=20, noise=0.0)
    planner = make_players(env, {**FIELD, "Me": {**PLANNER, "flat": True}})[-1].make()
    prior = np.exp(planner.planner._log_prior)
    assert np.allclose(prior, 1 / len(planner.planner.types))


def test_assumed_noise_and_rounds_replace_the_games_own():
    env = IteratedMatrixGame(PD, n_rounds=20, noise=0.1)
    me = {**PLANNER, "assumed_noise": 0.01, "assumed_rounds": 50}
    planner = make_players(env, {**FIELD, "Me": me})[-1].make().planner
    assert planner.env.noise == 0.01 and planner.env.n_rounds == 50


def test_care_for_all_puts_the_weight_on_every_type():
    env = IteratedMatrixGame(PD, n_rounds=20, noise=0.0)
    plain = make_players(env, {**FIELD, "Me": PLANNER})[-1].make().planner
    wide = {**PLANNER, "care_for_all": True}
    wide = make_players(env, {**FIELD, "Me": wide})[-1].make().planner
    assert list(plain.care) == [1, 0, 0] and list(wide.care) == [1, 1, 1]
