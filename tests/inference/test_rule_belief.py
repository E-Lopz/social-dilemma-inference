"""Tests of the belief over learning rules (sdi.inference.rule_belief)."""

import numpy as np
import pytest

from sdi.agents.learners import (
    FictitiousPlayLearner,
    KLNaturalLearner,
    QLearner,
    ReinforceTableLearner,
)
from sdi.agents.learning_aware import MaxEntLearner
from sdi.inference.history_tree import HistoryTree
from sdi.inference.learning_opponent import delta_features, learner_update
from sdi.inference.maxent_opponent import (
    FEATURES,
    FeatureConfig,
    feature_table,
    game_log_likelihoods,
)
from sdi.inference.rule_belief import (
    Game,
    build_rule_belief,
    replay_game,
)

OWN = np.array([[2.0, -1.0], [3.0, 0.0]])
PAY = np.stack([OWN, OWN.T])
T, NOISE = 6, 0.05
TREE = HistoryTree(T)
PHI = feature_table(TREE, PAY, FeatureConfig(1.0, 0.0))
GAME = Game(PAY, T, NOISE, TREE, delta_features(PHI))
P0 = [0.8, 0.8, 0.2, 0.8, 0.2]


def single(family: str, spec: dict, p0=P0):
    cfg = {"rule_belief": {"starts": {"s": p0}, family: spec}}
    return build_rule_belief(cfg, GAME)


def random_games(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(4, size=(n, T), p=[0.4, 0.2, 0.2, 0.2])


def scalar_cases():
    return [
        (
            "fictitious_play",
            {"kappa": 2.0, "tau": 0.5},
            lambda: FictitiousPlayLearner(PAY, np.array(P0), 2.0, 0.5, NOISE, T),
            ("counts", "counts"),
        ),
        (
            "reinforce_table",
            {"eta": 0.1, "v_lr": 0.3, "clip": 6.0},
            lambda: ReinforceTableLearner(PAY, np.array(P0), 0.1, 0.3, 6.0),
            ("logits", "logits"),
        ),
        (
            "kl_natural",
            {"eta": 0.3, "v_lr": 0.3, "clip": 6.0, "p_min": 0.02},
            lambda: KLNaturalLearner(PAY, np.array(P0), 0.3, 0.3, 6.0, 0.02),
            ("logits", "logits"),
        ),
        (
            "q_learning",
            {"alpha_q": 0.1, "tau": 1.0, "gamma": 0.9},
            lambda: QLearner(PAY, np.array(P0), 0.1, 0.9, 1.0),
            ("q", "q"),
        ),
    ]


@pytest.mark.parametrize("family,spec,make,attrs", scalar_cases())
def test_true_hypothesis_tracks_the_learner_exactly(family, spec, make, attrs):
    """The replayed state of the hypothesis equals the scalar learner's internal state after
    every game, and its log-likelihood equals the sum of log executed-move probabilities."""
    belief = single(family, spec)
    fam, st = belief.families[0], belief.states[0]
    lrn, rng = make(), np.random.default_rng(1)
    for joints in random_games(8):
        lrn.begin_game()
        logp = 0.0
        for t in range(T):
            lrn.act(joints[:t], rng)
            pe = (1 - NOISE) * lrn.last_p + NOISE * (1 - lrn.last_p)
            logp += np.log(pe if joints[t] & 1 == 0 else 1 - pe)
        lrn.end_game(joints)
        ll = replay_game(fam, st, joints)
        assert ll[0] == pytest.approx(logp, abs=1e-9)
        assert np.allclose(st[attrs[0]][0], getattr(lrn, attrs[1]), atol=1e-9)
    if family == "reinforce_table":
        assert np.allclose(st["v"][0], lrn.v)
    if family == "kl_natural":
        assert np.allclose(st["base"][0], lrn.base)


def test_maxent_family_matches_learning_opponent():
    lam0 = np.array([0.0, 1.0, 2.0, 0.0, 1.0])
    cfg = {
        "rule_belief": {
            "starts": {},
            "maxent": {
                "grid": {f: [float(v)] for f, v in zip(FEATURES, lam0, strict=False)},
                "eta": [0.1],
                "clip": 6.0,
            },
        }
    }
    belief = build_rule_belief(cfg, GAME)
    fam, st = belief.families[0], belief.states[0]
    lrn = MaxEntLearner(TREE, PHI, PAY, lam0, 0.1, 6.0)
    lam = lam0[None].copy()
    for joints in random_games(5, seed=3):
        ll_ref = game_log_likelihoods(TREE, PHI, lam, joints[None], NOISE)[0, 0]
        assert replay_game(fam, st, joints)[0] == pytest.approx(ll_ref)
        lrn.end_game(joints)
        lam = learner_update(TREE, GAME.dphi, lam, np.array([0.1]), joints, PAY, 6.0)
        assert np.allclose(st["lam"][0], lrn.lam) and np.allclose(lam[0], lrn.lam)


def test_zero_learning_rate_is_a_static_filter():
    """With eta = 0 the state never moves and the posterior is the product of static
    likelihoods, hypothesis by hypothesis."""
    tables = {"a": [0.9] * 5, "b": [0.5] * 5, "c": [0.1] * 5}
    cfg = {
        "rule_belief": {
            "starts": tables,
            "reinforce_table": {"eta": [0.0], "v_lr": 0.3, "clip": 20.0},
        }
    }
    belief = build_rule_belief(cfg, GAME)
    games = random_games(6, seed=5)
    expect = np.zeros(3)
    for joints in games:
        belief.observe(joints)
        for i, p in enumerate((0.9, 0.5, 0.1)):
            pe = (1 - NOISE) * p + NOISE * (1 - p)
            expect[i] += np.sum(np.log(np.where(joints & 1 == 0, pe, 1 - pe)))
    post = np.exp(belief.log_w[0])
    ref = np.exp(expect - expect.max())
    assert np.allclose(post, ref / ref.sum())
    start = np.log([0.9 / 0.1, 1.0, 0.1 / 0.9])
    gap = belief.states[0]["logits"][:, 0, 0] - belief.states[0]["logits"][:, 0, 1]
    assert np.allclose(gap, start)


def test_posterior_concentrates_on_the_true_family():
    """Simulated matches against a fixed memory-1 partner: the posterior mass of the true
    family is the largest after 20 games, for the three non-max-ent families."""
    cfg = {
        "rule_belief": {
            "starts": {"d": [0.2] * 5, "r": P0, "c": [0.8] * 5},
            "fictitious_play": {"kappa": [2.0], "tau": [0.5]},
            "reinforce_table": {"eta": [0.1], "v_lr": 0.3, "clip": 6.0},
            "kl_natural": {"eta": [0.3], "v_lr": 0.3, "clip": 6.0, "p_min": 0.02},
            "q_learning": {"alpha_q": [0.1], "tau": [1.0], "gamma": 0.9},
        }
    }
    from sdi.agents.fixed import TFT
    from sdi.evaluation.learning_match import MemoryOnePlayer, play_match

    truth = {
        "fictitious_play": lambda: FictitiousPlayLearner(
            PAY, np.array(P0), 2.0, 0.5, NOISE, T
        ),
        "q_learning": lambda: QLearner(PAY, np.array(P0), 0.1, 0.9, 1.0),
        "kl_natural": lambda: KLNaturalLearner(PAY, np.array(P0), 0.3, 0.3, 6.0),
    }
    for name, make in truth.items():
        belief = build_rule_belief(cfg, GAME)
        joints = play_match(
            MemoryOnePlayer(TFT, 0), make(), PAY, T, 20, NOISE, np.random.default_rng(0)
        )
        for g in joints:
            belief.observe(g)
        post = belief.family_posterior()
        assert max(post, key=post.get) == name, (name, post)


def test_pruning_keeps_alive_hypotheses_consistent():
    cfg = {
        "rule_belief": {
            "starts": {"d": [0.1] * 5, "c": [0.9] * 5},
            "reinforce_table": {"eta": [0.0, 0.1], "v_lr": 0.3, "clip": 6.0},
            "q_learning": {"alpha_q": [0.1], "tau": [1.0], "gamma": 0.9},
        }
    }
    belief = build_rule_belief(cfg, GAME)
    n0 = belief.n_hypotheses
    always_c = np.full((12, T), 0, dtype=np.int64)  # both cooperate always
    for g in always_c:
        belief.observe(g, prune=3.0)
    assert belief.n_hypotheses < n0
    assert np.isclose(np.logaddexp.reduce(np.concatenate(belief.log_w)), 0.0)
    for fam, st, w in zip(belief.families, belief.states, belief.log_w, strict=False):
        assert all(v.shape[0] == fam.n == w.size for v in st.values())
    sel = belief.select(5, np.random.default_rng(0), "sample")
    assert np.isclose(sum(w.sum() for _, _, w in sel), 1.0)
    top = belief.select(2, None, "top")
    assert sum(len(i) for _, i, _ in top) == 2
