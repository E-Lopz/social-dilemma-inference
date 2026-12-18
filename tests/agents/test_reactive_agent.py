"""The reactive agent (sdi/agents/reactive_agent.py): its changepoint filter against
brute force, its backup against soft_backup, and how it plays."""

import itertools

import numpy as np
import pytest

from sdi.agents import ALLC, ALLD, TFT, FixedAgent
from sdi.agents.reactive_agent import (
    ARCHETYPES,
    ReactiveAgent,
    ReactiveModel,
    beta_grid,
    plan_against_table,
)
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.inference.soft_bellman import soft_backup
from sdi.training.rollout import play

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
MEANS = np.array([[0.9, 0.2, 0.7], [0.5, 0.5, 0.5]])
STRENGTHS = np.array([3.0, 0.0])
WEIGHTS = np.array([0.6, 0.4])


def model(hazard):
    return ReactiveModel(
        3,
        archetypes=MEANS,
        strengths=STRENGTHS,
        weights=WEIGHTS,
        hazard=hazard,
        max_run=6,
        n_grid=7,
    )


def brute_force(m, contexts, liks, hazard):
    """Posterior mean table by listing every way to cut the moves into segments."""
    priors = np.stack(
        [beta_grid(m.grid, mean, n) for mean, n in zip(MEANS, STRENGTHS, strict=True)]
    )

    def z_and_mean(segment):
        lik = np.ones((3, len(m.grid)))
        for i in segment:
            lik[contexts[i]] *= liks[i]
        per = (priors * lik).sum(axis=2)  # [k, s]
        zk = WEIGHTS * per.prod(axis=1)
        post_k = zk / zk.sum()
        mean = (priors * lik * m.grid).sum(axis=2) / per
        return zk.sum(), post_k @ mean

    n = len(contexts)
    total, table = 0.0, np.zeros(3)
    for cuts in itertools.product([0, 1], repeat=n):
        weight = np.prod([hazard if c else 1 - hazard for c in cuts])
        starts = [i for i in range(n) if cuts[i]] or [0]
        bounds = sorted(set([0, *starts]))
        segments = [range(a, b) for a, b in zip(bounds, [*bounds[1:], n], strict=True)]
        for segment in segments:
            weight *= z_and_mean(segment)[0]
        total += weight
        table += weight * z_and_mean(segments[-1])[1]
    return table / total


@pytest.mark.parametrize("hazard", [0.0, 0.2])
def test_filter_matches_brute_force(hazard):
    m = model(hazard)
    rng = np.random.default_rng(0)
    contexts = rng.integers(0, 3, size=5)
    liks = rng.uniform(0.05, 1.0, size=(5, len(m.grid)))
    memory = m.start(1)
    for t in range(5):
        memory = m.update(memory, contexts[t : t + 1], liks[t][None])
        expected = brute_force(m, contexts[: t + 1], liks[: t + 1], hazard)
        assert np.allclose(m.mean_table(memory)[0], expected)
        assert np.isclose(m.run_lengths(memory).sum(), 1.0)


def test_backup_matches_soft_backup():
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.05)
    rng = np.random.default_rng(1)
    table = rng.uniform(size=(1, env.n_states))  # P(C | s), our view
    theirs = env.observe(np.arange(env.n_states), 1)
    opponent = np.zeros((env.n_states, 2))
    opponent[theirs, 0] = table[0]
    opponent[theirs, 1] = 1 - table[0]
    exact = soft_backup(env, opponent, alpha=0.3, method="variational")
    for t in range(env.n_rounds):
        for s in range(env.n_states):
            ours = plan_against_table(env, table, t, np.array([s]), alpha=0.3)
            assert np.allclose(ours[0], exact.policy[t, s])


def agent(hazard=0.02, n_rounds=20, noise=0.05):
    env = IteratedMatrixGame(PD, n_rounds=n_rounds, noise=noise)
    return env, ReactiveAgent(env, alpha=0.1, hazard=hazard)


@pytest.mark.parametrize(
    ("table", "cooperates"), [(ALLD, False), (TFT, True), (ALLC, False)]
)
def test_it_learns_how_to_answer(table, cooperates):
    """It defects against AllD and AllC, and cooperates with TFT until near the end."""
    env, me = agent()
    rollout = play(env, [me, FixedAgent(table)], 200, np.random.default_rng(0))
    middle = (rollout.actions[:, 5:15, 0] == 0).mean()
    assert (middle > 0.8) if cooperates else (middle < 0.2)


def test_with_changepoints_it_sees_a_switch_sooner():
    """Against TFT that turns into AllD at round 10, a hazard makes it stop giving
    sooner than with none."""

    class Switch:
        def __init__(self):
            self.a, self.b = FixedAgent(TFT), FixedAgent(ALLD)

        def reset(self, n):
            self.t = 0
            self.a.reset(n)
            self.b.reset(n)

        def act(self, obs, rng):
            self.t += 1
            return (self.a if self.t <= 10 else self.b).act(obs, rng)

    given = []
    for hazard in (0.0, 0.05):
        env, me = agent(hazard=hazard, n_rounds=30)
        rollout = play(env, [me, Switch()], 200, np.random.default_rng(0))
        given.append((rollout.actions[:, 10:20, 0] == 0).mean())
    assert given[1] < given[0]


def test_with_a_flat_prior_it_opens_by_defecting():
    """With the four archetypes equally likely, the mean table hardly reacts to us
    (cooperation 0.56 after our C, 0.44 after our D), so it defects first. With most
    weight on reciprocators, and archetypes sure of their tables, it cooperates."""
    env = IteratedMatrixGame(PD, n_rounds=49, noise=0.025)
    sharp = {"reciprocal": 20.0, "nice": 20.0, "nasty": 20.0, "unknown": 0.0}
    opens = []
    for kwargs in ({}, {"weights": [0.7, 0.1, 0.1, 0.1], "strengths": sharp}):
        me = ReactiveAgent(env, alpha=0.1, hazard=0.0, **kwargs)
        me.reset(1)
        table = me.model.mean_table(me._memory)
        opens.append(plan_against_table(env, table, 0, np.array([0]), 0.1)[0, 0])
    assert opens[0] < 0.05 < 0.9 < opens[1]


def test_reciprocal_archetype_is_tft_seen_from_our_side():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.05)
    theirs = env.observe(np.arange(env.n_states), 1)
    assert TFT[theirs, 0].tolist() == ARCHETYPES["reciprocal"]


@pytest.mark.parametrize("seat", [0, 1])
def test_coin_version_keeps_its_coins_from_always_defect(seat):
    from sdi.agents.coin_baselines import always_defect
    from sdi.envs import CoinGame
    from sdi.evaluation.players import make_players

    game = CoinGame(3, 3, n_rounds=30, penalty=2, noise=0.0)
    config = {
        "R": {"kind": "reactive", "alpha": 0.02, "hazard": 0.0, "min_noise": 0.025}
    }
    me = make_players(game, config)[0].make()
    agents = [me, FixedAgent(always_defect(game))]
    if seat:
        agents.reverse()
    play(game, agents, 100, np.random.default_rng(0))
    table = me.inner.model.mean_table(me.inner._memory)
    # Both end up defecting, so DD is where it learns: it expects defection there.
    # Contexts it never visits keep their prior.
    assert table[:, 4].mean() < 0.1
    nasty = me.inner.archetype_names.index("nasty")
    assert me.inner.model.archetypes(me.inner._memory)[:, nasty].mean() > 0.6
