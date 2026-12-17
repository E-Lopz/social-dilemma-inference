"""Tests for exact play over histories: against the env's exact returns and its
simulator."""

import numpy as np
import pytest

from sdi.agents.bayesian_tom import BayesianReciprocator, ReciprocatorBeliefs
from sdi.agents.fixed import ALLC, ALLD, TFT, WSLS, FixedAgent, gtft
from sdi.envs import IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.histories import other_side, play_exact, table_policy, tom_policy
from sdi.training.rollout import play

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)


def test_other_side_swaps_every_round():
    assert list(other_side(2, 1)) == [0, 2, 1, 3]
    assert other_side(2, 2)[1 * 4 + 3] == 2 * 4 + 3  # (CD, DD) seen as (DC, DD)


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_tables_match_the_exact_returns_of_the_env(noise):
    env = IteratedMatrixGame(PD, n_rounds=5, noise=noise)
    for a, b in [(TFT, WSLS), (gtft(0.3), ALLD), (ALLC, TFT)]:
        payoffs, _ = play_exact(env, table_policy(env, a), table_policy(env, b))
        assert payoffs.sum(axis=0) == pytest.approx(
            env.expected_returns(a, b), abs=1e-12
        )


def test_tom_matches_the_simulator():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.1)
    tom = BayesianReciprocator(
        ReciprocatorBeliefs(
            {"AllC": ALLC, "AllD": ALLD, "TFT": TFT},
            benefit=3.0,
            cost=1.0,
            noise=0.1,
            prior=0.5,
        )
    )
    exact, _ = play_exact(env, tom_policy(env, tom), table_policy(env, WSLS))
    sampled = play(env, (tom, FixedAgent(WSLS)), 40_000, np.random.default_rng(0))
    returns = sampled.rewards.sum(axis=1)
    error = returns.std(axis=0) / np.sqrt(len(returns))
    assert np.all(np.abs(returns.mean(axis=0) - exact.sum(axis=0)) < 4 * error)
