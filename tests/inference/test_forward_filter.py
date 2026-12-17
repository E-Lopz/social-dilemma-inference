"""Tests for the forward filter over opponent types on the iterated PD.

The ground truth never calls the module under test. It enumerates every way a short
game can go, with the opponent's hidden moves written out, from ``env.transitions``,
``env.observe`` and the type tables:

    p(theta, b_0..b_{n-1}, s_1..s_n | a_0..a_{n-1})
        = prior(theta) prod_t pi_theta(b_t | o1(s_t)) P(s_{t+1} | s_t, a_t, b_t)

and gets the belief by Bayes' rule on those numbers.
"""

import itertools

import numpy as np
import pytest

from sdi.agents.bayesian_tom import ReciprocatorBeliefs
from sdi.agents.fixed import ALLC, ALLD, GRIM, TFT, WSLS, gtft
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.forward_filter import (
    factored_filter_step,
    filter_step,
    forward_filter,
    log_prior,
    mean_table,
    row_likelihood,
    type_likelihood,
)

PD = prisoners_dilemma(R=-1.0, S=-3.0, T=0.0, P=-2.0)
TYPES = {"ALLC": ALLC, "ALLD": ALLD, "TFT": TFT, "WSLS": WSLS, "GTFT03": gtft(0.3)}
TABLES = np.array(list(TYPES.values()))
PRIOR = np.array([0.1, 0.3, 0.2, 0.15, 0.25])


def brute_force_beliefs(env, tables, prior, states, actions):
    """p(theta | s_0..s_n, a_0..a_{n-1}), summing over the opponent's hidden moves."""
    o1 = env.observe(np.arange(env.n_states), 1)
    n = len(actions)
    joint = np.zeros(len(tables))
    for k, table in enumerate(tables):
        for moves in itertools.product(range(env.n_actions), repeat=n):
            p = prior[k]
            for t, b in enumerate(moves):
                s, a, nxt = states[t], actions[t], states[t + 1]
                p *= table[o1[s], b] * env.transitions[s, a, b, nxt]
            joint[k] += p
    return joint / joint.sum()


def histories(env, n):
    """Every (states, actions) of n rounds from START; states 1.. are joint actions."""
    for actions in itertools.product(range(env.n_actions), repeat=n):
        for later in itertools.product(range(1, env.n_states), repeat=n):
            yield (START, *later), actions


@pytest.mark.parametrize("noise", [0.05, 0.3])
def test_matches_brute_force_on_every_history(noise):
    env = IteratedMatrixGame(PD, n_rounds=3, noise=noise)
    for states, actions in histories(env, 3):
        beliefs = forward_filter(env, TABLES, states, actions, PRIOR)
        assert beliefs[0] == pytest.approx(PRIOR)
        for n in range(1, 4):
            expected = brute_force_beliefs(
                env, TABLES, PRIOR, states[: n + 1], actions[:n]
            )
            assert beliefs[n] == pytest.approx(expected, abs=1e-12)


def test_likelihood_is_a_distribution_over_next_states():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    likelihood = type_likelihood(env, TABLES)
    assert likelihood.shape == (5, 5, 2, 5)
    assert likelihood.sum(axis=-1) == pytest.approx(np.ones((5, 5, 2)))


def test_our_own_actions_do_not_change_the_belief():
    """In the IPD our action only decides our half of the next state, the same way
    for every type, so it cancels when the belief is normalised."""
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    states = (START, 2, 4, 1)
    reference = forward_filter(env, TABLES, states, (0, 0, 0), PRIOR)
    for actions in itertools.product(range(2), repeat=3):
        assert forward_filter(env, TABLES, states, actions, PRIOR) == pytest.approx(
            reference
        )


def test_agrees_with_the_bayesian_tom_beliefs_on_fixed_strategies():
    """``ReciprocatorBeliefs`` (checked against the ToM reference code) has the same
    fixed strategies plus a reciprocator. Leaving that type out and renormalising must
    give our beliefs: both multiply the same likelihood per strategy."""
    noise, n_rounds, batch = 0.1, 12, 50
    env = IteratedMatrixGame(PD, n_rounds=n_rounds, noise=noise)
    tom = ReciprocatorBeliefs(TYPES, benefit=3.0, cost=1.0, noise=noise, prior=0.5)
    tom.reset(batch)
    rng = np.random.default_rng(0)
    executed = rng.integers(0, 2, size=(n_rounds, batch, 2))
    states = np.full((n_rounds + 1, batch), START)
    for t in range(n_rounds):
        tom.update(executed[t])
        states[t + 1] = 1 + executed[t, :, 0] * 2 + executed[t, :, 1]
    theirs = tom.beliefs[:, 1, 1:]  # about player 1, without the reciprocator
    theirs = theirs / theirs.sum(axis=1, keepdims=True)
    for g in range(batch):
        ours = forward_filter(env, TABLES, states[:, g], executed[:, g, 0])
        assert ours[-1] == pytest.approx(theirs[g], abs=1e-10)


def test_without_noise_one_move_rules_a_type_out():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.0)
    tables = np.array([ALLC, ALLD, TFT, GRIM])
    # We defect, the opponent cooperates (state DC = 3), then it defects (DD = 4).
    beliefs = forward_filter(env, tables, (START, 3, 4), (1, 1))
    assert beliefs[1] == pytest.approx([1 / 3, 0, 1 / 3, 1 / 3])
    assert beliefs[2] == pytest.approx([0, 0, 0.5, 0.5])


def test_an_observation_no_type_explains_is_an_error():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.0)
    with pytest.raises(ValueError, match="impossible under every type"):
        forward_filter(env, np.array([ALLC]), (START, 2), (0,))  # it defected


def test_a_type_with_no_prior_never_comes_back():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    prior = np.array([0.0, 0.5, 0.5, 0.0, 0.0])
    beliefs = forward_filter(env, TABLES, (START, 1, 1, 1), (0, 0, 0), prior)
    assert np.all(beliefs[:, [0, 3, 4]] == 0)
    assert beliefs.sum(axis=1) == pytest.approx(np.ones(4))


def test_filter_step_works_on_batches():
    log_belief = np.log(np.array([[0.5, 0.5], [0.2, 0.8]]))
    likelihood = np.array([[0.9, 0.1], [0.5, 0.5]])
    out = np.exp(filter_step(log_belief, likelihood))
    assert out == pytest.approx(np.array([[0.9, 0.1], [0.2, 0.8]]))


def test_bad_inputs_are_rejected():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    with pytest.raises(ValueError, match="types must have shape"):
        type_likelihood(env, ALLC)
    with pytest.raises(ValueError, match="distribution"):
        type_likelihood(env, np.array([ALLC * 2]))
    with pytest.raises(ValueError, match="prior must have shape"):
        log_prior(np.array([1.0]), 2)
    with pytest.raises(ValueError, match="prior must be a distribution"):
        log_prior(np.array([0.7, 0.7]), 2)
    with pytest.raises(ValueError, match="states of shape"):
        forward_filter(env, TABLES, (START, 1), (0, 0))


# --- one belief per row of the opponent's table -----------------------------------------

ROWS = np.array([[0.0, 1.0], [0.3, 0.7], [1.0, 0.0]])  # candidates for P(C), P(D)
ROW_PRIOR = np.array(  # one prior per observation, all different
    [
        [0.2, 0.5, 0.3],
        [0.6, 0.1, 0.3],
        [1 / 3, 1 / 3, 1 / 3],
        [0.1, 0.1, 0.8],
        [0.5, 0.25, 0.25],
    ]
)


def factored_beliefs(env, rows, row_prior, states, actions):
    """Run ``factored_filter_step`` over one game; ``b[t, o, g]``."""
    likelihood = row_likelihood(env, rows)
    log_belief = np.log(row_prior)[None]
    out = [np.exp(log_belief[0])]
    for t, a in enumerate(actions):
        seen = env.observe(np.array([states[t]]), 1)
        step = likelihood[:, states[t], a, states[t + 1]][None]
        log_belief = factored_filter_step(log_belief, step, seen)
        out.append(np.exp(log_belief[0]))
    return np.array(out)


@pytest.mark.parametrize("noise", [0.05, 0.3])
def test_factored_filter_is_the_filter_on_every_combination_of_rows(noise):
    """All 3^5 tables built from the candidate rows, as one list of types with the
    product prior: its marginal for each row must be the factored belief."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=noise)
    picks = np.array(list(itertools.product(range(3), repeat=5)))  # [type, o]
    tables = ROWS[picks]  # [type, o, b]
    prior = np.prod(ROW_PRIOR[np.arange(5), picks], axis=1)
    rng = np.random.default_rng(0)
    for _ in range(30):
        states = (START, *rng.integers(1, 5, size=4))
        actions = rng.integers(0, 2, size=4)
        full = forward_filter(env, tables, states, actions, prior)  # [t, type]
        ours = factored_beliefs(env, ROWS, ROW_PRIOR, states, actions)
        for o in range(5):
            for g in range(3):
                marginal = full[:, picks[:, o] == g].sum(axis=1)
                assert ours[:, o, g] == pytest.approx(marginal, abs=1e-12)
        # The belief stays a product, so the marginals give back the whole of it.
        product = np.prod(ours[-1][np.arange(5), picks], axis=1)
        assert product == pytest.approx(full[-1], abs=1e-12)


def test_factored_filter_only_touches_the_row_that_was_played():
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    # Player 1 sees CD (state 2) as DC = 3, so only its row 3 can change.
    beliefs = factored_beliefs(env, ROWS, ROW_PRIOR, (START, 2, 1), (0, 0))
    assert beliefs[1][1:] == pytest.approx(ROW_PRIOR[1:])
    assert beliefs[2][[1, 2, 4]] == pytest.approx(ROW_PRIOR[[1, 2, 4]])
    assert not np.allclose(beliefs[1][START], ROW_PRIOR[START])
    assert not np.allclose(beliefs[2][3], ROW_PRIOR[3])


def test_without_noise_the_factored_filter_counts():
    """Uniform prior on a fine grid, no noise: after c cooperations and d defections
    from one row, the expected P(C) is Laplace's (c + 1) / (c + d + 2)."""
    env = IteratedMatrixGame(PD, n_rounds=8, noise=0.0)
    p = np.linspace(0, 1, 2001)
    rows = np.stack([p, 1 - p], axis=1)
    prior = np.full((5, len(p)), 1 / len(p))
    # We always cooperate; it sees CC and cooperates 5 times, then defects once (CD).
    states = (START, 1, 1, 1, 1, 1, 1, 2)
    beliefs = factored_beliefs(env, rows, prior, states, (0,) * 7)
    with np.errstate(divide="ignore"):  # without noise some candidates reach 0
        mean = mean_table(np.log(beliefs[-1]), rows)
    assert mean[START, 0] == pytest.approx(2 / 3, abs=1e-3)  # 1 of 1
    assert mean[1, 0] == pytest.approx(6 / 8, abs=1e-3)  # 5 of 6 after CC
    assert mean[2:, 0] == pytest.approx(0.5, abs=1e-3)  # never seen


def test_mean_table_is_what_the_belief_predicts():
    log_belief = np.log(ROW_PRIOR)[None]
    mean = mean_table(log_belief, ROWS)
    assert mean.shape == (1, 5, 2)
    assert mean.sum(axis=-1) == pytest.approx(np.ones((1, 5)))
    assert mean[0, 0, 0] == pytest.approx(0.5 * 0.3 + 0.3 * 1.0)


def test_bad_rows_are_rejected():
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.1)
    with pytest.raises(ValueError, match="rows must have shape"):
        row_likelihood(env, np.ones((3, 3)) / 3)
    with pytest.raises(ValueError, match="candidate row must be a distribution"):
        row_likelihood(env, np.array([[0.5, 0.6]]))
