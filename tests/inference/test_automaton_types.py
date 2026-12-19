"""Tests for the generated automaton types."""

import itertools

import numpy as np
import pytest

from sdi.agents.fixed import ALLC, ALLD, TFT
from sdi.envs import COOPERATE, DEFECT, START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.automaton_types import (
    AutomatonType,
    automaton_types,
    machine_log_likelihoods,
    machines,
    size_prior,
)
from sdi.inference.maxent_types import game_log_likelihoods
from sdi.inference.opponent_types import GrimType, TableType

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)
C, D = COOPERATE, DEFECT
# (out, nxt) of the machines we can name.
NAMED = {
    "allc": ([C], [[0, 0]]),
    "alld": ([D], [[0, 0]]),
    "tft": ([C, D], [[0, 1], [0, 1]]),
    "grim": ([C, D], [[0, 1], [1, 1]]),
}


def _games(n_rounds: int) -> np.ndarray:
    """Every game of ``n_rounds`` rounds, as states from our side."""
    paths = itertools.product(range(1, 5), repeat=n_rounds)
    return np.array([[START, *p] for p in paths])


def _behaviour(out, nxt, length: int) -> tuple:
    """What a machine intends after every sequence of our moves up to ``length``."""
    result = []
    for n in range(length + 1):
        for ours in itertools.product((C, D), repeat=n):
            node = 0
            for x0 in ours:
                node = nxt[node][x0]
            result.append(out[node])
    return tuple(result)


def test_machines_are_all_different_and_none_is_missing():
    """Brute force: every labelled machine of up to 2 nodes has its behaviour in the
    list exactly once (compared on our move sequences up to length 6)."""
    outs, nexts = machines(2)
    kept = [_behaviour(o, n, 6) for o, n in zip(outs, nexts, strict=True)]
    assert len(set(kept)) == len(kept)
    for n in (1, 2):
        for out in itertools.product((C, D), repeat=n):
            for flat in itertools.product(range(n), repeat=2 * n):
                nxt = np.array(flat).reshape(n, 2)
                assert _behaviour(out, nxt, 6) in kept


def test_named_strategies_are_among_the_two_node_machines():
    outs, nexts = machines(2)
    kept = {_behaviour(o, n, 6) for o, n in zip(outs, nexts, strict=True)}
    for out, nxt in NAMED.values():
        assert _behaviour(out, nxt, 6) in kept


def test_a_machine_is_the_type_we_already_have():
    """AllC, AllD and TFT as machines give the likelihoods of their tables, and the
    Grim machine those of ``GrimType``, on every game of 4 rounds."""
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.1)
    states = _games(4)
    ours = {
        "allc": TableType(env, ALLC),
        "alld": TableType(env, ALLD),
        "tft": TableType(env, TFT),
        "grim": GrimType(env),
    }
    for name, (out, nxt) in NAMED.items():
        machine = AutomatonType(env, np.array(out), np.array(nxt))
        got = game_log_likelihoods([machine], states)
        assert got == pytest.approx(game_log_likelihoods([ours[name]], states))


def test_likelihoods_all_at_once_are_the_ones_type_by_type():
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.05)
    types = automaton_types(env, 2)
    states = _games(4)
    assert machine_log_likelihoods(types, states) == pytest.approx(
        game_log_likelihoods(types, states)
    )


def test_size_prior_halves_the_mass_per_node():
    outs, _ = machines(3)
    sizes = np.array([len(o) for o in outs])
    p = size_prior(outs, decay=0.5)
    assert p.sum() == pytest.approx(1.0)
    assert p[sizes == 2].sum() == pytest.approx(0.5 * p[sizes == 1].sum())
    assert p[sizes == 3].sum() == pytest.approx(0.25 * p[sizes == 1].sum())


def test_learned_prior_recovers_the_mix_and_returns_the_centre_without_data():
    env = IteratedMatrixGame(PD, n_rounds=4, noise=0.05)
    types = automaton_types(env, 2)
    centre = size_prior([k.out for k in types])
    states = _games(4)
    log_likelihoods = machine_log_likelihoods(types, states)
    # Many pseudo-games: the hand-set prior comes back.
    from sdi.inference.automaton_types import learned_prior

    assert learned_prior(log_likelihoods, centre, 1e9) == pytest.approx(
        centre, abs=1e-5
    )
    # No pseudo-games: no step lowers the likelihood, so it beats the centre's.
    w = learned_prior(log_likelihoods, centre, 0.0)

    def fit(p):
        return np.log(np.exp(log_likelihoods) @ p).sum()

    assert w.sum() == pytest.approx(1.0)
    assert fit(w) >= fit(centre)
