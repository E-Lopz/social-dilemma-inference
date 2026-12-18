"""Tests for the leave-one-out max-ent player and seed-generic configs."""

import numpy as np
import pytest

from sdi.agents.maxent_reputation import save_prior
from sdi.evaluation.players import make_players, run
from sdi.evaluation.seeds import with_seed
from sdi.inference.maxent_opponent import make_grid

GRID = {
    "opening": [-3.0, 3.0],
    "nice": [-3.0, 3.0],
    "reciprocal": [0.0, 3.0],
    "wsls": [0.0],
    "reputation": [0.0, 2.0],
}
ENV = {
    "game": "prisoners_dilemma",
    "payoffs": {"R": 2, "S": -1, "T": 3, "P": 0},
    "n_rounds": 3,
}
FIELD = {
    "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
    "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
}


@pytest.fixture
def priors(tmp_path):
    """A different prior for the full data and for each leave-one-out fit."""
    lambdas = make_grid(GRID)
    rng = np.random.default_rng(0)
    paths = {}
    for key in ("full", "AllD", "TFT"):
        weights = rng.random(lambdas.shape[0])
        file = tmp_path / ("prior_em.npz" if key == "full" else f"prior_loo_{key}.npz")
        save_prior(file, weights / weights.sum(), lambdas)
        paths[key] = str(file)
    return paths


def loo_settings(priors, tmp_path):
    return {
        "kind": "maxent_reputation",
        "alpha": 0.5,
        "kappa": 0.0,
        "grid": GRID,
        "prior": priors["full"],
        "loo_prior": str(tmp_path / "prior_loo_{opponent}.npz"),
        "loo_opponents": ["AllD", "TFT"],
    }


def env():
    from sdi.training.experiment import make_env

    return make_env(**ENV, noise=0.0)


def test_loo_player_uses_the_prior_fitted_without_its_opponent(priors, tmp_path):
    players = make_players(env(), {**FIELD, "Ours-LOO": loo_settings(priors, tmp_path)})
    ours = players[-1]
    used = lambda opponent: ours.agent(opponent).planner.config.prior  # noqa: E731
    assert used("TFT") == priors["TFT"]
    assert used("AllD") == priors["AllD"]
    # Not in the EM data (ToM, learners, itself): the prior fitted on all of it.
    assert used("ToM") == priors["full"]
    assert used("Ours-LOO") == priors["full"]
    # Without knowing the opponent, the full prior.
    assert ours.make().planner.config.prior == priors["full"]
    # One planner per prior, shared between agents.
    assert ours.agent("TFT").planner is ours.agent("TFT").planner


def test_loo_player_needs_its_files_and_both_settings(priors, tmp_path):
    settings = loo_settings(priors, tmp_path)
    (tmp_path / "prior_loo_TFT.npz").unlink()
    with pytest.raises(ValueError, match="does not exist"):
        make_players(env(), {**FIELD, "Ours-LOO": settings})
    with pytest.raises(ValueError, match="go together"):
        make_players(env(), {"x": {**settings, "loo_opponents": None}})


def test_tournament_runs_with_a_loo_player(priors, tmp_path):
    config = {
        "env": ENV,
        "noise": [0.0],
        "n_games": 20,
        "players": {**FIELD, "Ours-LOO": loo_settings(priors, tmp_path)},
    }
    result = run(config, seed=0)[0.0]
    assert result.names == ("AllD", "TFT", "Ours-LOO")
    assert np.isfinite(result.payoffs).all()


def test_with_seed_fills_only_the_seed():
    config = {"a": "x/seed{seed}/p_{opponent}.npz", "b": ["{seed}", 3], "c": {"d": 1.5}}
    assert with_seed(config, 4) == {
        "a": "x/seed4/p_{opponent}.npz",
        "b": ["4", 3],
        "c": {"d": 1.5},
    }


def test_tournament_tells_each_player_its_opponent_name():
    """A spy records ``make_against`` calls: each seat gets the other player's name,
    and the self-match gets the player's own name twice."""
    from sdi.agents import FixedAgent
    from sdi.agents.fixed import ALLC
    from sdi.evaluation.tournament import Player, fixed_player, tournament

    calls = []

    def spy(name):
        def make_against(opponent):
            calls.append((name, opponent))
            return FixedAgent(ALLC)

        return Player(name, lambda: FixedAgent(ALLC), make_against=make_against)

    game = env()
    players = [spy("A"), spy("B"), fixed_player("T", ALLC)]
    tournament(game, players, seed=0, n_games=4)
    # A (seat 0) meets B, T, and itself; B (seat 1 against A) meets A, T and itself.
    assert ("A", "B") in calls and ("B", "A") in calls
    assert ("A", "T") in calls and ("B", "T") in calls
    assert calls.count(("A", "A")) == 2 and calls.count(("B", "B")) == 2
    assert {c for c in calls if c[1] not in ("A", "B", "T")} == set()
