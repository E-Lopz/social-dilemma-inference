"""Tests for tournaments.

Exact before approximate: exact cells are checked against the games' expected returns,
and sampled cells against exact ones, by entering the same fixed strategy with and
without its table.
"""

import numpy as np
import pytest

from sdi.agents import ALLC, ALLD, TFT, WSLS, FixedAgent, memory_one
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator
from sdi.agents.mixture_filter import MixtureFilterAgent
from sdi.agents.table_filter import TableFilterAgent
from sdi.agents.type_filter import TypeFilterAgent
from sdi.envs import CoinGame, IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.players import make_players, report, run
from sdi.evaluation.tournament import (
    Player,
    fixed_player,
    format_table,
    tournament,
)

# Arbitrary valid payoffs, not from any paper. All distinct, so a swapped seat or
# index changes the result.
PD = prisoners_dilemma(R=3.0, S=-2.0, T=5.0, P=0.5)
MIXED = memory_one(0.3, 0.5, 0.8, 0.1, 0.4)
TABLES = {"AllC": ALLC, "AllD": ALLD, "TFT": TFT, "WSLS": WSLS, "Mixed": MIXED}


def sampled_player(name, table):
    """The same strategy without its table, so its matches are played out."""
    return Player(name, lambda: FixedAgent(table))


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_exact_cells_are_the_expected_returns_per_round(noise):
    game = IteratedMatrixGame(PD, n_rounds=8, noise=noise)
    players = [fixed_player(name, table) for name, table in TABLES.items()]
    result = tournament(game, players, seed=0, n_games=2)

    assert result.names == tuple(TABLES)
    assert result.exact.all()
    assert not result.sem.any()
    tables = list(TABLES.values())
    for i, row in enumerate(tables):
        for j, column in enumerate(tables):
            expected = game.expected_returns(row, column)[0] / game.n_rounds
            assert result.payoffs[i, j] == pytest.approx(expected)
    assert result.averages == pytest.approx(result.payoffs.mean(axis=1))


@pytest.mark.parametrize("noise", [0.0, 0.1])
def test_sampled_cells_match_exact_ones(noise):
    game = IteratedMatrixGame(PD, n_rounds=8, noise=noise)
    exact = tournament(
        game, [fixed_player(n, t) for n, t in TABLES.items()], seed=0, n_games=2
    )
    sampled = tournament(
        game,
        [sampled_player(n, t) for n, t in TABLES.items()],
        seed=0,
        n_games=20_000,
    )
    assert not sampled.exact.any()
    error = np.abs(sampled.payoffs - exact.payoffs)
    assert np.all(error <= 4 * sampled.sem + 1e-12)
    # Not trivially: the mixed strategy's matches really are random.
    assert sampled.sem[-1].min() > 0


def test_only_pairs_of_fixed_players_are_exact():
    game = IteratedMatrixGame(PD, n_rounds=8)
    players = [
        fixed_player("AllC", ALLC),
        fixed_player("TFT", TFT),
        sampled_player("Mixed", MIXED),
    ]
    result = tournament(game, players, seed=0, n_games=100)
    assert result.exact.tolist() == [
        [True, True, False],
        [True, True, False],
        [False, False, False],
    ]


def test_adding_a_player_changes_no_other_cell():
    game = IteratedMatrixGame(PD, n_rounds=8, noise=0.1)
    players = [sampled_player(name, table) for name, table in TABLES.items()]
    small = tournament(game, players[:3], seed=5, n_games=200)
    large = tournament(game, players, seed=5, n_games=200)
    assert np.array_equal(small.payoffs, large.payoffs[:3, :3])
    other_seed = tournament(game, players[:3], seed=6, n_games=200)
    assert not np.array_equal(small.payoffs, other_seed.payoffs)


def test_names_must_be_unique():
    game = IteratedMatrixGame(PD, n_rounds=8)
    players = [fixed_player("TFT", TFT), fixed_player("TFT", WSLS)]
    with pytest.raises(ValueError, match="unique"):
        tournament(game, players, seed=0, n_games=2)


def test_format_table_has_a_row_per_player_and_the_notes():
    game = IteratedMatrixGame(PD, n_rounds=8)
    players = [fixed_player("AllC", ALLC), fixed_player("AllD", ALLD, note="defects")]
    lines = format_table(tournament(game, players, seed=0, n_games=2)).splitlines()
    assert lines[0].split() == ["AllC", "AllD", "average"]
    # AllC gets R against itself and S against AllD.
    assert lines[1].split() == ["AllC", "3.00", "-2.00", "0.50"]
    assert lines[-1] == "AllD: defects"


CONFIG = {
    "env": {
        "game": "prisoners_dilemma",
        "payoffs": {"R": 2, "S": -1, "T": 3, "P": 0},
        "n_rounds": 10,
    },
    "noise": [0.0, 0.05],
    "n_games": 200,
    "players": {
        "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
        "Extort2": {"kind": "extortion", "chi": 2},
        "Grim": {"kind": "memory_one", "p": [1, 1, 0, 0, 0]},
        "ToM": {
            "kind": "bayesian_tom",
            "prior": 0.5,
            "min_noise": 0.05,
            "knows": ["AllD", "TFT"],
        },
    },
}


def test_run_plays_one_tournament_per_error_rate():
    results = run(CONFIG, seed=0)
    assert list(results) == [0.0, 0.05]
    for result in results.values():
        assert result.names == ("AllD", "TFT", "Extort2", "Grim", "ToM")
        assert result.exact[:4, :4].all()
        assert not result.exact[4].any()
        assert result.notes == {"ToM": "told its opponent may be AllD, TFT"}
    # Without errors two reciprocators cooperate throughout: R = 2 every round.
    assert results[0.0].payoffs[4, 4] == pytest.approx(2.0)
    assert "action-error rate 0.05" in report(results)


def test_coin_game_players():
    config = {
        "env": {
            "game": "coin_game",
            "height": 3,
            "width": 3,
            "n_rounds": 6,
            "penalty": 2,
        },
        "noise": [0.0, 0.05],
        "n_games": 50,
        "players": {
            "AC": {"kind": "coin_baseline", "strategy": "always_cooperate"},
            "AD": {"kind": "coin_baseline", "strategy": "always_defect"},
            "ToM": {"kind": "bayesian_tom", "prior": 0.5, "min_noise": 0.02},
        },
    }
    # With min_noise the agent can also play the game without errors.
    for result in run(config, seed=0).values():
        assert result.exact[:2, :2].all()
        assert not result.exact[2].any()
        assert np.isfinite(result.payoffs).all()


def test_coin_game_tom_assumes_at_least_min_noise():
    def assumed(game_noise, **settings):
        env = CoinGame(3, 3, n_rounds=6, penalty=2.0, noise=game_noise)
        config = {"ToM": {"kind": "bayesian_tom", "prior": 0.5, **settings}}
        agent = make_players(env, config)[0].make()
        assert isinstance(agent, CoinGameReciprocator)
        return agent.noise

    assert assumed(0.0, min_noise=0.02) == 0.02
    assert assumed(0.05, min_noise=0.02) == 0.05
    assert assumed(0.05) == 0.05  # without min_noise: the game's
    for settings in ({}, {"min_noise": 0.0}):  # then the game needs errors
        with pytest.raises(ValueError, match="min_noise"):
            assumed(0.0, **settings)
    with pytest.raises(ValueError, match="knows"):
        assumed(0.05, knows=["TFT"])


def test_make_players_rejects_bad_configs():
    game = IteratedMatrixGame(PD, n_rounds=8)
    with pytest.raises(ValueError, match="unknown kind"):
        make_players(game, {"X": {"kind": "nope"}})
    with pytest.raises(ValueError, match="listed before it"):
        make_players(
            game,
            {
                "ToM": {
                    "kind": "bayesian_tom",
                    "prior": 0.5,
                    "min_noise": 0.05,
                    "knows": ["TFT"],
                },
                "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
            },
        )
    with pytest.raises(ValueError, match="Coin Game"):
        make_players(
            game, {"AC": {"kind": "coin_baseline", "strategy": "always_cooperate"}}
        )


def test_type_filter_player_is_built_from_the_config():
    game = IteratedMatrixGame(PD, n_rounds=6, noise=0.0)
    config = {
        "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
        "Filter": {
            "kind": "type_filter",
            "rule": "average",
            "alpha": 0.5,
            "min_noise": 0.02,
            "knows": ["AllD", "TFT"],
        },
    }
    player = make_players(game, config)[-1]
    agent = player.make()
    assert isinstance(agent, TypeFilterAgent)
    assert agent.type_names == ("AllD", "TFT")
    assert agent.env.noise == 0.02  # the game's is 0, so it assumes min_noise
    assert (agent.rule, agent.alpha) == ("average", 0.5)
    assert player.table is None
    assert "AllD, TFT" in player.note
    # It plays a whole tournament, also against itself and in a game without errors.
    result = tournament(game, make_players(game, config), seed=0, n_games=50)
    assert np.isfinite(result.payoffs).all()

    config["Filter"]["knows"] = ["Nobody"]
    with pytest.raises(ValueError, match="not a memory-1 player listed before it"):
        make_players(game, config)


def test_table_filter_player_is_built_from_the_config():
    game = IteratedMatrixGame(PD, n_rounds=6, noise=0.0)
    config = {
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
        "Table": {
            "kind": "table_filter",
            "rule": "sample",
            "alpha": 0.5,
            "n_grid": 5,
            "min_noise": 0.02,
        },
    }
    player = make_players(game, config)[-1]
    agent = player.make()
    assert isinstance(agent, TableFilterAgent)
    assert agent.env.noise == 0.02  # the game's is 0, so it assumes min_noise
    assert (agent.rule, agent.alpha, len(agent.grid)) == ("sample", 0.5, 5)
    assert player.table is None
    result = tournament(game, make_players(game, config), seed=0, n_games=50)
    assert np.isfinite(result.payoffs).all()


def test_table_filter_player_can_start_from_an_expected_strategy():
    game = IteratedMatrixGame(PD, n_rounds=6, noise=0.05)
    settings = {
        "kind": "table_filter",
        "rule": "mean",
        "alpha": 0.5,
        "n_grid": 5,
        "min_noise": 0.02,
    }
    friendly = {**settings, "expects": [1, 1, 0, 1, 0], "strength": 2}
    player = make_players(game, {"Table": friendly})[0]
    agent = player.make()
    agent.reset(1)
    expected = agent.expected_table[0, :, 0]
    assert np.all(expected[[0, 1, 3]] > 0.5) and np.all(expected[[2, 4]] < 0.5)
    assert "expecting" in player.note
    for bad in ({"expects": [1, 1, 0, 1, 0]}, {"strength": 2}):
        with pytest.raises(ValueError, match="both expects and a positive strength"):
            make_players(game, {"Table": {**settings, **bad}})


def test_mixture_filter_player_is_built_from_the_config():
    game = IteratedMatrixGame(PD, n_rounds=6, noise=0.0)
    config = {
        "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
        "Mixture": {
            "kind": "mixture_filter",
            "alpha": 0.5,
            "min_noise": 0.02,
            "knows": ["AllD", "TFT"],
            "learners": ["none", "one"],
            "learner_prior": 0.2,
            "depth": 1,
        },
        "Learners": {
            "kind": "mixture_filter",
            "alpha": 0.5,
            "min_noise": 0.02,
            "learners": ["reactive"],
        },
    }
    players = make_players(game, config)
    agent = players[2].make()
    assert isinstance(agent, MixtureFilterAgent)
    assert agent.names == ("AllD", "TFT", "learner:none", "learner:one")
    assert agent.env.noise == 0.02  # the game's is 0, so it assumes min_noise
    assert (agent.alpha, agent.depth) == (0.5, 1)
    agent.reset(1)
    # The learners share learner_prior, the listed strategies the rest.
    assert agent.beliefs[0] == pytest.approx([0.4, 0.4, 0.1, 0.1])
    assert "AllD, TFT" in players[2].note
    assert players[3].make().names == ("learner:reactive",)
    assert "told nothing" in players[3].note
    result = tournament(game, players, seed=0, n_games=50)
    assert np.isfinite(result.payoffs).all()

    config["Learners"]["learner_prior"] = 0.5
    with pytest.raises(ValueError, match="learner_prior needs knows"):
        make_players(game, config)


def test_history_planner_player_is_built_from_the_config():
    env = IteratedMatrixGame(
        prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0), n_rounds=3, noise=0.0
    )
    planner = {
        "kind": "history_planner",
        "prior": 0.4,
        "knows": ["AllC", "AllD"],
        "min_noise": 0.05,
        "alpha": 0.1,
        "care": 1,
        "depth": 2,
    }
    config = {
        "AllC": {"kind": "memory_one", "p": [1, 1, 1, 1, 1]},
        "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
        "Plain": planner,
        "Robust": {
            **planner,
            "partner_priors": [0.5, 0.2],
            "stranger": 0.1,
            "if_returned": True,
        },
    }
    players = {p.name: p for p in make_players(env, config)}
    plain, robust = players["Plain"].make().planner, players["Robust"].make().planner
    assert plain.env.noise == 0.05  # assumed, though the game has no errors
    assert plain.belief(plain.start(1))[0] == pytest.approx([0.4, 0.3, 0.3])
    assert robust.belief(robust.start(1))[0] == pytest.approx(
        [0.18, 0.18, 0.27, 0.27, 0.1]
    )
    assert list(robust.care) == [1, 1, 0, 0, 0]
    assert robust.if_returned and not plain.if_returned
    with pytest.raises(ValueError, match="stranger must be"):
        make_players(env, {**config, "Bad": {**planner, "stranger": 1.0}})
