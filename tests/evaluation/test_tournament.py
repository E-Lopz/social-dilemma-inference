"""Tests for tournaments.

Exact before approximate: exact cells are checked against the games' expected returns,
and sampled cells against exact ones, by entering the same fixed strategy with and
without its table.
"""

import numpy as np
import pytest

from sdi.agents import ALLC, ALLD, TFT, WSLS, FixedAgent, memory_one
from sdi.agents.bayesian_tom_coin import CoinGameReciprocator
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


class Turncoat:
    """Cooperates in its first game and defects in all later ones, so its payoffs show
    which games a match is made of."""

    def __init__(self):
        self.games = 0

    def reset(self, batch_size):
        pass

    def act(self, obs, rng):
        return np.full(len(obs), int(self.games > 0))

    def learn(self, obs, actions, rewards, next_obs, done):
        self.games += done


def test_learners_start_anew_in_every_match_and_all_their_games_count():
    game = IteratedMatrixGame(PD, n_rounds=8)
    players = [
        fixed_player("AllC", ALLC),
        Player("Turncoat", Turncoat),
        fixed_player("TFT", TFT),
    ]
    result = tournament(
        game, players, seed=0, n_games=2, learning_games=4, n_learners=3
    )
    R, S, T, P = 3.0, -2.0, 5.0, 0.5
    # One game of cooperation and three of defection, in every match. TFT loses one round
    # of S in each of the three, and then both defect.
    against_tft = (R + 3 * (T + 7 * P) / 8) / 4
    assert result.payoffs[1] == pytest.approx(
        [(R + 3 * T) / 4, (R + 3 * P) / 4, against_tft]
    )
    assert result.payoffs[:, 1] == pytest.approx(
        [(R + 3 * S) / 4, (R + 3 * P) / 4, (R + 3 * (S + 7 * P) / 8) / 4]
    )
    assert result.exact.tolist() == [
        [True, False, True],
        [False, False, False],
        [True, False, True],
    ]


def test_matches_with_learners_need_their_own_settings():
    game = IteratedMatrixGame(PD, n_rounds=8)
    players = [fixed_player("AllC", ALLC), Player("Turncoat", Turncoat)]
    for settings in ({}, {"learning_games": 4}, {"n_learners": 3}):
        with pytest.raises(ValueError, match="learning_games and n_learners"):
            tournament(game, players, seed=0, n_games=2, **settings)
    for settings in (
        {"learning_games": 0, "n_learners": 3},
        {"learning_games": 4, "n_learners": 1},
    ):
        with pytest.raises(ValueError, match="at least"):
            tournament(game, players, seed=0, n_games=2, **settings)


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


LEARNERS = {
    "Q-learner": {
        "kind": "match_learner",
        "algorithm": "q_learning",
        "gamma": 0.9,
        "lr": 0.1,
        "epsilon": 1.0,
        "epsilon_decay": 0.9,
        "min_epsilon": 0.01,
    },
    "REINFORCE": {
        "kind": "match_learner",
        "algorithm": "reinforce",
        "gamma": 0.9,
        "lr": 0.03,
        "baseline_lr": 0.1,
    },
}


def test_learners_enter_from_a_config_without_changing_other_cells():
    without = run({**CONFIG, "noise": [0.0]}, seed=0)[0.0]
    config = {
        **CONFIG,
        "noise": [0.0],
        "learning_games": 100,
        "n_learners": 50,
        "players": {**CONFIG["players"], **LEARNERS},
    }
    result = run(config, seed=0)[0.0]
    assert result.names == (*without.names, "Q-learner", "REINFORCE")
    assert np.array_equal(result.payoffs[:5, :5], without.payoffs)
    assert not result.exact[5:].any()
    assert "from nothing against each opponent" in result.notes["REINFORCE"]
    # The same seed gives the same table.
    assert np.array_equal(run(config, seed=0)[0.0].payoffs, result.payoffs)
    # Both learn that nothing beats defection against AllD, which pays P = 0. Uniform
    # play, their start, pays (S + P) / 2 = -0.5.
    alld = result.names.index("AllD")
    assert np.all(result.payoffs[5:, alld] > -0.3)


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
    with pytest.raises(ValueError, match="unknown algorithm"):
        make_players(game, {"X": {"kind": "match_learner", "algorithm": "nope"}})
    with pytest.raises(ValueError, match="Coin Game"):
        make_players(
            game, {"AC": {"kind": "coin_baseline", "strategy": "always_cooperate"}}
        )
