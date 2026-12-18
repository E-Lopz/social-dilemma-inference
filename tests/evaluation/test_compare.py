"""Comparing candidates over seeds (sdi/evaluation/compare.py)."""

import numpy as np
import pytest

from sdi.evaluation.compare import compare, group_scores, interval, summary

CONFIG = {
    "env": {
        "game": "prisoners_dilemma",
        "payoffs": {"R": 2, "S": -1, "T": 3, "P": 0},
        "n_rounds": 5,
    },
    "seeds": [0, 1, 2],
    "n_games": 20,
    "candidates": ["TFT", "AllD"],
    "groups": {"nice": ["AllC", "TFT"], "nasty": ["AllD"]},
    "players": {
        "AllC": {"kind": "memory_one", "p": [1, 1, 1, 1, 1]},
        "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
    },
}


def test_interval_matches_the_t_formula():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    mean, half = interval(x)
    assert mean == 2.5
    assert np.isclose(half, 3.182 * x.std(ddof=1) / 2)
    with pytest.raises(ValueError):
        interval(np.array([1.0]))


def test_without_errors_fixed_players_score_their_exact_payoffs():
    result = compare(CONFIG, noise=0.0)
    assert result.opponents == ("AllC", "TFT", "AllD")
    tft, alld = result.payoffs[:, 0], result.payoffs[:, 1]
    assert np.allclose(tft, [2, 2, -1 / 5])  # TFT loses only the first round to AllD
    assert np.allclose(alld, [3, 3 / 5, 0])
    scores = group_scores(result, CONFIG["groups"])
    assert np.allclose(scores["nice"][:, 0], 2)
    assert np.allclose(scores["all"][:, 1], (3 + 3 / 5) / 3)


def test_summary_reports_the_paired_difference():
    text = summary(compare(CONFIG, noise=0.1), CONFIG["groups"])
    assert "TFT - AllD" in text
