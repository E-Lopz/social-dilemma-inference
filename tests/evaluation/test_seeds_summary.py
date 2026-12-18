"""Tests for the mean and standard error over seeds (``seeds_summary``)."""

import numpy as np
import pytest

from sdi.evaluation.seeds_summary import mean_se, tournament_tables


def test_mean_se_is_std_over_root_n():
    mean, se, n = mean_se([1.0, 2.0, 4.0])
    assert (mean, n) == (pytest.approx(7 / 3), 3)
    assert se == pytest.approx(np.std([1.0, 2.0, 4.0], ddof=1) / np.sqrt(3))
    assert mean_se([5.0]) == (5.0, 0.0, 1)


def test_tournament_tables_rank_and_margin_over_the_best_other_player():
    def run(a, b, c):
        return {
            "tables": {
                "0.0": {"names": ["Ours", "Grim", "Ours-in"], "averages": [a, b, c]}
            }
        }

    runs = {0: run(1.5, 1.4, 1.7), 1: run(1.6, 1.4, 1.8)}
    text = tournament_tables(runs, ours=["Ours", "Ours-in"], in_sample=["Ours-in"])
    lines = text.splitlines()
    assert "| 1 | Ours-in (in-sample) | 1.750 ± 0.050 | 2/2 |" in lines
    assert "| 2 | Ours | 1.550 ± 0.050 | 0/2 |" in lines
    assert "Ours minus the best player that is not ours: 0.150 ± 0.050" in text
