"""Tests of the config cells, the last-round-defect control and the analysis pairing."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.agents.fixed import TFT
from sdi.evaluation.learning_match import MemoryOnePlayer, learner_cells

ROOT = Path(__file__).resolve().parents[2]
PAY = np.stack([np.array([[2.0, -1.0], [3.0, 0.0]])] * 2)


def test_learner_cells_from_the_config():
    cfg = yaml.safe_load((ROOT / "configs/learning_match_unmodeled.yaml").read_text())
    cells = dict(learner_cells(cfg, None, None, PAY))
    # 3 learners x 3 starts, plus the fictitious-play-only extra start
    assert len(cells) == 10
    assert "reciprocity_prior|learner=fictitious_play" in cells
    assert "reciprocity_prior|learner=q_learning" not in cells
    assert type(cells["cooperative|learner=reinforce_table"]()).__name__ == (
        "ReinforceTableLearner"
    )
    cfg["learners"] = {"q_learning": cfg["learners"]["q_learning"]}
    assert len(learner_cells(cfg, None, None, PAY)) == 3  # a --learners split


def test_last_round_defect_control():
    rng = np.random.default_rng(0)
    p = MemoryOnePlayer(TFT, 0, defect_at=5)
    cc = np.zeros(5, dtype=int)  # five rounds of CC: TFT cooperates, round 6 defects
    assert p.act(cc[:4], rng) == 0
    assert p.act(cc, rng) == 1


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "lma", ROOT / "scripts/learning_match_analysis.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_analysis_pairs_same_learner_start_seed_only(tmp_path):
    lma = _load_script()
    rows = lambda v: {  # noqa: E731
        "return0": [v] * 6,
        "return1": [0.0] * 6,
        "coop0": [0.5] * 6,
        "coop1": [0.5] * 6,
        "coop0_last_round": [0.0] * 6,
    }
    for seed, (a, b) in {"seed0": (3.0, 1.0), "seed1": (5.0, 1.0)}.items():
        d = tmp_path / seed
        d.mkdir()
        res = {
            "eta_grid": [0.0],
            "matches": {
                "adaptive|cooperative|learner=q_learning": {"seeds": [rows(a)]},
                "TFT|cooperative|learner=q_learning": {"seeds": [rows(b)]},
                # a cell only adaptive has must not be paired
                "adaptive|defecting|learner=q_learning": {"seeds": [rows(100.0)]},
            },
        }
        (d / "results_x.json").write_text(json.dumps(res))
    matches = lma.load(tmp_path)
    assert len(matches) == 6
    out = "\n".join(lma.tables(matches, ["adaptive", "TFT"]))
    # pairs: seed0 diff 2, seed1 diff 4 -> mean 3.00, n = 2
    assert "| adaptive − TFT | 2 | 3.00 ± 1.00 |" in out
