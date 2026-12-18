"""The learning-rules config runs end to end (configs/learning_match_rules.yaml)."""

import copy
import json
from pathlib import Path

import numpy as np
import yaml

from sdi.evaluation.learning_match import (
    _payoffs,
    learner_cells,
    legibility_counts,
    run,
)
from sdi.inference.history_tree import HistoryTree
from sdi.inference.maxent_opponent import FeatureConfig, feature_table

CFG = yaml.safe_load(
    (Path(__file__).parents[2] / "configs" / "learning_match_rules.yaml").read_text()
)


def test_every_learner_of_the_config_plays_a_game():
    from sdi.agents.fixed import TFT
    from sdi.evaluation.learning_match import MemoryOnePlayer, play_match

    payoffs = _payoffs(CFG)
    tree = HistoryTree(6)
    phi = feature_table(tree, payoffs, FeatureConfig(CFG["rho"], CFG["aspiration"]))
    cells = learner_cells(CFG, tree, phi, payoffs)
    names = {key.split("=", 1)[1] for key, _ in cells}
    assert names == set(CFG["learners"]) and set(CFG["holdout"]) <= names
    for key, make in cells:
        joints = play_match(
            MemoryOnePlayer(TFT, 0),
            make(),
            payoffs,
            6,
            2,
            0.05,
            np.random.default_rng(0),
        )
        assert joints.shape == (2, 6), key


def test_legibility_counts():
    # we C once after their C (1 of 3) and once after their D (1 of 1): legibility 1/3 - 1 = -2/3
    joints = np.array(
        [[0, 0, 2, 3, 1]]
    )  # codes 2 * ours + theirs; rounds: CC CC DC DD CD
    c = legibility_counts(joints)
    # rounds 2..5: previous their moves C, C, C, D; ours C, D, D, C
    assert c["n_after_c"][0] == 3 and c["coop_after_c"][0] == 1
    assert c["n_after_d"][0] == 1 and c["coop_after_d"][0] == 1


def test_teaching_agent_match_through_run(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["game"]["n_rounds"], cfg["n_games"] = 3, 3
    cfg["agents"] = {"teaching_H2": {"kind": "teaching", "horizon": 2}}
    cfg["learners"] = {"kl_natural": cfg["learners"]["kl_natural"]}
    cfg["teaching"].update(top_m=6, n_samples=4, levels=3, max_sweeps=2, use_tree=False)
    cfg["rule_belief"]["maxent"]["grid"] = {
        k: v[:1] for k, v in cfg["rule_belief"]["maxent"]["grid"].items()
    }
    cfg["rule_belief"]["maxent"]["eta"] = [0.1]
    res = run(cfg, 0, tmp_path)
    assert len(res["matches"]) == 3  # three starts
    row = next(iter(res["matches"].values()))
    assert len(row["seeds"][0]["return0"]) == 3
    assert "n_after_c" in row["seeds"][0]
    assert abs(sum(row["family_posterior_final"][0].values()) - 1.0) < 1e-9
    assert json.loads(next(tmp_path.glob("results_*.json")).read_text())
