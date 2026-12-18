"""Smoke test: the figure functions write PNG and PDF from small synthetic inputs."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "maxent_figures", Path(__file__).parents[2] / "scripts" / "maxent_figures.py"
)
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _trust():
    rows = []
    for prior in ("em", "uniform"):
        for noise in (0.0, 0.05):
            for k in (0.0, 0.1, 1.0):
                for opp in ("field_average", "self_play"):
                    rows.append(
                        dict(
                            prior=prior,
                            noise=noise,
                            kappa=k,
                            opponent=opp,
                            return_ours=9 - k,
                            gap=k,
                        )
                    )
    return {"kappa_star": 0.0, "rows": rows}


def test_all_figures(tmp_path):
    mf._style()
    sp = {
        "rows": [
            {"pair": p, "noise": n, "recovery_slip_k2_pooled": 0.3}
            for p in (
                "TFT-TFT",
                "WSLS-WSLS",
                "ours-ours",
                "ablation-ablation",
                "ours-ablation",
            )
            for n in (0.02, 0.05)
        ]
    }
    tour = {
        "tables": {
            n: {
                "names": ["A", "Ours-EM", "Ours-EM-optimistic"],
                "averages": [1.0, 1.2, 0.9],
            }
            for n in ("0.0", "0.025", "0.1")
        }
    }
    pm = [[[0.1 * t] * 5 for t in range(7)]]
    traj = {
        "0.05": {
            "em": {
                o: [{"posterior_mean": pm[0]}] for o in ("TFT", "WSLS", "AllD", "AllC")
            }
        }
    }
    curves = [
        {
            "learner": lr,
            "partner": p,
            "seed": 0,
            "iteration": it,
            "p_coop_obs0": 0.5,
            "p_coop_obs1": 0.6,
        }
        for lr in ("Naive-tab", "AdAlign-tab")
        for p in ("ours", "ALLD", "TFT", "WSLS")
        for it in (0, 20)
    ]
    em = {
        "planted": {
            "true_proportions": dict(TFT=0.4, AllD=0.3, WSLS=0.3),
            "mass_nearest": dict(TFT=0.4, AllD=0.3, WSLS=0.3),
            "heldout_ll_per_game_learned": -2.0,
            "heldout_ll_per_game_uniform": -2.8,
        }
    }
    written = []
    written += mf.fig_trust(_trust(), tmp_path)
    written += mf.fig_recovery(sp, tmp_path)
    written += mf.fig_tournament(tour, tmp_path)
    written += mf.fig_beliefs({"trajectories": traj}, tmp_path)
    written += mf.fig_learners(curves, tmp_path)
    written += mf.fig_em(em, tmp_path)
    assert len(written) == 12
    assert all(p.exists() and p.stat().st_size > 0 for p in written)
