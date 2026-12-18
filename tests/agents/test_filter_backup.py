"""The forward filter with Vivaik's soft backup (``sdi/agents/filter_backup.py``)."""

import numpy as np

from sdi.agents import ALLD, TFT, FixedAgent
from sdi.agents.filter_backup import FilterBackupAgent, intended_table
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.history_planner import Planner
from sdi.inference.opponent_models import executed_table
from sdi.inference.opponent_types import TableType
from sdi.inference.soft_bellman import soft_backup
from sdi.training.rollout import play

PD = prisoners_dilemma(R=2, S=-1, T=3, P=0)


def _planner(env, tables, prior, hazard=0.0):
    return Planner(
        env,
        [TableType(env, t) for t in tables],
        prior=np.array(prior),
        care=np.zeros(len(tables)),
        alpha=0.1,
        depth=2,
        hazard=hazard,
    )


def test_intended_table_undoes_the_errors():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.05)
    seen = env.observe(np.arange(env.n_states), 1)
    executed = executed_table(env, TFT)[seen]  # from our side, as the filter gives it
    assert np.allclose(intended_table(env, executed), TFT)


def test_the_prediction_is_the_belief_weighted_mix_of_the_types():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.05)
    planner = _planner(env, [TFT, ALLD], [0.3, 0.7])
    seen = env.observe(np.arange(env.n_states), 1)
    mix = 0.3 * executed_table(env, TFT)[seen] + 0.7 * executed_table(env, ALLD)[seen]
    assert np.allclose(planner.predictive(planner.start(2)), mix)


def test_sure_of_the_type_it_plays_soft_backup_against_that_type():
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.05)
    agent = FilterBackupAgent(_planner(env, [TFT], [1.0]))
    agent.reset(4000)
    moves = agent.act(np.full(4000, START), np.random.default_rng(0))
    want = soft_backup(env, TFT, 0.1, "variational").policy[0, START]
    assert abs((moves == 0).mean() - want[0]) < 0.03


def test_it_cooperates_with_tft_and_defects_against_alld():
    env = IteratedMatrixGame(PD, n_rounds=20, noise=0.0)
    model = IteratedMatrixGame(PD, n_rounds=20, noise=0.025)
    rates = []
    for other in (TFT, ALLD):
        agent = FilterBackupAgent(_planner(model, [TFT, ALLD], [0.5, 0.5], 0.02))
        rollout = play(env, [agent, FixedAgent(other)], 50, np.random.default_rng(1))
        rates.append((rollout.actions[:, 5:15, 0] == 0).mean())
    assert rates[0] > 0.9 and rates[1] < 0.1
