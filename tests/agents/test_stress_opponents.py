"""The opponents that break our planners' assumptions (sdi/agents/stress_opponents.py)."""

import numpy as np

from sdi.agents import ALLC, ALLD, TFT, FixedAgent
from sdi.agents.stress_opponents import QLearner, Switcher
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.evaluation.players import make_players
from sdi.training.rollout import play

PD = prisoners_dilemma(R=2.0, S=-1.0, T=3.0, P=0.0)


def test_switcher_changes_after_the_given_round():
    env = IteratedMatrixGame(PD, n_rounds=10, noise=0.0)
    me = Switcher(FixedAgent(ALLC), FixedAgent(ALLD), at=4)
    rollout = play(env, [me, FixedAgent(ALLC)], 3, np.random.default_rng(0))
    assert (rollout.actions[:, :4, 0] == 0).all()
    assert (rollout.actions[:, 4:, 0] == 1).all()


def test_q_learning_update_by_hand():
    """One round: it cooperates (greedy tie goes to C), the other defects. Then
    Q(start, C) = 0 + lr (S + gamma * 0 - 0)."""
    env = IteratedMatrixGame(PD, n_rounds=3, noise=0.0)
    me = QLearner(env, lr=0.5, gamma=0.9, epsilon=0.0, q0=0.0)
    me.reset(1)
    rng = np.random.default_rng(0)
    assert me.act(np.array([START]), rng)[0] == 0
    cd = 1 + 2 * 0 + 1  # we played C, it played D
    me.act(np.array([cd]), rng)
    assert me._q is not None
    assert np.isclose(me._q[0, START, 0], 0.5 * -1.0)
    assert np.isclose(me._q[0, START, 1], 0.0)


def test_myopic_learner_learns_to_defect():
    """With gamma 0, defecting is better in every state of the Prisoner's Dilemma."""
    env = IteratedMatrixGame(PD, n_rounds=40, noise=0.0)
    me = QLearner(env, lr=0.5, gamma=0.0, epsilon=0.1, q0=4.0)  # optimistic: tries both
    rollout = play(env, [me, FixedAgent(TFT)], 200, np.random.default_rng(0))
    assert (rollout.actions[:, -10:, 0] == 1).mean() > 0.8


def test_players_build_from_config():
    env = IteratedMatrixGame(PD, n_rounds=5, noise=0.0)
    players = make_players(
        env,
        {
            "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
            "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
            "Turncoat": {"kind": "switcher", "first": "TFT", "then": "AllD", "at": 2},
            "Learner": {
                "kind": "q_learner",
                "lr": 0.3,
                "gamma": 0.9,
                "epsilon": 0.1,
                "q0": 4.0,
            },
        },
    )
    assert [p.name for p in players] == ["TFT", "AllD", "Turncoat", "Learner"]


def test_a_hazard_lets_the_planner_see_a_turncoat_sooner():
    """Design A with a hazard: against TFT that turns into AllD after 10 rounds, the
    planner stops cooperating sooner than with none."""
    env = IteratedMatrixGame(PD, n_rounds=30, noise=0.0)
    config = {
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
        "AllD": {"kind": "memory_one", "p": [0, 0, 0, 0, 0]},
        "Turncoat": {"kind": "switcher", "first": "TFT", "then": "AllD", "at": 10},
    }
    planner = {
        "kind": "history_planner",
        "prior": 0.5,
        "min_noise": 0.025,
        "knows": ["TFT", "AllD"],
        "alpha": 0.1,
        "care": 1,
        "depth": 2,
    }
    given = []
    for hazard in (0.0, 0.05):
        players = make_players(env, {**config, "Me": {**planner, "hazard": hazard}})
        me, other = players[-1], players[2]
        rollout = play(env, [me.make(), other.make()], 50, np.random.default_rng(0))
        given.append((rollout.actions[:, 12:20, 0] == 0).mean())
    assert given[1] < given[0]


class _Echo:
    """Plays its own observation back (as a move, 0 or 1) and records what it saw."""

    def reset(self, batch_size: int) -> None:
        self.seen: list[int] = []

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        self.seen.append(int(obs[0]))
        return np.zeros(len(obs), dtype=int)


def test_a_fresh_second_player_sees_start_at_the_switch_and_nothing_before():
    env = IteratedMatrixGame(PD, n_rounds=6, noise=0.0)
    watched, fresh = _Echo(), _Echo()
    for then, is_fresh in ((watched, False), (fresh, True)):
        me = Switcher(FixedAgent(ALLD), then, at=3, fresh=is_fresh)
        play(env, [me, FixedAgent(ALLD)], 1, np.random.default_rng(0))
    assert len(watched.seen) == 6 and watched.seen[0] == START
    assert len(fresh.seen) == 3 and fresh.seen[0] == START and fresh.seen[1] != START
